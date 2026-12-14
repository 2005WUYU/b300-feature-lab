"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：35B的40层仅10层使用完整注意力，生成时多数位置为带缓存的单步。
前因：只算注意力速度比会漏掉其余层、路由变化和30层递推状态的开销。
过程：在两种真实预填充规模上分别捕获四张图，固定解码输入，交错计时并检查全词表。
后果：每轮保留四卡最慢事件、最高分一致数与首层注意力输入的摘要。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

from safetensors.torch import save_file
import torch
import torch.distributed as dist

from ablation import TP
from b300_attention import LIB, MODES, create
from b300_fusion import create as fusion
from b300_mesh import Mesh, load_mesh
from b300_micro_rl import TIMEOUT
from b300_prefill import prepare
from b300_rollout import capture, draw
from prepare_assets import LAB, check_storage
from profile_mesh import forced
from verify_fusion import inputs
from verify_mesh import distribution, logits


def build(ids: torch.Tensor, w: dict, cfg: dict, mesh: Mesh, cache: dict,
          copies: int, folder: Path | None, reverse: bool) -> tuple:
    """背景：实际评估使用64个不同提示，训练侧采样会共享每题的8条轨迹。
    前因：不同批量的专家调度及舍入可能不同，不能共用末词分数作参考。
    过程：逐配置预热、捕获，保存第0卡首个完整注意力层的QKV供同形状重放。
    后果：全部图重填同一解码缓存，计时区间不包含诊断和词表收集。
    """
    graphs, scores = {}, {}
    for name in reversed(MODES) if reverse else MODES:
        plan = create(name)
        if name == "ex2" and folder:
            plan.sample = []
        local = dict(cfg, prefill_attention=plan)
        if cfg.get("gate_first"):
            baseline = prepare(ids, w, dict(local, gate_first=False), mesh.group, cache, mesh, copies)
            original = baseline.last.clone()
            baseline.graph.reset()
        pre = prepare(ids, w, local, mesh.group, cache, mesh, copies)
        if cfg.get("gate_first"):
            assert torch.equal(original, pre.last), "交换门乘顺序改变了末词隐藏状态"
        graphs[name] = pre
        scores[name] = logits(pre.last[::copies].contiguous(), w["lm_head.weight"], mesh.group)
        if name == "ex2" and folder:
            payload = {k: v.contiguous().cpu() for k, v in zip(("q", "k", "v"), plan.sample, strict=True)}
            assert tuple(payload["q"].shape) == (64 // copies, 4, 141, 256), "需本卡真实头数与提示长度"
            save_file(payload, folder / f"qkv-{64 // copies}.safetensors")
    drift = {name: distribution(x, scores["sdpa"]) for name, x in scores.items()}
    assert torch.equal(scores["shared"], scores["tmem"]), "概率位置不应改变分数"
    return graphs, drift


def measure(prompt: torch.Tensor, w: dict, cfg: dict, mesh: Mesh, copies: int, folder: Path | None,
            args: argparse.Namespace) -> dict:
    """背景：完整图含通信、词表抽样、缓存写入与解码，首位和后续词开销不同。
    前因：一处指数舍入差异可能改变后续所有输入和路由。
    过程：用原生路径生成32词作为强制前缀，各图在同一批次轮换先后次序。
    后果：保留每次首位、后31位和整步时延，单独检查共享与驻留版的逐位一致。
    """
    ids = prompt[:64 // copies].repeat_interleave(copies, dim=0)
    decoder = capture(ids, w, cfg, mesh.group, True, mesh)
    graphs, drift = build(ids, w, cfg, mesh, decoder.cache, copies, folder, args.reverse)
    if args.trace:
        dist.barrier(group=mesh.group)
        torch.cuda.synchronize()
        if mesh.group.rank() == 0:
            torch.cuda.cudart().cudaProfilerStart()
        for name in MODES:
            with torch.cuda.nvtx.range(f"attention/{copies}/{name}"):
                graphs[name].graph.replay()
                torch.cuda.synchronize()
        if mesh.group.rank() == 0:
            torch.cuda.cudart().cudaProfilerStop()
        for pre in graphs.values():
            pre.graph.reset()
        decoder.graph.reset()
        return dict(scores=drift)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    words = ids.new_empty((32, ids.size(0)))
    graphs["sdpa"].graph.replay()
    words[0], _ = draw(graphs["sdpa"].last, w["lm_head.weight"], mesh.group, True)
    decoder.pos.fill_(ids.size(1))
    for step in range(1, 32):
        decoder.ids[:, 0].copy_(words[step - 1])
        decoder.graph.replay()
        words[step].copy_(decoder.ids[:, 0])
    records, modes = [], list(MODES)
    span = len(modes)
    rng = random.Random(2026)
    for step in range(args.rounds + 1):
        if step % span == 1:
            rng.shuffle(modes)
        offset = (step - 1) % span if step else 0
        results = {}
        for name in modes[offset:] + modes[:offset]:
            with torch.cuda.nvtx.range(f"attention/{copies}/{name}"):
                labels, scores, times = forced(decoder, graphs[name], ids, w, words, events)
            assert torch.isfinite(scores).all().item(), "对数概率非有限"
            results[name] = (labels, scores)
            if name == "sdpa":
                assert torch.equal(labels, words), "原生固定前缀回放发生变化"
            if step:
                records.append(dict(round=step, mode=name, top1=(labels == words).sum().item(),
                                    prefill_ms=times[0], decode_ms=times[1], total_ms=times[2]))
        assert all(torch.equal(a, b) for a, b in zip(results["shared"], results["tmem"], strict=True)), "驻留改变预测"
    for pre in graphs.values():
        pre.graph.reset()
    decoder.graph.reset()
    return dict(samples=records, scores=drift, forced_sha256=hashlib.sha256(words.cpu().numpy().tobytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument("--gate-first", action="store_true", help="仅交换预填充输出门两个乘数的顺序")
    cli.add_argument("--rounds", type=int, default=4 * len(MODES))
    cli.add_argument("--trace", action="store_true", help="单独跟踪64个不同提示的预填充图")
    args = cli.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 1 << 30)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP and rank == int(os.environ["RANK"]), "单机四卡"
    assert args.rounds > 0 and args.rounds % len(MODES) == 0, "需按完整模式数轮转"
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=TIMEOUT)
    try:
        folder = None
        if rank == 0:
            folder = Path(tempfile.mkdtemp(prefix="mesh-attention-", dir=LAB / "runs"))
            print(folder, flush=True)
        ref, ids, _ = inputs(args.reference, rank)
        cfg, w, wire, mesh = load_mesh(LAB / "models" / Path(ref["model"]).name, dist.group.WORLD)
        cfg["gate_first"] = args.gate_first
        mesh.fusion = fusion("all")
        mesh.side = torch.cuda.Stream()
        info = dict(reference=ref, library=hashlib.sha256(LIB.read_bytes()).hexdigest(), reverse=args.reverse, gate_first=args.gate_first)
        for copies in ((1,) if args.trace else (1, 8)):
            info[str(64 // copies)] = measure(ids, w, cfg, mesh, copies, folder, args)
            if folder:
                (folder / "timing.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    finally:
        dist.destroy_process_group()
