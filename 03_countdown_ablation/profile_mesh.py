"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：40层内每个词包含40次路由、40次注意力归约和40次专家归约。
前因：换归约会改变BF16舍入，随后若自由生成，就会比较不同的词和路由负载。
过程：用原生Top8路径先贪心生成，再给四种图逐词回放相同输入，轮换顺序计时。
后果：报告四卡较慢事件时间和固定前缀上的预测变化，首轮准备和逐轮核对不计入。
"""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

from safetensors.torch import load_file
import torch
import torch.distributed as dist

from ablation import MOE, INFERENCE, TP
from b300_mesh import Mesh, load_mesh
from b300_fusion import LIB, create
from b300_micro_rl import TIMEOUT
from b300_prefill import Prefill, prepare, replay
from b300_rollout import Decoder, capture, draw, rollout
from prepare_assets import LAB, REVISIONS, check_storage

MODES = {"native": ("hist", "nccl"), "warp": ("warp", "nccl"),
         "prefill_mc": ("warp", "hybrid"), "all_mc": ("warp", "mc")}


FUSIONS = ("off", "tile", "auto", "phase", "gates", "both", "tile_all", "all")


def build(prompt: torch.Tensor, w: dict, cfg: dict, base: Mesh, fusion: bool = False) -> dict:
    """背景：不同图的KV和递推状态需要独立，但权重和通信域可共享。
    前因：仅修改Python开关不会改变已捕获的CUDA图节点。
    过程：为每种配置重新预热并捕获两个图，按顺序复用同一套多播映射。
    后果：预填充为64个独立提示，解码图固定单位置。
    """
    graphs = {}
    for name in (FUSIONS if fusion else MODES):
        route, transport = ("warp", "nccl") if fusion else MODES[name]
        plan = replace(base, route=route, method=transport, fusion=create(name) if fusion else None)
        decoder = capture(prompt, w, cfg, base.group, True, plan)
        prefill = prepare(prompt, w, cfg, base.group, decoder.cache, plan, 1)
        graphs[name] = (decoder, prefill)
    return graphs


def forced(d: Decoder, pre: Prefill, prompt: torch.Tensor, w: dict, words: torch.Tensor, events: list) -> tuple:
    """背景：同一批64题的每个位置都使用本组基准产生的上一个词。
    前因：复用旧状态、跳过词表头或在计时中同步到CPU都会改变对照。
    过程：全批图重新写入缓存，捕获的单步图运行31次，预测值与强制输入分别保存。
    后果：所有方案执行同样数量的读写，返回逐位置最高分词和对应的对数概率。
    """
    labels = torch.empty_like(words)
    scores = torch.empty_like(words, dtype=torch.float32)
    group = d.plan.group
    dist.barrier(group=group)
    torch.cuda.synchronize()
    events[0].record()
    h = replay(pre, prompt, d.cache)
    labels[0], scores[0] = draw(h, w["lm_head.weight"], group, True)
    d.pos.fill_(prompt.size(1))
    events[1].record()
    for i in range(1, words.size(0)):
        d.ids[:, 0].copy_(words[i - 1])
        d.graph.replay()
        labels[i].copy_(d.ids[:, 0])
        scores[i].copy_(d.logp)
    events[2].record()
    events[2].synchronize()
    stamps = torch.tensor([events[0].elapsed_time(events[1]), events[1].elapsed_time(events[2]),
                           events[0].elapsed_time(events[2])], device="cuda")
    dist.all_reduce(stamps, op=dist.ReduceOp.MAX, group=group)
    return labels, scores, stamps.tolist()


def benchmark(prompt: torch.Tensor, w: dict, cfg: dict, base: Mesh, fusion: bool = False,
              prepared: dict | None = None) -> dict:
    """背景：以同一套权重分别比较通信或逐元素融合。
    前因：同一条路径总排第一会引入固定顺序偏差。
    过程：每条先预热一次，再按路径数轮转首位，通信测12轮，融合测16轮。
    后果：对照记录每轮每路径的三个时间和2048个最高分词的一致数。
    """
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    graphs = prepared if prepared is not None else build(prompt, w, cfg, base, fusion)
    first = next(iter(graphs))
    ref, _ = rollout(graphs[first][0], prompt, w, cfg, base.group, 32, True, events)
    words = ref.T.contiguous()  # [S,B | 32,64 | int64 | 每次读64行]
    rng = random.Random(2026)
    samples, modes = [], list(graphs)
    for step in range(17 if fusion else 13):
        if step % len(modes) == 1:
            rng.shuffle(modes)
        offset = (step - 1) % len(modes) if step else 0
        order = modes[offset:] + modes[:offset]
        for name in order:
            d, pre = graphs[name]
            labels, scores, times = forced(d, pre, prompt, w, words, events)
            if step == 0 and name == first:
                original, baseline = labels, scores
                assert torch.equal(words, original), "预填充图改变了原生基准输入"
            assert torch.isfinite(scores).all().item(), "概率含非有限值"
            same = (labels == original).sum().item()
            if fusion or name in ("native", "warp"):
                assert same == words.numel() and torch.equal(scores, baseline), "切换路径后预测或概率改变"
            if step:
                samples.append(dict(round=step, mode=name, top1=same, logp_equal=torch.equal(scores, baseline),
                                    prefill_ms=times[0],
                                    decode_ms=times[1], total_ms=times[2]))
    for d, pre in graphs.values():
        pre.graph.reset()
        d.graph.reset()
    return dict(samples=samples, logp_sha256=hashlib.sha256(baseline.cpu().numpy().tobytes()).hexdigest(),
                forced_sha256=hashlib.sha256(words.cpu().numpy().tobytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--fusion", action="store_true", help="固定Warp与NCCL，逐项测量融合")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 1 << 30)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP and rank == int(os.environ["RANK"]), "单机四卡"
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=TIMEOUT)
    try:
        meta = json.loads((args.reference / "summary.json").read_text())
        assert meta["model"] in (MOE, INFERENCE) and meta["revision"] == REVISIONS[meta["model"]], "模型修订错误"
        ids = load_file(args.reference / "reference.safetensors")["prompt"]
        assert hashlib.sha256(ids.numpy().tobytes()).hexdigest() == meta["prompt_sha256"], "提示摘要不符"
        if rank == 0:
            folder = Path(tempfile.mkdtemp(prefix="mesh-time-", dir=LAB / "runs"))
            print(folder, flush=True)
        path = LAB / "models" / Path(meta["model"]).name
        cfg, w, wire, mesh = load_mesh(path, dist.group.WORLD)
        info = benchmark(ids.cuda(), w, cfg, mesh, args.fusion)
        if args.fusion:
            info["library"] = hashlib.sha256(LIB.read_bytes()).hexdigest()
        if rank == 0:
            info["reference"] = meta
            (folder / "timing.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    finally:
        dist.destroy_process_group()
