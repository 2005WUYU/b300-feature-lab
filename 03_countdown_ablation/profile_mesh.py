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
from b300_micro_rl import TIMEOUT
from b300_prefill import Prefill, prepare, replay
from b300_rollout import Decoder, capture, draw, rollout
from prepare_assets import LAB, REVISIONS, check_storage

MODES = {"native": ("hist", "nccl"), "warp": ("warp", "nccl"),
         "prefill_mc": ("warp", "hybrid"), "all_mc": ("warp", "mc")}


def build(prompt: torch.Tensor, w: dict, cfg: dict, base: Mesh) -> dict:
    """背景：不同图的KV和递推状态需要独立，但权重和通信域可共享。
    前因：仅修改Python开关不会改变已捕获的CUDA图节点。
    过程：为每种配置重新预热并捕获两个图，按顺序复用同一套多播映射。
    后果：预填充为64个独立提示，解码图固定单位置。
    """
    graphs = {}
    for name, (route, transport) in MODES.items():
        plan = replace(base, route=route, method=transport)
        decoder = capture(prompt, w, cfg, base.group, True, plan)
        prefill = prepare(prompt, w, cfg, base.group, decoder.cache, plan, 1)
        graphs[name] = (decoder, prefill)
    return graphs


def forced(d: Decoder, pre: Prefill, prompt: torch.Tensor, w: dict, words: torch.Tensor, events: list) -> tuple:
    """背景：同一批64题的每个位置都使用原生Top8基准产生的上一个词。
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


def benchmark(prompt: torch.Tensor, w: dict, cfg: dict, base: Mesh) -> dict:
    """背景：四条路径的全部权重相同，只有Top8选择与残差归约发生变化。
    前因：同一条路径总排第一会引入固定顺序偏差。
    过程：每条先预热一次，再以四轮一组轮转首位，总计12轮交错运行。
    后果：对照记录每轮每路径的三个时间和2048个最高分词的一致数。
    """
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    graphs = build(prompt, w, cfg, base)
    ref, _ = rollout(graphs["native"][0], prompt, w, cfg, base.group, 32, True, events)
    words = ref.T.contiguous()  # [S,B | 32,64 | int64 | 每次读64行]
    rng = random.Random(2026)
    samples, modes = [], list(MODES)
    for step in range(13):
        if step % 4 == 1:
            rng.shuffle(modes)
        order = modes if step == 0 else modes[(step-1) % 4:] + modes[:(step-1) % 4]
        for name in order:
            d, pre = graphs[name]
            labels, scores, times = forced(d, pre, prompt, w, words, events)
            if step == 0 and name == "native":
                original, baseline = labels, scores
                assert torch.equal(words, original), "预填充图改变了原生基准输入"
            assert torch.isfinite(scores).all().item(), "概率含非有限值"
            same = (labels == original).sum().item()
            if name in ("native", "warp"):
                assert same == words.numel() and torch.equal(scores, baseline), "切换Top8后预测或概率改变"
            if step:
                samples.append(dict(round=step, mode=name, top1=same, prefill_ms=times[0],
                                    decode_ms=times[1], total_ms=times[2]))
    for d, pre in graphs.values():
        pre.graph.reset()
        d.graph.reset()
    return dict(samples=samples, forced_sha256=hashlib.sha256(words.cpu().numpy().tobytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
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
        info = benchmark(ids.cuda(), w, cfg, mesh)
        if rank == 0:
            info["reference"] = meta
            (folder / "timing.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    finally:
        dist.destroy_process_group()
