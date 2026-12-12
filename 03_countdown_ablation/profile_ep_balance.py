"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：初测最慢的是额外承担共享专家的第0片，最繁忙的路由专家分片为第3片。
前因：每卡已有相同隐藏值，可将共享专家按词拆分，也可用独立CUDA流发射。
过程：固定Warp路由、分组投影和归约，比较共享专家所有权、双流执行与合并上投影。
后果：按最大卡时延选择本批次的方案，同时记录分片改变引起的BF16舍入差异。
"""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ablation import TP
from b300_ep import INNER, WIDTH, LIB, Exchange, Shard, allocate, count_layout, load_shard, merge, project, reduce, select
from check_ep import check_dynamic, error, fixed, inputs
from multimem import LIBRARY
from prepare_assets import LAB, ROOT, check_storage
from profile_ep import REPEATS, WARM, ROUNDS, measure

CUTS = {"single": (0, 8, 8, 8, 8), "equal": (0, 2, 4, 6, 8), "biased": (0, 3, 6, 7, 8)}
MODES = ("single", "single_async", "single_fused", "single_fused_async", "equal", "equal_async",
         "biased", "biased_async", "biased_fused", "biased_fused_async")


@dataclass
class Branch:
    """共享专家固定权重、分配给本片的词区间与录图时的流。"""
    weights: dict
    side: torch.cuda.Stream
    start: int
    stop: int
    scratch: torch.Tensor | None
    parallel: bool
    fused: bool


def replicate(shard: Shard) -> dict:
    """背景：首层共享权重原本只加载到第0卡。
    前因：按词拆分时另外3卡也需要全部共享参数。
    过程：一次广播4个BF16矩阵，并为合并上投影的候选预先拼接权重。
    后果：初始化时间单列于测量范围外，每次重放不再发送权重。
    """
    assert shard.layer == 0, "本次试验只处理第0层"
    shapes = {"shared_expert_gate.weight": (1, WIDTH), "shared_expert.gate_proj.weight": (INNER, WIDTH),
              "shared_expert.up_proj.weight": (INNER, WIDTH), "shared_expert.down_proj.weight": (WIDTH, INNER)}
    w = {}
    for k, shape in shapes.items():
        w[k] = shard.weights[k] if shard.rank == 0 else torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        dist.broadcast(w[k], 0)
    w["both"] = torch.cat((w["shared_expert.gate_proj.weight"], w["shared_expert.up_proj.weight"]), dim=0)  # [N,K | 1024,2048 | bf16 | 两矩阵首尾相接]
    return w


def branch(x: torch.Tensor, b: Branch) -> torch.Tensor | None:
    """背景：一个词的共享专家只由一张卡贡献。
    前因：将完整共享结果加在每卡的本地和上会引入4倍贡献。
    过程：各卡只做所属行的投影，写入固定清零缓冲区内互不重叠的行。
    后果：未参与行保持为零，单卡执行完整分支时省去缓冲写回。
    """
    if b.start == b.stop:
        return None
    y = x[b.start:b.stop]
    w = b.weights
    if b.fused:
        gate, up = F.linear(y, w["both"]).chunk(2, dim=1)  # [R,I | 3384,512 | bf16 | 每行的两半]
    else:
        gate = F.linear(y, w["shared_expert.gate_proj.weight"])
        up = F.linear(y, w["shared_expert.up_proj.weight"])
    down = F.linear(F.silu(gate) * up, w["shared_expert.down_proj.weight"])
    result = F.linear(y, w["shared_expert_gate.weight"]).sigmoid() * down
    if b.scratch is None:
        return result
    b.scratch[b.start:b.stop].copy_(result)
    return b.scratch


def forward(x: torch.Tensor, shard: Shard, b: Branch, buf: Exchange, method: str) -> None:
    """背景：共享专家与路由门控的输入相同，两支之间没有数据依赖。
    前因：GPU上同时运行两支也可能争用计算或访存资源。
    过程：并行候选让侧流等待输入，在本地合并前再汇合。串行候选先执行路由分支。
    后果：每张图内部完成同步，计时涵盖所有流及选定的归约。
    """
    main = torch.cuda.current_stream()
    if b.parallel:
        b.side.wait_stream(main)
        with torch.cuda.stream(b.side):
            extra = branch(x, b)
    ids, prob = select(x, shard.weights["gate.weight"], shard.lib)
    layout = count_layout(ids, shard.rank, shard.lib)
    rows = project(x, layout, shard, True)
    if b.parallel:
        main.wait_stream(b.side)
    else:
        extra = branch(x, b)
    merge(rows, layout, prob, extra, buf.row, shard.lib, True)
    if method != "none":
        reduce(buf, method)


def prepare(x: torch.Tensor, shard: Shard, buf: Exchange, ref: dict) -> tuple:
    """背景：所有分配策略都应对每个词恰好执行一次共享分支。
    前因：只验证首次输出可能忽略多流图在重放时缺失的依赖关系。
    过程：逐个检查共享项，捕获后换批再恢复，保存图和所有外部地址。
    后果：每个候选保留单卡局部、整层误差及恢复证据。
    """
    w = replicate(shard)
    graphs, checks, branches = {}, {}, []
    saved = {}
    side = torch.cuda.Stream()
    for mode in MODES:
        scheme = mode.split("_")[0]
        a, b = CUTS[scheme][shard.rank:shard.rank + 2]
        if scheme not in saved:
            saved[scheme] = None if scheme == "single" else torch.zeros_like(x)
        plan = Branch(w, side, a * 1128, b * 1128, saved[scheme], "async" in mode and a < b, "fused" in mode)
        branches.append(plan)
        part = branch(x, plan)
        full = torch.zeros_like(x) if part is None else part.clone()
        dist.all_reduce(full)
        probe = error(full, ref["shared"])
        assert probe["relative_l2"] < 0.001, f"共享分支变化过大{mode}{probe}"
        checks[mode] = dict(interval=[plan.start, plan.stop], shared=probe)
        for method in ("none", "mc", "nccl"):
            name = mode + "-" + method
            forward(x, shard, plan, buf, method)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                forward(x, shard, plan, buf, method)
            graph.replay()
            graphs[name] = graph
            if method == "none":
                continue
            anchor = buf.row.clone()
            mirror = anchor.clone()
            dist.broadcast(mirror, 0)
            assert torch.equal(anchor, mirror), "归约结果在卡间不一致"
            stats = error(anchor, ref["output"])
            assert stats["relative_l2"] < 0.01, "整层输出误差过大"
            checks[mode][method] = stats
            if method == "mc":
                checks[mode]["switch"] = check_dynamic(x, shard, buf, graph, anchor)
    return graphs, checks, branches


def report(folder: Path, ranks: list, info: dict) -> None:
    """背景：同一批中需要同时核对每卡区间、各卡时间和最长卡的变化。
    前因：把各卡中位数的最大值当作整体中位数会掩盖逐轮差异。
    过程：逐轮取最大值，记录完整样本、输入输出摘要、共享专家对照和运行环境。
    后果：便于核验工作量、计算复测偏差和检查每次换批。
    """
    for mode in MODES:
        start = 0
        for r in ranks:
            a, b = r["checks"][mode]["interval"]
            assert a == start and a <= b, "分片覆盖有缺失或重复"
            start = b
        assert start == 9024, "未处理全部共享行"
    timing = {}
    for name in ranks[0]["samples_us"]:
        raw = [r["samples_us"][name] for r in ranks]
        seq = sorted(max(a) for a in zip(*raw, strict=True))
        assert len(seq) == ROUNDS and min(seq) > 0, "逐轮计时缺失"
        timing[name] = dict(median_us=statistics.median(seq), p90_us=seq[35],
                            rank_medians_us=[statistics.median(s) for s in raw])
    files = (Path(__file__), Path(__file__).with_name("profile_ep.py"), Path(__file__).with_name("check_ep.py"),
             ROOT / "02_whitebox_engine/b300_ep.py", LIB, LIBRARY)
    data = dict(utc=datetime.now(timezone.utc).isoformat(), model=info["model"], layer=0,
                route_sha256=info["route_sha256"], reference=info["sha256"], gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, repeats=REPEATS, warm=WARM, rounds=ROUNDS,
                ranks=ranks, timing=timing, sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (folder / "balance.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    print({k: round(v["median_us"], 3) for k, v in timing.items() if k.endswith("-mc")}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--routes", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--model-dir", type=Path)
    args = cli.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需用run_local.sh运行且保留断言")
    check_storage(LAB / "runs", 2 << 30)
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
    try:
        assert dist.get_world_size() == TP and dist.get_rank() == rank, "需要本机4卡"
        if rank == 0:
            folder = Path(tempfile.mkdtemp(dir=LAB / "runs", prefix="ep-balance-"))
            print(folder, flush=True)
        data, ref, info = inputs(args.routes, args.reference, device)
        shard = load_shard(args.model_dir or LAB / "models" / Path(info["model"]).name, rank)
        x = data["hidden"]
        buf = allocate(x, shard, dist.group.WORLD)
        fixed(data, ref, shard)
        graphs, checks, hold = prepare(x, shard, buf, ref)
        samples = measure(graphs)
        result = dict(rank=rank, checks=checks, samples_us=samples, weights=shard.hashes,
                      peak_bytes=torch.cuda.max_memory_allocated())
        ranks = [None] * TP
        dist.all_gather_object(ranks, result)
        for g in graphs.values():
            g.reset()
        if rank == 0:
            report(folder, ranks, info)
    finally:
        dist.destroy_process_group()
