"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第4/4步】
背景：35B同批Top8有72192次分派，4卡各自持有64个完整专家。
前因：只量一个下投影或只计交换机带宽无法推断完整MoE前向的用时。
过程：保留相同输入，比较动态排序、按需派发、直方图和多播，单列固定紧凑参考与纯通信。
后果：测量层内真实工作，不包括前序注意力、残差、加载、建图或后续层。
"""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import traceback

import torch
import torch.distributed as dist

from ablation import TP
from b300_ep import LIB, MODES, Exchange, Shard, allocate, load_shard, local, reduce
from check_ep import check_dynamic, check_reduce, check_top8, compact, error, fixed, inputs, poison
from multimem import LIBRARY, audit_sass
from prepare_assets import LAB, ROOT, check_storage

METHODS = ("nccl", "mc", "mc4")
REPEATS, WARM, ROUNDS = 32, 12, 40


def audit(folder: Path) -> dict:
    """背景：C++向量、Warp内同值匹配与PTX多播需要核验实际编译产物。
    前因：源指针宽度与物理读取宽度可能不同，静态指令也不能当成动态执行量。
    过程：逐个核检查sm_103a的加载、写回与四次多播指令，保留完整反汇编。
    后果：已核验的库才用于计时。
    """
    counts = {"multimem": audit_sass(LIBRARY)}
    text = subprocess.check_output(["cuobjdump", "--dump-sass", str(LIB)], text=True)
    (folder / "ep.sass").write_text(text)
    ops = ("LDG.E.ENL2.256", "STG.E.ENL2.256", "MATCH.ANY", "POPC", "LDGMC.E.HPADD.BF16x8", "STG.E.128.STRONG.SYS",
           "CREDUX.MAX", "CREDUX.MIN.S32")
    assert "code for sm_103a" in text, "需原生B300机器码"
    for section in text.split("Function : ")[1:]:
        symbol = section.partition("\n")[0]
        name = next(key for key in ("histogram", "place", "dispatch", "activate", "combine", "reduce_ep4", "select_ep8") if key in symbol)
        counts[name] = {op: section.count(op) for op in ops}
    assert counts["select_ep8"][ops[6]] == counts["select_ep8"][ops[7]] == 8, "Top8需要8对Warp归约"
    assert counts["histogram"][ops[2]] and counts["histogram"][ops[3]], "局部排序需同值匹配与位计数"
    assert counts["reduce_ep4"][ops[4]] == counts["reduce_ep4"][ops[5]] == 4, "四向量读写指令数错误"
    for key in ("dispatch", "activate", "combine"):
        assert counts[key][ops[0]] and counts[key][ops[1]], f"{key}需要256位读取与写回"
    return counts


def run(name: str, x: torch.Tensor, shard: Shard, buf: Exchange, plan: tuple, partial: torch.Tensor) -> None:
    """背景：同一份对称地址支持本地写回和三种归约。
    前因：若只做原地归约而不重写输入，重放会把上一轮的和再放大4倍。
    过程：独立通信先覆盖相同部分和，完整路径则直接计算到目标地址。
    后果：通信对照含一次等量拷贝，另给出只做拷贝的下界。
    """
    mode, _, method = name.partition("-")
    if mode in ("comm", "short"):
        buf.row.copy_(partial)
    elif mode == "fixed":
        compact(x, shard, plan, buf.row)
    else:
        local(x, shard, mode, buf.row)
    if method != "none":
        reduce(buf, method)


def prepare(x: torch.Tensor, shard: Shard, buf: Exchange, small: Exchange, plan: tuple, ref: dict) -> tuple:
    """背景：先在同一份真实路由上校验输入、局部和与跨卡整层输出。
    前因：速度较快可能源于遗漏专家、丢失少数槽位或重放旧指针。
    过程：独立紧凑计算、哨兵检查、两种尺寸的整数归约和全批重放依次验证。
    后果：图捕获、首次调用和正确性检查全部排除在正式计时之外。
    """
    partial = torch.empty_like(x)
    compact(x, shard, plan, partial)
    checks = dict(rows=plan[0].numel(), boundaries=poison(shard), top8=check_top8(x, shard), local={}, full={})
    for mode in MODES:
        local(x, shard, mode, buf.row)
        value = error(buf.row, partial)
        assert value["relative_l2"] < 2e-4, f"{mode}本地输出与紧凑参考不符"
        checks["local"][mode] = value
    tiny = partial[140::141].contiguous()  # [B,H | 64,2048 | bf16 | 每题末词部分和]
    checks["comm"] = check_reduce(partial, buf)
    checks["short"] = check_reduce(tiny, small)
    tail = allocate(x[:33], shard, buf.group)
    checks["tail"] = check_reduce(partial[:33], tail)
    cases = ["torch-nccl", "vector-nccl", "hist-nccl", "hist-mc", "hist-mc4", "fixed-nccl"]
    cases.extend(f"warp-{method}" for method in METHODS)
    cases.extend(f"{mode}-none" for mode in ("fixed", "vector", "hist", "warp"))
    cases.extend(f"{size}-{method}" for size in ("comm", "short") for method in ("none", *METHODS))
    graphs = {}
    for name in cases:
        dst, src = (small, tiny) if name.startswith("short") else (buf, partial)
        run(name, x, shard, dst, plan, src)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            run(name, x, shard, dst, plan, src)
        graph.replay()
        graphs[name] = graph
        mode, _, method = name.partition("-")
        if mode in ("comm", "short") or method == "none":
            continue
        value = error(dst.row, ref["output"])
        assert value["relative_l2"] < 0.01, f"{name}整层输出超出误差限制"
        mirror = dst.row.clone()
        dist.broadcast(mirror, 0)
        assert torch.equal(dst.row, mirror), "部分卡未收到完整结果"
        checks["full"][name] = value
        if name == "warp-mc":
            checks["switch_input"] = check_dynamic(x, shard, buf, graph, dst.row.clone())
    return graphs, checks, (partial, tiny, tail)


def measure(graphs: dict) -> dict:
    """背景：专家分片负载不同，没有归约的本地路径尤其容易受最快卡影响。
    前因：只报告第0卡或把通信等待重复相加都不能代表关键路径。
    过程：每个候选先同步，交错轮换起点，逐卡记录每32次重放的CUDA事件。
    后果：单轮用四卡最大值，再对40轮取中位数和P90，保留原始序列。
    """
    names = list(graphs)
    samples = {name: [] for name in names}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i in range(WARM + ROUNDS):
        j = i % len(names)
        for name in names[j:] + names[:j]:
            dist.barrier()
            torch.cuda.synchronize()
            graph = graphs[name]
            start.record()
            for _ in range(REPEATS):
                graph.replay()
            end.record()
            end.synchronize()
            if i >= WARM:
                samples[name].append(1000.0 * start.elapsed_time(end) / REPEATS)
    return samples


def report(folder: Path, ranks: list, info: dict, instructions: dict) -> None:
    """背景：每张卡交付路由行数、权重摘要、误差和逐轮事件。
    前因：缺卡或误将4次共享专家计入归约会让总工作量不符。
    过程：检查分片总数和逐组测量轮次，记录输入摘要与各分片时延。
    后果：最终数据可复算中位数、分位数和轮转顺序。
    """
    assert sum(r["checks"]["rows"] for r in ranks) == 72192, "槽位合计错误"
    assert sum(r["checks"]["switch_input"]["changed_rows"] for r in ranks) == 72192, "动态换批时有遗漏"
    result = {}
    for name in ranks[0]["samples_us"]:
        raw = [r["samples_us"][name] for r in ranks]
        maxima = [max(group) for group in zip(*raw, strict=True)]
        assert len(maxima) == ROUNDS and min(maxima) > 0, "逐轮时间缺失"
        result[name] = dict(median_us=statistics.median(maxima), p90_us=sorted(maxima)[35],
                            rank_medians_us=[statistics.median(a) for a in raw])
    files = [Path(__file__), Path(__file__).with_name("check_ep.py"), ROOT / "02_whitebox_engine/b300_ep.py",
             ROOT / "01_kernels_cute_ptx/ep_route.cu", ROOT / "01_kernels_cute_ptx/multimem.cu",
             ROOT / "01_kernels_cute_ptx/multimem.py", LIBRARY, LIB]
    data = dict(utc=datetime.now(timezone.utc).isoformat(), model=info["model"], layer=0,
                route_sha256=info["route_sha256"], reference=info["sha256"], gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, repeats=REPEATS, warm=WARM, rounds=ROUNDS,
                ranks=ranks, timing=result, instructions=instructions,
                sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (folder / "run.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    print({k: round(v["median_us"], 3) for k, v in result.items()}, flush=True)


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
            folder = Path(tempfile.mkdtemp(dir=LAB / "runs", prefix="ep4-"))
            print(folder, flush=True)
            instructions = audit(folder)
        data, ref, info = inputs(args.routes, args.reference, device)
        shard = load_shard(args.model_dir or LAB / "models" / Path(info["model"]).name, rank)
        x = data["hidden"]
        buf = allocate(x, shard, dist.group.WORLD)
        small = allocate(x[:64], shard, dist.group.WORLD)
        plan = fixed(data, ref, shard)
        graphs, checks, hold = prepare(x, shard, buf, small, plan, ref)
        samples = measure(graphs)
        result = dict(rank=rank, checks=checks, samples_us=samples, weights=shard.hashes,
                      peak_bytes=torch.cuda.max_memory_allocated())
        ranks = [None] * TP
        dist.all_gather_object(ranks, result)
        for g in graphs.values():
            g.reset()
        if rank == 0:
            report(folder, ranks, info, instructions)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()
