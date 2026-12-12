"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：一次CUDA图发射内同时包含路由、分组乘法、本地合并与归约。
前因：仅看计时无法确认是否使用目标内核，重放中也可能出现额外复制。
过程：同时启动4卡，只在负载最重的第3片跟踪一次完整图的每个GPU节点。
后果：时间线用于核对内核顺序和通信类型，不用含分析器的时延作排名。
"""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import traceback

import torch
import torch.distributed as dist

from ablation import TP
from b300_ep import allocate, load_shard
from check_ep import error, fixed, inputs
from prepare_assets import LAB, check_storage
from profile_ep import prepare
from profile_ep_balance import prepare as prepare_balance

SCOPES = ("torch-nccl", "fixed-nccl", "vector-nccl", "hist-nccl", "warp-nccl",
          "warp-mc", "warp-mc4", "short-nccl", "short-mc", "short-mc4",
          "equal-mc", "equal_async-mc", "biased-mc", "biased_async-mc", "biased_fused-mc", "biased_fused_async-mc")


def worker(args: argparse.Namespace, rank: int) -> None:
    """背景：只有第3卡需要保留时间线，四卡必须按相同次序做集合通信。
    前因：CUDA图重放只有一次主机调用，仍需查看实际执行的各个图节点。
    过程：让第3卡单独在Nsight Systems下启动，四卡在原有形状上分别预热。
    后果：每个范围从空闲流开始，内核和内存操作全部在范围结束前完成。
    """
    if rank == 3 and not args.child:
        cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
               "--capture-range-end=stop", "--sample=none", "--cpuctxsw=none", "-o", str(args.folder / "timeline"),
               sys.executable, __file__, *sys.argv[1:], "--child"]
        os.execvp(cmd[0], cmd)
    if args.child:
        # 当前进程已装入采集器，后续cuobjdump子进程无需继承注入库。
        os.environ.pop("LD_PRELOAD", None)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
    try:
        data, ref, info = inputs(args.routes, args.reference, device)
        shard = load_shard(args.model_dir or LAB / "models" / Path(info["model"]).name, rank)
        x = data["hidden"]
        buf = allocate(x, shard, dist.group.WORLD)
        small = allocate(x[:64], shard, dist.group.WORLD)
        # 紧凑图只保留张量地址，第二批图分配工作区时仍须持有行号、权重和结束偏移。
        plan = fixed(data, ref, shard)
        graphs, checks, hold = prepare(x, shard, buf, small, plan, ref)
        more, tests, branches = prepare_balance(x, shard, buf, ref)
        graphs.update(more)
        for name in SCOPES:
            graphs[name].replay()
            if not name.startswith("short-"):
                mode, method = name.split("-")
                expected = checks["full"][name] if name in checks["full"] else tests[mode][method]
                assert error(buf.row, ref["output"]) == expected, f"{name}新增图后输出改变"
        torch.cuda.synchronize()
        if rank == 3:
            torch.cuda.profiler.start()
        for name in SCOPES:
            dist.barrier()
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range(name):
                graphs[name].replay()
                torch.cuda.synchronize()
        if rank == 3:
            torch.cuda.profiler.stop()
        for graph in graphs.values():
            graph.reset()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def overlap(kernels: list[dict]) -> int:
    """背景：记录到两个流无法证明两支同时占用了设备。
    前因：直接把所有核时长相加会重复计算重叠区间。
    过程：按开始和结束事件扫描，累加至少两个计算核同时活跃的时间。
    后果：不计内存拷贝、归约或屏障，重叠时间也不能直接当作无分析器时的节省量。
    """
    events = []
    for row in kernels:
        if row["name"].startswith(("barrier_kernel", "reduce_tp4", "reduce_ep4", "nccl")):
            continue
        t = row["start_ns"]
        events.extend(((t, 1), (t + row["duration_ns"], -1)))
    total = active = prev = 0
    for t, change in sorted(events):
        if active >= 2:
            total += t - prev
        prev, active = t, active + change
    assert active == 0, "计算核区间不完整"
    return total


def summarize(folder: Path) -> dict:
    """背景：只需本进程各NVTX区间内部的内核节点与显式复制。
    前因：集合通信可能在另一个流发射，按单一流筛选会遗漏节点。
    过程：按起止时间选取完整区间内的各条流，记录相对时间并核对最后一段通信。
    后果：每个范围保留按启动时刻排序的内核名和时间，范围外的同步通信单独排除。
    """
    db = sqlite3.connect((folder / "timeline.sqlite").as_uri() + "?mode=ro", uri=True)
    groups = {}
    try:
        tables = {x[0] for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for name in SCOPES:
            spans = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=?", (name,)))
            assert len(spans) == 1, f"{name}区间缺失或重复"
            left, right = spans[0]
            rows = list(db.execute("""SELECT k.start,k.end,s.value,k.streamId FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON k.shortName=s.id WHERE k.start>=? AND k.end<=? ORDER BY k.start""", (left, right)))
            assert rows, f"{name}缺少节点"
            kernels = [dict(name=k, start_ns=a - left, duration_ns=b - a, stream=s) for a, b, k, s in rows]
            labels = [k.lower() for _, _, k, _ in rows]
            comm = {"nccl": "nccl", "mc": "reduce_tp4", "mc4": "reduce_ep4"}[name.split("-")[-1]]
            assert sum(comm in k for k in labels) == 1, f"{name}归约节点不符{labels}"
            if name.startswith(("warp-", "equal", "biased")):
                for symbol in ("select_ep8", "histogram", "place", "dispatch", "activate", "combine"):
                    assert sum(k == symbol for k in labels) == 1, f"{name}缺少{symbol}或重复{labels}"
            copies = []
            if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
                copies = [r[0] for r in db.execute("""SELECT bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
                    WHERE start>=? AND end<=?""", (left, right))]
            groups[name] = dict(nodes=len(rows), scope_ns=right - left, copies=copies, kernels=kernels,
                                compute_overlap_ns=overlap(kernels))
    finally:
        db.close()
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="35B第0层EP4的第3片时间线")
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请使用run_local.sh并启用断言")
    check_storage(LAB / "runs", 2 << 30)
    if args.folder is not None:
        assert args.folder.resolve().parent == LAB / "runs", "采集目录必须在本地实验目录中"
        assert int(os.environ["WORLD_SIZE"]) == TP, "需要4卡"
        worker(args, int(os.environ["LOCAL_RANK"]))
    else:
        folder = Path(tempfile.mkdtemp(prefix="trace-ep-", dir=LAB / "runs"))
        print(folder, flush=True)
        cmd = ["torchrun", "--standalone", "--nproc-per-node=4", __file__, *sys.argv[1:], "--folder", str(folder)]
        with (folder / "profiler.log").open("x") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=240)
            subprocess.run(["nsys", "export", "-t", "sqlite", "-o", str(folder / "timeline.sqlite"),
                            str(folder / "timeline.nsys-rep")], check=True, stdout=log, stderr=subprocess.STDOUT)
        meta = json.loads((args.reference / "summary.json").read_text())
        files = (Path(__file__), Path(__file__).with_name("profile_ep.py"), Path(__file__).with_name("profile_ep_balance.py"))
        report = dict(nsys=subprocess.check_output(["nsys", "--version"], text=True).strip(),
                      model=meta["model"], rank=3, reference=meta["sha256"], groups=summarize(folder),
                      sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        (folder / "trace.json").write_text(json.dumps(report, indent=2))
        print({name: row["nodes"] for name, row in report["groups"].items()})
