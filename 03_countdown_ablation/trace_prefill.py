"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：K96采样预填充即使缩到8行，直接发射耗时仍接近64行。
前因：只看图重放时间无法区分设备工作量和主机发射空隙。
过程：仅分析本次TP4的第0个进程，预热后按同步区间采集CUDA图节点与逐次发射。
后果：保留原版时间线与分组计数，分析器附加开销不进入速度排名。
"""

import argparse
from collections import Counter
from datetime import timedelta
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

from ablation import DENSE, TP
from b300_infer import dense_hidden, load_text
from b300_mlp import create, repack
from b300_prefill import fanout, prepare, replay
from b300_tp import partition
from countdown_loop import COUNTDOWN, GROUP, batches, prompt_batch
from prepare_assets import LAB, check_storage

SCOPES = ("direct64", "direct8", "graph64", "graph8")


def worker(args: argparse.Namespace, rank: int) -> None:
    """背景：只有第0卡需要保留时间线，四卡必须按相同次序做集合通信。
    前因：CUDA图重放只有一次主机调用，仍需查看实际执行的各个图节点。
    过程：让第0卡单独在Nsight Systems下启动，四卡在原有形状上分别预热。
    后果：每个范围从空闲流开始，内核和内存操作全部在范围结束前完成。
    """
    if rank == 0 and not args.child:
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
    torch.manual_seed(args.seed)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
    try:
        if rank == 0:
            from transformers import AutoTokenizer

            args.steps, args.evaluate = 1, 0
            tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
            item = batches(args, tok)[0]
        else:
            item = ("end", [])
        ids, _ = prompt_batch(rank, item)
        cfg, full = load_text(args.model_dir, device)
        w, wire = partition(full, rank)
        del full
        plan = create(96, True, "grid", True, True, batch=True)
        repack(plan, w)
        group = dist.group.WORLD
        target = {}
        dense_hidden(ids, w, cfg, group, target, plan=plan)
        a, b = [prepare(ids, w, cfg, group, target, plan, n) for n in (1, GROUP)]
        small = ids[::GROUP].contiguous()
        # 捕获时未执行图外的相等性检查，单独预热，避免首次用到的核加载落入采集区。
        for pre in (a, b):
            replay(pre, ids, target)
        dist.barrier()
        torch.cuda.synchronize()
        if rank == 0:
            torch.cuda.profiler.start()
        for scope in SCOPES:
            dist.barrier()
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range(scope):
                if scope == "direct64":
                    dense_hidden(ids, w, cfg, group, target, plan=plan)
                elif scope == "direct8":
                    last = dense_hidden(small, w, cfg, group, b.source, plan=plan)[:, -1]
                    fanout(b.source, target, GROUP)
                    last.repeat_interleave(GROUP, 0)
                else:
                    replay(a if scope == "graph64" else b, ids, target)
                torch.cuda.synchronize()
        if rank == 0:
            torch.cuda.profiler.stop()
        a.graph.reset()
        b.graph.reset()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def summarize(folder: Path) -> dict:
    """背景：计算流与通信流可能同时活跃。
    前因：直接累加核时长会重复计算重叠部分，分析器也可能延长集合通信中的等待。
    过程：对每个已同步的NVTX区间合并内核时间段，分开计数通信、内存和主机API。
    后果：无核执行的时段还可能包含复制、同步和采集开销，不能全算作CPU瓶颈。
    """
    db = sqlite3.connect((folder / "timeline.sqlite").as_uri() + "?mode=ro", uri=True)
    groups = {}
    try:
        for name in SCOPES:
            spans = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=?", (name,)))
            assert len(spans) == 1, f"{name}区间缺失或重复"
            left, right = spans[0]
            rows = list(db.execute("""SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON k.shortName=s.id WHERE k.start>=? AND k.end<=? ORDER BY k.start""", (left, right)))
            assert rows, f"{name}未取到图节点"
            end, union, comm = rows[0][0], 0, 0
            names = Counter()
            for begin, stop, label in rows:
                union += max(0, stop - max(begin, end))
                end = max(end, stop)
                names[label] += 1
                if "nccl" in label.lower():
                    comm += stop - begin
            api = dict(db.execute("""SELECT s.value, count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN StringIds s ON r.nameId=s.id WHERE r.start>=? AND r.end<=? GROUP BY s.value""", (left, right)))
            copies = list(db.execute("""SELECT bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE start>=? AND end<=?""", (left, right)))
            groups[name] = dict(kernels=len(rows), kernel_ns=union, between_kernels_ns=end - rows[0][0] - union,
                                nccl_sum_ns=comm, scope_ns=right - left, memcpy=len(copies),
                                bytes_copied=sum(x[0] for x in copies), names=dict(names), runtime=api)
    finally:
        db.close()
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="仅采集本次4B K96第0个进程的预填充时间线")
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--countdown-dir", type=Path, default=LAB / "datasets" / Path(COUNTDOWN).name)
    parser.add_argument("--seed", type=int, default=2026)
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
        folder = Path(tempfile.mkdtemp(prefix="trace-prefill-", dir=LAB / "runs"))
        print(folder, flush=True)
        cmd = ["torchrun", "--standalone", "--nproc-per-node=4", __file__, *sys.argv[1:], "--folder", str(folder)]
        with (folder / "profiler.log").open("x") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=240)
            subprocess.run(["nsys", "export", "-t", "sqlite", "-o", str(folder / "timeline.sqlite"),
                            str(folder / "timeline.nsys-rep")], check=True, stdout=log, stderr=subprocess.STDOUT)
        report = dict(nsys=subprocess.check_output(["nsys", "--version"], text=True).strip(),
                      seed=args.seed, model=DENSE, groups=summarize(folder))
        (folder / "trace.json").write_text(json.dumps(report, indent=2))
        print({name: row["kernels"] for name, row in report["groups"].items()})
