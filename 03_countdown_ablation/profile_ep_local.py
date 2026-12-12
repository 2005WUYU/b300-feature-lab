"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：第3片在两份首层路由中均收到最多行，且不含共享专家。
前因：四卡端到端时间无法区分全局Top8、分派、投影和合并的代价。
过程：取同一份分片输入，逐项重放并另起进程采集各核，核对实际图节点数。
后果：定位局部访存与等待。独立调用改变缓存状态，不用分项之和替代整层时间。
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

from b300_ep import LIB, TOP, Shard, load_shard, count_layout, merge, move, select, sorted_layout
from check_ep import fixed, inputs
from prepare_assets import LAB, ROOT, check_storage
from profile_gemm import METRICS
from profile_pack import count_kernels

N = 32


def cases(data: dict, ref: dict, shard: Shard) -> tuple:
    """背景：路由、两次投影与合并必须使用一致的有效行。
    前因：分配的尾部容量可能含有未初始化值，不能纳入结果核对。
    过程：对真实分片构造独立输入，预先计算投影供合并复用，校验各中间结果。
    后果：每个候选只计入自身工作，分组投影单独查看原生核。
    """
    n = fixed(data, ref, shard)[0].numel()
    x = data["hidden"]
    gate = shard.weights["gate.weight"]
    ids, prob = select(x, gate)
    layout = count_layout(ids, shard.rank, shard.lib)
    up = shard.weights["experts.gate_up_proj"].transpose(1, 2)  # [E,K,N | 64,2048,1024 | bf16 | K连续]
    down = shard.weights["experts.down_proj"].transpose(1, 2)  # [E,K,N | 64,512,2048 | bf16 | K连续]
    original = sorted_layout(ids, shard.rank)
    src = move(x, layout, shard.lib, True)
    both = F.grouped_mm(src, up, offs=layout.ends)
    hidden = move(both, layout, shard.lib, False)
    rows = F.grouped_mm(hidden, down, offs=layout.ends)
    a, b = torch.empty_like(x), torch.empty_like(x)
    ops = {
        "select": lambda: select(x, gate),
        "warp": lambda: select(x, gate, shard.lib),
        "sort": lambda: sorted_layout(ids, shard.rank),
        "hist": lambda: count_layout(ids, shard.rank, shard.lib),
        "gather": lambda: x.index_select(0, original.order // TOP),
        "dispatch": lambda: move(x, layout, shard.lib, True),
        "up": lambda: F.grouped_mm(src, up, offs=layout.ends),
        "activate": lambda: move(both, layout, shard.lib, False),
        "down": lambda: F.grouped_mm(hidden, down, offs=layout.ends),
        "materialize": lambda: merge(rows, layout, prob, None, a, shard.lib, False),
        "combine": lambda: merge(rows, layout, prob, None, b, shard.lib, True),
    }
    for run in ops.values():
        run()
    assert torch.equal(a, b), "两套贡献合并不一致"
    assert torch.equal(src[:n], ops["gather"]()[:n]), "有效派发行不一致"
    left, right = both[:n].chunk(2, dim=1)  # [R,H | 21135,512 | bf16 | 有效区]
    assert torch.equal(hidden[:n], F.silu(left) * right), "门控舍入不一致"
    return ops, n


def measure(ops: dict) -> dict:
    """背景：直方图包含整数扫描，通用框架排序会调用多种核。
    前因：单次重放的主机间隙可能超过单个小核的运行时间。
    过程：单独捕获一次操作统计节点，再将32次调用放入同一张图，轮换40次。
    后果：按每次调用返回事件耗时，并保存全部原始样本与节点数。
    """
    graphs, counts = {}, {}
    for name, run in ops.items():
        once = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(once, stream=torch.cuda.current_stream()):
            run()
        once.replay()
        counts[name] = count_kernels(once)
        torch.cuda.synchronize()
        once.reset()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            for _ in range(N):
                run()
        graphs[name] = g
    names = list(graphs)
    samples = {m: [] for m in names}
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i in range(52):
        j = i % len(names)
        for mode in names[j:] + names[:j]:
            a.record()
            graphs[mode].replay()
            b.record()
            b.synchronize()
            if i >= 12:
                samples[mode].append(1000.0 * a.elapsed_time(b) / N)
    return dict(kernels=counts, median_us={k: statistics.median(v) for k, v in samples.items()}, samples_us=samples)


def profile(folder: Path, binary: str, expected: dict) -> None:
    """背景：每份NCU报告必须和无分析器样本分开。
    前因：设备重放影响数据驻留和时钟，硬件指标应映射到明确的NVTX范围。
    过程：另起进程复测，导出原始报告和按核整理的计数器。
    后果：原始文件可供复核，图中核数与同一范围实际核数要一致。
    """
    cmd = [binary, "--cache-control", "none", "--clock-control", "none", "--nvtx", "--profile-from-start", "off",
           "--target-processes", "application-only", "--devices", "0", "--metrics", ",".join(METRICS),
           "--export", str(folder / "kernels"), sys.executable, __file__, *sys.argv[1:], "--child", str(folder)]
    version = subprocess.check_output([binary, "--version"], text=True).strip().splitlines()[-1]
    (folder / "ncu.json").write_text(json.dumps(dict(command=cmd, version=version), indent=2))
    with (folder / "profiler.log").open("x") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
    with (folder / "raw.csv").open("x") as out:
        subprocess.run([binary, "--import", str(folder / "kernels.ncu-rep"), "--csv", "--page", "raw",
                        "--print-nvtx-rename", "kernel", "--print-units", "base"], stdout=out, check=True)
    counts = Counter()
    with (folder / "raw.csv").open() as source, (folder / "counters.csv").open("x") as dest:
        reader = csv.DictReader(source)
        next(reader)
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(["scope", "kernel", *METRICS])
        for row in reader:
            scope, sep, name = row["Kernel Name"].partition("/")
            # CUB嵌套范围在导出时可能遮住外层NVTX名。核对它们在本次发射序列中的归属。
            parent = {"cub::DeviceRadixSort": "sort", "cub::DeviceScan::InclusiveScan": "hist"}
            scope = parent.get(scope, scope)
            assert sep and scope in expected, "缺少采集范围"
            counts[scope] += 1
            writer.writerow([scope, name, *[row[m].replace(",", "") for m in METRICS]])
    assert dict(counts) == expected, f"节点数与采集不符{counts}和{expected}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第3分片真实Top8、分组投影与合并")
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--ncu", type=str)
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需用run_local.sh运行且保留断言")
    check_storage(LAB / "runs", 2 << 30)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    folder = args.child or Path(tempfile.mkdtemp(prefix="ep-local-", dir=LAB / "runs"))
    print(folder, flush=True)
    data, ref, info = inputs(args.routes, args.reference, torch.device("cuda", 0))
    shard = load_shard(args.model_dir or LAB / "models" / Path(info["model"]).name, 3)
    ops, num = cases(data, ref, shard)
    torch.cuda.synchronize()
    if args.child:
        with torch.cuda.profiler.profile():
            for name, run in ops.items():
                with torch.cuda.nvtx.range(name):
                    run()
            torch.cuda.synchronize()
    else:
        result = measure(ops)
        files = (Path(__file__), ROOT / "02_whitebox_engine/b300_ep.py", LIB)
        result.update(utc=datetime.now(timezone.utc).isoformat(), repeats=N, rounds=40, warm=12, model=info["model"],
                      route_sha256=info["route_sha256"], reference=info["sha256"], gpu=torch.cuda.get_device_name(),
                      rank=shard.rank, rows=num, weights=shard.hashes, torch=torch.__version__, cuda=torch.version.cuda,
                      sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        (folder / "local.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(result["median_us"], result["kernels"], flush=True)
        if args.ncu:
            profile(folder, args.ncu, result["kernels"])
