"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：训练侧每次刷新会覆盖每卡96个BF16矩阵，共1132462080字节。
前因：只看一次打包内核无法分开发射、临时副本和加载宽度的影响。
过程：固定4B第0片，轮换逐矩阵和两种批量刷新，各测直接发射及CUDA图。
后果：单独采集1个逐矩阵参考和两次全批更新，分析器中的时延不参与排名。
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
import time

import torch

from ablation import DENSE
from b300_infer import Weights, load_text
from b300_mlp import Plan, create, pack_1d16, refresh_weights, repack
from b300_tp import partition
from nvfp4 import LIBRARY
from prepare_assets import LAB, ROOT, check_storage
from profile_gemm import METRICS
from profile_pack import count_kernels

MODES = ("serial", "generic", "wide")
FIRST = "layers.0.mlp.gate_proj.weight"


def run(mode: str, plan: Plan, w: Weights) -> None:
    """背景：逐个处理和分组处理必须对同一批矩阵操作。
    前因：增益与数据地址影响解码重放。
    过程：每条路径都把完整结果写入已分配的联合投影与独立分片。
    后果：第一次创建目标的开销不计入刷新。
    """
    if mode == "serial":
        repack(plan, w)
    else:
        refresh_weights(plan, w, mode == "wide")


def collect(plan: Plan, w: Weights) -> None:
    """背景：采集逐个矩阵的全部重复内核会多次重放数百次同形状操作。
    前因：首个参考包含框架计算、转换和3次原位回写，只有一次投影的数据量。
    过程：标明各自范围，批量版两次都做完整96个矩阵。
    后果：参考的核数和流量只代表单个分片。
    """
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile():
        with torch.cuda.nvtx.range("single"):
            fresh = pack_1d16(w[FIRST], plan.lib)
            for dest, src in zip(plan.tensors[FIRST], fresh, strict=True):
                dest.copy_(src)
        for mode in MODES[1:]:
            with torch.cuda.nvtx.range(mode):
                refresh_weights(plan, w, mode == "wide")
        torch.cuda.synchronize()


def measure(plan: Plan, w: Weights) -> dict:
    """背景：6种路径各做同样的完整刷新。
    前因：按版本顺序连续测量可能混入升频影响，图内外主机代价也不同。
    过程：预热并记录图节点，每轮旋转首个候选，保留全部CUDA事件和墙钟样本。
    后果：墙钟含主机调用和流同步，设备时间也可能包含等待主机发射的间隙。
    """
    graphs, counts = {}, {}
    for mode in MODES:
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            run(mode, plan, w)
        graph.replay()
        graphs[mode] = graph
        counts[mode] = count_kernels(graph)
    assert counts["generic"] == counts["wide"] == 4, "批量刷新应发射4个内核"
    names = [(m, g) for m in MODES for g in (False, True)]
    samples = {m + ("-graph" if g else ""): [] for m, g in names}
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for j in range(42):
        offset = j % len(names)
        for mode, replay in names[offset:] + names[:offset]:
            a.record()
            start = time.perf_counter_ns()
            if replay:
                graphs[mode].replay()
            else:
                run(mode, plan, w)
            b.record()
            b.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1000.0
            if j >= 6:
                samples[mode + ("-graph" if replay else "")].append([1000.0 * a.elapsed_time(b), elapsed])
    medians = {key: list(map(statistics.median, zip(*rows))) for key, rows in samples.items()}
    return dict(kernels=counts, median_us=medians, samples_us=samples)


def profile(folder: Path, binary: str) -> None:
    """背景：每份NCU报告必须和无分析器样本分开。
    前因：设备重放影响数据驻留和时钟，硬件指标应映射到明确的NVTX范围。
    过程：另起进程复测，导出原始报告和按核整理的计数器。
    后果：原始文件可供复核，两组批量范围必须各有4个核。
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
            assert sep and scope in ("single", "generic", "wide"), "缺少采集范围"
            counts[scope] += 1
            writer.writerow([scope, name, *[row[m].replace(",", "") for m in METRICS]])
    assert counts["single"] > 0 and counts["generic"] == counts["wide"] == 4, "采集不完整"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="4B真实TP4第0分片全量权重刷新与NCU对照")
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--ncu", type=str)
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请使用run_local.sh并开启断言")
    check_storage(LAB / "runs", 2 << 30)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    folder = args.child or Path(tempfile.mkdtemp(prefix="profile-refresh-", dir=LAB / "runs"))
    print(folder, flush=True)
    cfg, full = load_text(args.model_dir, torch.device("cuda", 0))
    weights, wire = partition(full, 0)
    del full
    plan = create(96, True, "grid", True, True)
    repack(plan, weights)
    ref = {k: tuple(x.clone() for x in v) for k, v in plan.tensors.items()}
    digest = hashlib.sha256()
    for key in sorted(ref):
        data = weights[key].view(torch.uint8)  # [M,2K | 2304,5120 | uint8 | 原始字节]
        digest.update(data.cpu().numpy())
    for mode in MODES:
        for values in plan.tensors.values():
            for value in values:
                value.zero_()
        run(mode, plan, weights)
        for key, values in plan.tensors.items():
            assert all(torch.equal(x, y) for x, y in zip(values, ref[key], strict=True)), f"{mode}写回错误{key}"
    files = [LIBRARY, Path(__file__), ROOT / "02_whitebox_engine/b300_mlp.py",
             ROOT / "01_kernels_cute_ptx/refresh_fp4.cuh", ROOT / "01_kernels_cute_ptx/round_fp4.cu"]
    info = dict(model=DENSE, rank=0, weights=digest.hexdigest(), gpu=torch.cuda.get_device_name(),
                sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                torch=torch.__version__, cuda=torch.version.cuda)
    if args.child:
        assert info == json.loads((folder / "run.json").read_text())["inputs"], "采集输入或代码不一致"
        collect(plan, weights)
    else:
        stats = measure(plan, weights)
        print(stats["kernels"], stats["median_us"], flush=True)
        report = dict(inputs=info, utc=datetime.now(timezone.utc).isoformat(), timing=stats)
        (folder / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        if args.ncu:
            profile(folder, args.ncu)
