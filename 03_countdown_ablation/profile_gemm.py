"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：64行的原生调用和白盒调用可能使用不同的实际行数。
前因：记录调优期全部候选既增加采集开销，又难以确认最终胜者。
过程：从正式计时目录恢复胜者配置，独立采集计数器或CUDA图时间线，每轮创建一份记录。
后果：测量与解释可以分别审查，原始报告保留在数据盘，报告中的重放时间不参与排名。
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile

import cuda.bindings.driver as cuda
from cutlass.cute.runtime import from_dlpack
import torch

from native_gemm import DENSE, INFERENCE, KEYS, LAB, PTR, REPEATS, ROOT, WORKSPACE, ct
from native_gemm import check_result, check_storage, cute, gemm, libraries, operands, prepare_native, projection

FP4_OPS = "sm__ops_path_tensor_op_utcomma_src_fp4_dst_fp32_sparsity_off.sum"
METRICS = (
    "gpu__time_duration.sum",
    "sm__cycles_elapsed.avg.per_second",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    FP4_OPS,
    "sm__inst_executed_pipe_tensor_subpipe_hmma_op_utchmma_utcqmma_utcomma_scope_1cta.sum",
    "sm__inst_executed_pipe_tensor_subpipe_hmma_op_utchmma_utcqmma_utcomma_scope_2cta.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "lts__t_sectors.sum",
    "launch__waves_per_multiprocessor",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_dynamic",
    "launch__block_size",
    "launch__grid_size",
    "sm__inst_executed_pipe_tma.sum",
    "sm__mem_tensor_writes_op_utccp.sum",
    "sm__ops_path_tensor_op_utcomma_src_fp4_dst_fp32.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sectors_op_read.sum",
    "lts__t_sectors_op_write.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "smsp__warp_issue_stalled_membar_per_warp_active.pct",
    "smsp__warp_issue_stalled_no_instruction_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_drain_per_warp_active.pct",
    "launch__cluster_size",
)


def restore(lt: ct.CDLL, p: PTR, total: int, target: dict) -> int:
    """背景：算法66在两次查询中的索引可能不同。
    前因：照搬序号可能误采另一种簇形状或流水级数。
    过程：逐项匹配算法编号、分块、簇和工作区等10个字段。
    后果：配置无法复现时显式退出，禁止回退默认算法。
    """
    for i in range(total):
        fields = (ct.c_uint32 * len(KEYS))()
        assert lt.lt_config(p, i, fields) == 0, "读取原生候选失败"
        current = dict(zip(KEYS, fields, strict=True))
        current["split_k"] = ct.c_int32(current["split_k"]).value
        if current == target:
            return i
    raise ValueError(f"找不到原始配置{target}")


def capture(source: Path, folder: Path, case: str, tool: str, models: tuple[Path, Path], group: int) -> None:
    """背景：在35B专家down的64行对照中，最快原生库可直接处理64行。
    前因：若重新调优、重做权重选择或在采集期编译，采样对象会改变。
    过程：核对真实权重摘要和候选，预热后采两条获胜路径，另保留相同CTA下的另一步长。
    后果：每个NVTX范围都有明确的形状与算法，原生多核调用可在时间线上复核。
    """
    row = json.loads((source / case / "result.json").read_text())
    m, k = row["m"], row["k"]
    times = {name: v["median_us"] for name, v in row["time"].items()}
    official = min((key for key in times if key.startswith("lt") and "_pad" not in key), key=times.get)
    white = min((key for key in times if key.startswith("k") and "_gm" not in key), key=times.get)
    control = ("k64" if white.startswith("k96") else "k96") + "_" + white.partition("_")[2]
    if group:
        white, control = "k96_cta2", f"k96_cta2_gm{group}"
    label, _, variant = official.partition("_")
    lib = "cublas_local.so" if label == "lt130101" and (LAB / "cache/cublas_local.so").exists() else "cublas_reference.so"
    pack, lt = libraries(lib)
    assert label == f"lt{lt.lt_version()}", "需要加载原计时使用的cuBLASLt"
    requested = row["searches"][label]["first" if variant == "default" else "selected"]["config"]
    w, origin = projection(models[0] if row["model"] == DENSE else models[1], k)
    assert origin["weight_sha256"] == row["weight_sha256"], "权重字节与原计时不同"
    buffers, ref, info = operands(m, w, pack)
    out = buffers[4]  # [Mp,N | 128,2048 | bf16 | 复用输出]
    stream = torch.cuda.current_stream().cuda_stream
    args = [from_dlpack(v, assumed_align=32) for v in buffers]
    args.append(cuda.CUstream(stream))
    scratch = torch.empty(WORKSPACE, dtype=torch.uint8, device="cuda")  # [B | 268435456 | uint8 | 单设备]
    plan = PTR()
    compiled, graphs, labels = {}, {}, []
    try:
        _, total = prepare_native(lt, plan, buffers, scratch, m)
        idx = restore(lt, plan, total, requested)
        for name in (official, white, control):
            out.fill_(float("nan"))
            scope = case + "-" + name
            if name != official:
                step, _, variant = name[1:].partition("_cta")
                pair, _, width = variant.partition("_gm")
                # 正式计时已核验SASS。采集时直接比较机器码，避免向cuobjdump子进程注入分析器。
                dst = folder / scope
                dst.mkdir()
                arch = "sm_103a" if step == "96" else "sm_100f"
                options = f"--gpu-arch={arch} --keep-cubin --keep-ptx --dump-dir={dst}"
                compiled[name] = cute.compile(gemm, *args, int(step), True, int(pair), int(width or 0), options=options)
                saved, = (source / case / name).glob("*.cubin")
                current, = dst.glob("*.cubin")
                assert current.read_bytes() == saved.read_bytes(), f"{scope}与正式计时的机器码不同"
            graph = torch.cuda.CUDAGraph()
            for n in (1, REPEATS if tool == "nsys" else 1):
                if n > 1:
                    graph.capture_begin()
                if name == official:
                    rc = lt.lt_run(plan, idx, stream, n)
                    assert rc == 0, f"原生执行失败{rc}"
                else:
                    for _ in range(n):
                        compiled[name](*args)
                if n > 1:
                    graph.capture_end()
                    graph.replay()
                    graphs[name] = graph
            check_result(out, ref, m, len(info["probe_columns"]))
            labels.append({"scope": scope, "us": times[name], "ops": 2 * m * row["n"] * k,
                           "config": requested if name == official else name})
        torch.cuda.synchronize()
        with torch.cuda.profiler.profile():
            for entry in labels:
                with torch.cuda.nvtx.range(entry["scope"]):
                    name = entry["scope"].removeprefix(case + "-")
                    if tool == "nsys":
                        graphs[name].replay()
                    elif name == official:
                        assert lt.lt_run(plan, idx, stream, 1) == 0, "单次计数器采集失败"
                    else:
                        compiled[name](*args)
            torch.cuda.synchronize()
        (folder / f"{case}.json").write_text(json.dumps(labels, indent=2))
    finally:
        torch.cuda.synchronize()
        lt.lt_close(plan)


def counters(folder: Path, binary: str, labels: list[dict]) -> list[str]:
    """背景：K=512的K=96路径会执行6条乘加，物理K为576。
    前因：大批量的13轮重放会扰动时钟，原生切分K还可能附带归约内核。
    过程：按NVTX范围逐核提取计数器，按同一调用合计FP4操作数，除以2MNK。
    后果：保留完整原始报告和可读表格，任何多核范围均只报告一次正式时延。
    """
    cmd = [binary, "--import", str(folder / "kernels.ncu-rep"), "--csv", "--page", "raw",
           "--print-nvtx-rename", "kernel", "--print-units", "base"]
    with (folder / "raw.csv").open("x") as out:
        subprocess.run(cmd, stdout=out, check=True)
    by_scope = {label["scope"]: [] for label in labels}
    with (folder / "raw.csv").open() as file, (folder / "counters.csv").open("x", newline="") as out:
        reader = csv.DictReader(file)
        next(reader)
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["scope", "kernel", "logical_ops", *METRICS])
        for row in reader:
            key, sep, name = row["Kernel Name"].partition("/")
            assert sep and key in by_scope, f"未标记的内核{name}"
            values = [row[metric].replace(",", "") for metric in METRICS]
            by_scope[key].append((float(row[FP4_OPS].replace(",", "")), int(row["dram__bytes_read.sum"].replace(",", ""))))
            logical = next(label["ops"] for label in labels if label["scope"] == key)
            writer.writerow([key, name, logical, *values])
    lines = ["|范围|正式耗时/μs|核数|实际FP4操作数/2MNK|显存读取/MB|", "|---|---:|---:|---:|---:|"]
    for entry in labels:
        scope = entry["scope"]
        ops = sum(x[0] for x in by_scope[scope])
        read = sum(x[1] for x in by_scope[scope])
        assert ops >= entry["ops"], f"{scope}未采到完整FP4乘加"
        lines.append(f"|{scope}|{entry['us']:.3f}|{len(by_scope[scope])}|{ops / entry['ops']:.4f}|{read/1e6:.3f}|")
    return lines


def timeline(folder: Path, labels: list[dict]) -> list[str]:
    """背景：同流顺序提交3张图，每张各含64次矩阵乘。
    前因：图中子节点的correlationId可能为0，不能直接以它匹配父调用。
    过程：核对NVTX内的发射顺序，按首个GPU节点顺序匹配不重叠的图，再统计每张图的核数。
    后果：额外归约核按原图保留，时间线上的时延只供诊断。
    """
    path = folder / "timeline.sqlite"
    with (folder / "profiler.log").open("a") as log:
        subprocess.run(["nsys", "export", "-t", "sqlite", "-o", str(path), str(folder / "timeline.nsys-rep")],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        launches = db.execute("""SELECT n.text FROM NVTX_EVENTS n JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
            ON r.start BETWEEN n.start AND n.end AND r.globalTid=n.globalTid JOIN StringIds s ON s.id=r.nameId
            WHERE s.value LIKE 'cudaGraphLaunch%' ORDER BY r.start""").fetchall()
        assert [key for key, in launches] == [row["scope"] for row in labels], "NVTX范围和图发射次序不符"
        graphs = db.execute("""WITH nodes AS (SELECT graphId,start,end,demangledName,
            max(end) OVER(PARTITION BY graphId ORDER BY start,end ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
            AS prior_end FROM CUPTI_ACTIVITY_KIND_KERNEL)
            SELECT graphId,min(start),max(end),count(*),count(distinct demangledName),sum(max(0,start-prior_end))
            FROM nodes GROUP BY graphId ORDER BY min(start)""").fetchall()
    finally:
        db.close()
    lines = ["|范围|正式耗时/μs|图编号|核数|不同内核名|首末核跨度/μs|无核区间总计/μs|", "|---|---:|---:|---:|---:|---:|---:|"]
    previous = 0
    for entry, (graph, start, end, count, names, idle) in zip(labels, graphs, strict=True):
        assert graph and start >= previous and count >= REPEATS and count % REPEATS == 0, "图有重叠或节点缺失"
        previous = end
        # 时间戳可重叠。只把本节点起点晚于此前所有节点终点的正差计为间隙。
        span = (end - start) / 1000
        lines.append(f"|{entry['scope']}|{entry['us']:.3f}|{graph}|{count}|{names}|{span:.3f}|{idle/1000:.3f}|")
    return lines


def timing_table(source: Path, folder: Path) -> None:
    """背景：组宽4在32768行可能获益，却可能在2048行退化。
    前因：每个形状只汇报胜者会掩盖同一CTA改动的负收益。
    过程：从各形状完整计时取出每条路径的中位数、P90、误差与实际配置。
    后果：对照表保留未入选的正式路径，按形状复核网格和步长的独立贡献。
    """
    with (source / "summary.csv").open() as file, (folder / "timing.csv").open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["M", "N", "K", "path", "median_us", "p90_us", "relative_L2", "max_edge", "rounds",
                         "mean_MHz", "unique", *KEYS])
        for shape in csv.DictReader(file):
            case = source / f"m{int(shape['M'])}-k{int(shape['K'])}"
            row = json.loads((case / "result.json").read_text())
            for name, times in row["time"].items():
                check = row["checks"][name]
                config = []
                if name.startswith("lt"):
                    label, _, variant = name.rpartition("_")
                    pool = row["searches"][label]
                    chosen = pool["first" if variant == "default" else "selected"]["config"]
                    config = [pool["unique"]] + [chosen[key] for key in KEYS]
                else:
                    config = [""] * (len(KEYS) + 1)
                writer.writerow([row["m"], row["n"], row["k"], name, round(times["median_us"], 6),
                                 round(times["p90_us"], 6), check["relative_l2"], check["edge_max"],
                                 row["rounds"], round(row["mean_mhz"], 2), *config])


def collect(args: argparse.Namespace, meta: dict) -> None:
    """背景：每次采集都需保留计时来源、运行环境与可追溯的原始文件。
    前因：普通程序的权重加载、调优和数值核验也会产生GPU工作。
    过程：创建独立目录，限定采集范围，记录命令、版本和时间，再按工具类型导出。
    后果：失败时留下未完成标记，成功后按相同格式汇总，后续多轮可合并审查。
    """
    folder = Path(tempfile.mkdtemp(prefix=f"profile-{args.tool}-", dir=LAB / "runs"))
    print(folder, flush=True)
    use_ncu = args.tool == "ncu"
    binary = args.ncu if use_ncu else "nsys"
    version = subprocess.check_output([binary, "--version"], text=True).strip().splitlines()[-1]
    if use_ncu:
        cmd = [binary, "--cache-control", "none", "--clock-control", "none", "--nvtx", "--profile-from-start", "off",
               "--target-processes", "application-only", "--devices", "0", "--metrics", ",".join(METRICS),
               "--export", str(folder / "kernels")]
    else:
        cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
               "--sample=none", "--cpuctxsw=none", "--cuda-graph-trace=node", "-o", str(folder / "timeline")]
    cmd.extend([sys.executable, __file__, *sys.argv[1:], "--child", str(folder)])
    stamp = datetime.now(timezone.utc).isoformat()
    info = {"time": stamp, "tool": version, "device": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "command": cmd, "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "source": meta}
    (folder / "run.json").write_text(json.dumps(info, indent=2))
    paths = f"原生、K=96双CTA原网格及行分组{args.group_m}" if args.group_m else "原生、原网格白盒胜者及同CTA另一步长"
    note = [f"# {args.tool}采集记录", "", f"{stamp}，{version}，可见设备{info['device']}。",
            f"计时来源{args.source.name}，基线{meta['commit']}，工作区有修改={meta['dirty']}。",
            f"{meta['gpu']}，驱动{meta['driver']}，CUDA{meta['cuda']}，cuBLASLt{meta['cublas_lt']}。",
            f"形状{'、'.join(args.cases)}，同一权重与随机种子，检查数值后采集{paths}。",
            "耗时均来自无分析器的CUDA图中位数。命令和源码摘要见run.json，本轮全部正式路径含误差与P90见timing.csv。",
            "原始报告kernels.ncu-rep，逐核指标见counters.csv。" if use_ncu else
            f"原始报告timeline.nsys-rep，节点见timeline.sqlite，每图{REPEATS}次调用。", ""]
    record = folder / "record.md"
    record.write_text("\n".join(note + ["采集未完成。\n"]))
    timing_table(args.source, folder)
    with (folder / "profiler.log").open("x") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    labels = [entry for case in args.cases for entry in json.loads((folder / f"{case}.json").read_text())]
    rows = counters(folder, binary, labels) if use_ncu else timeline(folder, labels)
    record.write_text("\n".join(note + rows) + "\n")
    print(record.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从原生对照中恢复胜者，独立采集Nsight报告")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tool", required=True, choices=("ncu", "nsys"))
    parser.add_argument("--cases", required=True, nargs="+")
    parser.add_argument("--group-m", type=int, default=0, help="固定K=96双CTA，比较原网格和指定行分组")
    parser.add_argument("--ncu", default="/opt/ncu/ncu")
    parser.add_argument("--dense-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--moe-dir", type=Path, default=LAB / "models" / Path(INFERENCE).name)
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请使用run_local.sh且启用断言")
    check_storage(LAB / "runs", 2 << 30)
    args.source = args.source.resolve(strict=True)
    assert args.source.parent == LAB / "runs", "仅接受本仓库的计时目录"
    assert args.tool == "ncu" or len(args.cases) == 1, "每次时间线仅采一个形状"
    assert all(re.fullmatch("m[0-9]+-k[0-9]+", x) for x in args.cases), "形状名称例如m64-k512"
    assert len(set(args.cases)) == len(args.cases), "形状列表存在重复"
    with (args.source / "summary.csv").open() as file:
        valid = {f"m{row['M']}-k{row['K']}" for row in csv.DictReader(file)}
    assert set(args.cases) <= valid, "所选形状未完成正式计时"
    meta = json.loads((args.source / "metadata.json").read_text())
    assert not args.group_m or args.group_m in meta["group_m"], "该行分组未参加正式对照"
    for path, digest in meta["sha256"].items():
        local = (ROOT / path).resolve(strict=True)
        assert local.is_relative_to(ROOT) and hashlib.sha256(local.read_bytes()).hexdigest() == digest, f"{path}已变化"
    if args.child is None:
        collect(args, meta)
    else:
        assert args.child.resolve(strict=True).parent == LAB / "runs", "报告必须保存在数据盘"
        assert torch.cuda.get_device_properties(0).name == meta["gpu"], "采集设备型号和计时不符"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_stream(torch.cuda.Stream())
        for case in args.cases:
            capture(args.source, args.child, case, args.tool, (args.dense_dir, args.moe_dir), args.group_m)
