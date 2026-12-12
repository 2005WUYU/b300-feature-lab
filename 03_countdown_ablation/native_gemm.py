"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：相同8192行在35B专家和4B稠密层上未必适合相同的官方算法。
前因：只拿cuBLASLt第0个候选与调过分块的白盒路径比较，会低估原生实现。
过程：按真实形状查询、独立筛选并计时，记录候选、入选配置、误差和逐轮数据。
后果：同一批输入可用于独立的计数器采集，采集期间的耗时不进入性能表。
"""

import argparse
import csv
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import pynvml as nv
import torch

from ablation import DENSE, INFERENCE
from blackwell_gemm import gemm
from compare_gemm import LAYERS, REPEATS, SEED, audit, measure, operands, projection
from nvfp4 import K64, K96, LIBRARY, SHAPES
from prepare_assets import LAB, ROOT, check_storage

WORKSPACE = 256 << 20
KEYS = ("id", "tile", "split_k", "reduction", "swizzle", "custom", "stages", "inner", "cluster", "workspace")
PTR = ct.c_void_p
INT = ct.c_int


def libraries(filename: str) -> tuple[ct.CDLL, ct.CDLL]:
    """背景：打包库与原生矩阵乘库均接收64位CUDA地址。
    前因：ctypes默认整数为32位，若未声明类型，指针高位可能丢失。
    过程：设置本次运行需要的5个原生接口的参数和返回类型。
    后果：矩阵乘和量化复用当前流，库版本从实际加载的动态库读取。
    """
    pack = ct.CDLL(str(LIBRARY))
    pack.launch_pack.argtypes = [PTR, PTR, PTR, INT, PTR]
    pack.launch_pack.restype = INT
    lt = ct.CDLL(str(LAB / "cache" / filename))
    lt.lt_open.argtypes = [ct.POINTER(PTR), INT, INT, INT, PTR, PTR, PTR, PTR, PTR, ct.c_float, PTR, ct.c_size_t]
    lt.lt_open.restype = INT
    lt.lt_close.argtypes = [PTR]
    lt.lt_close.restype = None
    lt.lt_config.argtypes = [PTR, INT, ct.POINTER(ct.c_uint32)]
    lt.lt_config.restype = INT
    lt.lt_expand.argtypes = [PTR, INT]
    lt.lt_expand.restype = INT
    lt.lt_run.argtypes = [PTR, INT, PTR, INT]
    lt.lt_run.restype = INT
    lt.lt_version.argtypes = []
    lt.lt_version.restype = ct.c_size_t
    return pack, lt


def native_search(lt: ct.CDLL, problem: PTR, count: int, recompute: int) -> tuple[int, list[dict]]:
    """背景：64行的默认列表可能仅有1项，而公开的同精度配置超过200项。
    前因：一次发射的主机计时与实际内核时间不成比例。
    过程：去重后各自预热并捕获短图，按事件中位数选出前8项，再独立交错测量。
    后果：保留全部配置和筛选时间，正式对照中再次测量首选与调优结果。
    """
    stream = torch.cuda.current_stream().cuda_stream
    seen, trials, shortlisted = set(), [], {}
    left = torch.cuda.Event(enable_timing=True)
    right = torch.cuda.Event(enable_timing=True)
    for i in range(count):
        fields = (ct.c_uint32 * len(KEYS))()
        assert lt.lt_config(problem, i, fields) == 0, "原生算法参数读取失败"
        if tuple(fields) in seen:
            continue
        seen.add(tuple(fields))
        config = dict(zip(KEYS, fields, strict=True))
        config["split_k"] = ct.c_int32(config["split_k"]).value
        trial = {"index": i, "config": config}
        trials.append(trial)
        status = lt.lt_run(problem, i, stream, 1)
        if status:
            trial["rejected"] = status
            continue
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        code = lt.lt_run(problem, i, stream, 8)
        graph.capture_end()
        assert code == 0, "候选图录制失败"
        graph.replay()
        elapsed = []
        for _ in range(3):
            left.record()
            graph.replay()
            right.record()
            right.synchronize()
            elapsed.append(left.elapsed_time(right) * 1000 / 8)
        trial["screen_us"] = median(elapsed)
        shortlisted[i] = (trial, graph)
        if len(shortlisted) > 8:
            slow = max(shortlisted, key=lambda j: shortlisted[j][0]["screen_us"])
            del shortlisted[slow]
    assert shortlisted and "rejected" not in trials[0], "没有可运行的原生首选或入围配置"
    order = list(shortlisted)
    samples = {j: [] for j in order}
    for _ in range(12):
        for j in order:
            left.record()
            for _ in range(recompute):
                shortlisted[j][1].replay()
            right.record()
            right.synchronize()
            samples[j].append(left.elapsed_time(right) * 1000 / (8 * recompute))
        order = order[1:] + order[:1]
    for j, (trial, _) in shortlisted.items():
        trial["finalist_us"] = median(samples[j])
    best = min(order, key=lambda j: shortlisted[j][0]["finalist_us"])
    return best, trials


def check_result(out: torch.Tensor, ref: torch.Tensor, m: int, edge_count: int) -> dict:
    """背景：2048列的专家输出中，个别边界行可能整行量化为0。
    前因：仅检查全矩阵误差可能漏掉一行，零参考行也不能直接相除。
    过程：限制检查范围到实际M，按独立FP32解码结果分别核对全矩阵、边界与零行。
    后果：对全部正式候选执行同一误差门限，失败则该组不发布。
    """
    expected = ref[:m]  # [M,N | 64,2048 | fp32 | 逻辑行主序]
    diff = out[:m].float() - expected  # [M,N | 64,2048 | fp32 | 行主序]
    norms = expected[:edge_count].norm(dim=1)  # [P | 11 | fp32 | 边界行]
    zero = norms == 0  # [P | 11 | bool | 零行位置]
    assert not diff[:edge_count][zero].count_nonzero().item(), "零行必须严格一致"
    edge = (diff[:edge_count].norm(dim=1) / norms.masked_fill(zero, 1)).max().item()
    error = (diff.norm() / expected.norm()).item()
    assert error < 0.0025 and edge < 0.003, f"乘积对账失败，整体{error}，边界{edge}"
    return {"relative_l2": error, "edge_max": edge}


def prepare_native(lt: ct.CDLL, p: PTR, buffers: list[torch.Tensor], scratch: torch.Tensor, m: int) -> tuple[int, int]:
    """背景：原生库可直接计算64行，白盒的最小行块为128行。
    前因：强制原生补齐会掩盖实际小批量差距。
    过程：按逻辑行数传入5个数据地址和1个全局乘积，另测同地址128行对照。
    后果：记录原推荐列表长度与扩展后的配置数，各版本按同一工作区限额筛选。
    """
    a, b, sa, sb, out, gain = buffers
    n, k = b.size(0), b.size(1) * 2
    assert 0 < m <= a.size(0) and a.size(1) == b.size(1), "输入矩阵维度不一致"
    assert all(v.is_cuda and v.is_contiguous() and v.data_ptr() % 32 == 0 for v in buffers), "必须使用连续对齐的CUDA张量"
    assert out.shape == (a.size(0), n) and out.dtype == torch.bfloat16, "原生路径要求BF16输出"
    assert all(v.dtype == torch.uint8 for v in (a, b, sa, sb)), "输入和块缩放必须按字节打包"
    assert sa.numel() * 16 == a.size(0) * k and sb.numel() * 16 == n * k, "缩放表与逻辑矩阵不符"
    assert scratch.numel() >= WORKSPACE and scratch.dtype == torch.uint8, "工作区容量不符"
    first = lt.lt_open(ct.byref(p), m, n, k, a.data_ptr(), b.data_ptr(), sa.data_ptr(), sb.data_ptr(),
                       out.data_ptr(), gain.item(), scratch.data_ptr(), WORKSPACE)
    assert first > 0, f"库版本{lt.lt_version()}未返回推荐配置，错误码{first}"
    count = lt.lt_expand(p, 8 if m <= 2048 and k >= 1024 else 1)
    assert count >= first, "原生扩展配置查询失败"
    return first, count


def build_white(directory: Path, args: list, m: int, k: int, step: int, pair: int, group: int) -> tuple:
    """背景：K=9216在64和96两种步长下各需要144和96条MMA指令。
    前因：只对照K=96双CTA会遗漏小批量更快的单CTA和K=64路径。
    过程：使用完全相同的打包数据，按编译目标保存SASS并核对指令数。
    后果：调用方持有编译对象直至最后一次图重放完成。
    """
    directory.mkdir()
    arch = "sm_103a" if step == K96 else "sm_100f"
    options = f"--gpu-arch={arch} --keep-ptx --keep-cubin --dump-dir={directory}"
    function = cute.compile(gemm, *args, step, True, pair, group, options=options)
    return function, audit(directory, arch, m, k, pair, step, True)


def compare_native(folder: Path, buffers: list[torch.Tensor], ref: torch.Tensor, m: int, edges: int,
                   scratch: torch.Tensor, libs: list[ct.CDLL], device: object, sms: int, groups: list[int]) -> dict:
    """背景：两套原生库与白盒各分块及可选行分组共用一个输出地址。
    前因：编译和调优都改变缓存、温度与时钟，首次调用耗时不能当有效吞吐。
    过程：先分别搜索，再捕获每条路径的64次发射，数值通过后统一预热并交错计时。
    后果：保留首选和调优结果，发布前逐图再次清空输出并核验。
    """
    n, k = buffers[1].size(0), buffers[0].size(1) * 2
    stream = torch.cuda.current_stream().cuda_stream
    out = buffers[4]  # [M,N | 8192,2048 | bf16 | 共用输出]
    args = [from_dlpack(v, assumed_align=32) for v in buffers]
    args.append(cuda.CUstream(stream))
    plans, graphs, checks, searches, compiled, counts = [], {}, {}, {}, {}, {}
    try:
        for lt in libs:
            for actual in ([m, 128] if m == 64 else [m]):
                p = PTR()
                plans.append((lt, p))
                label = f"lt{lt.lt_version()}" + ("_pad" if actual != m else "")
                recommended, total = prepare_native(lt, p, buffers, scratch, actual)
                idx, trials = native_search(lt, p, total, 4 if m <= 2048 else 1)
                (folder / f"{label}.json").write_text(json.dumps(trials))
                best = next(t for t in trials if t["index"] == idx)
                searches[label] = {"recommended": recommended, "unique": len(trials), "selected": best,
                                   "first": trials[0], "rejected": sum("rejected" in t for t in trials)}
                for suffix, candidate in (("_default", 0), ("_tuned", idx)):
                    if candidate == 0 and suffix == "_tuned":
                        continue
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin()
                    status = lt.lt_run(p, candidate, stream, REPEATS)
                    graph.capture_end()
                    assert status == 0, "原生计时图捕获失败"
                    graphs[label + suffix] = graph
        pairs = [1] if m == 64 else [1, 2]
        variants = [(step, pair, 0) for pair in pairs for step in (K64, K96)]
        variants.extend((K96, 2, g) for g in groups)
        for step, pair, group in variants:
            name = f"k{step}_cta{pair}" + (f"_gm{group}" if group else "")
            fn, counts[name] = build_white(folder / name, args, out.size(0), k, step, pair, group)
            compiled[name] = fn
            fn(*args)
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            for _ in range(REPEATS):
                fn(*args)
            graph.capture_end()
            graphs[name] = graph
        baseline = None
        for name, graph in graphs.items():
            out.fill_(float("nan"))
            graph.replay()
            checks[name] = check_result(out, ref, m, edges)
            if name == "k96_cta2" and groups:
                baseline = out.clone()  # [M,N | 32768,2560 | bf16 | 原网格输出]
            if "_gm" in name:
                saved = baseline.view(torch.int16)  # [M,N | 32768,2560 | int16 | 原BF16位模式]
                test = out.view(torch.int16)  # [M,N | 32768,2560 | int16 | 重排后BF16位模式]
                assert torch.equal(saved, test), "仅调整网格不应改变任何输出位"
        result = measure(graphs, device, folder, 2 * m * n * k, sms)
        for name, graph in graphs.items():
            out.fill_(float("nan"))
            graph.replay()
            check_result(out, ref, m, edges)
        return dict(result, checks=checks, searches=searches, sass=counts)
    finally:
        torch.cuda.synchronize()
        for lt, p in plans:
            lt.lt_close(p)


def report(folder: Path, rows: list[dict]) -> None:
    """背景：同形状两次筛选有可能选到默认配置。
    前因：重复给同一路径计时会引入随机差别，还可能误把补行当作有效行。
    过程：仅在正式时延表中选最小中位数，单列补行结果，并保留每个库的首选。
    后果：比值大于1表示白盒较慢，额外提供所有候选和逐轮数据用于复核。
    """
    with (folder / "summary.csv").open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("M", "N", "K", "white", "white_us", "native", "native_us", "white_over_native",
                         "padded_native_us", "default_130101_us", "best_130101_us", "default_131100_us",
                         "best_131100_us", "max_rel_L2", "MHz", "rounds"))
        for row in rows:
            times = {name: v["median_us"] for name, v in row["time"].items()}
            custom = min((key for key in times if key.startswith("k")), key=times.get)
            official = min((key for key in times if key.startswith("lt") and "_pad" not in key), key=times.get)
            controls = [val for key, val in times.items() if "_pad" in key]
            versions = []
            for tag in ("lt130101_", "lt131100_"):
                first = times.get(tag + "default")
                best = min((v for key, v in times.items() if key.startswith(tag) and "_pad" not in key), default=None)
                versions.extend([first, best])
            worst = max(c["relative_l2"] for c in row["checks"].values())
            writer.writerow([row["m"], row["n"], row["k"], custom, times[custom], official, times[official],
                             times[custom] / times[official], min(controls, default=None), *versions, worst, row["mean_mhz"], row["rounds"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="同卡比较cuBLASLt与白盒NVFP4投影")
    parser.add_argument("--rows", type=int, nargs="+", default=[64, 256, 512, 1024, 2048, 8192, 32768])
    parser.add_argument("--k", type=int, nargs="+", choices=SHAPES, default=SHAPES)
    parser.add_argument("--group-m", type=int, nargs="+", default=[], help="增测K=96双CTA每个z分组内的256行块数")
    parser.add_argument("--dual", action="store_true", help="另外加载静态链接的本机cuBLASLt")
    parser.add_argument("--dense-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--moe-dir", type=Path, default=LAB / "models" / Path(INFERENCE).name)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请使用run_local.sh且启用断言")
    assert all(m == 64 or m > 0 and m % 256 == 0 for m in args.rows), "要求64行或256行的正倍数"
    assert len(set(args.group_m)) == len(args.group_m), "行分组不得重复"
    assert all(g > 0 and m % (256 * g) == 0 and m > 256 * g for g in args.group_m for m in args.rows), "要求至少2组完整行块"
    assert torch.cuda.get_device_capability() == (10, 3), "本对照要求B300"
    check_storage(LAB / "runs", 2 << 30)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()
    folder = Path(tempfile.mkdtemp(prefix=f"native-{rev[:8]}-", dir=LAB / "runs"))
    print(folder, flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_stream(torch.cuda.Stream())
    pack, dynamic = libraries("cublas_reference.so")
    libs = [dynamic]
    if args.dual:
        libs.insert(0, libraries("cublas_local.so")[1])
        assert [lt.lt_version() for lt in libs] == [130101, 131100], "双版本对照必须加载本机13.1.1和独立13.11.0"
    nv.nvmlInit()
    props = torch.cuda.get_device_properties(0)
    handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(props.uuid))
    meta = {"commit": rev, "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
            "gpu": props.name, "sms": props.multi_processor_count, "power_mw": nv.nvmlDeviceGetEnforcedPowerLimit(handle),
            "driver": nv.nvmlSystemGetDriverVersion(), "cublas_lt": [lt.lt_version() for lt in libs],
            "cutlass": cutlass.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
            "group_m": args.group_m, "seed": SEED, "repeat": REPEATS, "workspace": WORKSPACE}
    sources = ("01_kernels_cute_ptx/blackwell_gemm.py", "01_kernels_cute_ptx/nvfp4.py",
               "03_countdown_ablation/cublas_reference.cu", "03_countdown_ablation/native_gemm.py",
               "03_countdown_ablation/compare_gemm.py")
    meta["sha256"] = {key: hashlib.sha256((ROOT / key).read_bytes()).hexdigest() for key in sources}
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    scratch = torch.empty(WORKSPACE, dtype=torch.uint8, device="cuda")  # [B | 268435456 | uint8 | 原生工作区]
    results = []
    for k in args.k:
        model = args.dense_dir if LAYERS[k][0] == DENSE else args.moe_dir
        w, origin = projection(model, k)
        for m in args.rows:
            case = folder / f"m{m}-k{k}"
            case.mkdir()
            data, ref, inputs = operands(m, w, pack)
            stats = compare_native(case, data, ref, m, len(inputs["probe_columns"]), scratch, libs, handle, props.multi_processor_count, args.group_m)
            row = dict(origin, inputs=inputs, m=m, n=w.size(0), k=k)
            row.update(stats)
            results.append(row)
            (case / "result.json").write_text(json.dumps(row, indent=2))
            print(case.name, {s: round(v["median_us"], 3) for s, v in stats["time"].items()}, flush=True)
    nv.nvmlShutdown()
    report(folder, results)
