"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：35B的256个专家按连续编号均分4片，负载与补零量都取决于真实路由。
前因：单独测一个理想满块会掩盖分片倾斜、重复启动与尾行损耗。
过程：从固定路由还原各专家的BF16门控乘积，核对原生投影和任务覆盖，再交错计时整片down。
后果：计时只覆盖单卡分片的分组下投影，明确排除路由、排序、门控、量化和跨卡通信。
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cuda.bindings.driver as cuda
import cutlass as cl
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import pynvml as nv
from safetensors import safe_open
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from ablation import MOE
from compare_gemm import REPEATS, audit, measure
from moe_clc import project
from moe_reference import EXPERTS, K, WIDTH, matrices, native_args, native_fp4, native_graph, native_timing
from prepare_assets import LAB, ROOT, check_storage
from profile_gemm import FP4_OPS, METRICS, counters

MODES = ("grid", "stride", "clc")


def routed(model: Path, source: Path, rank: int) -> tuple:
    """背景：每个词进入8个专家，排序后的下标整除8得到原始隐藏行号。
    前因：分片0含专家0到63，不能把全局专家号直接用于后3片的权重寻址。
    过程：核对路由文件摘要，读取本片真实权重，逐专家用BF16算gate、up和门控乘积。
    后果：保留空专家与原顺序，分块方式只影响后续的补零行。
    """
    meta = json.loads((source / "summary.json").read_text())
    path = source / "routes.safetensors"
    assert meta["model"] == MOE and meta["native_exact"] and meta["layer"] == 0, "需要已核对的35B首层路由"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"], "路由文件摘要不符"
    data = load_file(path)
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    start = rank * EXPERTS
    weights, hashes = {}, {}
    for op in ("gate_up_proj", "down_proj"):
        key = "model.language_model.layers.0.mlp.experts." + op
        name = index[key]
        assert Path(name).name == name and name.endswith(".safetensors"), "需同目录的安全权重分片"
        with safe_open(model / name, framework="pt", device="cpu") as f:
            tensor = f.get_slice(key)[start:start + EXPERTS]
        raw = tensor.view(torch.uint8)  # [E,N,B | 64,2048,1024 | uint8 | 本片实际权重]
        hashes[op] = hashlib.sha256(raw.numpy()).hexdigest()
        weights[op] = tensor.cuda()
    counts = meta["counts"][start:start + EXPERTS]
    assert meta["counts"] == data["counts"].tolist() and meta["top_k"] == 8, "路由计数或专家数不符"
    cursor = sum(meta["counts"][:start])
    ids = data["order"][cursor:cursor + sum(counts)].long() // 8
    x = data["hidden"].index_select(0, ids).cuda()
    activations, pos = [], 0
    for i, rows in enumerate(counts):
        gate, up = F.linear(x[pos:pos + rows], weights["gate_up_proj"][i]).chunk(2, dim=1)
        activations.append(F.silu(gate) * up)
        pos += rows
    return activations, weights["down_proj"], dict(route=meta["sha256"], weights=hashes, counts=counts, rank=rank)


def compile_group(folder: Path, data: list, step: int, pair: int, mode: str, sms: int, trace: bool, prefetch: bool) -> tuple:
    """背景：每个512宽下投影在步长96只执行6条乘加，步长64需要8条。
    前因：内核名字或开关不能证明出现了动态取消。审计用的原子计数也会干扰正式时间。
    过程：把所有者检查和正式计时分别编译，核验PTX与机器码，双CTA额外要求广播。
    后果：每种配置都有独立产物，图中只出现关闭计数的正式版本。
    """
    folder.mkdir()
    args = [from_dlpack(t, assumed_align=32) for t in data]
    args.append(cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    arch = "sm_103a" if step == 96 else "sm_100f"
    options = f"--gpu-arch={arch} --keep-ptx --keep-cubin --dump-dir={folder}"
    fn = cute.compile(project, *args, step, pair, mode, sms // pair, trace, prefetch, options=options)
    counts = audit(folder, arch, data[0].size(0), K, pair, step, True)
    asm = (folder / "kernel.sass").read_text()
    ptx, = folder.glob("*.ptx")
    clc = mode == "clc"
    assert ("clusterlaunchcontrol.try_cancel" in ptx.read_text()) == clc, "PTX取消请求与策略不符"
    assert asm.count("UGETNEXTWORKID") == int(clc), "CLC指令数不符"
    assert ("UGETNEXTWORKID.BROADCAST" in asm) == (clc and pair == 2), "双CTA取消必须广播"
    counts["UGETNEXTWORKID"] = int(clc)
    counts["UTMACCTL.PF"] = asm.count("UTMACCTL.PF")
    assert counts["UTMACCTL.PF"] == 4 * int(prefetch), "TMA描述符预取与开关不符"
    return fn, args, counts


def validate(data: list, truth: torch.Tensor, first: torch.Tensor, mode: str, pair: int, sms: int) -> dict:
    """背景：每个分片有上百个行块，每个行块对应8或16个列块。
    前因：只检查总工作量不能排除漏块与重复执行互相抵消。
    过程：逐任务核对原子计数、执行者，核对全量BF16位模式与原生FP32参考。
    后果：统计后续领取的任务数与每簇最大任务数，保留完整归属表供复查。
    """
    hits, owners = data[-1].chunk(2)
    labels = torch.arange(owners.numel(), device="cuda")
    assert (hits == 1).all().item(), f"{mode}出现漏块或重复执行"
    assert ((owners >= 0) & (owners < owners.numel())).all().item(), "初始簇编号越界"
    if mode != "clc":
        expected = labels if mode == "grid" else labels % (sms // pair)
        assert torch.equal(owners, expected), "静态任务归属不符"
    else:
        assert torch.equal(owners[owners.long()], owners), "被取消的任务不能再次作为启动簇"
    actual = data[4].view(torch.int16)  # [M,N | 22144,2048 | int16 | BF16位模式]
    reference = first.view(torch.int16)  # [M,N | 22144,2048 | int16 | 逐位核对]
    assert torch.equal(actual, reference), "调度改变了输出位"
    err = ((data[4].float() - truth).norm() / truth.norm()).item()
    assert err < 0.0025, f"与原生scaled_mm的相对误差过大{err}"
    hist = torch.bincount(owners)
    return dict(tasks=owners.numel(), launches=hist.count_nonzero().item(), extra=(labels != owners).sum().item(),
                max_tasks=hist.max().item(), relative_l2=err, owners=owners.tolist())


def collect(folder: Path, data: list, truth: torch.Tensor, step: int, pair: int, sms: int, prefetch: bool,
            native: bool) -> tuple:
    """背景：相同行块大小有3种调度，同一个输出缓冲区可逐次复用。
    前因：上一次输出残留、重复计数或计时核与审计核不同都可能造成假通过。
    过程：分别清空后执行单次核、带审计内核和计时图，以首个普通网格为逐位参考。
    后果：所有检查通过后，持有编译对象和参数直至计时结束。
    """
    graphs, checks, functions = {}, {}, {}
    if native:
        key = f"native-pad{128 * pair}"
        graphs[key], functions[key], checks[key] = native_timing(data, truth, pair)
    for mode in MODES:
        label = f"cta{pair}-{mode}"
        fn, args, counts = compile_group(folder / label, data, step, pair, mode, sms, False, prefetch)
        data[4].fill_(float("nan"))
        fn(*args)
        if mode == "grid":
            first = data[4].clone()
        assert torch.equal(data[4], first), f"{label}单核结果不符"
        test, params, _ = compile_group(folder / (label + "-audit"), data, step, pair, mode, sms, True, prefetch)
        data[-1].chunk(2)[0].zero_()
        data[-1].chunk(2)[1].fill_(-1)
        data[4].fill_(float("nan"))
        test(*params)
        check = validate(data, truth, first, mode, pair, sms)
        (folder / label / "owners.json").write_text(json.dumps(check.pop("owners")))
        checks[label] = dict(check, sass=counts, padded=data[0].size(0))
        graph = torch.cuda.CUDAGraph()
        data[4].fill_(float("nan"))
        graph.capture_begin()
        for _ in range(REPEATS):
            fn(*args)
        graph.capture_end()
        graph.replay()
        assert torch.equal(data[4], first), f"{label}图重放结果不符"
        graphs[label], functions[label] = graph, (fn, args)
    return graphs, checks, functions


def trace(folder: Path, shard: int, xs: list, w: torch.Tensor, step: int, sms: int, origin: dict, prefetch: bool,
          native: bool) -> None:
    """背景：计数器使用单次分组投影，打包与编译在采集范围外。
    前因：不同路由表、编译目标或开启所有者计数都会污染计数器比较。
    过程：重建同一路由分片，逐个核对原正式cubin，仅在NVTX范围内启动待测内核。
    后果：每种网格、步长和簇形状都能关联回无分析器计时。
    """
    case = folder / f"ep{shard}"
    assert json.loads((case / "result.json").read_text())["origin"] == origin, "采集与计时的路由或权重不同"
    storage, functions = [], {}
    for pair in (1, 2):
        data, _ = matrices(xs, w, pair)
        storage.append(data)
        if native:
            params = native_args(data, pair)
            native_fp4(params)
            functions[f"native-pad{128 * pair}"] = native_fp4, (params,)
        for mode in MODES:
            key = f"cta{pair}-{mode}"
            dst = case / (key + "-profile")
            fn, params, _ = compile_group(dst, data, step, pair, mode, sms, False, prefetch)
            before, = (case / key).glob("*.cubin")
            now, = dst.glob("*.cubin")
            assert before.read_bytes() == now.read_bytes(), f"{key}机器码不一致"
            fn(*params)
            functions[key] = fn, params
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile():
        for label, (fn, params) in functions.items():
            with torch.cuda.nvtx.range(label):
                fn(*params)
        torch.cuda.synchronize()


def profile(folder: Path, binary: str, shard: int, step: int) -> list[str]:
    """背景：实际计算量由补齐行数和512维K尾块共同决定。
    前因：只看操作数变化容易把补行或短尾损耗当作CLC损耗。
    过程：逐核核对实际执行的FP4操作数，保留原始计数、工具版本和采集命令。
    后果：同分块的三种调度必须完成相同工作，单独列出与有效工作量之比。
    """
    version = subprocess.check_output([binary, "--version"], text=True).strip().splitlines()[-1]
    cmd = [binary, "--cache-control", "none", "--clock-control", "none", "--nvtx", "--profile-from-start", "off",
           "--target-processes", "application-only", "--devices", "0", "--metrics", ",".join(METRICS),
           "--export", str(folder / "kernels"), sys.executable, __file__, *sys.argv[1:], "--child", str(folder)]
    (folder / "ncu.json").write_text(json.dumps(dict(version=version, command=cmd), indent=2))
    with (folder / "profiler.log").open("x") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    measured = json.loads((folder / f"ep{shard}/result.json").read_text())
    ops = 2 * sum(measured["origin"]["counts"]) * WIDTH * K
    labels = [dict(scope=k, us=measured["time"][k]["median_us"], ops=ops) for k in measured["checks"]]
    table = counters(folder, binary, labels)
    with (folder / "counters.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert list(dict.fromkeys(r["scope"] for r in rows)) == list(measured["checks"]), "采集组与正式配置不一致"
    for row in rows:
        if row["scope"].startswith("native"):
            continue
        padded = measured["checks"][row["scope"]]["padded"]
        expected = 2 * padded * WIDTH * ((K + step - 1) // step) * step
        assert float(row[FP4_OPS]) == expected, f"{row['scope']}硬件操作数与推算不一致"
    return ["", f"分片{shard}，{version}。", ""] + table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="用真实首层路由测量EP4分片的分组down投影")
    parser.add_argument("--routes", required=True, type=Path, help="moe_routes.py输出目录")
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(MOE).name)
    parser.add_argument("--shards", type=int, choices=range(4), nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--step", type=int, choices=(64, 96), default=96)
    parser.add_argument("--ncu", help="另采指定分片的硬件计数器，传入Nsight Compute路径")
    parser.add_argument("--profile-shard", type=int, choices=range(4), default=2)
    parser.add_argument("--native-fp4", action="store_true", help="加入两组同字节原生NVFP4分组投影")
    parser.add_argument("--no-prefetch", action="store_true", help="只关闭4次TMA描述符预取")
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需通过run_local.sh启动并保留断言")
    assert torch.cuda.get_device_capability() == (10, 3), "本对照要求B300"
    assert len(set(args.shards)) == len(args.shards), "请勿重复指定分片"
    check_storage(LAB / "runs", 1 << 30)
    torch.set_grad_enabled(False)
    torch.cuda.set_stream(torch.cuda.Stream())
    props = torch.cuda.get_device_properties(0)
    sms = props.multi_processor_count
    if args.ncu:
        assert args.profile_shard in args.shards, "要采集的分片须先正式计时"
    if args.child:
        assert args.child.resolve(strict=True).parent == LAB / "runs", "只允许在本地记录目录采集"
        xs, w, origin = routed(args.model_dir, args.routes, args.profile_shard)
        trace(args.child, args.profile_shard, xs, w, args.step, sms, origin, not args.no_prefetch, args.native_fp4)
        sys.exit(0)
    folder = Path(tempfile.mkdtemp(prefix="profile-moe-", dir=LAB / "runs"))
    print(folder, flush=True)
    stamp = datetime.now(timezone.utc).isoformat()
    record = folder / "record.md"
    lines = ["# 35B首层专家分组下投影", "", f"{stamp}，{props.name}，{sms}个SM，CUTLASS{cl.__version__}。",
             f"单卡依次测试各分片，NVFP4步长{args.step}，预取={not args.no_prefetch}，每图{REPEATS}次。计时排除路由、门控和量化。",
             "调度审计使用独立内核，首次启动数和后续任务数只代表该次审计。分片结果不可相加作为多卡耗时。", "",
             "|片|方案|逻辑行|物理行|任务|启动簇|后续任务|中位数/μs|P90/μs|",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    record.write_text("\n".join(lines + ["采集未完成。\n"]))
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(props.uuid))
        files = [Path(__file__), Path(__file__).with_name("moe_reference.py"), ROOT / "01_kernels_cute_ptx/moe_clc.py", ROOT / "01_kernels_cute_ptx/blackwell_gemm.py"]
        config = dict(utc=stamp, native_fp4=args.native_fp4, model=MOE, gpu=props.name, torch=torch.__version__, cuda=torch.version.cuda, sms=sms,
                      cutlass=cl.__version__, driver=str(nv.nvmlSystemGetDriverVersion()), step=args.step, repeats=REPEATS, prefetch=not args.no_prefetch,
                      commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])), shards=args.shards,
                      sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        (folder / "run.json").write_text(json.dumps(config, indent=2))
        for rank in args.shards:
            case = folder / f"ep{rank}"
            case.mkdir()
            xs, w, origin = routed(args.model_dir, args.routes, rank)
            native, buffers, err = native_graph(xs, w)
            graphs, checks, functions, storage = {"bf16": native}, {}, {}, []
            rows = sum(origin["counts"])
            for pair in (1, 2):
                data, truth = matrices(xs, w, pair)
                storage.append(data)
                captures, results, compiled = collect(case, data, truth, args.step, pair, sms, not args.no_prefetch, args.native_fp4)
                graphs.update(captures)
                checks.update(results)
                functions.update(compiled)
            result = measure(graphs, handle, case, 2 * rows * WIDTH * K, sms)
            result.update(origin=origin, native_error=err, checks=checks)
            (case / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
            for name, time in result["time"].items():
                c = checks.get(name, dict(padded=rows, tasks="-", launches="-", extra="-"))
                lines.append(f"|{rank}|{name}|{rows}|{c['padded']}|{c['tasks']}|{c['launches']}|{c['extra']}|{time['median_us']:.3f}|{time['p90_us']:.3f}|")
                print(lines[-1], flush=True)
    finally:
        nv.nvmlShutdown()
    if args.ncu:
        record.write_text("\n".join(lines + ["", "计数器采集未完成。"]) + "\n")
        lines += profile(folder, args.ncu, args.profile_shard, args.step)
    record.write_text("\n".join(lines) + "\n")
