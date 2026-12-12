"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：35B专家down_proj的K=512在K=64路径和固定周期K=96路径都要8次乘加。
前因：仅用峰值比无法判断短尾退出到6次能否覆盖TMA和输出成本。
过程：取真实投影权重，固定量化字节与输出地址，反汇编后交错重放各路径的CUDA图。
后果：输出仅代表同一张B300上的热缓存GEMM，不计量化、路由、通信与端到端性能。
"""

import argparse
import csv
import ctypes
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import threading
import time

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import pynvml as nv
from safetensors import safe_open
import torch

from ablation import DENSE, INFERENCE, v3, v4
from blackwell_gemm import BLOCK_K, PERIOD, ROWS, gemm
from nvfp4 import BLOCK, K64, K96, LIBRARY, SHAPES, quantize, swizzle_128x4, unpack
from prepare_assets import LAB, ROOT, check_storage

LAYERS = {
    9216: (DENSE, "mlp.down_proj.weight", 2560),
    2560: (DENSE, "mlp.gate_proj.weight", 9216),
    2048: (INFERENCE, "mlp.experts.gate_up_proj", 1024),
    1024: (INFERENCE, "linear_attn.out_proj.weight", 2048),
    512: (INFERENCE, "mlp.experts.down_proj", 2048),
}
REPEATS = 64
SEED = 2026
POLL_SECONDS = 0.05


def projection(folder: Path, k: int) -> tuple[torch.Tensor, dict]:
    """背景：35B单专家的down_proj为2048×512，DeltaNet投影按TP4切成2048×1024。
    前因：直接加载全部35B专家会掩盖本次只需第0层单个矩阵的事实。
    过程：从索引精确定位第0层，专家取编号0，输出投影取第0个TP分片。
    后果：直接读取原生BF16值并记录字节摘要，缺少分片立即报错。
    """
    model, suffix, n = LAYERS[k]
    key = "model.language_model.layers.0." + suffix
    name = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"][key]
    assert Path(name).name == name and name.endswith(".safetensors"), "只接受同目录的安全权重分片"
    with safe_open(folder / name, framework="pt", device="cpu") as file:
        tensor = file.get_slice(key)
        if "experts." in suffix:
            weight = tensor[0]  # [N,K | 2048,512 | bf16 | 第0个专家行主序]
        elif suffix == "linear_attn.out_proj.weight":
            assert tensor.get_shape() == [n, k * 4], "35B输出投影需按4096列四等分"
            weight = tensor[:, :k]  # [N,K | 2048,1024 | bf16 | 原始行步长4096]
        else:
            weight = tensor[:]  # [N,K | 2560,9216 | bf16 | 稠密行主序]
    assert weight.shape == (n, k) and weight.dtype == torch.bfloat16, f"{name}中的{key}规格不符"
    weight = weight.contiguous()  # [N,K | 2048,1024 | bf16 | 行主序]
    raw = weight.view(torch.uint8)  # [N,2K | 2048,2048 | uint8 | 逐字节]
    digest = hashlib.sha256(raw.numpy()).hexdigest()
    return weight.cuda(), {"model": model, "file": name, "key": key, "weight_sha256": digest}


def operands(rows: int, w: torch.Tensor, lib: ctypes.CDLL) -> tuple[list[torch.Tensor], torch.Tensor, dict]:
    """背景：64条Decode序列需要补到128行，第255和256列分属两个TMA阶段。
    前因：整体误差可能掩盖最后一个部分周期漏掉的32或64列。
    过程：生成固定BF16输入，前几行只激活分界附近一列。按v3相同配方打包并独立解码。
    后果：分别保留矩阵乘参考和量化损失，补行不计入有效吞吐。
    """
    n, k = w.shape
    torch.manual_seed(SEED + k + rows)
    padded = max(rows, ROWS)
    x = torch.randn((padded, k), dtype=torch.bfloat16, device="cuda")  # [M,K | 128,512 | bf16 | 行主序]
    x[rows:].zero_()  # [Mp-M,K | 64,512 | bf16 | 末尾补行]
    boundaries = {0, 191, 192, 255, 256, 287, 288, 479, 480, 511, 512, 543, 544, 767, 768}
    index = sorted({i for i in boundaries if i < k} | {k - 1, k - 32, k - 64, k - 256})
    x[:len(index)].zero_()  # [P,K | 14,2048 | bf16 | 边界验证行]
    x[range(len(index)), index] = 1  # [P | 14 | bf16 | 每行仅1个非零值]
    a, sx, gx = quantize(x, "activation", v3, lib)
    b, sw, gw = quantize(w, "weight", v3, lib)
    sa = swizzle_128x4(sx, k // BLOCK).flatten()  # [MK/16 | 4096 | UE4M3 | 交错]
    sb = swizzle_128x4(sw, k // BLOCK).flatten()  # [NK/16 | 65536 | UE4M3 | 交错]
    ax = unpack(a) * sx.float().repeat_interleave(BLOCK, 1) * gx  # [Mp,K | 128,512 | fp32 | 行主序]
    bw = unpack(b) * sw.float().repeat_interleave(BLOCK, 1) * gw  # [N,K | 2048,512 | fp32 | 行主序]
    ref = ax @ bw.T  # [Mp,N | 128,2048 | fp32 | 量化输入乘积]
    original = x.float() @ w.float().T  # [Mp,N | 128,2048 | fp32 | 原输入乘积]
    loss = ((original - ref).norm() / original.norm()).item()
    gain = (gx * gw).reshape(1)  # [G | 1 | fp32 | 共享缩放]
    output = torch.empty((padded, n), dtype=torch.bfloat16, device="cuda")  # [Mp,N | 128,2048 | bf16 | 行主序]
    packed = [t.view(torch.uint8) for t in (a, b, sa, sb)]  # [Mp,K/2 | 128,256 | uint8 | 数据与缩放均按字节]
    return [*packed, output, gain], ref, {"probe_columns": index, "quantization_relative_l2": loss}


def audit(directory: Path, arch: str, m: int, k: int, pair: int, step: int, short: bool) -> dict:
    """背景：K=512时两条通用路径均发8条指令，只有原生短尾发6条。
    前因：只搜UTCOMMA不能区分两种步长，单有PTX也不能说明最终机器码。
    过程：读取本次独立编译的唯一内核，核对架构、块缩放、双CTA提交、数据和缩放搬运次数。
    后果：任一计数或编译目标不符时拒绝输出该轮计时。
    """
    binary, = directory.glob("*.cubin")
    ptx, = directory.glob("*.ptx")
    asm = subprocess.check_output(["cuobjdump", "--dump-sass", str(binary)], text=True)
    (directory / "kernel.sass").write_text(asm)
    assert f".target {arch}" in ptx.read_text() and asm.count("Function :") == 1, "必须逐个目标独立编译"
    code = "sm_103a" if step == K96 else "sm_100"
    assert f"code for {code}\n" in asm, "目标机器码架构不符"
    tag = ".2CTA" if pair == 2 else ""
    opcode = "UTCOMMA" + tag + (".BLOCK16" if step == K96 else ".4X")
    groups = (k + PERIOD - 1) // PERIOD
    span = k if short else groups * PERIOD
    count = (span + step - 1) // step
    # M补齐到128时仅有1个A缩放行组，编译器将其3维TMA降为2维。B仍有多个128行组。
    flat_a = groups if m == ROWS else 0
    expected = {opcode: count, "UTMALDG.2D" + tag: 2 * span // BLOCK_K + flat_a,
                "UTMALDG.3D" + tag: 2 * groups - flat_a, "UTCCP.T.S" + tag: (count * step + 63) // 64 * (1 + pair)}
    counts = {name: asm.count(name) for name in expected}
    assert counts == expected and asm.count("UTCOMMA") == count, f"实际指令{counts}与期望{expected}不同"
    if pair == 2:
        assert "UTCBAR.2CTA.MULTICAST" in asm, "双CTA缺少多播提交"
    else:
        assert ".2CTA" not in asm, "单CTA混入双CTA指令"
    assert not any(x in asm for x in ("HGMMA", "IMMA", "DGMMA", "DMMA")), "禁止旧架构、整数与FP64矩阵指令"
    return counts

def observe(handle: object, stop: threading.Event, samples: list[dict]) -> None:
    """背景：同一张1100W风冷卡的频率会随负载变化。
    前因：只在编译结束时取一次主频无法解释交错计时期间的漂移。
    过程：在计时区间每50毫秒采集单调时钟、SM主频、功率、温度和累计毫焦耳。
    后果：原始采样归属于整组对照，不能把整组能耗算作单个内核的能耗。
    """
    start = time.monotonic()
    while not stop.is_set():
        samples.append({"t": time.monotonic(), "mhz": nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
                        "mw": nv.nvmlDeviceGetPowerUsage(handle), "mj": nv.nvmlDeviceGetTotalEnergyConsumption(handle),
                        "c": nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU)})
        stop.wait(max(0.0, start + POLL_SECONDS * len(samples) - time.monotonic()))


def measure(graphs: dict, handle: object, directory: Path, flops: int, sms: int) -> dict:
    """背景：短核耗时可低至数微秒，一次CUDA图重放含64次同地址矩阵乘。
    前因：固定先后次序会把预热和频率变化错误归因到步长。
    过程：先预热，再循环轮换第一个运行的图，用同流事件测平均单次耗时，至少记录40轮和0.3秒。
    后果：报告热缓存中位数与按整组平均主频估算的单SM每周期有效浮点操作数。
    """
    for _ in range(12):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    stop = threading.Event()
    samples = []
    sensor = threading.Thread(target=observe, args=(handle, stop, samples))
    times = {name: [] for name in graphs}
    order = list(graphs)
    left = torch.cuda.Event(enable_timing=True)
    right = torch.cuda.Event(enable_timing=True)
    start = time.monotonic()
    sensor.start()
    try:
        while len(times[order[0]]) < 40 or time.monotonic() - start < 0.30:
            for name in order:
                left.record()
                graphs[name].replay()
                right.record()
                right.synchronize()
                times[name].append(left.elapsed_time(right) * 1000 / REPEATS)
            order = order[1:] + order[:1]
    finally:
        stop.set()
        sensor.join()
    assert len(samples) >= 3, "计时区间缺少NVML采样"
    mhz = sum(s["mhz"] for s in samples) / len(samples)
    (directory / "timing.json").write_text(json.dumps({"us": times, "nvml": samples}))
    report = {}
    for name, values in times.items():
        us = median(values)
        report[name] = {"median_us": us, "p90_us": sorted(values)[len(values) * 9 // 10],
                        "tflops": flops / us / 1e6, "flop_per_sm_cycle": flops / (us * mhz * sms)}
    return {"time": report, "mean_mhz": mhz, "rounds": len(times[order[0]]),
            "mean_watts": sum(s["mw"] for s in samples) / len(samples) / 1000}


def verify_edges(graph: torch.cuda.CUDAGraph, buffers: list[torch.Tensor], columns: list[int]) -> None:
    """背景：35B第0层专家0的第511列权重在量化后全为0。
    前因：只用真实权重验证该列，即使内核漏算最后一列也可能得到正确的零。
    过程：在原地址逐行放入单个1，权重前128行与首组缩放均置1，重放后恢复所有输入。
    后果：每个边界位置都必须恰好贡献1，不能用真实零列掩盖错误。
    """
    a, b, sa, sb, out, gain = buffers
    size = len(columns)
    width = ROWS * a.size(1) * 2 // BLOCK
    spans = (a[:size], b[:ROWS], sa[:width], sb[:width], gain)  # [R,B | 128,256 | uint8及fp32 | 首个物理行组]
    saved = [span.clone() for span in spans]
    a[:size].zero_()  # [P,K/2 | 11,256 | uint8 | 低4位为偶数列]
    for i, col in enumerate(columns):
        a[i, col // 2] = 0x20 if col % 2 else 0x02  # [B | 1 | uint8 | E2M1值1]
    b[:ROWS].fill_(0x22)  # [R,K/2 | 128,256 | uint8 | 双元素均为1]
    sa[:width].fill_(0x38)  # [C | 4096 | UE4M3 | 值1]
    sb[:width].fill_(0x38)  # [C | 4096 | UE4M3 | 值1]
    gain.fill_(1)
    out.fill_(float("nan"))
    graph.replay()
    for span, value in zip(spans, saved, strict=True):
        span.copy_(value)
    assert (out[:size, :ROWS] == 1).all().item(), "非零边界检查失败，检查跨界描述符和缩放地址"


def compare(directory: Path, rows: int, buffers: list[torch.Tensor], ref: torch.Tensor,
            columns: list[int], pair: int, handle: object, sms: int) -> dict:
    """背景：K=9216恰好有12个完整周期，K=512需要分别比较8次、8次和6次乘加。
    前因：不同架构共用旧二进制，或图重放前释放编译对象，都会破坏对照。
    过程：每种路径独立编译，沿用同一输入与输出，先检查边界行与全矩阵，再交错计时。
    后果：保留编译对象到所有重放结束，完整周期无尾部时省去重复编译。
    """
    k = buffers[0].size(1) * 2
    out = buffers[4]  # [Mp,N | 128,2048 | bf16 | 复用输出地址]
    assert all(t.is_contiguous() and t.data_ptr() % 32 == 0 for t in buffers), "DLPack地址需连续且32字节对齐"
    args = [from_dlpack(t, assumed_align=32) for t in buffers]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    paths = [("k64", v3, True), ("k96", v4, True)]
    if k % PERIOD:
        paths.insert(1, ("k96_full", v4, False))
    compiled, graphs, checks = {}, {}, {}
    for name, base, short in paths:
        cfg = replace(base, use_cta_group_two=pair == 2)
        step = K96 if cfg.use_sampler_k96_early_exit else K64
        group = 2 if cfg.use_cta_group_two else 1
        arch = "sm_103a" if step == K96 else "sm_100f"
        dest = directory / name
        dest.mkdir()
        options = f"--gpu-arch={arch} --keep-ptx --keep-cubin --dump-dir={dest}"
        compiled[name] = cute.compile(gemm, *args, stream, step, short, group, options=options)
        counts = audit(dest, arch, out.size(0), k, group, step, short)
        out.fill_(float("nan"))
        compiled[name](*args, stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(REPEATS):
                compiled[name](*args, stream)
        verify_edges(graph, buffers, columns)
        probe = len(columns)
        out.fill_(float("nan"))
        graph.replay()
        diff = out.float() - ref  # [Mp,N | 128,2048 | fp32 | 行主序]
        error = (diff.norm() / ref.norm()).item()
        norm = ref[:probe].norm(dim=1)  # [P | 14 | fp32 | 各边界行]
        zero = norm == 0  # [P | 14 | bool | 全零权重列]
        assert not diff[:probe][zero].count_nonzero().item(), "零参考行必须逐元素相同"
        edge = diff[:probe].norm(dim=1) / norm.masked_fill(zero, 1)  # [P | 14 | fp32 | 已单独核对全零行]
        assert error < 0.0025 and edge.max().item() < 0.003, f"{name}计算或边界行错误{error}，{edge}"
        assert not out[rows:].count_nonzero().item(), "补行输出必须严格为0"
        checks[name] = {"relative_l2": error, "probe_max": edge.max().item(), "zero_rows": zero.sum().item(), "sass": counts}
        graphs[name] = graph
    result = measure(graphs, handle, directory, 2 * rows * k * out.size(1), sms)
    clocks = result["time"]
    result["k64_over_k96"] = clocks["k64"]["median_us"] / clocks["k96"]["median_us"]
    if "k96_full" in graphs:
        result["full_over_short"] = clocks["k96_full"]["median_us"] / clocks["k96"]["median_us"]
    for name, graph in graphs.items():
        out.fill_(float("nan"))
        graph.replay()
        err = ((out.float() - ref).norm() / ref.norm()).item()
        assert err == checks[name]["relative_l2"], "重放前后误差改变，检查对象生命周期与跨CTA屏障"
    return dict(result, checks=checks)


def write_summary(directory: Path, results: list[dict]) -> None:
    """背景：0.3秒短测可能只取得6次功率读数。
    前因：这些读数的均值与同组累计能量的差分可能明显不同。
    过程：按首末采样的毫焦耳差和实际时间差换算瓦数，另外保留原始功率均值。
    后果：两种统计都对应交错组，不将其分摊给单个步长。
    """
    with (directory / "summary.csv").open("x", newline="") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(("M", "N", "K", "CTA", "K64_us", "K96_full_us", "K96_us", "K96_TFLOPs", "K64_over_K96",
                        "K96_p90_us", "K96_FLOP_per_SM_cycle", "MHz", "nvml_sample_W", "energy_window_W", "quant_rel_L2", "K96_rel_L2", "rounds"))
        for row in results:
            case = "m{m}-n{n}-k{k}-cta{cta}".format_map(row)
            samples = json.loads((directory / case / "timing.json").read_text())["nvml"]
            first, last = samples[0], samples[-1]
            watts = (last["mj"] - first["mj"]) / (last["t"] - first["t"]) / 1000
            metrics = row["metrics"]
            times = metrics["time"]
            short = times["k96"]
            full = times.get("k96_full", short)
            values = (times["k64"]["median_us"], full["median_us"], short["median_us"], short["tflops"],
                      metrics["k64_over_k96"], short["p90_us"], short["flop_per_sm_cycle"], metrics["mean_mhz"],
                      metrics["mean_watts"], watts, row["inputs"]["quantization_relative_l2"], metrics["checks"]["k96"]["relative_l2"])
            table.writerow([row["m"], row["n"], row["k"], row["cta"], *[round(v, 7) for v in values], metrics["rounds"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="单卡NVFP4白盒投影验证，保持量化与输出相同")
    parser.add_argument("--rows", type=int, nargs="+", default=[64, 256, 2048, 8192])
    parser.add_argument("--k", type=int, nargs="+", choices=SHAPES, default=SHAPES)
    parser.add_argument("--cta", type=int, nargs="+", choices=[1, 2], default=[1, 2])
    parser.add_argument("--dense-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--moe-dir", type=Path, default=LAB / "models" / Path(INFERENCE).name)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请通过run_local.sh启用存储保护和断言")
    assert all(m == 64 or m > 0 and m % 256 == 0 for m in args.rows), "只测Decode的64行与完整双CTA行块"
    assert 64 not in args.rows or 1 in args.cta, "Decode只能用单CTA"
    assert torch.cuda.get_device_capability() == (10, 3), "该比较需要原生B300"
    check_storage(LAB / "runs", 1 << 30)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()
    directory = Path(tempfile.mkdtemp(prefix=f"gemm-{revision[:8]}-", dir=LAB / "runs"))
    print(directory, flush=True)
    props = torch.cuda.get_device_properties(0)
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(props.uuid))
    meta = {"commit": revision, "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
            "gpu": props.name, "sms": props.multi_processor_count, "power_mw": nv.nvmlDeviceGetEnforcedPowerLimit(handle),
            "cutlass": cutlass.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
            "repeats": REPEATS, "seed": SEED, "inputs": "BF16 synthetic and boundary rows, checkpoint weights"}
    (directory / "metadata.json").write_text(json.dumps(meta, indent=2))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_stream(torch.cuda.Stream())
    lib = ctypes.CDLL(str(LIBRARY))
    lib.launch_pack.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
    lib.launch_pack.restype = ctypes.c_int
    results = []
    for k in args.k:
        folder = args.dense_dir if LAYERS[k][0] == DENSE else args.moe_dir
        w, origin = projection(folder, k)
        for m in args.rows:
            data, ref, inputs = operands(m, w, lib)
            for pair in args.cta:
                if m == 64 and pair == 2:
                    continue
                name = f"m{m}-n{w.size(0)}-k{k}-cta{pair}"
                case = directory / name
                case.mkdir()
                metrics = compare(case, m, data, ref, inputs["probe_columns"], pair, handle, props.multi_processor_count)
                row = dict(origin, inputs=inputs, m=m, n=w.size(0), k=k, cta=pair, metrics=metrics)
                results.append(row)
                (case / "result.json").write_text(json.dumps(row, indent=2))
                print(name, "K64/K96", round(metrics["k64_over_k96"], 4), flush=True)
    nv.nvmlShutdown()
    (directory / "results.json").write_text(json.dumps(results, indent=2))
    write_summary(directory, results)
