"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：权重梯度的收缩维由词组成，每16个连续位置构成一组。
前因：变换可能降低离群值的影响，也会改变块刻度和舍入误差。
过程：用真实首层下投影验证两侧同号的正交性，比较两种CUDA实现，再计时三组投影。
后果：保留异号反例、全精度参考、逐种子误差和可独立采集的硬件计数器入口。
"""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import tempfile

from safetensors.torch import load_file
import torch

from ablation import DENSE, model_ladder
from b300_fp4_train import Pair, buffers, build_pair, decode, native, paired, products
from b300_mlp import Plan, create, product
from prepare_assets import LAB, check_storage

CONFIGS = model_ladder(DENSE)
MODES = {"rn": "v5", "block": "v6", "sr": "v7", "shuffle": "v8", "register": "v8"}


def orthogonal(x: torch.Tensor, key: int) -> torch.Tensor:
    """背景：生产路径没有显式构建变换矩阵。
    前因：两种CUDA实现即使字节相同，也可能共同使用了错误的符号或轴。
    过程：在主机按行组计算掩码，按二进制内积奇偶生成正规化矩阵，在GPU做FP32乘法。
    后果：该参考不依赖蝶形实现或变换后的增益。
    """
    masks = []
    for group in range(x.size(0)//16):
        u = (key + 0x9e3779b9*(group+1)) & 0xffffffff
        u = ((u ^ (u >> 16)) * 0x7feb352d) & 0xffffffff
        u = ((u ^ (u >> 15)) * 0x846ca68b) & 0xffffffff
        masks.append(u ^ (u >> 16))
    signs = [[-1 if m & (1 << j) else 1 for j in range(16)] for m in masks]
    h = [[(-1)**((i & j).bit_count() % 2) / 4 for j in range(16)] for i in range(16)]
    matrix = x.new_tensor(h, dtype=torch.float32)
    scale = x.new_tensor(signs, dtype=torch.float32)[:, :, None]
    data = x.float().reshape(-1, 16, x.size(1))  # [G,S,K | 688,16,2304 | fp32 | 词按16分组]
    return (matrix @ (scale * data)).reshape_as(x)  # [T,K | 11008,2304 | fp32 | 词优先]


def relative(out: torch.Tensor, ref: torch.Tensor) -> float:
    """背景：反向梯度远小于激活。
    前因：最大绝对误差不足以反映整体误差。
    过程：对相同形状的张量计算FP32相对二范数。
    后果：全零参考或非有限输出触发失败。
    """
    assert out.shape == ref.shape, "比较的维度不一致"
    err = (out.float() - ref).norm() / ref.norm()
    assert torch.isfinite(err).item(), "出现无效误差"
    return err.item()


def pack(batch: dict, lib: ct.CDLL, mode: str, key: int) -> dict[str, Pair]:
    """背景：原向由前向与输入梯度消费，转置方向单独用于权重梯度。
    前因：梯度舍入由设备Philox提供随机字，与变换的符号密钥无关。
    过程：先打包激活，再以相同密钥打包输出梯度。
    后果：权重本身不参与变换，可以对这两个内核独立采集计数器。
    """
    cfg = CONFIGS[MODES[mode]]
    seed = key if mode in ("register", "shuffle") else None
    exchange = mode == "shuffle"
    x = paired(batch["x"], "activation", cfg, lib, key=seed, shuffle=exchange)
    dy = paired(batch["dy"], "gradient", cfg, lib, philox=True, key=seed, shuffle=exchange)
    return {"x": x, "dy": dy}


def compare(batch: dict, lib: ct.CDLL, engine: Plan) -> dict:
    """背景：转置后沿词轴重新分块，两种CUDA实现必须实现相同量化规则。
    前因：误配符号会破坏原乘积，只查最终误差无法判明变换是否正确。
    过程：独立构造同号与异号参考，逐字节比较两实现，再对照原生和双CTA乘法。
    后果：每一项同时报告相对未量化乘积的损失与同一量化输入的后端差。
    """
    x, w, dy = (batch[k].float() for k in ("x", "w", "dy"))
    refs = {"y": x @ w.T, "dx": dy @ w, "dw": dy.T @ x}
    u, v = orthogonal(x, 2026), orthogonal(dy, 2026)
    same = relative(v.T @ u, refs["dw"])
    wrong = relative(orthogonal(dy, 2027).T @ u, refs["dw"])
    assert same < 1e-4 and wrong > 0.5, "同号正交性或异号反例不成立"
    result = dict(matched=same, mismatched=wrong, products={}, seeds=[])
    saved = {}
    for mode, config in MODES.items():
        torch.manual_seed(2026)
        data = pack(batch, lib, mode, 2026)
        data["w"] = paired(batch["w"], "weight", CONFIGS[config], lib)
        saved[mode] = data
        triplet = {}
        for tag, (a, b) in products(data).items():
            fp32 = native(a, b)
            cute = product(a, b, engine, 2)
            bf16 = native(a, b, torch.bfloat16)
            delta = relative(cute, bf16.float())
            assert delta < 0.001, "白盒结果偏离同输入原生BF16输出"
            triplet[tag] = dict(fp32_l2=relative(fp32, refs[tag]), cute_l2=relative(cute, refs[tag]),
                                backend_l2=delta, unequal=(cute != bf16).sum().item())
        result["products"][mode] = triplet
    for name, target in (("x", u), ("dy", v)):
        for i, tensors in enumerate(saved["register"][name]):
            assert all(torch.equal(t, r) for t, r in zip(tensors, saved["shuffle"][name][i], strict=True)), "实现字节不同"
            if i == 0:
                assert all(torch.equal(t, r) for t, r in zip(tensors, saved["sr"][name][i], strict=True)), "原向被误改"
        data, sf, gain = saved["register"][name][1]
        scales = sf & 127
        result[name] = dict(decoded_l2=relative(decode((data, sf, gain)), target.T),
                            zero=(scales == 0).sum().item(), subnormal=((scales > 0) & (scales < 8)).sum().item(),
                            blocks=sf.numel(), max_code=scales.max().item(), gain=gain.item())
    # 相同批次反复打包，隔离随机舍入与符号变化。这里没有参数更新。
    sums = {name: torch.zeros_like(refs["dw"]) for name in ("sr", "fixed", "register")}
    for seed in range(2026, 2058):
        record = {"seed": seed}
        for mode in sums:
            torch.manual_seed(seed)
            if mode == "fixed":
                data = pack(batch, lib, "register", 2026)
            else:
                data = pack(batch, lib, mode, seed)
            dw = native(data["dy"][1], data["x"][1])
            record[mode] = relative(dw, refs["dw"])
            sums[mode].add_(dw)
            record[mode + "_mean"] = relative(sums[mode] / (seed - 2025), refs["dw"])
        result["seeds"].append(record)
    return result

def spike(lib: ct.CDLL) -> dict:
    """背景：设计中的16个词含一个96和15个1，尖峰会淹没小值。
    前因：真实样本不保证具有这个结构，且单纯查看均方误差会漏掉小值归零。
    过程：额外插入全零列与恰可表示的单位基，逐元素核对独立符号参考与逆变换。
    后果：报告尖峰与小值重建，单独列出量化前后的变化。
    """
    x = torch.ones(128, 128, device="cuda", dtype=torch.bfloat16)
    x[::16] = 96
    x[:, 1] = 0
    x[:, 2:18] = torch.eye(16, device="cuda").repeat(8, 1)
    target = orthogonal(x, 2026)
    # 随原向峰值改变，实际UE4M3刻度也会舍入。单独验证量化后的正负号及零列。
    plain = decode(paired(x, "activation", CONFIGS["v7"], lib)[1]).T
    rotated = decode(paired(x, "activation", CONFIGS["v8"], lib, key=2026)[1]).T
    assert torch.equal(rotated[:, 2:18].sign(), target[:, 2:18].sign()), "单位基与独立正交矩阵符号不符"
    assert not rotated[:, 1].count_nonzero().item() and not plain[1:16, 0].count_nonzero().item(), "零列或尖峰反例异常"
    basis = orthogonal(torch.eye(128, device="cuda"), 2026)
    restored = basis.T @ rotated
    return dict(target_peak=target[:16, 0].abs().max().item(), plain=plain[:16, 0].tolist(),
                transformed=target[:16, 0].tolist(), restored=restored[:16, 0].tolist(),
                error_plain=relative(plain[:, 0], x[:, 0].float()), error_restored=relative(restored[:, 0], x[:, 0].float()))


def execute(batch: dict, lib: ct.CDLL, engine: Plan, name: str) -> torch.Tensor:
    """背景：双向打包与完整投影要分开计时。
    前因：只计内积看不到正交变换的增量，排除原生打包则会错估相对代价。
    过程：对相同输入执行两次打包或包含权重打包与三组乘法的完整路径。
    后果：返回随机梯度输出以检查图重放没有冻结随机数。
    """
    x, w, dy = (batch[k] for k in ("x", "w", "dy"))
    if name == "bf16":
        return (x @ w.T, dy @ w, dy.T @ x)[-1]
    kind, mode = name.split("-")
    data = pack(batch, lib, mode, 2026)
    if kind == "pack":
        return data["dy"][1][0]
    data["w"] = paired(w, "weight", CONFIGS[MODES[mode]], lib)
    args = products(data)
    if kind == "native":
        return [native(a, b, torch.bfloat16) for a, b in args.values()][-1]
    return [product(a, b, engine, 2) for a, b in args.values()][-1]


def measure(batch: dict, lib: ct.CDLL, engine: Plan, variants: dict[str, ct.CDLL] | None = None) -> dict:
    """背景：图事件只比较相同输入的设备工作，不计编译和解释器。
    前因：单个短内核容易受预热与频率影响。
    过程：每个图预热20轮，轮换首项，逐轮记录80个单次事件。
    后果：保留各轮微秒耗时，时间线与完整训练另测。
    """
    graphs = {}
    names = ["bf16"] + [f"{k}-{v}" for k in ("pack", "cute", "native") for v in ("sr", "shuffle", "register")]
    if variants:
        names = [f"{k}-register@{v}" for k in ("pack", "cute", "native") for v in variants]
        names += ["pack-sr", "pack-shuffle", "cute-sr", "native-sr"]
    for name in names:
        mode, _, label = name.partition("@")
        current = variants[label] if label else lib
        execute(batch, current, engine, mode)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = execute(batch, current, engine, mode)
        graph.replay()
        before = out.clone()
        graph.replay()
        assert torch.equal(before, out) == (name == "bf16"), "重放没有更新梯度随机数"
        graphs[name] = (graph, out)
    events = {name: [] for name in names}
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(100):
        for name in names:
            start.record()
            graphs[name][0].replay()
            stop.record()
            stop.synchronize()
            if i >= 20:
                events[name].append(start.elapsed_time(stop) * 1000)
        names = names[1:] + names[:1]
    return events


def hot(batch: dict, lib: ct.CDLL, folder: Path, digest: str) -> None:
    """背景：原生默认路径与固定形状下实测最快的候选可能不同。
    前因：对比未变换输入的旧计时不能保证相同缩放、库版本或硬件状态。
    过程：每种输入分别对两版cuBLASLt筛选，复用原生基准交错复测K64和K96单双CTA。
    后果：只计已打包的dW乘法，需独立于PyTorch的scaled_mm进程运行。
    """
    import cutlass
    import pynvml as nv

    from native_gemm import WORKSPACE, compare_native, libraries

    libs = [libraries(name)[1] for name in ("cublas_local.so", "cublas_reference.so")]
    versions = [lt.lt_version() for lt in libs]
    assert versions == [130101, 131100], "热乘法需要分别加载两版cuBLASLt"
    scratch = torch.empty(WORKSPACE, dtype=torch.uint8, device="cuda")
    props = torch.cuda.get_device_properties(0)
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(props.uuid))
        info = dict(gpu=props.name, sms=props.multi_processor_count, power_mw=nv.nvmlDeviceGetEnforcedPowerLimit(handle),
                    driver=nv.nvmlSystemGetDriverVersion(), cublas_lt=versions, seed=2026, cutlass=cutlass.__version__,
                    torch=str(torch.__version__), cuda=torch.version.cuda, workspace=WORKSPACE, input_sha256=digest)
        (folder / "metadata.json").write_text(json.dumps(info, indent=2))
        for mode in ("sr", "register"):
            torch.manual_seed(2026)
            data = pack(batch, lib, mode, 2026)
            a, b = data["dy"][1], data["x"][1]
            ref = decode(a) @ decode(b).T
            case = folder / mode
            case.mkdir()
            table = compare_native(case, buffers(a, b), ref, ref.size(0), 32, scratch, libs, handle, info["sms"], [])
            (case / "result.json").write_text(json.dumps(table, indent=2, allow_nan=False))
            print(mode, {n: round(v["median_us"], 2) for n, v in table["time"].items()}, flush=True)
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--counters", action="store_true")
    task.add_argument("--hot", action="store_true")
    task.add_argument("--duel", action="store_true", help="同进程交错测四种寄存器实现")
    parser.add_argument("--xor", action="store_true")
    parser.add_argument("--wide", action="store_true", help="后三层使用双路FP32加减")
    parser.add_argument("--fold", action="store_true", help="归一化系数折进量化分母")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 1 << 29)
    source = args.source.resolve()
    assert source.is_relative_to(LAB / "runs"), "仅接受本仓库运行目录"
    meta = json.loads((source / "batch.json").read_text())
    capture = source / "batch.safetensors"
    assert meta["model"] == DENSE and hashlib.sha256(capture.read_bytes()).hexdigest() == meta["sha256"], "批次不符"
    folder = Path(tempfile.mkdtemp(prefix="rht-", dir=LAB / "runs"))
    print(folder, flush=True)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(2026)
    assert torch.cuda.get_device_capability() == (10, 3), "只运行在B300上"
    batch = load_file(str(capture), device="cuda:0")
    assert {k: list(v.shape) for k, v in batch.items()} == {"x": [11008, 2304], "dy": [11008, 2560],
                                                           "w": [2560, 2304]}, "需要4B首层下投影分片"
    lib, instructions = build_pair(folder, args.xor, args.wide, args.fold)
    (folder / "packing.json").write_text(json.dumps(instructions, indent=2))
    if args.duel:
        assert not (args.xor or args.wide or args.fold), "同进程模式需从标量版本开始"
        variants = {"plain": lib}
        for label, wide, fold in (("dual", True, False), ("divide", False, True), ("both", True, True)):
            path = folder / label
            path.mkdir()
            variants[label], _ = build_pair(path, False, wide, fold)
        engine = create(96, True)
        print(engine.directory, flush=True)
        timings = measure(batch, lib, engine, variants)
        (folder / "duel_us.json").write_text(json.dumps(timings, indent=2))
        print({name: median(values) for name, values in timings.items()})
    elif args.hot:
        hot(batch, lib, folder, meta["sha256"])
    elif args.counters:
        for mode in ("sr", "shuffle", "register"):
            pack(batch, lib, mode, 2026)
        torch.cuda.synchronize()
    else:
        engine = create(96, True)
        print(engine.directory, flush=True)
        report = compare(batch, lib, engine)
        report["spike"] = spike(lib)
        report.update(sha256=meta["sha256"], xor=args.xor, wide=args.wide, fold=args.fold,
                      torch=str(torch.__version__), device=torch.cuda.get_device_name())
        (folder / "numbers.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        timings = measure(batch, lib, engine)
        (folder / "events_us.json").write_text(json.dumps(timings, indent=2))
        print({name: median(values) for name, values in timings.items()})
