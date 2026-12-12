"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第4/4步】
背景：训练投影的预打包乘法与含量化总耗时是两个不同问题。
前因：省略转置、梯度熵或增益会导致NVFP4训练收益虚高。
过程：先核对三档各方向的字节、数值和硬件指令，再测热乘法与完整投影。
后果：胜者记录供独立采集计数器，原始张量和大报告仅在数据盘留存。
"""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from statistics import median
import tempfile

import cuda.bindings.driver as cuda
import cutlass
from cutlass.cute.runtime import from_dlpack
import pynvml as nv
from safetensors.torch import load_file
import torch

from ablation import DENSE, model_ladder
from b300_fp4_train import ROLES, buffers, build_pair, decode, native, paired, products, reference
from compare_gemm import SEED
from native_gemm import PTR, WORKSPACE, build_white, compare_native, libraries, prepare_native
from profile_gemm import restore
from prepare_assets import LAB, ROOT, check_storage

CONFIGS = model_ladder(DENSE)
DRAWS = 32


def arguments(data: list) -> list:
    """背景：CuTe编译按静态形状复用。
    前因：每个量化方案有各自的数据地址。
    过程：按固定输入顺序传入连续张量和当前CUDA流。
    后果：预编译三种矩阵形状后可在图捕获时直接替换输入。
    """
    args = [from_dlpack(t, assumed_align=32) for t in data]
    args.append(cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    return args


def error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """背景：上下游梯度幅度相差多个数量级。
    前因：只报告最大绝对差会低估小梯度偏差。
    过程：转FP32后计算相对二范数。
    后果：分母为零或存在非有限值时拒绝发布。
    """
    delta = (actual.float() - expected).norm() / expected.norm()
    assert delta.isfinite().item(), "相对误差无效"
    return delta.item()


def boundaries(pack: ct.CDLL, fused: ct.CDLL) -> None:
    """背景：真实梯度不能保证覆盖全零张量或每个分块边界的正负极值。
    前因：遗漏尾部写入可能恰好被真实零元素掩盖。
    过程：以全零和跨16、32、64、128边界的稀疏矩阵校验双向数据、刻度和增益。
    后果：确定性与随机特化都必须复现逐方向参考，避免只依赖整层误差。
    """
    zero = torch.zeros((128, 256), dtype=torch.bfloat16, device="cuda")
    sparse = zero.clone()
    for i in (0, 15, 16, 31, 32, 63, 64, 127):
        sparse[i, i] = 3.5
        sparse[i, 255-i] = -0.5
        sparse[i, (i + 1) % 128] = 0.125
    for matrix in (zero, sparse):
        for role, tag in (("activation", "v5"), ("weight", "v6"), ("gradient", "v7")):
            torch.manual_seed(SEED)
            expected = reference(matrix, role, CONFIGS[tag], pack)
            torch.manual_seed(SEED)
            got = paired(matrix, role, CONFIGS[tag], fused)
            for a, b in zip(got, expected, strict=True):
                assert all(torch.equal(u, v) for u, v in zip(a, b, strict=True)), "边界或全零矩阵打包不一致"


def verify(batch: dict, pack: ct.CDLL, fused: ct.CDLL, folder: Path) -> tuple:
    """背景：4B的X、W、dY构成三种不同的收缩维度。
    前因：混合量化误差和矩阵乘执行误差无法定位劣化来源。
    过程：先逐字节对照双向打包，再用FP32解码、原生FP4和原BF16值分别验证。
    后果：每档都保留转置差异和三个方向的误差，供计时前审核。
    """
    x, w, dy = batch["x"], batch["w"], batch["dy"]
    raw = {"y": (x, w.T), "dx": (dy, w), "dw": (dy.T, x)}
    targets = {name: torch.mm(a, b, out_dtype=torch.float32) for name, (a, b) in raw.items()}
    bx, bw = x.detach().requires_grad_(), w.detach().requires_grad_()
    by = bx @ bw.T
    grads = torch.autograd.grad(by, (bx, bw), dy)
    stats = {"bf16": {}}
    for (name, (a, b)), z in zip(raw.items(), (by.detach(), *grads), strict=True):
        assert torch.equal(a @ b, z), f"{name}与BF16自动求导不一致"
        stats["bf16"][name] = error(z, targets[name])
    compiled = {}
    for tag in ("v5", "v6", "v7", "v7_philox"):
        cfg = CONFIGS[tag.partition("_")[0]]
        philox = tag.endswith("_philox")
        torch.manual_seed(SEED)
        ordered = {key: reference(batch[key], role, cfg, pack) for key, role in ROLES.items()}
        torch.manual_seed(SEED)
        pairs = {key: paired(batch[key], role, cfg, fused, philox) for key, role in ROLES.items()}
        checks = {}
        for key in ROLES:
            for got, exp in zip(pairs[key], ordered[key], strict=True):
                start = int(philox and key == "dy")
                assert all(torch.equal(u, v) for u, v in zip(got[start:], exp[start:], strict=True)), f"{key}双向打包与逐方向不同"
            left, right = (decode(p) for p in pairs[key])
            checks[key] = dict(transpose_unequal=(left.T != right).sum().item(), original=error(left, batch[key].float()),
                               transposed=error(right, batch[key].T.float()))
        fw, bw_q = (decode(p) for p in pairs["w"])
        drift = error(dy.float() @ bw_q.T, dy.float() @ fw)
        assert (checks["w"]["transpose_unequal"] == 0) == cfg.use_weight_2d_16x16_scale, "权重转置一致性异常"
        results = {}
        for name, (a, b) in products(pairs).items():
            data = buffers(a, b)
            args = arguments(data)
            if name not in compiled:
                compiled[name], counts = build_white(folder / name, args, data[0].size(0), data[0].size(1)*2, 96, 2, 0)
                stats.setdefault("sass", {})[name] = counts
            compiled[name](*args)
            exact = decode(a) @ decode(b).T
            baseline = native(a, b)
            result = dict(white_decode=error(data[4], exact), native_decode=error(baseline, exact),
                          white_native=error(data[4], baseline), white_original=error(data[4], targets[name]),
                          native_original=error(baseline, targets[name]))
            native_out = native(a, b, torch.bfloat16)
            result["native_bf16_decode"] = error(native_out, exact)
            result["native_bf16_original"] = error(native_out, targets[name])
            result["bf16_output_differences"] = (native_out != data[4]).sum().item()
            assert result["white_native"] < 0.0025 and result["native_decode"] < 1e-5, "白盒或原生的FP4乘法偏差过大"
            assert result["native_bf16_decode"] < 0.0025, "原生BF16输出误差过大"
            results[name] = result
        stats[tag] = dict(checks=checks, weight_only_dx_drift=drift, results=results)
    return stats, compiled


def stochastic(dy: torch.Tensor, lib: ct.CDLL, philox: bool) -> dict:
    """背景：单次随机舍入可能增大相对误差。
    前因：只观察单次结果不能判断重复抽样的均值表现。
    过程：在相同真实梯度上生成32次随机结果，记录非零变零和逐次累计均值误差。
    后果：该检验只隔离舍入误差，不推断多步训练的收敛。
    """
    torch.manual_seed(SEED)
    source = dy.float()
    rn = decode(paired(dy, "gradient", CONFIGS["v6"], lib)[0])
    total = torch.zeros_like(source)
    active = dy != 0
    rows = []
    for i in range(DRAWS):
        sample = decode(paired(dy, "gradient", CONFIGS["v7"], lib, philox)[0])
        total.add_(sample)
        assert not torch.count_nonzero((~active) & (sample != 0)).item(), "随机舍入改变了精确零"
        rows.append(dict(single=error(sample, source), cumulative=error(total / (i+1), source),
                         lost=int((active & (sample == 0)).sum())))
    return dict(total=dy.numel(), nonzero=int(active.sum()), rn_lost=int((active & (rn == 0)).sum()),
                rn=error(rn, source), rs=rows)


def triplet(batch: dict, variant: str, libs: tuple, compiled: dict) -> dict:
    """背景：完整投影对照需包含两次反向乘法。
    前因：将张量增益、两个方向打包或随机数准备放在图外会高估训练收益。
    过程：以同一份BF16批次起步，按方案生成六个布局和三个乘积。
    后果：三份输出都保留到图执行结束，不包含后续跨卡归约和优化器。
    """
    x, w, dy = batch["x"], batch["w"], batch["dy"]
    if variant == "bf16":
        return {"y": x @ w.T, "dx": dy @ w, "dw": dy.T @ x}
    kind, _, tag = variant.partition("_")
    if kind == "staged":
        pack = {key: reference(batch[key], role, CONFIGS[tag], libs[0]) for key, role in ROLES.items()}
    else:
        pack = {key: paired(batch[key], role, CONFIGS[tag], libs[1], kind in ("philox", "native")) for key, role in ROLES.items()}
    result = {}
    for name, operands in products(pack).items():
        if kind == "native":
            result[name] = native(*operands, dtype=torch.bfloat16)
            continue
        data = buffers(*operands)
        compiled[name](*arguments(data))
        result[name] = data[4]
    return result


def timed(batch: dict, libs: tuple, compiled: dict, folder: Path) -> dict:
    """背景：本批完整投影比单次热乘法更长。
    前因：随机舍入若图重放始终复用相同随机字，会改变训练语义。
    过程：每图一次完整投影，预热并检查随机性，然后交错测量80轮。
    后果：保留每轮事件耗时，报告每条路径的中位数和P90。
    """
    graphs = {}
    for label in ("bf16", "staged_v7", "paired_v5", "paired_v6", "paired_v7", "philox_v7", "native_v7"):
        triplet(batch, label, libs, compiled)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            results = triplet(batch, label, libs, compiled)
        g.replay()
        before = {key: v.clone() for key, v in results.items()}
        g.replay()
        for key, value in results.items():
            same = key == "y" or label == "bf16" or not CONFIGS[label.partition("_")[2]].use_bwd_stochastic_rounding_cvtrs
            assert torch.equal(before[key], value) == same and value.isfinite().all().item(), "重放舍入模式不符合配置"
        graphs[label] = (g, results)
    order = list(graphs)
    elapsed = {key: [] for key in order}
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    for i in range(100):
        for label in order:
            a.record()
            graphs[label][0].replay()
            b.record()
            b.synchronize()
            if i >= 20:
                elapsed[label].append(a.elapsed_time(b)*1000)
        order = order[1:] + order[:1]
    (folder / "triplet.json").write_text(json.dumps(elapsed))
    return {key: dict(median_us=median(values), p90_us=sorted(values)[72]) for key, values in elapsed.items()}


def capture(source: Path, folder: Path, pairs: dict, libs: list, batch: dict, fused: ct.CDLL) -> None:
    """背景：原生首选与调优胜者可能随形状改变。
    前因：采集期间重新选择算法会混淆诊断对象。
    过程：恢复正式胜者的全部算法参数，核对白盒机器码，独立标记三组乘法和双向打包。
    后果：NCU计数器可按范围核对，重放耗时不并入正式计时。
    """
    stream = torch.cuda.current_stream().cuda_stream
    scratch = torch.empty(WORKSPACE, dtype=torch.uint8, device="cuda")
    prepared = []
    plans = []
    try:
        for key, (a, b) in products(pairs).items():
            case = source / ("hot-" + key)
            row = json.loads((case / "result.json").read_text())
            times = row["time"]
            name = min((n for n in times if n.startswith("lt")), key=lambda n: times[n]["median_us"])
            label, _, variant = name.partition("_")
            picked = row["searches"][label]["first" if variant == "default" else "selected"]["config"]
            lt = next(d for d in libs if f"lt{d.lt_version()}" == label)
            data = buffers(a, b)
            plan = PTR()
            plans.append((lt, plan))
            _, count = prepare_native(lt, plan, data, scratch, data[0].size(0))
            idx = restore(lt, plan, count, picked)
            args = arguments(data)
            fn, _ = build_white(folder / key, args, data[0].size(0), data[0].size(1)*2, 96, 2, 0)
            saved, = (case / "k96_cta2").glob("*.cubin")
            loaded, = (folder / key).glob("*.cubin")
            assert loaded.read_bytes() == saved.read_bytes(), "白盒机器码与正式计时不同"
            assert lt.lt_run(plan, idx, stream, 1) == 0, "原生预热失败"
            ref = data[4].float()
            fn(*args)
            assert error(data[4], ref) < 0.003, "计数器重放前输出不一致"
            prepared.append((key, name, lt, plan, idx, fn, args, data))
        torch.cuda.synchronize()
        with torch.cuda.profiler.profile():
            for key, name, lt, plan, idx, fn, args, data in prepared:
                with torch.cuda.nvtx.range(key + "-" + name):
                    assert lt.lt_run(plan, idx, stream, 1) == 0, "原生发射失败"
                with torch.cuda.nvtx.range(key + "-k96_cta2"):
                    fn(*args)
            for key in ("x", "w", "dy", "dy_philox"):
                role = key.partition("_")[0]
                with torch.cuda.nvtx.range("pack-" + key):
                    paired(batch[role], ROLES[role], CONFIGS["v7"], fused, key.endswith("_philox"))
            torch.cuda.synchronize()
    finally:
        torch.cuda.synchronize()
        for lt, plan in plans:
            lt.lt_close(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B300训练投影对照")
    parser.add_argument("--name", default="countdown")
    parser.add_argument("--task", choices=("verify", "measure", "hot", "ncu"), default="measure")
    parser.add_argument("--xor", action="store_true", help="异或共享内存列号以分散写入")
    parser.add_argument("--hot", help="NCU恢复同一批次下的hot目录名")
    opts = parser.parse_args()
    assert opts.name.isidentifier(), "只允许单个目录名"
    source = LAB / "runs" / "fp4-train" / opts.name
    check_storage(source, 2 << 30)
    folder = Path(tempfile.mkdtemp(prefix=opts.task + "-", dir=source))
    print(folder, flush=True)
    info = json.loads((source / "batch.json").read_text())
    batchfile = source / "batch.safetensors"
    assert hashlib.sha256(batchfile.read_bytes()).hexdigest() == info["sha256"], "张量摘要不符"
    assert torch.cuda.get_device_capability() == (10, 3), "仅允许B300"
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.backends.cuda.matmul.allow_tf32 = False
    batch = load_file(batchfile, device="cuda:0")
    assert {k: list(x.shape) for k, x in batch.items()} == {"x": [11008, 2304], "w": [2560, 2304], "dy": [11008, 2560]}, "形状不符"
    pack, remote = libraries("cublas_reference.so")
    sources = ("01_kernels_cute_ptx/train_fp4.cu", "02_whitebox_engine/b300_fp4_train.py",
               "03_countdown_ablation/prepare_fp4_train.py", "03_countdown_ablation/profile_fp4_train.py")
    hashes = {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in sources}
    (folder / "sources.json").write_text(json.dumps(hashes, indent=2))
    fused, instructions = build_pair(folder, opts.xor)
    if opts.task in ("verify", "measure"):
        assert remote.lt_version() == 130101, "PyTorch数值和完整投影使用本机13.1.1"
        boundaries(pack, fused)
        stats, compiled = verify(batch, pack, fused, folder)
        stats["stochastic"] = stochastic(batch["dy"], fused, False)
        stats["philox"] = stochastic(batch["dy"], fused, True)
        stats["packing_sass"] = instructions
        stats["shared_xor"] = opts.xor
        stats["input"] = info
        (folder / "numerics.json").write_text(json.dumps(stats, indent=2))
        print("v5/v6/v7通过逐字节、原生和独立解码对照，Philox另用独立随机样本", flush=True)
        if opts.task == "measure":
            report = timed(batch, (pack, fused), compiled, folder)
            (folder / "full.json").write_text(json.dumps(report, indent=2))
            print(report)
    else:
        libs = [libraries("cublas_local.so")[1], remote]
        assert [lt.lt_version() for lt in libs] == [130101, 131100], "请在独立热测试进程中预加载13.11.0"
        torch.manual_seed(SEED)
        pairs = {key: paired(batch[key], role, CONFIGS["v7"], fused) for key, role in ROLES.items()}
        if opts.task == "ncu":
            assert opts.hot and opts.hot.startswith("hot-") and Path(opts.hot).name == opts.hot, "需指定热计时目录"
            hot = source / opts.hot
            check_storage(hot, 0)
            saved = json.loads((hot / "metadata.json").read_text())
            assert saved["input_sha256"] == info["sha256"], "重放必须使用相同的张量批次"
            capture(hot, folder, pairs, libs, batch, fused)
            raise SystemExit
        props = torch.cuda.get_device_properties(0)
        nv.nvmlInit()
        handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(props.uuid))
        meta = dict(gpu=props.name, sms=props.multi_processor_count, power_mw=nv.nvmlDeviceGetEnforcedPowerLimit(handle),
                    driver=nv.nvmlSystemGetDriverVersion(), cublas_lt=[lt.lt_version() for lt in libs], seed=SEED,
                    cutlass=cutlass.__version__, torch=torch.__version__, cuda=torch.version.cuda, workspace=WORKSPACE, input_sha256=info["sha256"])
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
        scratch = torch.empty(WORKSPACE, dtype=torch.uint8, device="cuda")
        for key, (a, b) in products(pairs).items():
            case = folder / ("hot-" + key)
            case.mkdir()
            data = buffers(a, b)
            ref = decode(a) @ decode(b).T
            table = compare_native(case, data, ref, ref.size(0), 32, scratch, libs, handle, props.multi_processor_count, [])
            (case / "result.json").write_text(json.dumps(table, indent=2))
            print(key, {n: round(v["median_us"], 2) for n, v in table["time"].items()}, flush=True)
        nv.nvmlShutdown()
