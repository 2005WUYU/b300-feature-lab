"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：4B首层投影的三个方向都需要双CTA块缩放乘法，收缩维与尾部各不相同。
前因：只改变K步长无法判断刻度队列、提前复制与独立生产Warp是否有收益。
过程：逐项改变编译期调度，以同地址CUDA图交错筛选，再独立复测和采集。
后果：原生使用上轮胜者配置，默认K96必须复现原机器码，任一白盒变体不能改变输出位。
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile

import cutlass
import cutlass.cute as cute
import pynvml as nv
from safetensors.torch import load_file
import torch

from b300_fp4_train import ROLES, buffers, decode, products, reference
from blackwell_gemm import gemm
from compare_gemm import REPEATS, SEED, audit, measure
from native_gemm import PTR, WORKSPACE, check_result, libraries, prepare_native
from prepare_assets import LAB, ROOT, check_storage
from profile_fp4_train import CONFIGS, arguments
from profile_gemm import restore

RUNS = LAB / "runs" / "fp4-pipeline"
PRIOR = ROOT / "03_countdown_ablation" / "profiling" / "2026-12-12-fp4-train" / "evidence"
# 分别为行分组宽度、数据阶段、刻度阶段、提前复制的64元素组数、是否独立刻度生产Warp。
SCHEDULES = {
    "old": (0, 5, 2, 0, False),
    "ab3": (0, 3, 2, 0, False),
    "ab4": (0, 4, 2, 0, False),
    "sf3": (0, 5, 3, 0, False),
    "lead2": (0, 5, 2, 2, False),
    "lead12": (0, 5, 2, 12, False),
    "sf3_lead2": (0, 5, 3, 2, False),
    "warp": (0, 5, 2, 0, True),
    "warp_sf3": (0, 5, 3, 0, True),
    "warp_sf3_lead2": (0, 5, 3, 2, True),
    "warp_ab6_sf1_lead2": (0, 6, 1, 2, True),
    "warp_ab6_sf1_lead12": (0, 6, 1, 12, True),
    "gm1": (1, 5, 2, 0, False),
    "gm1_sf3": (1, 5, 3, 0, False),
}
# 上轮hot-eslp_4jx的三个原始cubin，先于本次调度开关生成。
BINARIES = {
    "y": "75759be338ff26352ed1a0f9380080e154c197a8a95708fc4f9a5e61ad727456",
    "dx": "21cf39c210646de153ec1e8174b9aa10f530ca863cfb6857e4b1ae1ed04055c7",
    "dw": "fc10ccf86350772aac5191c091a8e91f030af446ae7a315240320dfb2123f250",
}


def build(folder: Path, key: str, labels: list[str], data: list, args: list) -> tuple:
    """背景：同一CTA分块允许不同的A和B阶段、刻度阶段及复制顺序。
    前因：跳过原始调用形式无法证明新增参数不会改变既有二进制。
    过程：默认调用不传新参数，所有变体核对静态指令计数并计算cubin摘要。
    后果：保留编译对象与每个候选机器码，默认哈希变化时终止实验。
    """
    compiled, records = {}, {}
    for name in labels:
        dst = folder / name
        dst.mkdir()
        options = f"--gpu-arch=sm_103a --keep-ptx --keep-cubin --dump-dir={dst}"
        settings = SCHEDULES[name]
        if name == "old":
            fn = cute.compile(gemm, *args, 96, True, 2, 0, options=options)
        else:
            fn = cute.compile(gemm, *args, 96, True, 2, *settings, options=options)
        counts = audit(dst, "sm_103a", data[0].size(0), data[0].size(1)*2, 2, 96, True)
        binary, = dst.glob("*.cubin")
        sha = hashlib.sha256(binary.read_bytes()).hexdigest()
        if name == "old":
            assert BINARIES[key] == sha, "原始双CTA调用与上轮机器码不同"
        compiled[name] = fn
        records[name] = dict(schedule=settings, cubin_sha256=sha, sass=counts)
    return compiled, records


def validate(out: torch.Tensor, ref: torch.Tensor, native: str, lt: object, plan: PTR, idx: int,
             compiled: dict, args: list) -> tuple:
    """背景：每个产品共享输入、输出地址、当前流和增益。
    前因：缺写可能复用先前的正确结果，转置方向和短尾可能发生独立错误。
    过程：先污染输出再捕获每图64次乘法，对解码参考和原始路径逐位核对。
    后果：原生允许BF16输出小误差，白盒只允许调度变化。
    """
    graphs, checks = {}, {}
    stream = torch.cuda.current_stream().cuda_stream
    baseline = None
    for name in [*compiled, native]:
        out.fill_(float("nan"))
        graph = torch.cuda.CUDAGraph()
        if name == native:
            assert lt.lt_run(plan, idx, stream, 1) == 0, "原生预热失败"
        else:
            compiled[name](*args)
        out.fill_(float("nan"))
        graph.capture_begin()
        if name == native:
            code = lt.lt_run(plan, idx, stream, REPEATS)
        else:
            code = 0
            for _ in range(REPEATS):
                compiled[name](*args)
        graph.capture_end()
        assert code == 0, "原生图捕获失败"
        graph.replay()
        checks[name] = check_result(out, ref, len(ref), 32)
        bits = out.view(torch.int16)  # [M,N | 11008,2560 | int16 | BF16原始位]
        if name == "old":
            baseline = bits.clone()
        different = (bits != baseline).count_nonzero().item()
        checks[name]["different_bits_vs_old"] = different
        assert name == native or different == 0, f"{name}与默认结果不一致"
        graphs[name] = graph
    return graphs, checks, baseline


def sample(key: str, saved: dict, native: str, lt: object, plan: PTR, idx: int,
           compiled: dict, args: list, flops: int) -> list[dict]:
    """背景：NCU每个内核会重放多次。
    前因：直接分析正式计时图会重复采集64个同构内核。
    过程：按已验证的同一组指针和机器码各发射1次，用NVTX标出所属方案。
    后果：报告只用于观察等待与工作量，耗时仍来自无分析器的复测。
    """
    stream = torch.cuda.current_stream().cuda_stream
    entries = []
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile():
        for name in [*compiled, native]:
            scope = key + "-" + name
            entries.append(dict(scope=scope, ops=flops, us=saved["time"][name]["median_us"]))
            with torch.cuda.nvtx.range(scope):
                if name == native:
                    assert lt.lt_run(plan, idx, stream, 1) == 0, "原生计数器发射失败"
                else:
                    compiled[name](*args)
        torch.cuda.synchronize()
    return entries


def compare(key: str, folder: Path, inputs: tuple, lt: object, scratch: torch.Tensor, handle: object,
            mode: str, source: Path | None) -> dict:
    """背景：上轮同一批输入的三个方向均由13.11.0获胜，参数并不相同。
    前因：重新选择原生算法或用同一轮数据选出白盒胜者再报告会偏向个别方案。
    过程：逐字段恢复原生配置，先筛选再独立复测，计数器重放对照机器码和误差。
    后果：每个形状的调度、编译结果、逐轮计时与核对结果独立保存。
    """
    prior = json.loads((PRIOR / "hot" / key / "result.json").read_text())
    name = min((n for n in prior["time"] if n.startswith("lt")), key=lambda n: prior["time"][n]["median_us"])
    label, _, choice = name.partition("_")
    assert label == f"lt{lt.lt_version()}", "原生库版本与前次胜者不同"
    target = prior["searches"][label]["first" if choice == "default" else "selected"]["config"]
    data = buffers(*inputs)
    args = arguments(data)
    ref = decode(inputs[0]) @ decode(inputs[1]).T
    flops = 2 * ref.numel() * data[0].size(1) * 2
    saved = json.loads((source / key / "result.json").read_text()) if source else {}
    controls = ["old", "ab3", "sf3", "lead2", "warp", "warp_ab6_sf1_lead2"]
    labels = list(SCHEDULES)
    if saved:
        winner = saved["picked"]
        labels = list(dict.fromkeys([*controls, winner]))
    folder.mkdir()
    compiled, audit_info = build(folder, key, labels, data, args)
    for variant in labels:
        if saved:
            assert audit_info[variant]["cubin_sha256"] == saved["machines"][variant]["cubin_sha256"], "机器码改变"
    plan = PTR()
    try:
        _, n = prepare_native(lt, plan, data, scratch, len(ref))
        idx = restore(lt, plan, n, target)
        graphs, checks, bits = validate(data[4], ref, name, lt, plan, idx, compiled, args)
        row = dict(operation=key, native=name, native_config=target, machines=audit_info, checks=checks, ops=flops)
        if mode == "ncu":
            row["entries"] = sample(key, saved, name, lt, plan, idx, compiled, args, flops)
        else:
            row.update(measure(graphs, handle, folder, flops, torch.cuda.get_device_properties(0).multi_processor_count))
            best = min(compiled, key=lambda v: row["time"][v]["median_us"])
            row["picked"] = saved["picked"] if saved else best
            row["observed_best"] = best
            print(key, {s: round(v["median_us"], 3) for s, v in row["time"].items()}, flush=True)
        for variant, graph in graphs.items():
            data[4].fill_(float("nan"))
            graph.replay()
            check_result(data[4], ref, len(ref), 32)
            raw = data[4].view(torch.int16)  # [M,N | 11008,2560 | int16 | BF16原始位]
            assert variant == name or torch.equal(raw, bits), "计时后逐位复核失败"
        (folder / "result.json").write_text(json.dumps(row, indent=2))
        return row
    finally:
        torch.cuda.synchronize()
        lt.lt_close(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B300双CTA的TMA和刻度提前复制对照")
    parser.add_argument("--mode", choices=("sweep", "confirm", "ncu"), default="sweep")
    parser.add_argument("--source", type=Path)
    opts = parser.parse_args()
    assert (opts.mode == "sweep") == (opts.source is None), "复测必须指定筛选目录，计数器必须指定复测目录"
    check_storage(RUNS, 2 << 30)
    RUNS.mkdir(parents=True, exist_ok=True)
    source = None
    if opts.source:
        source = opts.source.absolute()
        check_storage(source, 0)
        previous = json.loads((source / "metadata.json").read_text())
        assert previous["mode"] == ("sweep" if opts.mode == "confirm" else "confirm"), "来源阶段错误"
    assert torch.cuda.get_device_capability() == (10, 3), "K96对照限B300"
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.backends.cuda.matmul.allow_tf32 = False
    batchfile = LAB / "runs" / "fp4-train" / "capture2" / "batch.safetensors"
    fixture = json.loads((PRIOR / "numerics.json").read_text())["input"]
    assert hashlib.sha256(batchfile.read_bytes()).hexdigest() == fixture["sha256"], "训练批次与既有测量不一致"
    folder = Path(tempfile.mkdtemp(prefix=opts.mode + "-", dir=RUNS))
    print(folder, flush=True)
    batch = load_file(batchfile, device="cuda:0")
    pack, lt = libraries("cublas_reference.so")
    torch.manual_seed(SEED)
    pairs = {key: reference(batch[key], role, CONFIGS["v7"], pack) for key, role in ROLES.items()}
    nv.nvmlInit()
    props = torch.cuda.get_device_properties(0)
    handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(props.uuid))
    files = ("01_kernels_cute_ptx/blackwell_gemm.py", "03_countdown_ablation/profile_pipeline.py")
    meta = dict(mode=opts.mode, source=source.name if source else None, utc=datetime.now(timezone.utc).isoformat(),
                inputs=fixture, seed=SEED, repeats=REPEATS, gpu=props.name, sms=props.multi_processor_count,
                power_mw=nv.nvmlDeviceGetEnforcedPowerLimit(handle), driver=nv.nvmlSystemGetDriverVersion(),
                cutlass=cutlass.__version__, torch=torch.__version__, cuda=torch.version.cuda, cublas_lt=lt.lt_version(),
                sha256={k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() for k in files})
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    scratch = torch.empty(WORKSPACE, dtype=torch.uint8, device="cuda")
    entries = []
    for key, tensors in products(pairs).items():
        row = compare(key, folder / key, tensors, lt, scratch, handle, opts.mode, source)
        entries.extend(row.get("entries", []))
    if entries:
        (folder / "labels.json").write_text(json.dumps(entries, indent=2))
    nv.nvmlShutdown()
