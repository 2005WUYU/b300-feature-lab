"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：K96热乘法改善可能被双向打包时间稀释，同一套辅助函数还供专家内核调用。
前因：只测试三次预打包矩阵乘不能解释训练投影收益，也不能发现专家接口回归。
过程：用固定胜者重测完整投影，并对常量专家输入核对全部输出。
后果：单投影结果与独立计时分列，仍不修改八卡主线。
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import tempfile

import cutlass.cute as cute
from safetensors.torch import load_file
import torch

from b300_fp4_train import ROLES, buffers, build_pair, paired, products
from compare_gemm import SEED, audit
from moe_clc import project
from native_gemm import libraries
from prepare_assets import LAB, check_storage
from profile_fp4_train import CONFIGS, arguments, triplet
from profile_pipeline import RUNS, build


def experts(folder: Path) -> dict:
    """背景：分组专家乘法直接复用三项共享流水线函数的旧参数形式。
    前因：只核对稠密调用的默认cubin，无法排除其他调用者的参数回归。
    过程：令E2M1为1、UE4M3为1，覆盖K为512时的双CTA和单CTA短尾。
    后果：256行和2048列的每个输出都要严格等于512。
    """
    rows = 256
    result = {}
    for pair in (1, 2):
        dst = folder / f"expert{pair}"
        dst.mkdir()
        x = torch.full((rows, 256), 0x22, dtype=torch.uint8, device="cuda")
        w = torch.full((64*2048, 256), 0x22, dtype=torch.uint8, device="cuda")
        sx = torch.full((rows*32,), 0x38, dtype=torch.uint8, device="cuda")
        sw = torch.full((64*2048*32,), 0x38, dtype=torch.uint8, device="cuda")
        out = torch.full((rows, 2048), float("nan"), dtype=torch.bfloat16, device="cuda")
        gains = torch.ones(64, device="cuda")
        table = torch.arange(2 // pair, dtype=torch.int32, device="cuda")
        owners = torch.zeros(table.numel() * (32 // pair), dtype=torch.int32, device="cuda")
        args = arguments([x, w, sx, sw, out, gains, table, owners])
        opts = f"--gpu-arch=sm_103a --keep-ptx --keep-cubin --dump-dir={dst}"
        fn = cute.compile(project, *args, 96, pair, "grid", 148//pair, False, True, options=opts)
        fn(*args)
        assert torch.all(out == 512).item(), "分组专家的默认短尾计算错误"
        result[f"cta{pair}"] = audit(dst, "sm_103a", rows, 512, pair, 96, True)
    return result


def measure_projection(batch: dict, libs: tuple, kernels: dict) -> dict:
    """背景：完整投影包含双向数据、刻度与熵准备，固定原与新白盒的随机样本才能比较输出位。
    前因：只相加热乘法耗时无法给出投影实际耗时。
    过程：用同一随机种子逐项核对，再以独立CUDA图轮换首个运行路径，预热20轮计时80轮。
    后果：保存所有事件样本，核对随机图每次重放都刷新梯度。
    """
    graphs = {}
    for label in ("bf16", "old", "selected", "native_v7"):
        kind = "philox_v7" if label in kernels else label
        compiled = kernels.get(label, {})
        torch.manual_seed(SEED)
        eager = triplet(batch, kind, libs, compiled)
        if label == "old":
            before = eager
        if label == "selected":
            assert all(torch.equal(before[k], v) for k, v in eager.items()), "同熵投影结果应一致"
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = triplet(batch, kind, libs, compiled)
        graph.replay()
        first = {k: v.clone() for k, v in out.items()}
        graph.replay()
        for k, v in out.items():
            assert torch.equal(v, first[k]) == (k == "y" or label == "bf16"), "重放随机性异常"
        graphs[label] = (graph, out)
    events = {k: [] for k in graphs}
    order = list(graphs)
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    for i in range(100):
        for key in order:
            a.record()
            graphs[key][0].replay()
            b.record()
            b.synchronize()
            if i >= 20:
                events[key].append(a.elapsed_time(b)*1000)
        order = order[1:] + order[:1]
    return events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="核对训练投影和分组专家调用")
    parser.add_argument("--source", type=Path, required=True)
    opts = parser.parse_args()
    source = opts.source.absolute()
    check_storage(source, 1 << 30)
    meta = json.loads((source / "metadata.json").read_text())
    assert meta["mode"] == "confirm", "需要独立复测目录"
    batchfile = LAB / "runs" / "fp4-train" / "capture2" / "batch.safetensors"
    assert hashlib.sha256(batchfile.read_bytes()).hexdigest() == meta["inputs"]["sha256"], "必须固定训练样本"
    folder = Path(tempfile.mkdtemp(prefix="projection-", dir=RUNS))
    print(folder, flush=True)
    torch.cuda.set_stream(torch.cuda.Stream())
    batch = load_file(batchfile, device="cuda:0")
    pack, lt = libraries("cublas_reference.so")
    assert lt.lt_version() == 130101, "完整投影使用本机库，不能预加载独立版"
    fused, counts = build_pair(folder, True)
    pairs = {k: paired(batch[k], r, CONFIGS["v7"], fused, True) for k, r in ROLES.items()}
    kernels = {"old": {}, "selected": {}}
    selected = {}
    for key, tensors in products(pairs).items():
        case = folder / key
        case.mkdir()
        row = json.loads((source / key / "result.json").read_text())
        selected[key] = row["picked"]
        data = buffers(*tensors)
        compiled, checks = build(case, key, list(dict.fromkeys(["old", selected[key]])), data, arguments(data))
        for name, info in checks.items():
            assert info["cubin_sha256"] == row["machines"][name]["cubin_sha256"], "投影与热乘法机器码不同"
        kernels["old"][key] = compiled["old"]
        kernels["selected"][key] = compiled[selected[key]]
    events = measure_projection(batch, (pack, fused), kernels)
    summary = {k: dict(median_us=median(t), p90_us=sorted(t)[72]) for k, t in events.items()}
    print(summary, flush=True)
    result = dict(schedule=selected, cublas_lt=lt.lt_version(), input_sha256=meta["inputs"]["sha256"],
                  projection=summary, us=events, expert_compatibility=experts(folder))
    (folder / "projection.json").write_text(json.dumps(result, indent=2))
