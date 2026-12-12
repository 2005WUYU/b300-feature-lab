"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：原生融合核通常原位改写输入，两次发射之间若不恢复就会逐步偏离首批数据。
前因：只对原生路径计入恢复成本会高估新核的收益，改变归约顺序也可能被均值掩盖。
过程：准备16对独立缓冲，一次图内连续发射，计时外恢复原始数据。逐个核对两种残差舍入约定。
后果：同时给出不同形状的实测时间、误差和原生对照，供整模测量选择候选。
"""

import argparse
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import torch
import torch.nn.functional as F

from b300_fusion import LIB, NORM, Fusion, create, skip_norm
from prepare_assets import LAB, check_storage

BATCHES = 16
METHODS = ("torch", "torch_rms", "cute", "cuda", "sgl", "cute_pdl", "cuda_pdl", "sgl_pdl", "cute_split", "sgl_split", *NORM)
SHAPES = (64, 1160, 9024)


def residual(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """背景：输入可为相加后立即舍入的BF16或保留低位的FP32。
    前因：两者写到残差区的内容同为BF16，不能仅用该值判断均方来源。
    过程：将同一份输入升到FP32再执行零中心RMSNorm。
    后果：只在归一化完成后转回BF16，保留原生拆分路径的舍入位置。
    """
    z = x.float()
    inv = torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)
    return (z * inv * (1 + w.float())).bfloat16()


def run(name: str, a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, plan: Fusion) -> tuple:
    """背景：SGLang封装可能自动转发给FlashInfer。
    前因：从两个Python包调用同一个核无法提供两个独立对照。
    过程：走FlashInfer的CuTe和显式CUDA实现，再直调已注册的SGLang算子。
    后果：所有路径均返回残差与归一化结果，原位写入允许覆盖测试缓冲。
    """
    if name in NORM:
        plan.norm = name
        return skip_norm(a, b, w, plan)
    if name == "torch":
        z = a + b
        values = z.float()
        scale = torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
        return z, (values * scale * (1 + w.float())).bfloat16()
    if name == "torch_rms":
        z = a + b
        return z, F.rms_norm(z.float(), (2048,), 1 + w.float(), 1e-6).bfloat16()
    if name.startswith("cute"):
        from flashinfer import norm
        if name == "cute_split":
            z = a + b
            return z, norm.gemma_rmsnorm(z, w, 1e-6, enable_pdl=False)
        norm.gemma_fused_add_rmsnorm(a, b, w, 1e-6, name.endswith("_pdl"))
    elif name in ("cuda", "cuda_pdl"):
        from flashinfer import norm
        norm.get_norm_module().gemma_fused_add_rmsnorm(a, b, w, 1e-6, name.endswith("_pdl"))
    elif name == "sgl_split":
        z = a + b
        out = torch.empty_like(z)
        torch.ops.sgl_kernel.gemma_rmsnorm.default(out, z, w, 1e-6, False)
        return z, out
    else:
        assert name in ("sgl", "sgl_pdl"), "未知归一化路径"
        torch.ops.sgl_kernel.gemma_fused_add_rmsnorm.default(a, b, w, 1e-6, name.endswith("_pdl"))
    return b, a


def error(actual: torch.Tensor, ref: torch.Tensor) -> dict:
    """背景：零均差也可能对应正负符号相反的小偏差。
    前因：只看一次最大误差无法判断改变了多少行。
    过程：按元素与行分别计数，给出相对二范数和绝对最大值。
    后果：非有限结果立即中止，所有其它差异保留。
    """
    diff = actual.float() - ref.float()
    assert torch.isfinite(diff).all().item(), "归一化产生非有限值"
    return dict(changed=diff.count_nonzero().item(), rows=diff.ne(0).any(1).sum().item(),
                peak=diff.abs().amax().item(), l2=(diff.norm() / ref.float().norm()).item())


def capture(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, plan: Fusion, methods: tuple) -> tuple:
    """背景：每组基准含16次相同形状的不同地址，图只捕获待测部分。
    前因：在计时范围内克隆原生核的输入会附加两次设备复制。
    过程：预热、正式核对第一份输入，再把全部16份指针按相同次序捕获到独立图。
    后果：独立缓冲一直保留到所有图释放，原位与非原位候选使用相同输入。
    """
    rounded = x[0] + y[0]
    ref = residual(rounded, w)
    unrounded = residual(x[0].float() + y[0].float(), w)
    a, b = torch.empty_like(x), torch.empty_like(y)
    checks, graphs = {}, {}
    for name in methods:
        skip, value = run(name, x[0].clone(), y[0].clone(), w, plan)
        assert torch.equal(skip, rounded), f"{name}残差不同"
        info = dict(rounded=error(value, ref), unrounded=error(value, unrounded))
        if name in NORM and name != "relaxed":
            assert not info["rounded"]["changed"], f"{name}未复现原生归约"
        checks[name] = info
        a.copy_(x)
        b.copy_(y)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for j in range(BATCHES):
                result = run(name, a[j], b[j], w, plan)
        graphs[name] = (graph, result)
        graph.replay()
        last = residual(x[-1] + y[-1], w)
        if name == "torch" or name in NORM and name != "relaxed":
            assert torch.equal(result[1], last), f"{name}图末位与原生不符"
    return a, b, checks, graphs


def bench(rows: int, plan: Fusion, methods: tuple) -> dict:
    """背景：64行解码使每行一个Warp和每行一个CTA的并行度不同。
    前因：冷启动和固定的测试顺序可能影响短核的排名。
    过程：三轮预热后交错次序计24轮，使用同流事件排除输入恢复。
    后果：保存每轮每次发射的平均微秒，分开报告误差与时延。
    """
    x = torch.randn(BATCHES, rows, 2048, dtype=torch.bfloat16, device="cuda")
    y = torch.randn_like(x)
    w = torch.randn_like(x[0, 0])
    a, b, checks, graphs = capture(x, y, w, plan, methods)
    rng = random.Random(2026)
    names, times = list(methods), []
    for i in range(27):
        rng.shuffle(names)
        for name in names:
            first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.copy_(x)
            b.copy_(y)
            first.record()
            graphs[name][0].replay()
            last.record()
            times.append((i, name, first, last))
    torch.cuda.synchronize()
    samples = [dict(round=i-2, mode=m, us=e.elapsed_time(f) * 1000 / BATCHES) for i, m, e, f in times if i >= 3]
    for graph, _ in graphs.values():
        graph.reset()
    return dict(checks=checks, samples=samples)


def counters(plan: Fusion) -> None:
    """背景：硬件计数器会引入串行化和额外重放。
    前因：与交错计时混用会偏置时延。
    过程：在独立进程对每种形状与每条自研路径各发射一次受控残差操作。
    后果：计数器只解释指令、访存、活跃Warp与屏障，不参与图时延排序。
    """
    for size in SHAPES:
        x = torch.randn(size, 2048, device="cuda", dtype=torch.bfloat16)
        y = torch.randn_like(x)
        w = torch.randn_like(x[0])
        for name in NORM:
            plan.norm = name
            skip_norm(x, y, w, plan)
        torch.cuda.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--counters", action="store_true")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 256 << 20)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    torch.manual_seed(2026)
    plan = create("warp")
    if args.counters:
        counters(plan)
    else:
        import sgl_kernel
        from flashinfer import norm
        assert not norm._use_cuda_norm(torch.device("cuda", 0)), "CuTe对照没有启用"
        folder = Path(tempfile.mkdtemp(prefix="fusion-norm-", dir=LAB / "runs"))
        print(folder, flush=True)
        meta = dict(torch=torch.__version__, cuda=torch.version.cuda, flash=version("flashinfer-python"),
                    sgl=version("sglang-kernel"), calls=BATCHES, seed=2026, shapes={},
                    library=hashlib.sha256(LIB.read_bytes()).hexdigest())
        for size in SHAPES:
            meta["shapes"][size] = bench(size, plan, METHODS)
            print("rows", size, flush=True)
            (folder / "timing.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
