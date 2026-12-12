"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：训练的第一层没有第二加数，末层归一化也没有跳路梯度。
前因：只测解码小形状无法发现训练列归约、张量生命周期和舍入顺序问题。
过程：给原生和自研路径相同的两路上游，逐元素比较输出和梯度，再交错重放完整前反向。
后果：保留计时原样本和分配器峰值，最终是否提速还需放进八卡更新验证。
"""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

from b300_infer import rms
from b300_norm_grad import LIB, TrainNorm, bind_train_norm
from prepare_assets import LAB, check_storage


def compute(inputs: tuple, case: str, kernel: ct.CDLL | None) -> dict:
    """背景：基线先做BF16残差加法，投影和残差的上游梯度独立给定。
    前因：漏测其中任一项都可能掩盖某条支路没有回传的问题。
    过程：根据层位置选择参与求导的输入和输出，取得各梯度。
    后果：按功能命名张量，便于逐项报告。
    """
    x, y, w, ds, dy = inputs
    if case == "first":
        y = None
    if kernel:
        res, norm = TrainNorm.apply(x, y, w, kernel)
    else:
        res = x + y if y is not None else x
        norm = rms(res, w)
    outputs = (norm,) if case == "last" else (norm, res)
    upstream = (dy,) if case == "last" else (dy, ds)
    params = dict(dx=x, dw=w)
    if y is not None:
        params["dy"] = y
    values = torch.autograd.grad(outputs, tuple(params.values()), grad_outputs=upstream)
    return dict(residual=res, norm=norm) | dict(zip(params, values))


def compare(inputs: tuple, case: str, lib: ct.CDLL) -> dict:
    """背景：出现数值不一致时需要同时知道差异的规模与幅度。
    前因：只给相对误差无法判断小值或符号零的影响。
    过程：比较BF16位模式，同时输出绝对误差最大值。
    后果：保留全部比较项，统一在退出前断言。
    """
    ref, new = compute(inputs, case, None), compute(inputs, case, lib)
    info = {}
    for name, value in ref.items():
        a = value.detach().view(torch.int16)  # [B,T,H或H | 64,172,2048或2048 | i16 | 连续]
        b = new[name].detach().view(torch.int16)  # [B,T,H或H | 64,172,2048或2048 | i16 | 连续]
        diff = (value.detach().float() - new[name].detach().float()).abs()
        info[name] = dict(elements=a.numel(), bits_changed=int((a != b).sum()), maximum=float(diff.max()))
    return info


def measure(inputs: tuple, lib: ct.CDLL) -> dict:
    """背景：每层只计算一次前反向，训练会反复使用同一形状。
    前因：首次进入自动求导有额外开销，测量时还要隔离缓存与输入存储。
    过程：先热身再分别测量急切执行的额外峰值分配，捕获两张图后按轮交换先后次序。
    后果：事件只覆盖重放，原样本以微秒计，内存记录以字节计。
    """
    graphs, memory, times = {}, {}, []
    for name, kernel in (("torch", None), ("learn", lib)):
        compute(inputs, "middle", kernel)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        outputs = compute(inputs, "middle", kernel)
        memory[name] = torch.cuda.max_memory_allocated() - before
        del outputs
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = compute(inputs, "middle", kernel)
        graphs[name] = graph, outputs
    for i in range(30):
        for name in list(graphs)[::1 if i % 2 else -1]:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            graphs[name][0].replay()
            end.record()
            times.append((i, name, begin, end))
    torch.cuda.synchronize()
    samples = [dict(round=i-5, mode=n, us=a.elapsed_time(b)*1000) for i, n, a, b in times if i >= 6]
    for graph, _ in graphs.values():
        graph.reset()
    return dict(extra_peak_bytes=memory, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--counters", action="store_true", help="仅在中间层每个形状发射一次供NCU计数")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 16 << 20)
    folder = Path(tempfile.mkdtemp(prefix="fusion-grad-", dir=LAB / "runs"))
    print(folder, flush=True)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(2026)
    lib = bind_train_norm()
    sha = hashlib.sha256(LIB.with_name("fusion_grad.so").read_bytes()).hexdigest()
    report = dict(torch=torch.__version__, seed=2026, library=sha, shapes={})
    errors = 0
    for length in (1, 171, 172, 175, 176):
        x = torch.randn(64, length, 2048, dtype=torch.bfloat16, device="cuda")
        inputs = (x.requires_grad_(), torch.randn_like(x, requires_grad=True),
                  torch.randn_like(x[0, 0], requires_grad=True), torch.randn_like(x), torch.randn_like(x))
        if args.counters:
            compute(inputs, "middle", lib)
            torch.cuda.synchronize()
            continue
        checks = {case: compare(inputs, case, lib) for case in ("first", "middle", "last")}
        errors += sum(v["bits_changed"] for case in checks.values() for v in case.values())
        report["shapes"][64*length] = dict(checks=checks) | measure(inputs, lib)
        print(length, errors, flush=True)
        (folder / "timing.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    assert errors == 0, f"前向或梯度改变{errors}个元素"
