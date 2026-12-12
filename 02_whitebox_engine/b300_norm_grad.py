"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：35B的残差既接入归一化，也沿跳路进入下一个子层。
前因：只计算归一化分支，或在FP32合并跳路后才舍入，都会改变输入梯度。
过程：用显式的一阶反传同时接收两路梯度，按原精度合并后返回各加数。
后果：训练单独开关，权重梯度沿原始批与时间维执行相同的列归约。
"""

import ctypes as ct
import torch
from torch.autograd.function import once_differentiable

from b300_fusion import LIB, addresses


def bind_train_norm() -> ct.CDLL:
    """背景：训练与采样在不同进程里初始化。
    前因：采样不依赖反传库，单独启用训练也不需要加载采样核。
    过程：静态绑定两个入口的地址、行数和流。
    后果：前向和反向通过上下文使用同一个库句柄。
    """
    lib = ct.CDLL(str(LIB.with_name("fusion_grad.so")))
    ptr = ct.c_void_p
    lib.rms_learn.argtypes = [ptr] * 6 + [ct.c_int, ptr]
    lib.rms_back.argtypes = [ptr] * 7 + [ct.c_int, ptr]
    lib.rms_learn.restype = lib.rms_back.restype = ct.c_int
    return lib


class TrainNorm(torch.autograd.Function):
    """仅提供连续BF16残差与零中心增益的一阶导数。"""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, y: torch.Tensor | None, w: torch.Tensor, lib: ct.CDLL) -> tuple:
        """背景：首层只有嵌入，末层只消费归一化输出。
        前因：将缺失的梯度物化为零会多分配一个整批张量。
        过程：保存BF16残差和权重，每行只保存一个FP32倒数，允许缺失的梯度。
        后果：输出两个张量，首层残差与输入共享存储。
        """
        assert x.ndim in (2, 3) and x.shape[-1] == 2048 and w.shape == (2048,), "归一化形状不符"
        assert y is None or x.shape == y.shape, "残差形状错误"
        residual = x if y is None else torch.empty_like(x)
        out = torch.empty_like(x)
        inv = x.new_empty(x.numel() // 2048, dtype=torch.float32)
        a, b, gain, skip, norm = addresses((x, x if y is None else y, w, residual, out), 32)
        stream = torch.cuda.current_stream().cuda_stream
        status = lib.rms_learn(a, 0 if y is None else b, gain, skip, norm, inv.data_ptr(), inv.numel(), stream)
        if status:
            raise RuntimeError(f"训练归一化前向失败{status}")
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(residual, w, inv)
        ctx.has_second = y is not None
        ctx.lib = lib
        return residual, out

    @staticmethod
    @once_differentiable
    def backward(ctx: object, ds: torch.Tensor | None, dy: torch.Tensor | None) -> tuple:
        """背景：最后一层没有残差上游，独立测试也可只用残差分支。
        前因：反向张量可能是广播视图，直接用宽向量访问会越界。
        过程：先连续化，再按前向列序算输入梯度及每行的权重梯度贡献。
        后果：同一份合并梯度传回加法两端，增益只在列归约完成时舍入一次。
        """
        if dy is None:
            return ds, ds if ctx.has_second else None, None, None
        x, w, inv = ctx.saved_tensors
        dy = dy.contiguous()
        ds = ds.contiguous() if ds is not None else None
        dx = torch.empty_like(x)
        terms = torch.empty_like(x, dtype=torch.float32)
        a, b, c, d, e = addresses((x, w, dy, dy if ds is None else ds, dx), 32)
        stream = torch.cuda.current_stream().cuda_stream
        status = ctx.lib.rms_back(a, b, c, d if ds is not None else 0, inv.data_ptr(), e, terms.data_ptr(),
                                  inv.numel(), stream)
        if status:
            raise RuntimeError(f"训练归一化反向失败{status}")
        dw = terms.sum(tuple(range(terms.ndim - 1))).bfloat16()
        return dx, dx if ctx.has_second else None, dw, None
