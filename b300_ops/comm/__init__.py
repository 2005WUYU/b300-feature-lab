"""【建议Review阅读顺序第1/4步】显式进程组上的标准交换与四卡对称内存归约。
背景：张量并行的两个边界分别在前向或反向求和。
前因：默认世界组可能包含多个副本，硬件多播还要求所有地址指向同一对称区。
过程：标准路径按方向求和，多播路径检查映射、精度与幅值再执行屏障。
后果：单卡恒等返回，多卡只在指定的组内交换数据。
"""
from __future__ import annotations

from collections.abc import Sequence
import ctypes as ct
import math
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from b300_ops.libraries import load_library

FP8 = torch.float8_e4m3fn
MAX_FP8 = torch.finfo(FP8).max
BARRIER_MS = 30000


def _configure(lib: ct.CDLL) -> None:
    """背景：两种多播实现的屏障状态不同。前因：快速入口额外接收四个地址与当前代号。
    过程：分别指定指针、字节数和整数类型。后果：两个入口可共用同一动态库。
    """
    ptr, num = ct.c_void_p, ct.c_int
    lib.launch_tp4.argtypes = [ptr, ct.c_size_t, num, num, ptr]
    lib.launch_tp4.restype = num
    if hasattr(lib, "launch_multimem_fast"):
        lib.launch_multimem_fast.argtypes = [ptr, ct.c_size_t] + [num] * 4 + [ptr] * 4 + [ct.c_uint32, ptr]
        lib.launch_multimem_fast.restype = num


def bind_multimem(lib_dir: Path | None = None, *, explicit: Path | None = None) -> ct.CDLL:
    """背景：通信可独立于训练使用。前因：单卡与标准路径不需要原生入口。
    过程：按需解析并绑定多播库。后果：重复调用返回已有句柄。
    """
    return load_library("multimem", "multimem_v1", _configure, explicit, lib_dir)


def validate_fp8_scales(scales: Sequence[float], max_abs: float) -> None:
    """背景：四路E4M3在统一刻度相加。前因：单卡量化幅值超过112可能导致同号和溢出。
    过程：检查四个刻度完全一致且有限为正，核对幅度上界。后果：归约前拒绝不安全的输入。
    """
    if len(scales) != 4 or len(set(scales)) != 1 or not math.isfinite(scales[0]) or scales[0] <= 0:
        raise ValueError("四卡FP8多播要求相同的有限正刻度")
    if not 0 <= max_abs <= MAX_FP8 / 4:
        raise ValueError("单卡FP8幅值越界")


def tp4_multimem_sum(row: torch.Tensor, group: dist.ProcessGroup | None, use_multimem: bool,
                     mapping: symm._SymmetricMemory | None = None, lib: ct.CDLL | None = None,
                     scales: Sequence[float] = (), max_abs: float | None = None) -> torch.Tensor:
    """背景：每张卡负责多播区的四分之一。前因：普通指针或切片偏移会使归约写错地址。
    过程：核验组、基址与容量，在同一流用两个屏障包围硬件归约。
    后果：返回原位求和结果，标准通信仅处理BF16。
    """
    if group is None or group.size() == 1:
        return row
    if row.dtype not in (torch.bfloat16, FP8) or not row.is_contiguous():
        raise ValueError("归约要求连续BF16或E4M3张量")
    if not use_multimem or group.size() != 4:
        if row.dtype != torch.bfloat16:
            raise ValueError("标准归约只使用BF16")
        dist.all_reduce(row, group=group)
        return row
    if not row.is_cuda or row.get_device() != torch.cuda.current_device():
        raise ValueError("多播数据必须位于当前CUDA设备")
    rank = group.rank()
    if mapping is None or mapping.world_size != 4 or mapping.rank != rank:
        raise ValueError("对称内存与四卡组不匹配")
    if not mapping.multicast_ptr or mapping.multicast_ptr % 16 or mapping.offset:
        raise ValueError("多播映射必须无偏移且按16字节对齐")
    if row.data_ptr() != mapping.buffer_ptrs[rank] or not 0 < row.nbytes <= mapping.buffer_size:
        raise ValueError("数据超出对称区或本地基址不符")
    if row.nbytes % 64 or row.nbytes // 16 >= 2**31:
        raise ValueError("每卡需分得完整16字节向量并满足INT32索引")
    if row.dtype == FP8:
        if max_abs is None:
            raise ValueError("FP8需要显式的量化幅度上界")
        validate_fp8_scales(scales, max_abs)
    library = lib if lib is not None else bind_multimem()
    stream = torch.cuda.current_stream(row.device)
    mapping.barrier(timeout_ms=BARRIER_MS)
    code = library.launch_tp4(mapping.multicast_ptr, row.nbytes, rank, int(row.dtype == FP8), stream.cuda_stream)
    if code:
        raise RuntimeError(f"多播归约发射失败{code}")
    mapping.barrier(timeout_ms=BARRIER_MS)
    return row


class ParallelSum(torch.autograd.Function):
    """行并行的前向求和与列并行的反向求和共用一对互补边界。"""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, group: dist.ProcessGroup, reverse: bool) -> torch.Tensor:
        """背景：部分和与复制输入共享入口。前因：原位改写会破坏反传所需的输入。
        过程：仅对前向边界的独立副本求和。后果：反向边界保留原张量。
        """
        ctx.group, ctx.reverse = group, reverse
        if reverse:
            return x
        y = x.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(y, group=group)
        return y

    @staticmethod
    def backward(ctx: object, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        """背景：复制输入接收多路局部梯度。前因：前向已求和的边界无需再归约。
        过程：只在反向边界求和连续梯度副本。后果：每条路径恰好归约一次。
        """
        if ctx.reverse:
            grad = grad.clone(memory_format=torch.contiguous_format)
            dist.all_reduce(grad, group=ctx.group)
        return grad, None, None


def exchange(x: torch.Tensor, group: dist.ProcessGroup | None, reverse: bool = False) -> torch.Tensor:
    """背景：冻结推理和可导训练共享组内交换。前因：单卡可能尚未初始化分布式环境。
    过程：单卡直通，需导时记录边界，其余前向直接原位求和。后果：保留无梯度交换的地址语义。
    """
    if group is None or group.size() == 1:
        return x
    if x.requires_grad and torch.is_grad_enabled():
        return ParallelSum.apply(x, group, reverse)
    if not reverse:
        x = x.contiguous()
        dist.all_reduce(x, group=group)
    return x
