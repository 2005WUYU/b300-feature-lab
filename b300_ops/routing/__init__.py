"""【建议Review阅读顺序第3/3步】构建本卡稳定路由表并按固定次序归约。
背景：上游提供全局专家编号和每词概率。
前因：不同分片的有效槽位与补齐行数均可变化。
过程：稳定分组并生成紧凑逆表，归并接口另接受已映射的补齐逆表。
后果：路由无需模型常量，两个方向使用各自确定的FP32累加次序。
"""
from __future__ import annotations

import ctypes as ct
from pathlib import Path

import torch
from torch import Tensor

from b300_ops import Layout
from b300_ops.libraries import load_library

_INT_MAX = 2**31 - 1


def build_layout(ids: Tensor, local_experts: int, expert_start: int = 0) -> Layout:
    """背景：槽位以词优先顺序存放，远端专家不在本卡计算。
    前因：直接按全局编号排序时本卡起点取决于其他分片。
    过程：将远端编号统一置于末尾，稳定排序后在设备上查找各段右端。
    后果：有效前缀按专家与槽号递增，远端槽的逆表项为负一。
    """
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64) or ids.shape[1] < 1:
        raise ValueError("expected int32 or int64 ids [T, top_k] with positive top_k")
    if not 0 < local_experts <= _INT_MAX or ids.numel() > _INT_MAX:
        raise ValueError("expert count and slot indices must fit int32")
    flat = ids.flatten().long() - expert_start  # [S | T*k且k>=1 | int64 | 词优先槽号]
    remote = (flat < 0) | (flat >= local_experts)
    keys, order = flat.masked_fill(remote, local_experts).int().sort(stable=True)
    bounds = torch.arange(local_experts, device=ids.device, dtype=torch.int32)
    ends = torch.searchsorted(keys, bounds, right=True, out_int32=True)
    rows = torch.arange(ids.numel(), device=ids.device, dtype=torch.int32)
    inverse = torch.empty_like(rows).scatter_(0, order, rows)
    return Layout(order.int(), inverse.masked_fill_(remote, -1), ends)


def _configure(lib: ct.CDLL) -> None:
    """背景：设备地址与流句柄均为指针。前因：默认整数传参会截断地址。
    过程：为两个入口声明指针、三项尺寸与返回类型。后果：启动错误可由调用方检查。
    """
    p, i = ct.c_void_p, ct.c_int
    lib.merge_by_row_gen.argtypes = [p] * 5 + [i, i, i, p]
    lib.undispatch_gen.argtypes = [p] * 3 + [i, i, i, p]
    lib.merge_by_row_gen.restype = lib.undispatch_gen.restype = i


def bind_ordered_merge(lib_dir: Path | None = None, explicit: Path | None = None) -> ct.CDLL:
    """背景：训练与冻结共享归并库。前因：重复装载会增加启动开销。
    过程：按规范路径和接口版本获取句柄。后果：可通过目录或文件显式覆盖。
    """
    return load_library("ordered_merge", "gen", _configure, explicit, lib_dir)


def _destination(rows: Tensor, inverse: Tensor, tokens: int, top_k: int, out: Tensor | None,
                 prob: Tensor | None = None, extra: Tensor | None = None) -> Tensor:
    """背景：裸指针入口不知道源矩阵完整行数。前因：输出覆盖任一源区会导致跨块竞争。
    过程：在主机校验物理形状、连续性、对齐、同卡及所有输出交叠区间。
    后果：调用者只需保证每个非负逆表项唯一且指向存在的源行。
    """
    if rows.ndim != 2 or not rows.is_cuda or not 0 < rows.size(1) <= _INT_MAX or rows.size(1) % 16:
        raise ValueError("expected CUDA rows [P,H] with positive H divisible by 16")
    if min(tokens, top_k) <= 0 or tokens * top_k > _INT_MAX:
        raise ValueError("T and top_k must be positive with T * top_k in int32")
    if inverse.shape not in ((tokens * top_k,), (tokens, top_k)):
        raise ValueError("expected one inverse index per slot")
    if prob is not None and prob.shape != (tokens, top_k):
        raise ValueError("expected probabilities [T, top_k]")
    shape = (tokens, rows.size(1))
    if extra is not None and extra.shape != shape or out is not None and out.shape != shape:
        raise ValueError("expected extra and output [T,H]")
    y = rows.new_empty(shape) if out is None else out
    for tensor, dtype, align in ((rows, torch.bfloat16, 32), (inverse, torch.int32, 4),
                                 (prob, torch.bfloat16, 2), (extra, torch.bfloat16, 32), (y, torch.bfloat16, 32)):
        if tensor is None:
            continue
        if tensor.device != rows.device or tensor.dtype != dtype or not tensor.is_contiguous() or tensor.data_ptr() % align:
            raise ValueError(f"expected contiguous {dtype} on {rows.device}, aligned to {align} bytes")
    for src in (rows, inverse, prob, extra):
        if src is not None and src.data_ptr() < y.data_ptr() + y.nbytes and y.data_ptr() < src.data_ptr() + src.nbytes:
            raise ValueError("routing output overlaps an input")
    return y


def merge_by_row(rows: Tensor, inverse: Tensor, prob: Tensor, extra: Tensor | None = None,
                 out: Tensor | None = None, *, lib: ct.CDLL | None = None) -> Tensor:
    """背景：专家输出的槽序可能与行序不同。前因：加法顺序影响最终舍入。
    过程：按补齐行递增做FP32乘加，最后加入可选旁路。后果：每个词只舍入一次。
    """
    tokens, top_k = prob.shape
    y = _destination(rows, inverse, tokens, top_k, out, prob, extra)
    if not rows.size(0):
        return y.zero_() if extra is None else y.copy_(extra)
    lib = bind_ordered_merge() if lib is None else lib
    with torch.cuda.device(rows.device):
        rc = lib.merge_by_row_gen(rows.data_ptr(), inverse.data_ptr(), prob.data_ptr(),
                                  None if extra is None else extra.data_ptr(), y.data_ptr(),
                                  tokens, rows.size(1), top_k, torch.cuda.current_stream().cuda_stream)
    if rc != 0:
        raise RuntimeError(f"merge_by_row_gen failed with CUDA error {rc}")
    return y


def undispatch(rows: Tensor, inverse: Tensor, tokens: int | None = None, top_k: int | None = None,
               out: Tensor | None = None, *, lib: ct.CDLL | None = None) -> Tensor:
    """背景：同一输入可对应多个专家。前因：反向必须按原始槽序求和。
    过程：由二维逆表或显式词数及槽数确定形状，逐槽累加有效行。
    后果：未命中词写零，所有有效词以BF16返回。
    """
    if tokens is None:
        if inverse.ndim == 2:
            tokens = inverse.size(0)
        elif top_k is not None and top_k > 0:
            tokens = inverse.numel() // top_k
        else:
            raise ValueError("provide tokens or top_k for a flat inverse")
    if top_k is None:
        top_k = inverse.numel() // max(1, tokens)
    dx = _destination(rows, inverse, tokens, top_k, out)
    if not rows.size(0):
        return dx.zero_()
    lib = bind_ordered_merge() if lib is None else lib
    with torch.cuda.device(rows.device):
        rc = lib.undispatch_gen(rows.data_ptr(), inverse.data_ptr(), dx.data_ptr(),
                                tokens, rows.size(1), top_k, torch.cuda.current_stream().cuda_stream)
    if rc != 0:
        raise RuntimeError(f"undispatch_gen failed with CUDA error {rc}")
    return dx
