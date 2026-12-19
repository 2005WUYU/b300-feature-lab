"""【建议Review阅读顺序第1/2步】按显式模式执行短序列因果分组查询注意力。
背景：共享区与TMEM可分别保存概率，指数实现也有不同精度。
前因：输入投影和位置编码产生的物理步长未必相同。
过程：保留真实步长，校验TMA和可选诊断区，按模式选择原生实例。
后果：原生路径仅执行前向，标准SDPA可用于独立对照。
"""
from __future__ import annotations

import ctypes as ct
from pathlib import Path

import torch
import torch.nn.functional as F

from b300_ops.libraries import load_library

_NATIVE = {"shared": 0, "tmem": 1, "ex2": 2, "ex2_bf16x2": 3}
MODES = ("sdpa", *_NATIVE)


def _configure(lib: ct.CDLL) -> None:
    """背景：每个输入有三个非连续维度。前因：传错步长会读取相邻头的键值。
    过程：按地址、批距、头距和词距声明三个输入。后果：输出与诊断地址均保持指针宽度。
    """
    ptr, num = ct.c_void_p, ct.c_int
    lib.launch.argtypes = [ptr, num, num, num] * 3 + [ptr] + [num] * 6 + [ptr, ptr]
    lib.launch.restype = num


def bind_attention(lib_dir: Path | None = None, *, explicit: Path | None = None) -> ct.CDLL:
    """背景：标准注意力无需动态库。前因：提前绑定会限制纯张量调用。
    过程：按需解析目录或显式文件并设置签名。后果：不同模式复用同一发射入口。
    """
    return load_library("attention", "attention_v1", _configure, explicit, lib_dir)


def operand(x: torch.Tensor) -> tuple[int, int, int, int]:
    """背景：TMA映射的首地址和外围步长按16字节对齐。前因：切片可能破坏对齐或引入零步长。
    过程：检查当前设备、BF16精度、连续末维和整数范围。后果：返回按元素计的三项步长。
    """
    if not x.is_cuda or x.get_device() != torch.cuda.current_device():
        raise ValueError("输入必须在当前CUDA设备")
    if x.ndim != 4 or x.dtype != torch.bfloat16 or x.stride(-1) != 1 or x.is_neg():
        raise ValueError("需要头内连续的四维BF16张量")
    strides = x.stride()[:3]
    if x.data_ptr() % 16 or not all(0 < s < 2**31 and s % 8 == 0 for s in strides):
        raise ValueError("TMA首地址或行距未对齐或超界")
    return x.data_ptr(), *strides


def tmem_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mode: str = "tmem",
                   lib: ct.CDLL | None = None, probe: torch.Tensor | None = None) -> torch.Tensor:
    """背景：短序列同一查询块内可以完成因果Softmax与输出投影。
    前因：分组不整除、诊断区重叠或错误头维会使原生地址无效。
    过程：校验查询和键值，选用标准SDPA或共享区、TMEM、原生指数、双路指数实例。
    后果：原生输出保持词优先存储，诊断区每行含256个分子和一个分母倒数。
    """
    if mode not in MODES:
        raise ValueError(f"未知注意力模式{mode}")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("输入维度依次为批、头、词和通道")
    b, h, t, d = q.shape
    kv = k.size(1)
    if k.shape != v.shape or k.shape != (b, kv, t, d) or not 0 < kv <= h or h % kv:
        raise ValueError("查询与键值的分组或序列长度不符")
    if mode == "sdpa":
        if probe is not None:
            raise ValueError("SDPA不支持原生诊断区")
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=h != kv)
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
        raise RuntimeError("原生注意力仅支持无梯度预填充")
    if not (0 < b <= 65535 and 0 < h <= 65535 and 2 <= t <= 256 and d in (128, 256)):
        raise ValueError("原生注意力要求序列长度2至256且头维为128或256")
    padded = (t + 127) // 128 * 128
    if b * h * padded * 257 >= 2**31:
        raise ValueError("输出索引溢出")
    inputs = [operand(x) for x in (q, k, v)]
    if probe is not None:
        if mode == "shared" or probe.shape != (b, h, padded, 257):
            raise ValueError("诊断区模式或形状错误")
        if probe.device != q.device or probe.dtype != torch.float32 or not probe.is_contiguous():
            raise ValueError("诊断区需要同设备连续FP32")
        if probe.is_neg() or probe.requires_grad:
            raise ValueError("诊断区必须可直接写入")
        if any(probe.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for x in (q, k, v)):
            raise ValueError("诊断区不能与输入重叠")
    library = lib if lib is not None else bind_attention()
    out = q.new_empty((b, t, h, d))
    stream = torch.cuda.current_stream().cuda_stream
    status = library.launch(*inputs[0], *inputs[1], *inputs[2], out.data_ptr(), b, h, kv, t, d,
                            _NATIVE[mode], stream, probe.data_ptr() if probe is not None else None)
    if status:
        raise RuntimeError(f"注意力发射失败{status}")
    return out.transpose(1, 2)  # [B,N,T,D | 2,4,141,256 | bf16 | 词优先且头内连续]
