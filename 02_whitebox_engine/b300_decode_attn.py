"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：35B单步解码的FullAttention每卡为4个Q头和1个KV头，需要原位写缓存并乘输出门。
前因：直接传入非连续视图或图内临时分配分片缓冲会读错通道或破坏CUDA图捕获。
过程：一次性绑定CUDA入口并按需预分配分片工作区，校验形状、精度与32字节对齐后在当前流发射。
后果：仅用于无梯度单步解码前向，返回融合门控后的连续输出以直连o_proj。
"""

import builtins
from collections.abc import Callable
import ctypes as ct
from dataclasses import dataclass
import os
from pathlib import Path

import torch

from prepare_assets import LAB

HEAD_DIM = 256
SPLITS_MAP = {"off": 0, "single": 1, "split2": 2, "split4": 4, "split8": 8}
MODES = tuple(SPLITS_MAP)


@dataclass
class DecodeAttn:
    """解码注意力执行计划，保存动态库句柄、分片数与可复用的FP32分片工作区。"""
    lib: ct.CDLL
    splits: int
    partial_o: torch.Tensor | None = None
    partial_m: torch.Tensor | None = None
    partial_l: torch.Tensor | None = None
    varpos: Callable[..., int] | None = None


LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "decode_attn.so"


def allocate_workspace(batch: int, splits: int, num_heads: int, device: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """背景：分片KV路径在两阶段之间需要FP32临时累加区。
    前因：若在CUDA图捕获期间按步分配工作区，重放时地址失效或捕获报错。
    过程：按最大批大小、分片数与头数一次性在当前GPU分配partial_o、partial_m和partial_l。
    后果：所有图重放复用固定设备指针，且尺寸小于数MB以驻留L2缓存。
    """
    dev = torch.device("cuda", device)
    partial_o = torch.empty((batch, splits, num_heads, HEAD_DIM), dtype=torch.float32, device=dev)
    partial_m = torch.empty((batch, splits, num_heads), dtype=torch.float32, device=dev)
    partial_l = torch.empty((batch, splits, num_heads), dtype=torch.float32, device=dev)
    return partial_o, partial_m, partial_l


def create(mode: str = "off", max_batch: int = 256, num_heads: int = 4,
           lib_path: str | Path | None = None) -> DecodeAttn | None:
    """背景：CUDA入口同时接收11个设备指针、4个整型尺寸与1个CUDA流句柄。
    前因：ctypes默认参数宽度会截断64位设备指针并引发非法访存。
    过程：显式声明入口签名，按模式解析分片数并在分片模式下预分配工作区。
    后果：关闭模式不加载动态库，其余模式可直接进入CUDA图捕获与重放。
    """
    assert mode in SPLITS_MAP, "未知解码注意力模式"
    splits = SPLITS_MAP[mode]
    if splits == 0:
        return None
    assert 1 <= max_batch <= 4096 and 1 <= num_heads <= 64, "工作区批大小或头数超界"
    lib = ct.CDLL(str(LIB if lib_path is None else lib_path))
    ptr, num = ct.c_void_p, ct.c_int
    lib.decode_attn_launch.argtypes = [ptr] * 11 + [num] * 4 + [ptr]
    lib.decode_attn_launch.restype = num
    # 旧库仅导出共享位置入口，按固定符号名只读查询，逐行调用时才要求重编译。
    varpos = builtins.getattr(lib, "decode_attn_launch_varpos", None)
    if varpos is not None:
        varpos.argtypes = lib.decode_attn_launch.argtypes
        varpos.restype = num
    if splits == 1:
        return DecodeAttn(lib, splits, varpos=varpos)
    po, pm, pl = allocate_workspace(max_batch, splits, num_heads, torch.cuda.current_device())
    return DecodeAttn(lib, splits, po, pm, pl, varpos)


def check_bf16(tensors: tuple[torch.Tensor, ...], device: int) -> list[int]:
    """背景：单步解码内核以256位指令读取KV并以128位指令读写Q、门控与输出。
    前因：非连续切片、跨卡张量或未按32字节对齐的首地址会触发硬件对齐异常。
    过程：逐项校验无梯度模式、同卡BF16类型、连续内存与32字节对齐并提取裸指针。
    后果：仅在主机侧返回整数地址列表，不触发任何设备同步或元素回读。
    """
    assert not torch.is_grad_enabled(), "融合解码注意力仅支持无梯度推理"
    assert all(x.is_cuda and x.get_device() == device and x.dtype == torch.bfloat16 for x in tensors), "需要当前设备的BF16张量"
    assert all(x.is_contiguous() and x.data_ptr() % 32 == 0 for x in tensors), "张量须连续且按32字节对齐"
    return [x.data_ptr() for x in tensors]


def decode_attn(q: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor,
                projected: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                position: torch.Tensor, plan: DecodeAttn,
                out: torch.Tensor | None = None) -> torch.Tensor:
    """背景：单步解码需将新KV写入缓存的position槽位，对0至position做GQA并乘输出门。
    前因：拆分为缓存拷贝、带掩码SDPA与门控乘法会引入数十次内核启动与FP32显存往返。
    过程：验证输入维度与缓存布局，按单CTA或分片KV计划发射融合核并原地更新缓存。
    后果：直接返回[B,1,H*256]连续BF16结果，可在不重排的前提下输入o_proj。
    """
    batch, num_heads, tokens, dim = q.shape
    capacity = k_cache.size(2)
    assert tokens == 1 and dim == HEAD_DIM and 1 <= num_heads <= 64, "查询张量须为单步256维头布局"
    assert k_new.shape == v_new.shape == (batch, 1, 1, HEAD_DIM), "新增KV形状须为单步单KV头"
    assert projected.shape == (batch, 1, num_heads * HEAD_DIM * 2), "投影张量须按每头512维交错排列"
    assert k_cache.shape == v_cache.shape == (batch, 1, capacity, HEAD_DIM), "KV缓存形状与容量不符"
    device = torch.cuda.current_device()
    assert position.shape in ((1,), (batch,)), "位置须为全批共享的1个元素或每行1个元素"
    assert position.is_cuda and position.get_device() == device and position.dtype == torch.int64, "位置须为同卡INT64张量"
    assert position.is_contiguous() and position.data_ptr() % 8 == 0, "位置须连续且按8字节对齐"
    launch = plan.lib.decode_attn_launch if position.numel() == 1 else plan.varpos
    if launch is None:
        raise RuntimeError("逐行解码需要decode_attn_launch_varpos，请重新编译decode_attn.so")
    if out is None:
        out = q.new_empty((batch, 1, num_heads * HEAD_DIM))
    else:
        assert out.shape == (batch, 1, num_heads * HEAD_DIM), "预分配输出张量形状不符"
    ptrs = check_bf16((q, k_new, v_new, projected, k_cache, v_cache, out), device)
    po_ptr = pm_ptr = pl_ptr = 0
    if plan.splits > 1:
        need = (plan.partial_o is None or plan.partial_o.size(0) < batch
                or plan.partial_o.size(2) < num_heads or plan.partial_o.get_device() != device)
        if need:
            assert not torch.cuda.is_current_stream_capturing(), "图捕获期间禁止动态扩容分片工作区"
            plan.partial_o, plan.partial_m, plan.partial_l = allocate_workspace(batch, plan.splits, num_heads, device)
        assert plan.partial_o is not None and plan.partial_m is not None and plan.partial_l is not None, "分片工作区未初始化"
        po_ptr, pm_ptr, pl_ptr = plan.partial_o.data_ptr(), plan.partial_m.data_ptr(), plan.partial_l.data_ptr()
    stream = torch.cuda.current_stream().cuda_stream
    status = launch(
        ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5], position.data_ptr(), ptrs[6],
        po_ptr, pm_ptr, pl_ptr, batch, num_heads, capacity, plan.splits, stream,
    )
    if status:
        raise RuntimeError(f"融合解码注意力启动失败{status}")
    return out
