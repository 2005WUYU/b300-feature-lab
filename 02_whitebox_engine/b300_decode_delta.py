"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：35B解码每层DeltaNet需先后执行门控、状态递推、状态复制与门控归一化。
前因：直接调用裸指针缺少形状、精度与对齐校验，且图内首次装入动态库会触发捕获失败。
过程：一次性绑定decode_delta动态库入口，校验全部张量布局后在当前CUDA流原位更新状态。
后果：单次发射完成门控、原位状态更新与RMSNorm输出，零状态复制且可直接接入CUDA图。
"""

import ctypes as ct
from dataclasses import dataclass
import os
from pathlib import Path

import torch

from prepare_assets import LAB

LIB = Path(os.environ.get("B300_DELTA_LIB", str(Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "decode_delta.so")))
CONV_LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "decode_conv_delta.so"
MODES = ("warp16", "warp8", "warp8_l2")
ALL_MODES = (*MODES, "conv_l2")


@dataclass
class DecodeDelta:
    """动态库句柄与线程配置在图捕获前固定，解码重放期间不再变更。"""
    lib: ct.CDLL
    mode: int
    conv: bool = False


def create(mode: str = "warp16", lib_path: Path | None = None) -> DecodeDelta:
    """背景：CUDA入口含设备指针、批大小与流句柄，conv_l2额外融合4抽头因果卷积。
    前因：未显式声明argtypes会导致64位设备地址在ctypes传参时被截断。
    过程：按模式加载decode_delta.so或decode_conv_delta.so并绑定对应参数签名。
    后果：图捕获与基准脚本共用同一入口，默认配置与V5历史路径保持不变。
    """
    assert mode in ALL_MODES, "未知DeltaNet解码核配置"
    ptr, size = ct.c_void_p, ct.c_int
    if mode == "conv_l2":
        path = CONV_LIB if lib_path is None else lib_path
        assert path.is_file(), f"缺少编译产物{path}"
        lib = ct.CDLL(str(path))
        lib.decode_conv_delta.argtypes = [ptr] * 11 + [size, ptr]
        lib.decode_conv_delta.restype = size
        return DecodeDelta(lib=lib, mode=3, conv=True)
    path = LIB if lib_path is None else lib_path
    assert path.is_file(), f"缺少编译产物{path}"
    lib = ct.CDLL(str(path))
    lib.decode_delta.argtypes = [ptr] * 9 + [size, size, ptr]
    lib.decode_delta.restype = size
    return DecodeDelta(lib=lib, mode=MODES.index(mode), conv=False)


def check_tensors(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
) -> int:
    """背景：CUDA图重放阶段Python侧校验只执行一次，错误步幅会在设备端静默越界。
    前因：256位状态访存要求32字节对齐，128位权重与64位BF16访存也有明确边界。
    过程：核对无梯度模式、当前设备、精确形状、BF16或FP32精度、连续性与指针模对齐。
    后果：所有张量均满足sm_103a向量访存契约，返回合法批大小供发射使用。
    """
    assert not torch.is_grad_enabled(), "仅支持无梯度推理"
    assert qkv.ndim == 3 and qkv.shape[1:] == (1, 2048), "qkv须为B乘1乘2048单步解码张量"
    batch = qkv.shape[0]
    assert 1 <= batch <= 65536, "批大小超出核函数支持范围"
    assert a.shape == (batch, 1, 8) and b.shape == (batch, 1, 8), "门控输入a或b形状不符"
    assert dt_bias.shape == (8,) and a_log.shape == (8,), "头级衰减参数dt_bias或A_log形状不符"
    assert z.shape == (batch, 1, 1024) and out.shape == (batch, 1, 1024), "输出门z或输出out形状不符"
    assert norm_w.shape == (128,) and state.shape == (batch, 8, 128, 128), "归一化权重或状态形状不符"
    dev = torch.cuda.current_device()
    bf16_tensors = (qkv, a, b, dt_bias, z, out)
    fp32_tensors = (a_log, norm_w, state)
    assert all(t.get_device() == dev and t.dtype == torch.bfloat16 and t.is_contiguous() for t in bf16_tensors), (
        "BF16张量须位于当前设备且内存连续"
    )
    assert all(t.get_device() == dev and t.dtype == torch.float32 and t.is_contiguous() for t in fp32_tensors), (
        "FP32张量须位于当前设备且内存连续"
    )
    assert qkv.data_ptr() % 8 == 0 and z.data_ptr() % 8 == 0 and out.data_ptr() % 8 == 0, "BF16向量地址未按8字节对齐"
    assert norm_w.data_ptr() % 16 == 0 and state.data_ptr() % 32 == 0, "权重或状态地址未满足向量对齐"
    return batch


def decode_delta(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    plan: DecodeDelta,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """背景：每层DeltaNet单步解码输出1024维BF16，并原位更新8头128乘128状态矩阵。
    前因：外部传入复用的out缓冲可避免图外分配，未传入时则需自动创建匹配输出。
    过程：校验全部张量契约后，将九个设备指针与当前CUDA流交给decode_delta入口发射。
    后果：state严格原位更新且返回门控RMSNorm后的BF16结果，异常错误码立即抛错。
    """
    dst = z.new_empty(z.shape) if out is None else out
    batch = check_tensors(qkv, a, b, dt_bias, a_log, z, norm_w, state, dst)
    stream = torch.cuda.current_stream().cuda_stream
    status = plan.lib.decode_delta(
        qkv.data_ptr(),
        a.data_ptr(),
        b.data_ptr(),
        dt_bias.data_ptr(),
        a_log.data_ptr(),
        z.data_ptr(),
        norm_w.data_ptr(),
        state.data_ptr(),
        dst.data_ptr(),
        batch,
        plan.mode,
        stream,
    )
    if status != 0:
        raise RuntimeError(f"DeltaNet原位解码核发射失败{status}")
    return dst


def decode_conv_delta(
    qkv: torch.Tensor,
    past: torch.Tensor,
    conv_w: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    plan: DecodeDelta,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """背景：35B解码每层线性注意力先做4抽头因果卷积与SiLU再更新128乘128状态。
    前因：独立发射causal_conv1d_update额外读写一次2048列中间结果并增加930次核发射。
    过程：核验历史缓存与卷积权重布局后，单次发射2CTA硬件簇融合核原位更新历史与状态。
    后果：与分离路径逐位一致且直接消除全部930次独立卷积核。
    """
    assert plan.conv, "当前DeltaNet计划未启用conv_l2融合核"
    dst = z.new_empty(z.shape) if out is None else out
    batch = check_tensors(qkv, a, b, dt_bias, a_log, z, norm_w, state, dst)
    dev = qkv.get_device()
    assert past.shape == (batch, 2048, 3) and conv_w.shape == (2048, 4), "卷积历史或权重形状不符"
    assert past.get_device() == dev and conv_w.get_device() == dev, "卷积张量须与输入同卡"
    assert past.dtype == torch.bfloat16 and conv_w.dtype == torch.bfloat16, "卷积张量须为BF16"
    assert past.is_contiguous() and conv_w.is_contiguous(), "卷积历史与权重须内存连续"
    assert past.data_ptr() % 4 == 0 and conv_w.data_ptr() % 8 == 0, "卷积地址未满足对齐要求"
    stream = torch.cuda.current_stream().cuda_stream
    status = plan.lib.decode_conv_delta(
        qkv.data_ptr(), past.data_ptr(), conv_w.data_ptr(),
        a.data_ptr(), b.data_ptr(), dt_bias.data_ptr(), a_log.data_ptr(),
        z.data_ptr(), norm_w.data_ptr(), state.data_ptr(), dst.data_ptr(),
        batch, stream,
    )
    if status != 0:
        raise RuntimeError(f"2CTA簇融合卷积递推核发射失败{status}")
    return dst
