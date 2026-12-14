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
MODES = ("warp16", "warp8", "warp8_l2")


@dataclass
class DecodeDelta:
    """动态库句柄与线程配置在图捕获前固定，解码重放期间不再变更。"""
    lib: ct.CDLL
    mode: int


def create(mode: str = "warp16", lib_path: Path | None = None) -> DecodeDelta:
    """背景：CUDA入口含9个设备指针、2个整型参数与1个流句柄。
    前因：未显式声明argtypes会导致64位设备地址在ctypes传参时被截断。
    过程：加载指定或默认位置的decode_delta.so，绑定参数类型并返回计划对象。
    后果：图捕获与基准脚本共用同一入口，切换warp16与warp8无需重编译。
    """
    assert mode in MODES, "未知DeltaNet解码核配置"
    path = LIB if lib_path is None else lib_path
    assert path.is_file(), f"缺少编译产物{path}"
    lib = ct.CDLL(str(path))
    ptr, size = ct.c_void_p, ct.c_int
    lib.decode_delta.argtypes = [ptr] * 9 + [size, size, ptr]
    lib.decode_delta.restype = ct.c_int
    return DecodeDelta(lib=lib, mode=MODES.index(mode))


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
