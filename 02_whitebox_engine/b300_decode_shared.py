"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：35B解码每层共享专家原路径发射11个零碎算子与SplitK归约，占满侧流并争抢SM。
前因：64行乘2048列小矩阵乘在cuBLASLt中会被切K，引发中间缓冲读写与图节点膨胀。
过程：绑定decode_shared_moe.so的2核双链有序HMMA融合核，一次完成门上投影、标量门与下投影。
后果：11核压为2核且与原生路径逐位零差异，冷L2耗时由23.86us降至9.40us提速2.54倍。
"""

import ctypes as ct
import os
from pathlib import Path

import torch

from prepare_assets import LAB

LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "decode_shared_moe.so"
BATCH, WIDTH, INNER = 64, 2048, 512


def bind_shared_moe() -> ct.CDLL:
    """背景：共享专家上投影需要200KiB动态共享内存，下投影需要64KiB动态共享内存。
    前因：未在图捕获前配置动态共享内存上限会导致CUDA图发射失败。
    过程：加载decode_shared_moe.so，调用init_shared_moe并声明全部指针参数类型。
    后果：返回可直接用于图捕获与侧流重放的动态库句柄。
    """
    lib = ct.CDLL(str(LIB))
    lib.init_shared_moe.argtypes = []
    lib.init_shared_moe.restype = ct.c_int
    rc = lib.init_shared_moe()
    assert rc == 0, f"共享专家动态共享内存初始化失败{rc}"
    ptr = ct.c_void_p
    lib.launch_shared_moe.argtypes = [ptr] * 9
    lib.launch_shared_moe.restype = ct.c_int
    return lib


def shared_decode_fused(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    scalar_w: torch.Tensor,
    lib: ct.CDLL,
) -> torch.Tensor:
    """背景：单步解码输入固定为64行2048列，每张采样卡仅负责10个轮转层的共享专家。
    前因：256位对齐加载与有序HMMA要求输入与权重按32字节对齐且连续驻留当前卡。
    过程：核验全部张量形状、精度与对齐后发射两段式融合核并返回2048列共享贡献。
    后果：零SplitK与零逐元素拆核，输出与PyTorch原生共享专家完全逐位一致。
    """
    assert not torch.is_grad_enabled(), "融合共享专家仅支持无梯度单步解码"
    assert x.shape == (BATCH, WIDTH) and gate_w.shape == (INNER, WIDTH), "输入或门权重形状不符"
    assert up_w.shape == (INNER, WIDTH) and down_w.shape == (WIDTH, INNER), "上或下投影权重形状不符"
    assert scalar_w.shape == (1, WIDTH), "标量门权重形状不符"
    dev = x.get_device()
    tensors = (x, gate_w, up_w, down_w, scalar_w)
    assert all(t.get_device() == dev and t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 32 == 0
               for t in tensors), "共享专家张量须为同卡32字节对齐连续BF16"
    mid = x.new_empty((BATCH, INNER))
    gate_h = x.new_empty((BATCH,))
    out = x.new_empty((BATCH, WIDTH))
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc = lib.launch_shared_moe(
        x.data_ptr(), gate_w.data_ptr(), up_w.data_ptr(), down_w.data_ptr(),
        scalar_w.data_ptr(), mid.data_ptr(), gate_h.data_ptr(), out.data_ptr(), stream,
    )
    if rc:
        raise RuntimeError(f"解码共享专家融合核发射失败{rc}")
    return out
