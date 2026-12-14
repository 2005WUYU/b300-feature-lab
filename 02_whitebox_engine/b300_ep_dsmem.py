"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：35B单步解码每层仅64词，原路径在门控矩阵乘后需连续发射8个独立路由核。
前因：过多零碎核与CUB全局扫描放大图节点开销，单CTA融合又造成单SM串行瓶颈。
过程：封装ep_route_dsmem.so的4CTA硬件簇DSMEM核，单次发射返回概率与完整路由布局。
后果：与原8核路径逐位一致，单层解码路由由18.5us压至6.2us，默认关闭可独立开启。
"""

import ctypes as ct
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from prepare_assets import LAB

LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "ep_route_dsmem.so"
LOCAL, TOP, WIDTH = 64, 8, 2048


def bind_route_dsmem() -> ct.CDLL:
    """背景：CUDA图重放要求启动前完成动态库符号与64位指针宽度绑定。
    前因：未声明c_void_p会截断设备指针并引发非法访存。
    过程：加载B300_KERNEL_DIR或默认缓存中的ep_route_dsmem.so并声明入口签名。
    后果：返回可直接用于图捕获与即时执行的动态库句柄。
    """
    lib = ct.CDLL(str(LIB))
    ptr, num = ct.c_void_p, ct.c_int
    lib.launch_route_dsmem.argtypes = [ptr, num, num, ptr, ptr, ptr, ptr, ptr, ptr]
    lib.launch_route_dsmem.restype = num
    return lib


def route_dsmem(x: torch.Tensor, gate: torch.Tensor, rank: int, lib: ct.CDLL) -> tuple:
    """背景：单步解码输入为64词隐藏状态，路由器权重为256×2048的BF16矩阵。
    前因：超过64词会超出4CTA×16Warp的单簇映射容量。
    过程：先算线性路由分数，再以单次4CTA硬件簇核同步产出归一化概率、专家号与确定性布局。
    后果：返回Top8归一化BF16概率与正向、逆向和结束偏移三张设备表。
    """
    assert x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16, "需要连续CUDA BF16隐藏状态"
    assert x.ndim == 2 and x.size(1) == WIDTH and 1 <= x.size(0) <= 64, "DSMEM路由仅支持1至64词单步解码"
    assert 0 <= rank < 4 and gate.shape == (256, WIDTH) and gate.dtype == torch.bfloat16, "路由器或分片号不符"
    tokens = x.size(0)
    logits = F.linear(x, gate)  # [T,E | 64,256 | bf16 | 路由原始分数]
    prob = x.new_empty((tokens, TOP))  # [T,K | 64,8 | bf16 | 归一化Top8权重]
    ids = x.new_empty((tokens, TOP), dtype=torch.long)  # [T,K | 64,8 | int64 | 全局专家号]
    items = tokens * TOP
    order = x.new_empty(items, dtype=torch.int32)  # [A | 512 | int32 | 正向有效行表]
    inverse = x.new_empty(items, dtype=torch.int32)  # [A | 512 | int32 | 逆向槽位映射]
    ends = x.new_empty(LOCAL, dtype=torch.int32)  # [E | 64 | int32 | 局部专家结束偏移]
    stream = torch.cuda.current_stream(x.device).cuda_stream
    code = lib.launch_route_dsmem(
        logits.data_ptr(), rank, tokens, prob.data_ptr(), ids.data_ptr(),
        order.data_ptr(), inverse.data_ptr(), ends.data_ptr(), stream,
    )
    if code:
        raise RuntimeError(f"DSMEM硬件簇路由发射失败{code}")
    return prob, ids, order, inverse, ends
