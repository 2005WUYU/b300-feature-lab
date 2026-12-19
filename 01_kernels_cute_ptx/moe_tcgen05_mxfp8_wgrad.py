"""【建议Review阅读顺序第1/1步】旧权重梯度入口沿用通用W系列内核及编译缓存。"""

from functools import partial
from pathlib import Path
import sys

import torch

if (_ROOT := str(Path(__file__).resolve().parents[1])) not in sys.path:
    sys.path.insert(0, _ROOT)

from b300_ops.mxfp8_moe import wgrad
from b300_ops.mxfp8_moe.wgrad import (
    BLOCK_K, GRID_N, ROWS, SF_SCALE, SF_TYPE, THREADS, _VARIANTS, buffer_ptr, cute, drain_tma,
    launch_mxfp8_wgrad, make_mxf8f6f4_mma, make_panel_tma, make_pipeline, output_map,
    output_stage, reduce_tile, store_tma, wgrad_kernel,
)

if __package__:
    from .moe_mxfp8_layout import EXPERTS
else:
    from moe_mxfp8_layout import EXPERTS

# 只绑定专家数，保留变体、累加开关和输出精度在原编译键中的位置。
compile_mxfp8_wgrad = partial(wgrad.compile_mxfp8_wgrad, local_experts=EXPERTS)
compile_mxfp8_wgrad.cache_info = wgrad.compile_mxfp8_wgrad.cache_info
compile_mxfp8_wgrad.cache_clear = wgrad.compile_mxfp8_wgrad.cache_clear
compile_mxfp8_wgrad.cache_parameters = wgrad.compile_mxfp8_wgrad.cache_parameters


def mxfp8_wgrad(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, kb: torch.Tensor,
                desc_order: torch.Tensor, dw: torch.Tensor, *, variant: str, accumulate: bool,
                out_dtype: str = "bf16", local_experts: int = EXPERTS) -> None:
    """背景：旧分片按本卡64个专家存放梯度。
    前因：覆盖与累加对空专家的处理不同，部分变体还支持FP32目标。
    过程：将面板、专家顺序、变体、累加开关和输出精度原样交给通用入口。
    后果：通用内核按指定模式直接更新调用方的梯度张量。
    """
    wgrad.mxfp8_wgrad(a, b, sa, sb, kb, desc_order, dw, variant=variant, accumulate=accumulate,
                      out_dtype=out_dtype, local_experts=local_experts)
