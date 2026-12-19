"""【建议Review阅读顺序第1/1步】旧单CTA分组投影默认使用本卡64个专家。"""

from functools import partial
from pathlib import Path
import sys

import torch

if (_ROOT := str(Path(__file__).resolve().parents[1])) not in sys.path:
    sys.path.insert(0, _ROOT)

from b300_ops.mxfp8_moe import mgrouped
from b300_ops.mxfp8_moe.mgrouped import (
    BLOCK_K, GRID_N, ROWS, SF_SCALE, SF_TYPE, SWIZZLE_GROUPS, THREADS, _FORMATS, _UP,
    buffer_ptr, cute, cyclic_grid, drain_tma, expert_tile, launch_mxfp8_mgrouped, make_mxf8f6f4_mma,
    make_pipeline, mgrouped_kernel, output_map, output_stage, reduce_tile, store_bf16_tile,
    store_tma, store_up_train_mxfp8,
)

if __package__:
    from .moe_mxfp8_layout import EXPERTS
else:
    from moe_mxfp8_layout import EXPERTS

# 只绑定专家数，保留调用方省略的可选参数，避免改变通用编译缓存的键。
compile_mxfp8_mgrouped = partial(mgrouped.compile_mxfp8_mgrouped, local_experts=EXPERTS)
compile_mxfp8_mgrouped.cache_info = mgrouped.compile_mxfp8_mgrouped.cache_info
compile_mxfp8_mgrouped.cache_clear = mgrouped.compile_mxfp8_mgrouped.cache_clear
compile_mxfp8_mgrouped.cache_parameters = mgrouped.compile_mxfp8_mgrouped.cache_parameters


def mxfp8_mgrouped(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
                   kb: torch.Tensor, table: torch.Tensor, c: torch.Tensor | None, *,
                   mode: str, s_q: torch.Tensor | None = None, s_sf: torch.Tensor | None = None,
                   tile_n: int = 128, stages: int | None = None, b_fmt: str = "e4m3",
                   swizzle_g: int = 1, strict: bool = False, tma_store: bool = True,
                   local_experts: int = EXPERTS) -> None:
    """背景：旧投影调用省略本卡专家数。
    前因：该维度决定权重布局和专家前缀长度。
    过程：补齐默认专家数，按原顺序传入量化缓冲、分块和回写选项。
    后果：通用投影在当前流写回结果，新旧入口复用同一编译缓存。
    """
    mgrouped.mxfp8_mgrouped(a, b, sa, sb, kb, table, c, mode=mode, s_q=s_q, s_sf=s_sf,
                            tile_n=tile_n, stages=stages, b_fmt=b_fmt, swizzle_g=swizzle_g,
                            strict=strict, tma_store=tma_store, local_experts=local_experts)
