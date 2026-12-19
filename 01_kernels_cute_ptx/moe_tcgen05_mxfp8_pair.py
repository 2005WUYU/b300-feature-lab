"""【建议Review阅读顺序第1/1步】旧双CTA投影与通用入口共用编译、指针和执行器缓存。"""

from functools import partial
from pathlib import Path
import sys

import torch

if (_ROOT := str(Path(__file__).resolve().parents[1])) not in sys.path:
    sys.path.insert(0, _ROOT)

from b300_ops.mxfp8_moe import pair
from b300_ops.mxfp8_moe.pair import (
    BLOCK_K, GRID_N, ROWS, SF_SCALE, SF_TYPE, THREADS, _FORMATS, _executor, _launch_args,
    cute, make_mxf8f6f4_mma, make_pipeline, pair_kernel, reduce_tile,
)

if __package__:
    from .moe_mxfp8_layout import EXPERTS
else:
    from moe_mxfp8_layout import EXPERTS

# 直接绑定通用编译器，保留缓存查询和清理接口。
compile_mxfp8_mgrouped_pair = partial(pair.compile_mxfp8_mgrouped_pair, local_experts=EXPERTS)
compile_mxfp8_mgrouped_pair.cache_info = pair.compile_mxfp8_mgrouped_pair.cache_info
compile_mxfp8_mgrouped_pair.cache_clear = pair.compile_mxfp8_mgrouped_pair.cache_clear
compile_mxfp8_mgrouped_pair.cache_parameters = pair.compile_mxfp8_mgrouped_pair.cache_parameters


def mxfp8_mgrouped_pair(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
                        kb: torch.Tensor, table: torch.Tensor, c: torch.Tensor, *,
                        stages: int = 8, swizzle_g: int = 4, b_fmt: str = "e4m3",
                        local_experts: int = EXPERTS) -> None:
    """背景：旧双CTA投影按本卡64个专家解释权重。
    前因：指针参数和执行器必须匹配编译时的专家维度。
    过程：将该维度与流水级数、分组高度和权重格式交给通用投影。
    后果：相同设备、流和地址可直接复用原有启动参数。
    """
    pair.mxfp8_mgrouped_pair(a, b, sa, sb, kb, table, c, stages=stages, swizzle_g=swizzle_g,
                             b_fmt=b_fmt, local_experts=local_experts)
