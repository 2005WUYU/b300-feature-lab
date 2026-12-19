"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：变长训练主循环需要在原精度BF16和自研sm_103a MXFP8两种专家路径间无损切换。
前因：直接在b300_packed.py内展开分支会超出文件行数上限并耦合两套实现。
过程：按mesh.mxfp8是否开启显式路由至原BF16紧缩路径或MXFP8融合路径，共享分支复用侧流重叠。
后果：BF16默认路径保持零改动逐位一致，MXFP8路径无缝接入40层与8卡全归约。
"""
from __future__ import annotations

import ctypes as ct
from typing import TYPE_CHECKING

import torch

from b300_compact_routed import CompactRouted, compact_routed
from b300_ep import count_layout, select, shared
from b300_ep_grad import fast_routed
from b300_mxfp8_autograd import Mxfp8RoutedFn, mxfp8_routed_freeze

if TYPE_CHECKING:
    from b300_ep import Shard
    from b300_mxfp8_weights import Mxfp8TrainContext
    from b300_train_ar import TrainAllReducePool


def routed_train_layer(x: torch.Tensor, shard: Shard, grad: ct.CDLL, side: torch.cuda.Stream | None,
                       out_ar: TrainAllReducePool | None, stats: list[CompactRouted] | None,
                       mxfp8: Mxfp8TrainContext | None) -> torch.Tensor:
    """背景：每层路由专家与轮转共享专家共同产生待归约的隐藏增量。
    前因：共享分支在侧流计算可隐藏到路由和专家矩阵乘之后。
    过程：未启用MXFP8时沿用原有compact_routed/fast_routed；启用后复用相同侧流重叠与路由结果。
    后果：训练与冻结旧策略均支持MXFP8和direct对称页直写全归约。
    """
    if mxfp8 is None:
        if torch.is_grad_enabled():
            return compact_routed(x, shard, grad, side, out_ar, stats)
        return fast_routed(x, shard, grad, side, out_ar)

    main = torch.cuda.current_stream()
    overlap = side is not None and shard.rank == shard.layer % 4
    if overlap:
        side.wait_stream(main)
        with torch.cuda.stream(side):
            extra = shared(x, shard)
    ids, prob = select(x, shard.weights["gate.weight"], shard.lib)
    layout = count_layout(ids, shard.rank, shard.lib)
    if overlap:
        main.wait_stream(side)
        extra.record_stream(main)
    else:
        extra = shared(x, shard)
    lay = mxfp8.layers[shard.layer]
    if torch.is_grad_enabled():
        return Mxfp8RoutedFn.apply(x, prob, extra, layout, shard, grad, out_ar, mxfp8, lay)
    return mxfp8_routed_freeze(x, prob, extra, layout, grad, out_ar, mxfp8, lay)
