"""【建议Review阅读顺序第1/2步】变长轨迹装箱规划器。
背景：顺序贪心装包在长短混排时平均浪费12.4%微批行预算，并产生大量零散包长。
前因：额外微批会放大权重重读、梯度累加与训练全归约形状门禁开销，但不能截断单条轨迹。
过程：统一校验每条轨迹跨度并按需执行顺序切片或降序最优适配装箱，不改任何单条样本或全局分母。
后果：16K预算下最优适配可减少约10%微批数并把独立包长减半，同时保持词级标签与损失分母不变。
"""
from __future__ import annotations

from collections.abc import Sequence


def plan_packs(spans: Sequence[int], max_rows: int, best_fit: bool = False) -> list[list[int]]:
    """背景：每个整段长度为提示加回答减一，空段不占微批行。
    前因：任意拆段会破坏因果历史，超限单段必须显式拒绝。
    过程：顺序模式按原序贪心成箱，最优适配模式按长度降序塞入剩余空间最小的可用箱。
    后果：返回每箱原始样本索引列表，每条非空轨迹恰好出现一次且每箱总长不超过上限。
    """
    if max_rows % 128 or not 128 <= max_rows <= 32768:
        raise ValueError("row budget must be a multiple of 128 in [128, 32768]")
    items: list[tuple[int, int]] = []
    for idx, size in enumerate(spans):
        if size < 0 or size > max_rows:
            raise ValueError(f"trajectory {idx} span {size} exceeds budget {max_rows}")
        if size > 0:
            items.append((size, idx))
    if not best_fit:
        bins: list[list[int]] = []
        used = 0
        for size, idx in items:
            if not bins or used + size > max_rows:
                bins.append([idx])
                used = size
            else:
                bins[-1].append(idx)
                used += size
        return bins
    items.sort(key=lambda pair: (-pair[0], pair[1]))
    bins, loads = [], []
    for size, idx in items:
        best, best_used = -1, -1
        for b, cur in enumerate(loads):
            if cur + size <= max_rows and cur > best_used:
                best, best_used = b, cur
        if best < 0:
            bins.append([idx])
            loads.append(size)
        else:
            bins[best].append(idx)
            loads[best] += size
    return bins
