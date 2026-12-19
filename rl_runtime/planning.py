"""【建议Review阅读顺序第2/4步】从完整回答组规划各数据副本的工作量。
背景：同一轮评分结果在每个副本均有一份。
前因：重复计数或删行后再归一化都会改变梯度。
过程：先按题切批，交错统计全局词数，再按完整轨迹代价均衡分配。
后果：空副本也能知道全局分母和其他副本的工作量。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import TypeVar

import torch
import torch.distributed as dist

from . import Responses, TrainPlan
from .packing import pack_sequences

Item = TypeVar("Item")
T = torch.Tensor


def split_minibatches(waves: list[Responses], count: int, group_size: int = 8) -> list[list[Responses]]:
    """背景：同题回答共用组内优势。前因：任意切行会让同一题跨越更新边界。
    过程：按全局题号等分，再将区间与每波取交集。
    后果：保留原始波序和提示长度，尾批不产生空组。"""
    if count < 1 or group_size < 1 or any(len(w.prompt) % group_size for w in waves):
        raise ValueError("minibatches require complete response groups")
    groups = sum(len(w.prompt) for w in waves) // group_size
    if not groups:
        raise ValueError("expected at least one response group")
    count = min(count, groups)
    if count == 1:
        return [waves]
    result: list[list[Responses]] = [[] for _ in range(count)]
    offset = 0
    for w in waves:
        end = offset + len(w.prompt)
        for i, batch in enumerate(result):
            first = max(i * groups // count * group_size, offset)
            last = min((i + 1) * groups // count * group_size, end)
            if first < last:
                s = slice(first - offset, last - offset)
                widths = None if w.prompt_lengths is None else w.prompt_lengths[s]
                batch.append(Responses(w.prompt[s], w.words[s], w.logp[s], w.lengths[s], w.advantage[s], widths))
        offset = end
    return result


def prune_zero_advantage(prompt: T, words: T, logp: T, lengths: T, advantage: T,
                         prompt_lengths: T | None = None) -> tuple[Responses, int]:
    """背景：零优势行不贡献梯度。前因：丢弃它的长度会放大剩余梯度。
    过程：先统计有效词总数，再用同一行索引筛选六个字段。
    后果：即使整波为空也保留剪枝前分母。"""
    assert lengths.shape == advantage.shape == (len(prompt),) and len(words) == len(prompt), "回答行数错误"
    assert words.shape == logp.shape and words.ndim == prompt.ndim == 2, "回答或提示形状错误"
    assert prompt_lengths is None or prompt_lengths.shape == lengths.shape, "逐行提示长度缺失"
    total = int(lengths.sum().item())
    keep = torch.nonzero(advantage != 0, as_tuple=True)[0]
    widths = None if prompt_lengths is None else prompt_lengths[keep]
    return Responses(prompt[keep], words[keep], logp[keep], lengths[keep], advantage[keep], widths), total


def balance_dp_sequences(items: Sequence[Item], dp_size: int = 2,
                         cost_fn: Callable[[Item], float] = lambda length: length) -> tuple[list[Item], ...]:
    """背景：长短轨迹交错且不能切断。前因：并列代价若无稳定规则会改变副本归属。
    过程：按代价稳定降序，每次取累计负载最小且编号最小的副本。
    后果：双副本平局归零号，更多副本也只分配每条轨迹一次。"""
    if dp_size < 1:
        raise ValueError("dp_size must be positive")
    lanes: tuple[list[Item], ...] = tuple([] for _ in range(dp_size))
    costs = [0] * dp_size
    ordered = [(cost_fn(item), item) for item in items]
    for cost, item in sorted(ordered, key=lambda pair: pair[0], reverse=True):
        assert math.isfinite(cost) and cost >= 0, "序列代价必须有限且非负"
        lane = min(range(dp_size), key=costs.__getitem__)
        lanes[lane].append(item)
        costs[lane] += cost
    return lanes


def plan_microbatches(lengths: Sequence[int], max_tokens: int = 16384,
                      route_limit: int = 32768) -> list[list[int]]:
    """背景：矩形微批包含右侧补齐行。前因：仅累加有效长度会低估物理开销。
    过程：按输入长度降序分组，以最长行乘行数检验预算。
    后果：返回原行号，超限的单行不会被截断。"""
    if not 0 < max_tokens <= route_limit or any(not 0 < length <= max_tokens for length in lengths):
        raise ValueError("each input must fit the token budget and route limit")
    batches: list[list[int]] = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if not batches or (len(batches[-1]) + 1) * lengths[batches[-1][0]] > max_tokens:
            batches.append([])
        batches[-1].append(i)
    return batches


def plan_training(waves: list[Responses], dp_group: dist.ProcessGroup | None, prune: bool, max_tokens: int,
                  packed: bool = False, best_fit: bool = False, pack_alignment: int = 128,
                  route_limit: int = 32768) -> TrainPlan:
    """背景：各副本都持有完整的回答波。前因：直接归约所有长度会重复计算分母。
    过程：先按组内编号交错取行求和，再检查全局信号并按需剪枝。
    后果：全局无信号时共同跳步，仅本地为空时仍参与后续归约。"""
    if not waves:
        raise ValueError("expected at least one response wave")
    rank, size = (0, 1) if dp_group is None else (dp_group.rank(), dp_group.size())
    total = torch.stack([w.lengths[rank::size].sum() for w in waves]).sum()
    if size > 1:
        dist.all_reduce(total, group=dp_group)
    denominator = int(total.item())
    valid = []
    for w in waves:
        assert w.lengths.shape == w.advantage.shape == (len(w.prompt),), "逐行长度或优势形状错误"
        valid.append(((w.lengths > 0) & (w.lengths <= w.words.size(1)) & torch.isfinite(w.advantage)).all())
    assert torch.stack(valid).all().item(), "有效回答长度或优势异常"
    if not torch.stack([w.advantage.any() for w in waves]).any().item():
        return TrainPlan(denominator, (0,) * size, (0,) * size, [])
    if prune:
        kept = [prune_zero_advantage(w.prompt, w.words, w.logp, w.lengths, w.advantage, w.prompt_lengths)
                for w in waves]
        assert sum(n for _, n in kept) == denominator, "剪枝前有效词数与全局分母不一致"
        waves = [batch for batch, _ in kept]
    return pack_sequences(waves, rank, size, denominator, max_tokens, packed, best_fit, pack_alignment, route_limit)
