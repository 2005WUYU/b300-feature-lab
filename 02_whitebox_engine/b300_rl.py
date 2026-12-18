"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
背景：同一批采样有多组奖励，训练四卡分片中又包含重复参数。
前因：按批号衰减步长或重复统计副本会改变实际更新。
过程：独立定义组内优势、按更新编号计算的学习率和跨卡梯度裁剪。
后果：评分与两种优化器共享同一套规则，纯CPU可复核数值。
"""

import math

import torch
import torch.distributed as dist

CAPACITY = 256


def advantages(rewards: torch.Tensor, mode: str = "grpo") -> torch.Tensor:
    """背景：每题独立生成多条轨迹，奖励可能全相同。
    前因：同分组没有学习信号，非零舍入残差也可能触发更新。
    过程：原路径按总体标准差缩放，Dr.GRPO只减均值并显式清零同分组。
    后果：两条路径都按题分组，原路径保留原有运算顺序。
    """
    assert rewards.ndim == 2 and rewards.size(1) > 1, "奖励必须按问题和同组多条轨迹排布"
    assert rewards.dtype == torch.float32 and mode in ("grpo", "dr_grpo"), "优势模式或奖励精度错误"
    centered = rewards - rewards.mean(1, keepdim=True)  # [B,G | 16,8 | fp32 | 轨迹连续]
    if mode == "dr_grpo":
        return centered.masked_fill((rewards == rewards[:, :1]).all(1, keepdim=True), 0)
    deviation = centered.square().mean(1, keepdim=True).sqrt()  # [B,1 | 16,1 | fp32 | 组内广播]
    return centered / deviation.clamp_min(1e-6)


def learning_rate(update: int, total: int, peak: float, schedule: str = "constant",
                  warmup: int = 0, minimum: float = 0.0) -> float:
    """背景：采样可能因同分跳过更新，首个有效更新编号为1。
    前因：按采样批衰减会提前到达最低学习率。
    过程：前若干次线性升至峰值，随后保持或余弦降至最后一次更新的下限。
    后果：无预热时首次使用峰值，单步训练也不会除零。
    """
    assert 1 <= update <= total and 0 <= warmup <= total, "更新编号或预热长度越界"
    assert schedule in ("constant", "cosine") and 0 <= minimum <= peak, "学习率范围或调度方式错误"
    if update <= warmup:
        return peak * (update / warmup)
    if schedule == "constant" or update == 1:
        return peak
    start = max(1, warmup)
    progress = (update - start) / (total - start)
    return minimum + (peak - minimum) * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def clip_gradients(grads: list[tuple[torch.Tensor, int]], group: dist.ProcessGroup, limit: float) -> float:
    """背景：标准优化器持有FP32主梯度，融合路径另有两个归约后的复制桶。
    前因：直接相加各卡范数或重复累加副本都会过度裁剪。
    过程：按副本数分摊平方和，再在训练组求和开方，用相同标量缩放实际更新输入。
    后果：返回裁剪前全模型二范数，非有限值不能进入动量。
    """
    assert limit > 0 and group.size() == 4 and grads, "梯度裁剪需要四卡训练组和正阈值"
    squares = [torch.linalg.vector_norm(g, dtype=torch.float32).square() / count for g, count in grads]
    total = torch.stack(squares).sum()  # [1 | 1 | fp32 | 本卡去重平方和]
    dist.all_reduce(total, group=group)
    norm = total.sqrt().item()
    assert math.isfinite(norm) and norm > 0, "分片梯度非有限或全部为0，禁止更新"
    if norm > limit:
        torch._foreach_mul_([g for g, _ in grads], limit / norm)
    return norm
