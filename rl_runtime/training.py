"""【建议Review阅读顺序第3/4步】冻结策略、累计训练指标并协调优化器更新。
背景：副本的微批数可不同，策略头也可由自动微分或显式梯度实现。
前因：仅凭本地梯度判断更新会使空副本漏掉归约。
过程：按统一分母反传，合并未归一化的统计量，再决定是否提交。
后果：学习率与权重刷新只随已提交的更新推进。
"""
from __future__ import annotations

import math

import torch
import torch.distributed as dist

from b300_ops.grpo_head import LOWER, UPPER, ppo_terms, validate_policy
from . import OptimizerAdapter, PackedBatch, Policy, TrainBackend, TrainPlan, ppo_active

T = torch.Tensor
LOG_LOWER, LOG_UPPER = math.log(LOWER), math.log(UPPER)


def advantages(rewards: T, mode: str = "grpo") -> T:
    """背景：每行是一题的所有回答奖励。前因：同分组的舍入残差可能产生伪信号。
    过程：按行减均值，标准模式再除以总体标准差，去标准化模式显式清零同分组。
    后果：任意组宽沿用相同的组内统计。"""
    assert rewards.ndim == 2 and rewards.size(1) > 1, "每题至少需要两条回答"
    assert rewards.dtype == torch.float32 and mode in ("grpo", "dr_grpo"), "优势模式或奖励精度错误"
    centered = rewards - rewards.mean(1, keepdim=True)
    if mode == "dr_grpo":
        return centered.masked_fill((rewards == rewards[:, :1]).all(1, keepdim=True), 0)
    return centered / centered.square().mean(1, keepdim=True).sqrt().clamp_min(1e-6)


def learning_rate(step: int, total: int, peak: float, schedule: str = "constant",
                  warmup: int = 0, min_lr: float = 0.0) -> float:
    """背景：第一次提交的步号为1。前因：跳步时按采样轮次衰减会提前到达下限。
    过程：先线性预热，随后保持峰值或按余弦衰减。
    后果：单步训练和全程预热均无需除以零。"""
    assert 1 <= step <= total and 0 <= warmup <= total, "更新编号或预热长度越界"
    assert schedule in ("constant", "cosine") and 0 <= min_lr <= peak, "学习率范围或调度方式错误"
    if step <= warmup:
        return peak * (step / warmup)
    if schedule == "constant" or step == 1:
        return peak
    start = max(1, warmup)
    progress = (step - start) / (total - start)
    return min_lr + (peak - min_lr) * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def global_clip(grads: list[tuple[T, int]], world_group: dist.ProcessGroup | None, limit: float,
                clip_mode: str = "foreach_fp32") -> float:
    """背景：同一逻辑梯度可能被多个副本持有。前因：重复计数和求和顺序都会改变缩放系数。
    过程：按重数分摊平方和，选择分精度批量范数或原序双精度范数，再做一次全局归约。
    后果：返回缩放前的二范数，零阈值关闭缩放，异常梯度无法进入动量。"""
    assert grads and math.isfinite(limit) and limit >= 0, "梯度列表或裁剪阈值错误"
    assert all(count > 0 for _, count in grads), "每个梯度的重数必须为正"
    if clip_mode == "per_tensor_fp64":
        squares = [torch.linalg.vector_norm(g, dtype=torch.float64).square() / count for g, count in grads]
        total = torch.stack(squares).sum()
    elif clip_mode == "foreach_fp32":
        by_dtype: dict[torch.dtype, tuple[list[T], list[int]]] = {}
        for g, count in grads:
            tensors, counts = by_dtype.setdefault(g.dtype, ([], []))
            tensors.append(g.float() if g.dtype == torch.float64 else g)
            counts.append(count)
        device = grads[0][0].device
        total = torch.zeros((), device=device, dtype=torch.float64)
        for tensors, counts in by_dtype.values():
            norms = torch._foreach_norm(tensors, 2.0, dtype=torch.float32)
            denom = torch.tensor(counts, device=device, dtype=torch.float64)
            total = total + (torch.stack(norms).double().square() / denom).sum()
    else:
        raise ValueError(f"unknown gradient clip mode {clip_mode}")
    if world_group is not None and world_group.size() > 1:
        dist.all_reduce(total, group=world_group)
    norm = math.sqrt(total.item())
    assert math.isfinite(norm) and norm > 0, "梯度非有限或全部为零，禁止更新"
    if 0 < limit < norm:
        torch._foreach_mul_([g for g, _ in grads], limit / norm)
    return norm


@torch.no_grad()
def clip_gradients(grads: list[tuple[T, int]], group: dist.ProcessGroup | None, limit: float) -> float:
    """背景：普通优化器使用单精度主梯度。前因：改变累加精度会改变原有裁剪结果。
    过程：按重数校正单精度平方和，跨组求和后开方。
    后果：返回原范数并原位缩放输入张量。"""
    assert grads and limit > 0 and all(n > 0 for _, n in grads), "需要梯度、正重数和正阈值"
    squares = [torch.linalg.vector_norm(g, dtype=torch.float32).square() / count for g, count in grads]
    total = torch.stack(squares).sum()
    if group is not None and group.size() > 1:
        dist.all_reduce(total, group=group)
    norm = total.sqrt().item()
    assert math.isfinite(norm) and norm > 0, "分片梯度非有限或全部为零，禁止更新"
    if norm > limit:
        torch._foreach_mul_([g for g, _ in grads], limit / norm)
    return norm


@torch.no_grad()
def add_metrics(metrics: T, pi: T, rollout: T, advantage: T, tis: bool, policy: Policy, frozen: T | None) -> None:
    """背景：当前策略、冻结策略和采样分布的偏差不同。前因：单侧裁剪也会改变有效梯度数。
    过程：按优势符号严格比较概率比边界，分别累加目标、漂移、越界和有效词数。
    后果：等于边界的词保留信号，冻结无裁剪时使用原概率比。"""
    if not len(pi):
        return
    delta = pi - rollout
    drift = delta.abs() if frozen is None else (pi - frozen).abs()
    if ppo_active(policy.low, policy.high, frozen):
        ratio, corrected, clipped = ppo_terms(pi, rollout, advantage, tis, frozen, policy.low, policy.high)
        effective = torch.where(clipped, ratio.clamp(1 - policy.low, 1 + policy.high), ratio)
        metrics[0] -= (effective.masked_fill(advantage == 0, 0.) * corrected).sum()
        metrics[6] += clipped.sum()
        metrics[7] += (~clipped & (advantage != 0) & (ratio != 0)).sum()
    else:
        scale = delta.clamp(LOG_LOWER, LOG_UPPER).exp() if tis else 1.0
        metrics[0] -= (pi * advantage * scale).sum()
    metrics[1] += drift.sum()
    metrics[2] += ((delta < LOG_LOWER) | (delta > LOG_UPPER)).sum()
    metrics[3] += len(pi)
    metrics[4] = torch.maximum(metrics[4], drift.amax())
    if frozen is not None:
        metrics[8] += (frozen - rollout).abs().sum()


@torch.no_grad()
def freeze_logpi(plan: TrainPlan, train_backend: TrainBackend, policy: Policy) -> list[T]:
    """背景：多次更新共用一次采样。前因：后端临时区可被后续前向覆盖。
    过程：按反传计划保存每包独立的旧策略概率。后果：更新后仍按同一词序比较。"""
    validate_policy(policy.temperature, policy.low, policy.high)
    return [train_backend.freeze(batch, policy).detach().clone() for batch in plan.batches]


def accumulate(plan: TrainPlan, train_backend: TrainBackend, tis: bool, policy: Policy,
               old_logpi: list[T] | None, device: torch.device) -> tuple[T | None, T]:
    """背景：部分策略头在主干外计算显式梯度。前因：逐包更新或按局部词数归一都会改变目标。
    过程：以全局分母调用每包反传，按原序相加显式梯度，并累计九项双精度统计。
    后果：自动微分头与本地空批均可返回空梯度标记。"""
    validate_policy(policy.temperature, policy.low, policy.high)
    metrics = torch.zeros(9, device=device, dtype=torch.float64)
    metrics[5] = len(plan.batches)
    dw = None
    if old_logpi is not None and len(old_logpi) != len(plan.batches):
        raise ValueError("expected one frozen policy vector per microbatch")
    for i, batch in enumerate(plan.batches):
        frozen = None if old_logpi is None else old_logpi[i]
        pi, grad = train_backend.backward(batch, plan.denominator, tis, policy, frozen)
        if isinstance(batch, PackedBatch):
            rollout, advantage = batch.response_old_logp, batch.response_adv
        else:
            rollout, advantage = batch.old, batch.advantage
        if grad is not None:
            dw = grad.detach() if dw is None else dw.add_(grad.detach())
        add_metrics(metrics, pi, rollout, advantage, tis, policy, frozen)
        del grad
    return dw, metrics


def train_colocated(plan: TrainPlan, train_backend: TrainBackend, optimizer: OptimizerAdapter,
                    dp_group: dist.ProcessGroup | None, tis: bool, lr: float, grad_clip: float,
                    policy: Policy = Policy(), old_logpi: list[T] | None = None) -> dict:
    """背景：局部空批次也须参加全局更新。前因：只按本地信号跳步会让副本失去同步。
    过程：收集各副本统计，全部截断时丢弃梯度，否则更新并刷新训练影子。
    后果：跳步保留原步号，损失始终使用剪枝前分母。"""
    size = 1 if dp_group is None else dp_group.size()
    assert len(plan.counts) == len(plan.loads) == size, "计划与数据副本数量不符"
    stats = dict(denominator=plan.denominator, sequences=plan.counts, input_tokens=plan.loads, updated=False,
                 learning_rate=None, optimizer_step=optimizer.step(), global_l2=0.)
    ppo = ppo_active(policy.low, policy.high, None) or old_logpi is not None
    if ppo:
        stats.update(clip_frac=0., behavior_drift_mean=0.)
    if not sum(plan.counts):
        return dict(stats, microbatches=(0,) * size, loss=0., active=0, drift_max=0., drift_mean=0., outside=0)
    device = next((p.device for _, p in optimizer.parameters()), torch.device("cpu"))
    dw, metrics = accumulate(plan, train_backend, tis, policy, old_logpi, device)
    gathered = metrics[None, :]
    if size > 1:
        gathered = metrics.new_empty((size, len(metrics)))
        dist.all_gather_single(gathered, metrics[None, :], group=dp_group)
    loss, drift, outside, active, _, _, clipped, signal, behavior = gathered.sum(0).tolist()
    assert all(map(math.isfinite, (loss, drift, behavior))) and 0 < active <= plan.denominator, "有效词或策略概率错误"
    stats.update(microbatches=gathered[:, 5].long().tolist(), loss=loss / plan.denominator, active=int(active),
                 outside=int(outside), drift_max=gathered[:, 4].amax().item(), drift_mean=drift / active)
    if ppo:
        stats.update(clip_frac=clipped / active, behavior_drift_mean=(behavior if old_logpi is not None else drift) / active)
        if not signal:
            train_backend.zero_grad()
            optimizer.zero_grad()
            return stats
    norm = optimizer.apply(dw, lr, grad_clip)
    train_backend.refresh()
    return dict(stats, updated=True, optimizer_step=optimizer.step(), global_l2=norm, learning_rate=lr)


def minibatch_summary(rows: list[dict]) -> dict:
    """背景：小批间分母与有效词数不同。前因：直接平均会过度放大小批的贡献。
    过程：损失按分母加权，漂移和裁剪比例按有效词加权，逐副本累计工作量。
    后果：保留最后一次成功更新的步号、学习率与范数。"""
    if not rows:
        raise ValueError("cannot summarize an empty list of minibatches")
    updates = [r for r in rows if r["updated"]]
    denominator = sum(r["denominator"] for r in rows)
    active = sum(r["active"] for r in rows)
    stats = dict(updates[-1] if updates else rows[-1])
    stats.update(minibatches=rows, num_updates=len(updates), denominator=denominator, active=active,
                 loss=sum(r["loss"] * r["denominator"] for r in rows) / max(denominator, 1),
                 drift_max=max(r["drift_max"] for r in rows), outside=sum(r["outside"] for r in rows))
    for key in ("sequences", "input_tokens", "microbatches"):
        stats[key] = [sum(r[key][i] for r in rows) for i in range(len(rows[0]["sequences"]))]
    for key in ("drift_mean", "behavior_drift_mean", "clip_frac"):
        if key in stats:
            stats[key] = sum(r[key] * r["active"] for r in rows) / max(active, 1)
    return stats
