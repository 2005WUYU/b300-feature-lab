"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：一次策略更新可以包含多个等长提示桶，每桶都已按原题完成G8判分。
前因：分桶或剪枝后重新计算分母会改变梯度，跨桶左填充会改变递推状态。
过程：保留原批分母，按实际输入长度均衡后只补右尾，按每行提示末位抽取监督位置。
后果：两个副本可独立完成不同数量的微批，只有更新与指标在副本间通信。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ablation import v0, v9
from b300_colocate import ColocateAdam, Responses, balance_dp2_sequences, plan_microbatches, prune_zero_advantage
from b300_grpo_head import LOWER, UPPER, ppo_terms, selected_logpi
from b300_optim import HEAD
from b300_packed import PackedBatch, pack_batches, packed_backward, packed_logpi
from b300_tp import Weights

if TYPE_CHECKING:
    from b300_mesh import Mesh


@dataclass(frozen=True)
class Microbatch:
    """词号输入为右填充矩形，其他字段只含有效回答词，位置指向前一词。"""
    inputs: torch.Tensor
    row: torch.Tensor
    position: torch.Tensor
    labels: torch.Tensor
    old: torch.Tensor
    advantage: torch.Tensor


@dataclass(frozen=True)
class TrainPlan:
    """批号与负载在八卡一致，只有本地微批依赖数据副本编号。"""
    denominator: int
    counts: tuple[int, int]
    loads: tuple[int, int]
    batches: list[Microbatch | PackedBatch]


@dataclass(frozen=True)
class Policy:
    """冻结和反传共用相同的温度、两侧裁剪宽度与注意力实现。"""
    temperature: float = 1.0
    low: float = 0.0
    high: float = 0.0
    backend: str = "auto"


def pack_sequences(waves: list[Responses], dp_rank: int, denominator: int, max_tokens: int,
                   packed: bool = False, best_fit: bool = False) -> TrainPlan:
    """背景：长逻辑批里相邻提示的长度可能不同。前因：固定取最后几列会错配短提示的标签。
    过程：用每行的提示长度减一定位首个预测，再按提示加有效回答减一的长度分配和装批。
    后果：前向只用微批所需宽度，所有有效目标都有且只有一个对应隐藏状态。
    """
    width = max(b.prompt.size(1) for b in waves)
    widths = [b.prompt_lengths if b.prompt_lengths is not None else torch.full_like(b.lengths, b.prompt.size(1))
              for b in waves]
    starts = torch.cat(widths).long() - 1  # [B | 1368 | int64 | 首预测列]
    lengths = torch.cat([b.lengths for b in waves])  # [B | 512 | int64 | 逐波拼接]
    spans = (starts + lengths).tolist()
    if max(spans, default=0) > max_tokens:
        raise ValueError(f"最长输入{max(spans)}词，超过训练预算{max_tokens}，不能截断上下文")
    lanes = balance_dp2_sequences(range(len(spans)), spans.__getitem__)
    counts = (len(lanes[0]), len(lanes[1]))
    loads = (sum(spans[i] for i in lanes[0]), sum(spans[i] for i in lanes[1]))
    local = lanes[dp_rank]
    if not local:
        return TrainPlan(denominator, counts, loads, [])
    words = torch.cat([b.words for b in waves])  # [B,S | 512,384 | int64 | 回答词序]
    logp = torch.cat([b.logp for b in waves])  # [B,S | 512,384 | fp32 | 采样对数概率]
    advantage = torch.cat([b.advantage for b in waves])  # [B | 512 | fp32 | 已判分的逐行优势]
    if packed:
        prompts = []
        for b, sizes in zip(waves, widths, strict=True):
            if b.prompt_lengths is None:
                prompts.extend(b.prompt.unbind())
                continue
            for p, n in zip(b.prompt.unbind(), sizes.tolist(), strict=True):
                assert 0 < n <= len(p), "提示有效长度必须落在本行内"
                prompts.append(p[:n])  # [P | 141 | int64 | 不含通信填充]
        ids = lengths.new_tensor(local)
        packs = pack_batches([prompts[i] for i in local], words[ids], lengths[ids], logp[ids], advantage[ids],
                             max_tokens, best_fit=best_fit)
        return TrainPlan(denominator, counts, loads, list(packs))
    indices = plan_microbatches([spans[i] for i in local], max_tokens)
    pieces = []
    for b in waves:
        if b.prompt_lengths is None:
            ids = torch.cat((b.prompt, b.words[:, :-1]), dim=1)  # [B,T | 64,596 | int64 | 最后一个回答词不输入]
            ids = F.pad(ids, (0, width - b.prompt.size(1)))
        else:
            ids = F.pad(b.prompt, (0, width - b.prompt.size(1) + words.size(1) - 1))
            column = torch.arange(ids.size(1), device=ids.device)
            sizes = b.prompt_lengths.long()[:, None]  # [B,1 | 1368,1 | int64 | 每行首回答列]
            assert ((sizes > 0) & (sizes <= b.prompt.size(1))).all(), "逐行提示长度越界"
            ids.masked_fill_(column >= sizes, 0)
            ids.scatter_(1, sizes + column[:words.size(1) - 1], b.words[:, :-1])
        pieces.append(ids)
    inputs = torch.cat(pieces)  # [B,T | 512,601 | int64 | 各提示从第0列开始]
    columns = torch.arange(words.size(1), device=words.device)
    batches = []
    for rows in indices:
        ids = lengths.new_tensor([local[i] for i in rows])
        last = max(spans[local[i]] for i in rows)
        block = inputs[:, :last].index_select(0, ids)
        assert block.numel() <= max_tokens, "含右尾的物理行数超出预算"
        row, col = torch.where(columns[None, :] < lengths[ids, None])
        source = ids[row]
        batches.append(Microbatch(block, row, starts[source] + col, words[source, col],
                                  logp[source, col], advantage[source]))
    return TrainPlan(denominator, counts, loads, batches)


def plan_training(waves: list[Responses], dp: dist.ProcessGroup, prune: bool, max_tokens: int,
                  packed: bool = False, best_fit: bool = False) -> TrainPlan:
    """背景：判分后八卡均有相同的回答，每个TP组内又有四份相同的长度。
    前因：整批长度直接跨组求和会多算一倍，若按本地有效行决定跳步又会死锁。
    过程：每波按行号奇偶只贡献一次长度，先在DP对求和，再检查全批并按选项剪枝。
    后果：全空批次不建立微批，单侧空批次仍携带全局负载加入更新。
    """
    assert waves and dp.size() == 2, "需要至少一波完整评分和两个数据副本"
    total = torch.stack([b.lengths[dp.rank()::2].sum() for b in waves]).sum()
    dist.all_reduce(total, group=dp)
    denominator = int(total.item())
    valid = [((b.lengths > 0) & (b.lengths <= b.words.size(1)) & torch.isfinite(b.advantage)).all() for b in waves]
    assert torch.stack(valid).all().item(), "有效回答长度或优势异常"
    if not torch.stack([b.advantage.any() for b in waves]).any().item():
        return TrainPlan(denominator, (0, 0), (0, 0), [])
    if prune:
        kept = [prune_zero_advantage(b.prompt, b.words, b.logp, b.lengths, b.advantage, b.prompt_lengths) for b in waves]
        assert sum(n for _, n in kept) == denominator, "剪枝前有效词数与DP分母不一致"
        waves = [batch for batch, _ in kept]
    return pack_sequences(waves, dp.rank(), denominator, max_tokens, packed, best_fit=best_fit)


@torch.no_grad()
def freeze_logpi(plan: TrainPlan, w: Weights, cfg: dict, mesh: Mesh, policy: Policy) -> list[torch.Tensor]:
    """背景：每个副本在剪枝后拥有不同的有效词序。前因：按原行号冻结会混淆变长段。
    过程：逐个复用反传计划和原精度模型，只保存回答词的概率。后果：更新后仍能对齐每个旧策略词。"""
    from b300_train import forward

    frozen = []
    for b in plan.batches:
        if isinstance(b, PackedBatch):
            pi = packed_logpi(b, w, cfg, mesh, policy.backend, policy.temperature)
        else:
            h = forward(b.inputs, w, cfg, mesh.group, plan=mesh)[b.row, b.position]
            pi = selected_logpi(h, w[HEAD], b.labels, mesh.group, policy.temperature, mesh.head_lib)
            del h
        frozen.append(pi)
    return frozen


def rectangular_backward(b: Microbatch, w: Weights, cfg: dict, mesh: Mesh, denominator: int, tis: bool,
                         policy: Policy, frozen: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """背景：矩形输入也有逐行不同的首预测列。前因：填充行没有目标概率。
    过程：仅抽取有效前驱，两个策略头共用全局分母和冻结概率。后果：原始默认调用保持不变。"""
    from b300_train import forward, policy_head, policy_head_fast

    hidden = forward(b.inputs, w, cfg, mesh.group, plan=mesh)[b.row, b.position]
    with torch.no_grad():
        args = (hidden, w[HEAD], b.labels, b.old, b.advantage, mesh.group, v9 if tis else v0)
        tail = (policy.temperature, frozen, policy.low, policy.high)
        if frozen is None and policy.temperature == 1 and policy.low == policy.high == 0:
            tail = ()
        if mesh.head_lib is None:
            pi, dx, grad = policy_head(*args, denominator, *tail)
        else:
            pi, dx, grad = policy_head_fast(*args, mesh.head_lib, denominator, *tail)
    hidden.backward(dx.bfloat16())
    return pi, grad


@torch.no_grad()
def add_metrics(metrics: torch.Tensor, pi: torch.Tensor, rollout: torch.Tensor, advantage: torch.Tensor,
                tis: bool, policy: Policy, frozen: torch.Tensor | None) -> None:
    """背景：旧策略偏离采样与新策略偏离旧策略是两种误差。前因：混用会误报截断比例。
    过程：按有符号掩码累计目标和梯度有效数，两个绝对漂移分开累加。
    后果：仅在两副本统计汇合后归一化，微批内无需读回标量。"""
    ratio = pi - rollout
    drift = ratio.abs() if frozen is None else (pi - frozen).abs()
    if policy.low or frozen is not None:
        r, corrected, clipped = ppo_terms(pi, rollout, advantage, tis, frozen, policy.low, policy.high)
        effective = torch.where(clipped, r.clamp(1 - policy.low, 1 + policy.high), r)
        metrics[0] -= (effective.masked_fill(advantage == 0, 0.) * corrected).sum()
        metrics[6] += clipped.sum()
        metrics[7] += (~clipped & (advantage != 0) & (r != 0)).sum()
    else:
        scale = ratio.clamp(math.log(LOWER), math.log(UPPER)).exp() if tis else 1.0
        metrics[0] -= (pi * advantage * scale).sum()
    metrics[1] += drift.sum()
    metrics[2] += ((ratio < math.log(LOWER)) | (ratio > math.log(UPPER))).sum()
    metrics[3] += len(pi)
    metrics[4] = torch.maximum(metrics[4], drift.amax())
    if frozen is not None:
        metrics[8] += (frozen - rollout).abs().sum()


def accumulate(plan: TrainPlan, w: Weights, cfg: dict, mesh: Mesh, tis: bool, policy: Policy = Policy(),
               old_logpi: list[torch.Tensor] | None = None) -> tuple[torch.Tensor | None, torch.Tensor]:
    """背景：两种主干的词序不同。前因：按局部词数归一化会偏重短序列副本。
    过程：按计划逐包取冻结概率，以同一全局分母反传，手工累加FP32词表梯度。
    后果：最后一包之后才跨副本通信，空侧用空标记请求零梯度。"""
    metrics = w[HEAD].new_zeros(9, dtype=torch.float64)  # [F | 9 | fp64 | 目标、漂移、越界、词数、峰值、包数、截断、有效、行为漂移]
    metrics[5] = len(plan.batches)
    dw = None
    previous = [None] * len(plan.batches) if old_logpi is None else old_logpi
    for b, frozen in zip(plan.batches, previous, strict=True):
        if isinstance(b, PackedBatch):
            pi, grad = packed_backward(b, w, cfg, mesh, plan.denominator, tis, policy.backend,
                                       temperature=policy.temperature, old_logpi=frozen,
                                       ppo_clip_low=policy.low, ppo_clip_high=policy.high)
            rollout, advantage = b.response_old_logp, b.response_adv
        else:
            pi, grad = rectangular_backward(b, w, cfg, mesh, plan.denominator, tis, policy, frozen)
            rollout, advantage = b.old, b.advantage
        dw = grad if dw is None else dw.add_(grad)
        add_metrics(metrics, pi, rollout, advantage, tis, policy, frozen)
        del grad
    return dw, metrics


def train_colocated(plan: TrainPlan, optimizer: ColocateAdam, cfg: dict, mesh: Mesh,
                    tis: bool, lr: float, grad_clip: float, policy: Policy = Policy(),
                    old_logpi: list[torch.Tensor] | None = None) -> dict:
    """背景：调度按实际提交的更新次数推进。前因：局部空批次和全局无信号必须区分。
    过程：全局无信号直接返回，否则先汇总两侧未归一化的统计量，再判定是否全部截断。
    后果：跳步不修改动量，损失仍使用剪枝前分母，两个副本的步号一致。"""
    stats = dict(denominator=plan.denominator, sequences=plan.counts, input_tokens=plan.loads, updated=False,
                 learning_rate=None, optimizer_step=optimizer.opt.step, global_l2=0.)
    ppo = policy.low > 0 or old_logpi is not None
    if ppo:
        stats.update(clip_frac=0., behavior_drift_mean=0.)
    if not sum(plan.counts):
        return dict(stats, microbatches=(0, 0), loss=0., active=0, drift_max=0., drift_mean=0., outside=0)
    dp = optimizer.groups.dp_group
    dw, metrics = accumulate(plan, optimizer.weights, cfg, mesh, tis, policy, old_logpi)
    both = metrics.new_empty((2, len(metrics)))  # [D,F | 2,9 | fp64 | 每副本一行]
    dist.all_gather_single(both, metrics[None, :], group=dp)
    loss, drift, outside, active, _, _, clipped, signal, behavior = both.sum(0).tolist()
    assert all(map(math.isfinite, (loss, drift, behavior))) and 0 < active <= plan.denominator, "有效词或策略概率错误"
    stats.update(microbatches=both[:, 5].long().tolist(), loss=loss / plan.denominator, active=int(active),
                 outside=int(outside), drift_max=both[:, 4].amax().item(), drift_mean=drift / active)
    if ppo:
        stats.update(clip_frac=clipped / active, behavior_drift_mean=(behavior if old_logpi is not None else drift) / active)
        if not signal:
            for p in optimizer.weights.values():
                p.grad = None
            return stats
    norm = optimizer.apply(dw, lr, grad_clip)
    if mesh.mxfp8 is not None:
        mesh.mxfp8.refresh(mesh.shards)
    return dict(stats, updated=True, optimizer_step=optimizer.opt.step, global_l2=norm, learning_rate=lr)


def minibatch_summary(rows: list[dict]) -> dict:
    """背景：一个采样版本可产生多次或零次写回。前因：跳步、剪枝和截断使各批分母不同。
    过程：按原分母加权损失，按计算词数加权漂移与截断率，记录每批及最后一次更新的范数。
    后果：外层调度取得实际步数，训练日志可还原每次学习率和裁剪结果。"""
    updates = [r for r in rows if r["updated"]]
    denominator = sum(r["denominator"] for r in rows)
    active = sum(r["active"] for r in rows)
    stats = dict(updates[-1] if updates else rows[-1])
    stats.update(minibatches=rows, num_updates=len(updates), denominator=denominator, active=active,
                 loss=sum(r["loss"] * r["denominator"] for r in rows) / denominator,
                 drift_max=max(r["drift_max"] for r in rows), outside=sum(r["outside"] for r in rows))
    for key in ("sequences", "input_tokens", "microbatches"):
        stats[key] = [sum(r[key][i] for r in rows) for i in range(2)]
    for key in ("drift_mean", "behavior_drift_mean", "clip_frac"):
        stats[key] = sum(r[key] * r["active"] for r in rows) / max(active, 1)
    return stats
