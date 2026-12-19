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
from b300_optim import HEAD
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
    batches: list[Microbatch]


def pack_sequences(waves: list[Responses], dp_rank: int, denominator: int, max_tokens: int) -> TrainPlan:
    """背景：长逻辑批里相邻提示的长度可能不同。前因：固定取最后几列会错配短提示的标签。
    过程：用每行的提示长度减一定位首个预测，再按提示加有效回答减一的长度分配和装批。
    后果：前向只用微批所需宽度，所有有效目标都有且只有一个对应隐藏状态。
    """
    width = max(b.prompt.size(1) for b in waves)
    starts = torch.cat([torch.full_like(b.lengths, b.prompt.size(1) - 1) for b in waves])  # [B | 512 | int64 | 首预测列]
    lengths = torch.cat([b.lengths for b in waves])  # [B | 512 | int64 | 逐波拼接]
    spans = (starts + lengths).tolist()
    if max(spans, default=0) > max_tokens:
        raise ValueError(f"最长输入{max(spans)}词，超过训练预算{max_tokens}，不能截断上下文")
    lanes = balance_dp2_sequences(range(len(spans)), spans.__getitem__)
    counts = (len(lanes[0]), len(lanes[1]))
    loads = (sum(spans[i] for i in lanes[0]), sum(spans[i] for i in lanes[1]))
    local = lanes[dp_rank]
    indices = plan_microbatches([spans[i] for i in local], max_tokens)
    if not indices:
        return TrainPlan(denominator, counts, loads, [])
    pieces = []
    for b in waves:
        ids = torch.cat((b.prompt, b.words[:, :-1]), dim=1)  # [B,T | 64,596 | int64 | 最后一个回答词不输入]
        pieces.append(F.pad(ids, (0, width - b.prompt.size(1))))
    inputs = torch.cat(pieces)  # [B,T | 512,601 | int64 | 各提示从第0列开始]
    words = torch.cat([b.words for b in waves])  # [B,S | 512,384 | int64 | 回答词序]
    logp = torch.cat([b.logp for b in waves])  # [B,S | 512,384 | fp32 | 采样对数概率]
    advantage = torch.cat([b.advantage for b in waves])  # [B | 512 | fp32 | 已判分的逐行优势]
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


def plan_training(waves: list[Responses], dp: dist.ProcessGroup, prune: bool, max_tokens: int) -> TrainPlan:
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
        kept = [prune_zero_advantage(b.prompt, b.words, b.logp, b.lengths, b.advantage) for b in waves]
        assert sum(n for _, n in kept) == denominator, "剪枝前有效词数与DP分母不一致"
        waves = [batch for batch, _ in kept]
    return pack_sequences(waves, dp.rank(), denominator, max_tokens)


def accumulate(plan: TrainPlan, w: Weights, cfg: dict, mesh: Mesh, tis: bool) -> tuple[torch.Tensor | None, torch.Tensor]:
    """背景：两个TP组的本地词数不同，策略头在每个微批显式给出两路梯度。
    前因：按局部词数取平均会让短序列副本权重过大，空副本没有隐藏状态。
    过程：逐批传同一全局分母，立即反传隐藏梯度，单独累加输出头的FP32梯度。
    后果：最后一个微批之后才允许跨副本通信，空侧用空标记请求零梯度。
    """
    from b300_train import LOWER, UPPER, forward, policy_head, policy_head_fast

    head_cfg, dw = v9 if tis else v0, None
    metrics = w[HEAD].new_zeros(6, dtype=torch.float64)  # [F | 6 | fp64 | 损失和、漂移和、越界数、词数、峰值、微批数]
    metrics[5] = len(plan.batches)
    for b in plan.batches:
        output = forward(b.inputs, w, cfg, mesh.group, plan=mesh)
        hidden = output[b.row, b.position]
        with torch.no_grad():
            if mesh.head_lib is None:
                pi, dx, grad = policy_head(hidden, w[HEAD], b.labels, b.old, b.advantage, mesh.group,
                                           head_cfg, plan.denominator)
            else:
                pi, dx, grad = policy_head_fast(hidden, w[HEAD], b.labels, b.old, b.advantage, mesh.group,
                                                head_cfg, mesh.head_lib, plan.denominator)
            dw = grad if dw is None else dw.add_(grad)
            ratio = pi - b.old
            scale = ratio.clamp(math.log(LOWER), math.log(UPPER)).exp() if tis else 1.0
            metrics[0] -= (pi * b.advantage * scale).sum()
            metrics[1] += ratio.abs().sum()
            metrics[2] += ((ratio < math.log(LOWER)) | (ratio > math.log(UPPER))).sum()
            metrics[3] += len(pi)
            metrics[4] = torch.maximum(metrics[4], ratio.abs().amax())
        hidden.backward(dx.bfloat16())
        del hidden, output, dx, grad
    return dw, metrics


def train_colocated(plan: TrainPlan, optimizer: ColocateAdam, cfg: dict, mesh: Mesh,
                    tis: bool, lr: float, grad_clip: float) -> dict:
    """背景：调度按实际提交的更新次数推进。前因：局部空批次和全局无信号必须区分。
    过程：全局无信号直接返回，否则先汇总两侧未归一化的统计量，再统一更新。
    后果：损失使用原批分母，漂移只统计实际计算的回答词，两个副本的步号一致。
    """
    update = sum(plan.counts) > 0
    stats = dict(denominator=plan.denominator, sequences=plan.counts, input_tokens=plan.loads, updated=update,
                 learning_rate=lr if update else None, optimizer_step=optimizer.opt.step)
    if not update:
        return dict(stats, microbatches=(0, 0), loss=0., active=0, drift_max=0., drift_mean=0.,
                    outside=0, global_l2=0.)
    dp = optimizer.groups.dp_group
    dw, metrics = accumulate(plan, optimizer.weights, cfg, mesh, tis)
    both = metrics.new_empty((2, 6))  # [D,F | 2,6 | fp64 | 每副本一行]
    dist.all_gather_single(both, metrics[None, :], group=dp)
    loss, drift, outside, active = both[:, :4].sum(0).tolist()
    assert math.isfinite(loss) and math.isfinite(drift) and 0 < active <= plan.denominator, "有效词或策略概率错误"
    norm = optimizer.apply(dw, lr, grad_clip)
    return dict(stats, optimizer_step=optimizer.opt.step, microbatches=both[:, 5].long().tolist(), global_l2=norm,
                loss=loss / plan.denominator, active=int(active), outside=int(outside),
                drift_max=both[:, 4].amax().item(), drift_mean=drift / active)
