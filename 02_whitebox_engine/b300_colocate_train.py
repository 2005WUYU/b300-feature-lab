"""【建议Review阅读顺序第1/1步】把旧主干与策略头接入运行时计划、冻结和梯度累积。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

import _legacy_root
from ablation import v0, v9
from models.qwen35_35b_a3b import HEAD, Weights
from rl_runtime import Batch, Microbatch, PackedBatch, Policy, Responses, TrainBackend, TrainPlan, packing, planning, training
from rl_runtime.training import add_metrics, minibatch_summary
from b300_colocate import ColocateAdam
from b300_grpo_head import selected_logpi
from b300_packed import packed_backward, packed_logpi

if TYPE_CHECKING:
    from b300_mesh import Mesh


def pack_sequences(waves: list[Responses], dp_rank: int, denominator: int, max_tokens: int,
                   packed: bool = False, best_fit: bool = False) -> TrainPlan:
    """背景：旧调用约定固定两个数据副本。前因：通用接口要求显式副本数。
    过程：按原副本编号和总分母装批。后果：单侧空批仍保留全局负载。"""
    return packing.pack_sequences(waves, dp_rank, 2, denominator, max_tokens, packed, best_fit)


def plan_training(waves: list[Responses], dp: dist.ProcessGroup, prune: bool, max_tokens: int,
                  packed: bool = False, best_fit: bool = False) -> TrainPlan:
    """背景：每个副本都持有全部评分。前因：必须先定分母再剪枝。
    过程：向规划器传入实际通信组与行预算。后果：冻结和训练共享同一批次顺序。"""
    return planning.plan_training(waves, dp, prune, max_tokens, packed, best_fit)


def _refresh(mesh: Mesh) -> float:
    """背景：仅量化训练有影子权重。前因：轻量执行计划可以没有量化字段。
    过程：先检查可选上下文，再按分片顺序原位刷新。后果：普通训练不读取分片或发射刷新。"""
    context = vars(mesh).get("mxfp8")
    return 0.0 if context is None else context.refresh(mesh.shards)


@dataclass
class _Backend:
    """背景：原脚本分别观测打包和矩形前向。前因：提前绑定会绕过采集器。
    过程：在每次调用时查找对应的前向与反传入口。后果：两条路径共用通用累积和统计。"""
    w: Weights
    cfg: dict
    mesh: Mesh

    def freeze(self, b: Batch, policy: Policy) -> torch.Tensor:
        """背景：多次更新共用同一冻结策略。前因：打包与矩形索引不同。
        过程：按批类型选择回答前驱。后果：返回逐词旧策略。"""
        w, cfg, mesh = self.w, self.cfg, self.mesh
        if isinstance(b, PackedBatch):
            return packed_logpi(b, w, cfg, mesh, policy.backend, policy.temperature)
        from b300_train import forward
        h = forward(b.inputs, w, cfg, mesh.group, plan=mesh)[b.row, b.position]
        return selected_logpi(h, w[HEAD], b.labels, mesh.group, policy.temperature, mesh.head_lib)

    def backward(self, b: Batch, total: int, tis: bool, policy: Policy,
                 frozen: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """背景：旧策略与采样概率分开传递。前因：微批不能独立归一化。
        过程：按批类型传递同一全局分母和两侧宽度。后果：只返回词表梯度和概率。"""
        w, cfg, mesh = self.w, self.cfg, self.mesh
        if isinstance(b, PackedBatch):
            return packed_backward(b, w, cfg, mesh, total, tis, policy.backend, temperature=policy.temperature,
                                   old_logpi=frozen, ppo_clip_low=policy.low, ppo_clip_high=policy.high)
        return rectangular_backward(b, w, cfg, mesh, total, tis, policy, frozen)

    def zero_grad(self) -> None:
        """背景：首批反传可能先于全局跳步判断。前因：下批不能继承残留。
        过程：清除所有本地模型梯度。后果：跳步不改变权重。"""
        for p in self.w.values():
            p.grad = None

    def bind(self) -> TrainBackend:
        """背景：旧训练接口分别接收权重、配置和网格。前因：运行时只持有回调。
        过程：绑定本轮主干和刷新回调。后果：无需全局保存模型状态。"""
        return TrainBackend(self.freeze, self.backward, lambda: _refresh(self.mesh), self.zero_grad)


@torch.no_grad()
def freeze_logpi(plan: TrainPlan, w: Weights, cfg: dict, mesh: Mesh, policy: Policy) -> list[torch.Tensor]:
    """背景：每个副本在剪枝后拥有不同的有效词序。前因：按原行号冻结会混淆变长段。
    过程：逐个复用反传计划和原精度模型，只保存回答词的概率。后果：更新后仍能对齐每个旧策略词。"""
    return training.freeze_logpi(plan, _Backend(w, cfg, mesh).bind(), policy)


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


def accumulate(plan: TrainPlan, w: Weights, cfg: dict, mesh: Mesh, tis: bool, policy: Policy = Policy(),
               old_logpi: list[torch.Tensor] | None = None) -> tuple[torch.Tensor | None, torch.Tensor]:
    """背景：两种主干的词序不同。前因：按局部词数归一化会偏重短序列副本。
    过程：按计划逐包取冻结概率，以同一全局分母反传，手工累加FP32词表梯度。
    后果：最后一包之后才跨副本通信，空侧用空标记请求零梯度。"""
    return training.accumulate(plan, _Backend(w, cfg, mesh).bind(), tis, policy, old_logpi, w[HEAD].device)


def train_colocated(plan: TrainPlan, optimizer: ColocateAdam, cfg: dict, mesh: Mesh,
                    tis: bool, lr: float, grad_clip: float, policy: Policy = Policy(),
                    old_logpi: list[torch.Tensor] | None = None) -> dict:
    """背景：调度按实际提交的更新次数推进。前因：局部空批次和全局无信号必须区分。
    过程：全局无信号直接返回，否则先汇总两侧未归一化的统计量，再判定是否全部截断。
    后果：跳步不修改动量，损失仍使用剪枝前分母，两个副本的步号一致。"""
    stats = dict(denominator=plan.denominator, sequences=plan.counts, input_tokens=plan.loads, updated=False,
                 learning_rate=None, optimizer_step=optimizer.opt.step, global_l2=0.)
    ppo = policy.low > 0 or policy.high > 0 or old_logpi is not None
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
    _refresh(mesh)
    return dict(stats, updated=True, optimizer_step=optimizer.opt.step, global_l2=norm, learning_rate=lr)
