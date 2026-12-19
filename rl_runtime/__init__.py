"""【建议Review阅读顺序第1/4步】冻结通用RL训推运行时的无继承契约与核心批次类型。
背景：同址训练、变长打包、滚动采样与断点续训不应绑定任何具体模型结构。
前因：可读性门禁禁止Protocol或ABC继承，且旧代码在运行时直接读写Qwen字典和层名。
过程：全部契约采用不可变dataclass与显式类型签名回调，同时冻结批次与数值策略类型。
后果：任意模型适配器只需实现本文件契约即可复用完整同址RL运行时，零模型反向依赖。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.distributed as dist

T = torch.Tensor
PG = dist.ProcessGroup


@dataclass(frozen=True)
class Topology:
    """通信组抽象，任意维度为空即代表本地单卡模式，不假设固定TP或DP规模。"""
    tp_group: PG | None
    kv_pair: PG | None
    dp_group: PG | None
    world_group: PG | None


@dataclass(frozen=True)
class ModelSpec:
    """模型向通用运行时暴露的外部几何与预算边界，不含层数或专家拓扑细节。"""
    hidden_size: int
    vocab_size: int
    device: torch.device
    dtype: torch.dtype
    max_context: int
    max_train_rows: int
    max_prefill_rows: int
    max_decode_rows: int
    pack_alignment: int = 128


@dataclass(frozen=True)
class Policy:
    """冻结旧策略与反传共用的温度、PPO双侧裁剪宽度与注意力实现选择。"""
    temperature: float = 1.0
    low: float = 0.0
    high: float = 0.0
    backend: str = "auto"


@dataclass(frozen=True)
class NumericsPolicy:
    """显式区分当前主线与历史V11数值复现策略，避免在实现中按版本号分支。"""
    clip_mode: Literal["foreach_fp32", "per_tensor_fp64"] = "foreach_fp32"
    frozen_ar_mode: Literal["pool", "nccl"] = "pool"


@dataclass(frozen=True)
class Responses:
    """已判分的一波回答数据，首维按原题序排列，变长提示由逐行有效长度标定。"""
    prompt: T
    words: T
    logp: T
    lengths: T
    advantage: T
    prompt_lengths: T | None = None


@dataclass(frozen=True)
class Microbatch:
    """矩形右填充微批，监督位置仅覆盖有效回答词并指向前一词隐藏态。"""
    inputs: T
    row: T
    position: T
    labels: T
    old: T
    advantage: T


@dataclass(frozen=True)
class PackedBatch:
    """通用变长打包微批，仅含紧凑词元、边界索引与响应监督元信息，不含模型缓存字段。"""
    tokens: T
    offsets: T
    cu_seqlens: T
    cu_seqlens32: T
    seq_idx: T
    positions: T
    response_hidden_idx: T
    response_labels: T
    response_old_logp: T
    response_adv: T
    real_rows: int
    max_seqlen: int


Batch = Microbatch | PackedBatch


@dataclass(frozen=True)
class TrainPlan:
    """单次PPO小批的全局分母、各DP副本序列负载与本副本本地微批列表。"""
    denominator: int
    counts: tuple[int, ...]
    loads: tuple[int, ...]
    batches: list[Batch]


@dataclass
class RollingRollout:
    """滚动采样整轮输出，按逻辑行对齐词元、对数概率、有效长度、终止原因与统计。"""
    tokens: T
    logp: T
    lengths: T
    finish_reasons: T
    stats: dict


@dataclass(slots=True)
class Slot:
    """主机在轮询点保存的物理槽快照，generation_id在槽复用与跨轮后单调递增不重复。"""
    logical_id: int
    group_id: int
    prompt_length: int
    response_length: int
    stop_state: int
    stop_depth: int
    finish_reason: int
    generation_id: int
    position: int
    pending_token: int
    alive: int


@dataclass(frozen=True)
class TrainBackend:
    """模型向运行时提供的冻结前向、单包反传、量化影子刷新与清零梯度回调。"""
    freeze: Callable[[Batch, Policy], T]
    backward: Callable[[Batch, int, bool, Policy, T | None], tuple[T, T | None]]
    refresh: Callable[[], float]
    zero_grad: Callable[[], None]


@dataclass(frozen=True)
class RolloutCache:
    """模型侧物理缓存池句柄，运行时仅调度切片视图、紧缩、重置与地址指纹校验。"""
    slots: int
    capacity: int
    rows: Callable[[int, int], object]
    compact: Callable[[T, int], None]
    reset: Callable[[T], None]
    pointers: Callable[[], tuple[int, ...]]


@dataclass(frozen=True)
class RolloutBackend:
    """模型向采样运行时提供的缓存分配、预填、单步解码、抽样与权重影子刷新回调。"""
    allocate: Callable[[int, int], RolloutCache]
    prefill: Callable[[Sequence[T], T, RolloutCache], T]
    decode: Callable[[T, T, T | None, object], T]
    sample: Callable[[T, bool, float], tuple[T, T]]
    refresh: Callable[[], float]
    stream: torch.cuda.Stream | None = None


@dataclass(frozen=True)
class OptimizerAdapter:
    """优化器状态与提交抽象，保持断点读写与参数归属顺序完全由模型适配器掌控。"""
    parameters: Callable[[], list[tuple[str, T]]]
    masters: Callable[[], list[T]]
    moments: Callable[[], list[tuple[T, T]]]
    step: Callable[[], int]
    learning_rate: Callable[[], float]
    restore_progress: Callable[[int, float], None]
    apply: Callable[[T | None, float, float], float]
    sync_experts: Callable[[], None]
    zero_grad: Callable[[], None]


@dataclass(frozen=True)
class RuntimeBundle:
    """模型工厂向通用运行时交付的完整绑定实例，集合规格、拓扑与三类执行后端。"""
    spec: ModelSpec
    topology: Topology
    train: TrainBackend
    rollout: RolloutBackend
    optimizer: OptimizerAdapter


def ppo_active(low: float, high: float, old_logpi: T | None) -> bool:
    """背景：历史代码仅判断low大于0，遗漏了单侧高裁剪场景。
    前因：训练与指标汇总若使用不同判定条件会导致损失和截断率口径不一致。
    过程：统一以任一侧裁剪宽度为正或存在冻结旧策略作为PPO路径启用条件。
    后果：全系统策略头、指标与日志共享唯一判定真值。
    """
    return low > 0.0 or high > 0.0 or old_logpi is not None


__all__ = [
    "Batch",
    "Microbatch",
    "ModelSpec",
    "NumericsPolicy",
    "OptimizerAdapter",
    "PackedBatch",
    "Policy",
    "Responses",
    "RolloutBackend",
    "RolloutCache",
    "RollingRollout",
    "RuntimeBundle",
    "Slot",
    "Topology",
    "TrainBackend",
    "TrainPlan",
    "ppo_active",
]
