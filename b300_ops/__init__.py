"""【建议Review阅读顺序第1/3步】冻结B300通用算子库的公开数据结构与参数契约。
背景：B300硬件算子涵盖路由、MXFP8专家训练、策略头、融合优化器、通信与注意力。
前因：若各算子直接依赖模型常量或引擎对象，就无法作为独立库复用或沉淀上游补丁。
过程：仅用标准库与PyTorch张量定义不可变规格类型，导入本包不触发CUDA或动态库加载。
后果：上层运行时与任意模型适配器均通过本文件锁定的纯数据结构交互。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Layout:
    """路由布局数据，仅前ends末项行为本卡有效路由，inverse负值表示非本卡槽位。"""
    order: torch.Tensor
    inverse: torch.Tensor
    ends: torch.Tensor


@dataclass(frozen=True)
class ExpertWeights:
    """本地路由专家成对BF16权重，上投影保持门在前、值在后的标准布局。"""
    gate_up: torch.Tensor
    down: torch.Tensor


@dataclass(frozen=True)
class Mxfp8MoESpec:
    """单层本地MXFP8路由专家的几何与执行规格，不携带全局层号或模型名称。"""
    hidden_size: int
    intermediate_size: int
    local_experts: int
    top_k: int
    use_m4_pair: bool = True
    use_sr: bool = False
    save_x_panel: bool = True
    fallback: Literal["error", "bf16"] = "error"


@dataclass(frozen=True)
class VocabSpec:
    """分片词表策略头规格，tp_group为空时按单卡直通执行且不发起任何集合通信。"""
    vocab_size: int
    tp_group: dist.ProcessGroup | None = None
    chunk_rows: int = 2048


@dataclass(frozen=True)
class ParamSpec:
    """通用融合优化器的单参数描述项，由模型适配器按确定顺序构造并传入。"""
    wire: torch.Tensor
    master: torch.Tensor
    grad_mode: int
    bucket: int | None
    scale: float
    copies: int


__all__ = [
    "ExpertWeights",
    "Layout",
    "Mxfp8MoESpec",
    "ParamSpec",
    "VocabSpec",
]
