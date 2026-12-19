"""【建议Review阅读顺序第11/17步】EP4训练只持久保存本卡实际命中的专家行。
背景：分组乘法和逆表使用八倍容量，尾行从未初始化。
前因：保存切片仍会保留整个底层存储，改变分组乘法形状又可能改变反传舍入。
过程：仅在三个保存点复制有效前缀，读取时临时恢复原形状和原有结束偏移。
后果：每层回读一个整数，训练图内不截断也不重算专家投影。
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from b300_ops import ExpertWeights, Mxfp8MoESpec
from b300_ops.libraries import KernelLibraries
from . import operator_dir
from .ep import INNER, LOCAL, TOP, WIDTH, Shard, count_layout, select, shared
from .ep_grad import Activate, GroupUp, combine, direct_buffer, fast_routed

if TYPE_CHECKING:
    from b300_ops.comm.train_ar import TrainAllReducePool


@dataclass
class CompactRouted:
    """每次路由独立持有行数和字节统计。钩子对象本身不保留原始张量。"""
    active: int
    capacity: int
    stored: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """背景：每词最多八次本卡命中。前因：平均两次不能作为容量上限。
        过程：以实际结束偏移分配到最后一行。后果：零命中与全命中均无需特殊容量预测。"""
        if not 0 <= self.active <= self.capacity:
            raise ValueError("local EP count outside the complete Top8 layout")

    def save(self, value: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """背景：激活、下投影和合并各保存一个大矩阵。前因：同时还有偏移、权重及路由概率。
        过程：只复制这三处的二维容量矩阵，其他张量只断开梯度引用。后果：钩子不会循环持有计算图。"""
        matrix = (value.ndim == 2 and value.size(0) == self.capacity
                  and value.size(1) in (1024, 512, 2048) and value.dtype == torch.bfloat16)
        if not matrix:
            return value.detach(), False
        assert value.is_contiguous(), "专家行应为连续BF16"
        prefix = value.detach()[:self.active].clone()
        self.stored[value.size(1)] = prefix.untyped_storage().nbytes()
        return prefix, True

    def restore(self, saved: tuple[torch.Tensor, bool]) -> torch.Tensor:
        """背景：原反传按容量分配输出。前因：缩短矩阵会改变形状契约。
        过程：只在该反传节点运行时恢复前缀，原核以结束偏移或逆表限定读取。
        后果：临时尾部仍不可读，反向经过的核与原路径一致。"""
        value, compact = saved
        if not compact or self.active == self.capacity:
            return value
        full = value.new_empty((self.capacity, value.size(1)))
        full[:self.active].copy_(value)
        return full

    @property
    def saved_bytes(self) -> int:
        """背景：三个缓冲的列数不同。前因：只报行数无法核实物理存储是否释放。
        过程：用原容量字节数减去实际存储大小。后果：遗漏任何保存点都会显式失败。"""
        assert self.stored.keys() == {1024, 512, 2048}, "缺少门值、激活或下投影保存点"
        return self.capacity * 2 * sum(self.stored) - sum(self.stored.values())


def compact_routed(x: torch.Tensor, shard: Shard, grad: ct.CDLL, side: torch.cuda.Stream | None = None,
                   out_ar: TrainAllReducePool | None = None, stats: list[CompactRouted] | None = None) -> torch.Tensor:
    """背景：路由、共享专家和合并次序决定BF16舍入。前因：外层钩子还可能捕获共享分支和参数。
    过程：复用原派发和全部算子，仅在激活到合并之间启用局部保存钩子。
    后果：共享分支独立执行，直写对称页和原生归约均沿用已有梯度边。"""
    weights = shard.weights
    main = torch.cuda.current_stream()
    overlap = side is not None and shard.rank == shard.layer % 4
    if overlap:
        side.wait_stream(main)
        with torch.cuda.stream(side):
            extra = shared(x, shard)
    ids, prob = select(x, weights["gate.weight"], shard.lib)
    layout = count_layout(ids, shard.rank, shard.lib)
    both = GroupUp.apply(x, weights["experts.gate_up_proj"], layout, shard.lib, grad)
    if not overlap:
        extra = shared(x, shard)
    compact = CompactRouted(int(layout.ends[-1].item()), ids.numel())
    with torch.autograd.graph.saved_tensors_hooks(compact.save, compact.restore):
        inner = Activate.apply(both, layout, shard.lib, grad)
        del both
        out = F.grouped_mm(inner, weights["experts.down_proj"].mT, offs=layout.ends)
        del inner
        if overlap:
            main.wait_stream(side)
            extra.record_stream(main)
        result = combine(out, prob, extra, layout, grad, out_ar)
    if stats is not None:
        stats.append(compact)
    return result


def expert_pairs(shards: list[Shard]) -> list[ExpertWeights]:
    """背景：模型以完整键名保存各层投影。前因：通用算子只接受成对的本地权重。
    过程：核对数值层序并直接引用原始门值与下投影。后果：反传可直写叶张量梯度。
    """
    assert [s.layer for s in shards] == list(range(40)), "需要完整且按层排列的40个本地分片"
    return [ExpertWeights(s.weights["experts.gate_up_proj"], s.weights["experts.down_proj"]) for s in shards]


class Mxfp8TrainContext:
    """将四十层的本地专家映射到共享执行上下文，层号只在适配器内使用。"""

    def __init__(self, shards: list[Shard], max_tokens: int = 32768, *, use_sr: bool = False,
                 save_x_panel: bool = True, use_m4_pair: bool = True,
                 libraries: KernelLibraries = KernelLibraries()) -> None:
        """背景：每层有64个本地专家和两份BF16主权重。前因：同一副本内各层轮流使用临时区。
        过程：用真实分片构造通用上下文，按原预算预留激活块和完整槽位计划。
        后果：量化影子随原位更新一起刷新，工作区可按实际路由扩容。
        """
        from b300_ops.mxfp8_moe import Mxfp8Context

        self.spec = Mxfp8MoESpec(WIDTH, INNER, LOCAL, TOP, use_m4_pair, use_sr, save_x_panel)
        self.use_sr, self.save_x_panel, self.use_m4_pair = use_sr, save_x_panel, use_m4_pair
        blocks = max(512, (max_tokens * 3) // 128 + LOCAL)
        pairs = expert_pairs(shards)
        with operator_dir(libraries, ("moe_mxfp8", "ordered_merge")) as lib_dir:
            self.context = Mxfp8Context(self.spec, pairs, max_tokens, init_blocks=blocks, lib_dir=lib_dir)
        self.layers = self.context.layers
        self.last_refresh_ms = self.context.last_refresh_ms

    @property
    def seed_counter(self) -> int:
        """背景：随机舍入的两次量化各消耗一个种子。前因：预热也会推进序列。
        过程：返回通用上下文的当前计数。后果：测量前可以恢复预热前的序列。
        """
        return self.context.seed_counter

    @seed_counter.setter
    def seed_counter(self, value: int) -> None:
        """背景：随机种子为无符号32位。前因：恢复值可能携带更高位。
        过程：保留低32位写回通用上下文。后果：后续量化使用同一计数序列。
        """
        self.context.seed_counter = value & 0xFFFFFFFF

    def next_seed(self) -> int:
        """背景：随机舍入按梯度顺序推进。前因：两层各自计数会重复使用种子。
        过程：委托共享上下文推进。后果：所有层消费同一序列。
        """
        return self.context.next_seed()

    def refresh(self, shards: list[Shard] | None = None) -> float:
        """背景：更新和恢复都会改变主权重。前因：影子地址需跨多轮保持稳定。
        过程：刷新原有量化区并复位首写记录。后果：下一轮无旧梯度贡献。
        """
        self.context.reset_grad_state()
        self.last_refresh_ms = self.context.refresh(None if shards is None else expert_pairs(shards))
        return self.last_refresh_ms


def routed_train_layer(x: torch.Tensor, shard: Shard, grad: ct.CDLL | None, side: torch.cuda.Stream | None,
                       out_ar: TrainAllReducePool | None, stats: list[CompactRouted] | None,
                       mxfp8: Mxfp8TrainContext | None) -> torch.Tensor:
    """背景：每层路由专家与轮转共享专家共同产生待归约的隐藏增量。
    前因：共享分支在侧流计算可隐藏到路由和专家矩阵乘之后。
    过程：未启用MXFP8时沿用原有compact_routed/fast_routed；启用后复用相同侧流重叠与路由结果。
    后果：训练与冻结旧策略均支持MXFP8和direct对称页直写全归约。
    """
    if mxfp8 is None:
        assert grad is not None, "BF16训练需要合并反向库"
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
    from b300_ops.mxfp8_moe import Mxfp8RoutedInPlaceFn, mxfp8_routed_freeze

    layer = mxfp8.layers[shard.layer]
    weights = layer.weights
    out = direct_buffer(out_ar, len(x))
    args = (x, prob, weights.gate_up, weights.down, extra, layout, mxfp8.spec, mxfp8.context, layer, out)
    if torch.is_grad_enabled():
        return Mxfp8RoutedInPlaceFn.apply(*args)
    return mxfp8_routed_freeze(*args)
