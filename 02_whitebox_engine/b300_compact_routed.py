"""【建议Review阅读顺序第1/2步】EP4训练只持久保存本卡实际命中的专家行。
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

if TYPE_CHECKING:
    from b300_ep import Shard
    from b300_train_ar import TrainAllReducePool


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
    from b300_ep import count_layout, select, shared
    from b300_ep_grad import Activate, Combine, GroupUp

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
        combine = Combine.apply if out_ar is None else out_ar.combine
        result = combine(out, prob, extra, layout, grad)
    if stats is not None:
        stats.append(compact)
    return result
