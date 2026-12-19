"""【建议Review阅读顺序第1/1步】适配双副本的训练入口、参数归属和可替换的通信回调。"""

from collections.abc import Callable, Sequence
from typing import TypeVar

import torch
import torch.distributed as dist

import _legacy_root
from b300_ops import optim
from models.qwen35_35b_a3b import EXPERT_OWNERS, TP, WORLD, Weights, create_topology
from models.qwen35_35b_a3b.backends import load_colocated
from models.qwen35_35b_a3b.weights import copies
from rl_runtime import Responses, Topology, training
from rl_runtime.planning import balance_dp_sequences, plan_microbatches, prune_zero_advantage, split_minibatches
from b300_fast_verify import FastVerifier, N
from b300_optim import HEAD, pack_wire, wire_adam

ROUTE_LIMIT = 32768
Item = TypeVar("Item")


def replica_checks(wire: torch.Tensor, steps: int) -> list[FastVerifier]:
    """背景：现有双通道指纹核一次读取固定的5796260352字节。
    前因：原精度分片略短于三个窗口，直接按等长切块会在末段越界。
    过程：第三段向前移到分片末尾对齐，三个窗口使用独立系数，初始版本也要检查。
    后果：一次检查覆盖每个字节，无需额外传输整片或分配第二份模型。
    """
    assert 2 * N <= wire.numel() <= 3 * N and wire.numel() % 32 == 0, "原精度分片必须由三个对齐窗口覆盖"
    return [FastVerifier(wire[start:start + N], steps + 1) for start in (0, N, wire.numel() - N)]


def owned_parameters(weights: Weights, dp_rank: int, expert_zero1: bool) -> Weights:
    """背景：共享专家按TP层号轮换，路由专家在每个TP分片都有偶层和奇层。
    前因：两种专家不能共用归属规则，非本卡更新的参数也要参与反传。
    过程：只筛选路由专家的优化器视图，保留模型字典原顺序。
    后果：开启分片后每卡持有493个普通参数和40个专家张量的状态。
    """
    assert dp_rank in (0, 1) and len(weights) == 573 and EXPERT_OWNERS.keys() <= weights.keys(), "需要完整35B分片"
    return {k: p for k, p in weights.items() if not expert_zero1 or EXPERT_OWNERS.get(k, dp_rank) == dp_rank}


def sum_dp_gradients(weights: Weights, dw: torch.Tensor, buckets: list[torch.Tensor],
                     dp: dist.ProcessGroup, expert_zero1: bool) -> list[tuple[torch.Tensor, int]]:
    """背景：两个FP32桶已经分别完成TP与KV归约，其他参数的梯度仍在原处。
    前因：若只遍历本卡优化器，两个副本会以不同顺序调用专家归约。
    过程：先合并两桶，再沿完整同号分片逐项求和，分片专家仅在归属卡保留结果。
    后果：返回更新核真正读取的张量和全局重数，未归属专家不计入范数。
    """
    assert dp.size() == 2 and len(buckets) == 2, "需要两个数据副本及两个复制梯度桶"
    grads = [(buckets[0], TP * 2), (buckets[1], 2 * 2)]
    for bucket in buckets:
        dist.all_reduce(bucket, group=dp)
    for name, p in weights.items():
        if copies(name, False) != 1:
            continue
        g = dw if name == HEAD else p.grad
        assert g is not None and g.is_contiguous() and g.shape == p.shape, f"{name}缺少连续梯度"
        owner = EXPERT_OWNERS.get(name) if expert_zero1 else None
        if owner is None:
            dist.all_reduce(g, group=dp)
            grads.append((g, 2))
        else:
            dist.reduce(g, group=dp, group_dst=owner)
            if owner == dp.rank():
                grads.append((g, 1))
    return grads


def global_clip(grads: list[tuple[torch.Tensor, int]], world: dist.ProcessGroup, limit: float) -> float:
    """背景：同址训练按完整八卡计算范数。前因：漏掉副本会改变裁剪系数。
    过程：核验组大小后按重数计算全局范数。后果：裁剪直接作用于更新核读取的梯度。"""
    assert world.size() == WORLD, "全局组须包含八卡"
    return training.global_clip(grads, world, limit)


class ColocateAdam:
    """模型上的573个梯度只存活一轮，融合表和已归属的主权重与动量常驻。"""

    def __init__(self, weights: Weights, groups: Topology, lr: float, expert_zero1: bool = False) -> None:
        """背景：同一分片供解码和反传使用。前因：未归属的专家仍要提供本地梯度。
        过程：先定归属，再给所有叶子启用梯度，仅为归属项复制独立FP32主权重。
        后果：融合表按实际长度建两个动量，两个角色的模型地址不变。
        """
        self.clip_mode = "foreach_fp32"
        self.weights, self.groups, self.expert_zero1 = weights, groups, expert_zero1
        owned = owned_parameters(weights, groups.dp_group.rank(), expert_zero1)
        for p in weights.values():
            p.requires_grad_(True)
        masters = [p.detach().to(dtype=torch.float32, copy=True) for p in owned.values()]
        self.opt = wire_adam(owned, masters, lr, expert_zero1=expert_zero1)

    @torch.no_grad()
    def apply(self, dw: torch.Tensor | None, lr: float, grad_clip: float) -> float:
        """背景：一个副本可能没有序列。前因：另一个副本仍需它参加每个归约和写回。
        过程：空副本提供零梯度，依次做TP与KV、DP、全局裁剪、融合更新和逐层广播。
        后果：同一流先完成更新再复制专家，下一轮采样直接读取同步后的原始地址。
        """
        opt, groups = self.opt, self.groups
        if dw is None:
            assert all(p.grad is None for p in self.weights.values()), "空副本有残留梯度"
            for name, p in self.weights.items():
                if name != HEAD:
                    p.grad = torch.zeros_like(p)
            dw = torch.zeros_like(self.weights[HEAD], dtype=torch.float32)
        stream = torch.cuda.current_stream().cuda_stream
        pack_wire(opt, groups.tp_group, groups.kv_pair, dw, stream)
        grads = sum_dp_gradients(self.weights, dw, opt.buckets, groups.dp_group, self.expert_zero1)
        if self.clip_mode == "foreach_fp32":
            norm = global_clip(grads, groups.world_group, grad_clip)
        else:
            norm = training.global_clip(grads, groups.world_group, grad_clip, self.clip_mode)
        if opt.specs:
            optim.step_wire(opt, lr)
        else:
            step = opt.step + 1
            status = opt.lib.update_wire(opt.table.data_ptr(), opt.ids.data_ptr(), opt.ids.numel(), lr, step, stream)
            assert status == 0, "同址AdamW写回失败"
            opt.step, opt.lr = step, lr
        self.sync_experts()
        self.zero_grad()
        return norm

    def zero_grad(self) -> None:
        """背景：两副本的归属不同。前因：未归属专家也积累梯度。
        过程：遍历全部参数清空引用。后果：下一次更新不带入旧梯度。"""
        for p in self.weights.values():
            p.grad = None

    @torch.no_grad()
    def sync_experts(self) -> None:
        """背景：分片动量只在归属卡更新。前因：恢复状态时另一卡也缺少一半专家。
        过程：按相同的层序从归属卡广播。后果：两个副本进入采样前均有完整原精度权重。"""
        if self.expert_zero1:
            for name, owner in EXPERT_OWNERS.items():
                dist.broadcast(self.weights[name], group=self.groups.dp_group, group_src=owner)


def balance_dp2_sequences(
    items: Sequence[Item], cost_fn: Callable[[Item], float] = lambda length: length,
) -> tuple[list[Item], list[Item]]:
    """背景：判分后G8中的每条回答都已有独立优势。
    前因：整组分发会把长回答集中到一侧，少于两条时也不能复制样本。
    过程：稳定地按代价降序处理，每次选累计代价较小的一侧，平局选副本零。
    后果：每个输入只分配一次，空侧无需前向。
    """
    return balance_dp_sequences(items, 2, cost_fn)
