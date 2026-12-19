"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
背景：每个TP4加EP4副本能独立采样与反传，两个副本共用一次策略更新。
前因：路由专家占每卡15GiB，先建立全部主权重再筛选会浪费初始显存。
过程：先定优化器归属，分开处理组内梯度、跨组求和、全局裁剪与专家写回。
后果：每张卡只有一份模型，采样图和训练视图在整个运行期保持同址。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import torch
import torch.distributed as dist

from ablation import TP
from b300_fast_verify import FastVerifier, N
from b300_micro_rl import TIMEOUT, WORLD
from b300_optim import HEAD, pack_wire, wire_adam
from b300_tp import Weights, copies

if TYPE_CHECKING:
    from b300_mesh import Mesh

EXPERT_OWNERS = {f"layers.{layer}.mlp.experts.{proj}": layer % 2
                 for layer in range(40) for proj in ("gate_up_proj", "down_proj")}
ROUTE_LIMIT = 32768
Item = TypeVar("Item")


@dataclass(frozen=True)
class Topology:
    """组内编号分别对应模型分片、KV副本、数据副本与全局进程。"""
    tp_group: dist.ProcessGroup
    kv_pair: dist.ProcessGroup
    dp_group: dist.ProcessGroup
    world_group: dist.ProcessGroup


def create_topology() -> Topology:
    """背景：每个数据副本都有独立的四卡组和两对KV头。
    前因：各进程若只创建自己的通信组，集合通信的初始化顺序会分叉。
    过程：全体先建两组TP4，再建四对KV与四对同号分片。
    后果：每个进程只使用自己的三个子组，范数在八卡归约。
    """
    assert dist.get_world_size() == WORLD, "同机双副本需要八个进程"
    rank = dist.get_rank()
    tp = [dist.new_group(list(range(i, i + TP)), timeout=TIMEOUT) for i in (0, TP)]
    kv = [dist.new_group([i, i + 1], timeout=TIMEOUT) for i in range(0, WORLD, 2)]
    dp = [dist.new_group([i, i + TP], timeout=TIMEOUT) for i in range(TP)]
    return Topology(tp[rank // TP], kv[rank // 2], dp[rank % TP], dist.group.WORLD)


def load_colocated(folder: Path, groups: Topology) -> tuple[dict, Weights, torch.Tensor, Mesh, Mesh]:
    """背景：解码图固定权重地址，训练也要写回同一组张量。
    前因：创建第二个模型或复制任一专家都会使采样读到旧版本。
    过程：只加载一份分片，复用字典装配第二套执行计划，检查所有底层存储与专家别名。
    后果：两套计划只共享参数，缓存和训练状态各自独立。
    """
    from b300_mesh import SHARD_BYTES, assemble_mesh, load_mesh

    cfg, weights, wire, sampler = load_mesh(folder, groups.tp_group)
    trainer = assemble_mesh(weights, groups.tp_group)
    trainer.training, trainer.pair = True, groups.kv_pair
    assert not sampler.training and wire.nbytes == SHARD_BYTES, "采样角色或原精度分片大小错误"
    assert all(p.untyped_storage().data_ptr() == wire.data_ptr() for p in weights.values()), "参数脱离原始分片"
    for sample, train in zip(sampler.shards, trainer.shards, strict=True):
        assert all(train.weights[k] is v for k, v in sample.weights.items()), "专家没有复用同一权重"
    return cfg, weights, wire, sampler, trainer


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


@torch.no_grad()
def global_clip(grads: list[tuple[torch.Tensor, int]], world: dist.ProcessGroup, limit: float) -> float:
    """背景：路由分片在八卡唯一，其他逻辑权重可能有2、4或8份。
    前因：逐张量发射343个双精度范数核每次更新耗280毫秒，按精度批量融合可压至数毫秒。
    过程：按张量精度分组调用多张量L2范数并在双精度按重数加权求和，八卡归约一次后原位缩放。
    后果：与逐张量参考误差约1e-8且消除每轮逾2秒裁剪开销，异常梯度仍禁止进入动量。
    """
    assert world.size() == WORLD and math.isfinite(limit) and limit >= 0, "全局组或裁剪阈值错误"
    by_dtype: dict[torch.dtype, tuple[list[torch.Tensor], list[int]]] = {}
    for g, count in grads:
        bucket = by_dtype.setdefault(g.dtype, ([], []))
        bucket[0].append(g)
        bucket[1].append(count)
    dev = grads[0][0].device
    total = torch.zeros((), device=dev, dtype=torch.float64)
    for tensors, counts in by_dtype.values():
        norms = torch._foreach_norm(tensors, 2.0, dtype=torch.float32)  # [N | 343 | fp32 | 批量单核范数]
        denom = torch.tensor(counts, device=dev, dtype=torch.float64)
        total = total + (torch.stack(norms).double().square() / denom).sum()
    dist.all_reduce(total, group=world)
    norm = math.sqrt(total.item())
    assert math.isfinite(norm) and norm > 0, "八卡梯度非有限或全部为零，禁止更新"
    if 0 < limit < norm:
        torch._foreach_mul_([g for g, _ in grads], limit / norm)
    return norm


class ColocateAdam:
    """模型上的573个梯度只存活一轮，融合表和已归属的主权重与动量常驻。"""

    def __init__(self, weights: Weights, groups: Topology, lr: float, expert_zero1: bool = False) -> None:
        """背景：同一分片供解码和反传使用。前因：未归属的专家仍要提供本地梯度。
        过程：先定归属，再给所有叶子启用梯度，仅为归属项复制独立FP32主权重。
        后果：融合表按实际长度建两个动量，两个角色的模型地址不变。
        """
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
        norm = global_clip(grads, groups.world_group, grad_clip)
        step = opt.step + 1
        status = opt.lib.update_wire(opt.table.data_ptr(), opt.ids.data_ptr(), opt.ids.numel(), lr, step, stream)
        assert status == 0, "同址AdamW写回失败"
        self.sync_experts()
        opt.step, opt.lr = step, lr
        for p in self.weights.values():
            p.grad = None
        return norm

    @torch.no_grad()
    def sync_experts(self) -> None:
        """背景：分片动量只在归属卡更新。前因：恢复状态时另一卡也缺少一半专家。
        过程：按相同的层序从归属卡广播。后果：两个副本进入采样前均有完整原精度权重。"""
        if self.expert_zero1:
            for name, owner in EXPERT_OWNERS.items():
                dist.broadcast(self.weights[name], group=self.groups.dp_group, group_src=owner)


@dataclass(frozen=True)
class Responses:
    """首维均按原回答顺序排列，变宽提示的有效前缀由逐行长度指定。"""
    prompt: torch.Tensor
    words: torch.Tensor
    logp: torch.Tensor
    lengths: torch.Tensor
    advantage: torch.Tensor
    prompt_lengths: torch.Tensor | None = None


def split_minibatches(waves: list[Responses], count: int, group_size: int = 8) -> list[list[Responses]]:
    """背景：每题的八条回答共用优势。前因：按词或任意行切分会把同一题分给不同版本。
    过程：按题号等分，边界落在波内时同步切分所有字段。后果：各批独立归一化且不重复用题。"""
    groups = sum(len(w.prompt) for w in waves) // group_size
    assert count >= 1 and groups and all(len(w.prompt) % group_size == 0 for w in waves), "每个小批至少一题完整回答"
    count = min(count, groups)
    if count == 1:
        return [waves]
    result = [[] for _ in range(count)]
    offset = 0
    for w in waves:
        end = offset + len(w.prompt)
        for i, batch in enumerate(result):
            first = max(i * groups // count * group_size, offset)
            last = min((i + 1) * groups // count * group_size, end)
            if first < last:
                s = slice(first - offset, last - offset)
                widths = None if w.prompt_lengths is None else w.prompt_lengths[s]
                batch.append(Responses(w.prompt[s], w.words[s], w.logp[s], w.lengths[s], w.advantage[s], widths))
        offset = end
    return result


def prune_zero_advantage(prompt: torch.Tensor, words: torch.Tensor, logp: torch.Tensor,
                         lengths: torch.Tensor, advantage: torch.Tensor,
                         prompt_lengths: torch.Tensor | None = None) -> tuple[Responses, int]:
    """背景：两种优势模式都用原批有效回答词总数归一化。
    前因：零优势的每个词贡献为零，但删掉它的长度会放大其他梯度。
    过程：先保留完整分母，再用同一行索引筛选提示、回答、概率、长度与优势。
    后果：混合批可删整组或组内零行，全空时仍保留原分母。
    """
    assert lengths.shape == advantage.shape == (len(prompt),) and len(words) == len(prompt), "回答行数错误"
    assert words.shape == logp.shape and words.ndim == prompt.ndim == 2, "回答或提示形状错误"
    total = int(lengths.sum().item())
    keep = torch.nonzero(advantage != 0, as_tuple=True)[0]
    widths = None if prompt_lengths is None else prompt_lengths[keep]
    return Responses(prompt[keep], words[keep], logp[keep], lengths[keep], advantage[keep], widths), total


def balance_dp2_sequences(
    items: Sequence[Item], cost_fn: Callable[[Item], float] = lambda length: length,
) -> tuple[list[Item], list[Item]]:
    """背景：判分后G8中的每条回答都已有独立优势。
    前因：整组分发会把长回答集中到一侧，少于两条时也不能复制样本。
    过程：稳定地按代价降序处理，每次选累计代价较小的一侧，平局选副本零。
    后果：每个输入只分配一次，空侧无需前向。
    """
    lanes, costs = ([], []), [0, 0]
    ordered = [(cost_fn(item), item) for item in items]
    for cost, item in sorted(ordered, key=lambda pair: pair[0], reverse=True):
        assert math.isfinite(cost) and cost >= 0, "序列代价必须有限且非负"
        lane = 0 if costs[0] <= costs[1] else 1
        lanes[lane].append(item)
        costs[lane] += cost
    return lanes


def plan_microbatches(lengths: Sequence[int], max_tokens: int = 16384) -> list[list[int]]:
    """背景：路由核看到的是提示和回答右填充后的矩形，总行数最多32768。
    前因：只加有效长度会低估实际行数，沿序列轴截断还会丢失因果上下文。
    过程：按输入长度降序返回原行号，同批按最长行乘行数计费，超长单行直接拒绝。
    后果：所有完整序列恰好出现一次，空列表生成零个微批。
    """
    if not 0 < max_tokens <= ROUTE_LIMIT or any(not 0 < length <= max_tokens for length in lengths):
        raise ValueError("单条完整输入必须放入训练预算，预算范围为1至32768")
    batches = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if not batches or (len(batches[-1]) + 1) * lengths[batches[-1][0]] > max_tokens:
            batches.append([])
        batches[-1].append(i)
    return batches
