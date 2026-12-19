"""【建议Review阅读顺序第4/17步】将Qwen的参数归属与复制规则转换成通用AdamW描述符。
背景：每卡持有573个叶张量，按层分担专家状态时只更新其中533个。
前因：参数打包、数据并行归约和更新后广播分别要求不同的参数序列。
过程：先按权重顺序构造描述符，再对全量梯度做DP归约，最后按数值层序广播。
后果：优化器只持有归属分片，采样与训练仍然看到完整且同址的参数。
"""
from collections.abc import Callable

import torch
import torch.distributed as dist

from b300_ops import ParamSpec, optim
from b300_ops.libraries import KernelLibraries
from b300_ops.optim import WireAdam, WireRanges
from rl_runtime import NumericsPolicy, Topology
from rl_runtime.training import global_clip
from . import EXPERT_OWNERS, HEAD, TP, WORLD, Weights, operator_dir
from .weights import REPLICATED, copies, owned_parameters


def param_specs(weights: Weights, masters: list[torch.Tensor], replicas: int = TP) -> list[ParamSpec]:
    """背景：残差归一化梯度在四卡相同，头内增益与路由器则各有局部贡献。
    前因：统一平均会缩小分片贡献，独立词表头的FP32梯度也不能按BF16读取。
    过程：按原顺序指定梯度模式、打包桶、缩放和复制数。后果：只有普通归一化启用四分之一缩放。
    """
    assert replicas in (1, TP), "仅支持单卡对照或四卡分片"
    specs = []
    for (name, p), master in zip(weights.items(), masters, strict=True):
        count = copies(name, False)
        bucket = {TP: 0, 2: 1, 1: None}[count]
        mean = name == "norm.weight" or name.endswith(REPLICATED)
        mode = 2 if name == HEAD else int(p.dtype == torch.float32)
        scale = 0.25 if mean and replicas == TP else 1.0
        specs.append(ParamSpec(p, master, mode, bucket, scale, count if replicas == TP else 1))
    return specs


def wire_adam(w: Weights, masters: list[torch.Tensor], lr: float, replicas: int = TP, *,
              expert_zero1: bool = False, groups: Topology | None = None,
              libraries: KernelLibraries = KernelLibraries()) -> WireAdam:
    """背景：通用更新表只按输入顺序编号。前因：恢复断点还要核验同序的原始逻辑键。
    过程：检查两类复制数并指定通信组，选择原打包入口，保留每一项的模型键。
    后果：表、主权重和动量始终一一对应。
    """
    expected = 533 if expert_zero1 else 573
    assert len(w) == len(masters) == expected and w[HEAD] is not w["embed_tokens.weight"], "归属或输出头错误"
    specs = param_specs(w, masters, replicas)
    assert [sum(s.bucket == i for s in specs) for i in (0, 1)] == [171, 20], "TP4与KV2复制参数数量错误"
    domains = (groups.tp_group, groups.kv_pair) if groups is not None else None
    with operator_dir(libraries, ("optim",)) as lib_dir:
        opt = optim.build_wire_adam(specs, lr, domains, use_scaled_pack=False, lib_dir=lib_dir)
    opt.params = list(w.items())
    return opt


def bind_ranges(opt: WireAdam, prefix: Weights, ready: Callable[[int, torch.cuda.Stream], None]) -> WireRanges:
    """背景：分段发布先写493个普通参数，再每八层写一组专家。
    前因：分段次序与描述符顺序不同，重排描述符会改变梯度归约和断点序。
    过程：将前缀和数值层序专家映射到原始编号，交由通用优化器生成分段工作表。
    后果：每个参数只更新一次，门值投影始终先于下投影。
    """
    assert opt.ranges is None and opt.step == 0, "仅可在首次更新前绑定一次"
    index = {name: i for i, (name, _) in enumerate(opt.params)}
    assert len(index) == len(opt.params) == 573 and len(prefix) == 493, "需要完整分片与493个前缀视图"
    assert all(p.data_ptr() == prefix[k].data_ptr() for k, p in opt.params if k in prefix), "前缀必须原位写回"
    groups = [[index[k] for k in prefix]]
    experts = [index[k] for k in EXPERT_OWNERS]
    groups.extend(experts[i:i + 16] for i in range(0, len(experts), 16))
    return optim.bind_ranges(opt, groups, ready)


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


class ColocateAdam:
    """模型上的573个梯度只存活一轮，融合表和已归属的主权重与动量常驻。"""

    def __init__(self, weights: Weights, groups: Topology, lr: float, expert_zero1: bool = False,
                 numerics: NumericsPolicy = NumericsPolicy(), libraries: KernelLibraries = KernelLibraries()) -> None:
        """背景：同一分片供解码和反传使用。前因：未归属的专家仍要提供本地梯度。
        过程：先定归属，再给所有叶子启用梯度，仅为归属项复制独立FP32主权重。
        后果：融合表按实际长度建两个动量，两个角色的模型地址不变。
        """
        assert groups.world_group.size() == WORLD and groups.dp_group.size() == 2, "需要八卡DP2拓扑"
        assert groups.tp_group.size() == TP and groups.kv_pair.size() == 2, "需要TP4与KV2通信域"
        self.numerics = numerics
        self.weights, self.groups, self.expert_zero1 = weights, groups, expert_zero1
        owned = owned_parameters(weights, groups.dp_group.rank(), expert_zero1)
        for p in weights.values():
            p.requires_grad_(True)
        masters = [p.detach().to(dtype=torch.float32, copy=True) for p in owned.values()]
        self.opt = wire_adam(owned, masters, lr, expert_zero1=expert_zero1, groups=groups, libraries=libraries)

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
        gradients = [dw if name == HEAD else p.grad for name, p in opt.params]
        optim.pack_gradients(opt, gradients)
        grads = sum_dp_gradients(self.weights, dw, opt.buckets, groups.dp_group, self.expert_zero1)
        norm = global_clip(grads, groups.world_group, grad_clip, clip_mode=self.numerics.clip_mode)
        optim.step_wire(opt, lr)
        self.sync_experts()
        self.zero_grad()
        return norm

    def zero_grad(self) -> None:
        """背景：未归属专家也参与反传。前因：只清理本地优化器会令它们跨步累加。
        过程：遍历完整分片解除所有梯度引用。后果：下次贡献从首次写入开始。
        """
        for p in self.weights.values():
            p.grad = None

    @torch.no_grad()
    def sync_experts(self) -> None:
        """背景：分片动量只在归属卡更新。前因：恢复状态时另一卡也缺少一半专家。
        过程：按相同的层序从归属卡广播。后果：两个副本进入采样前均有完整原精度权重。"""
        if self.expert_zero1:
            for name, owner in EXPERT_OWNERS.items():
                dist.broadcast(self.weights[name], group=self.groups.dp_group, group_src=owner)
