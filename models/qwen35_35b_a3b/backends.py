"""【建议Review阅读顺序第9/17步】将权重、训练、缓存、采样和优化器绑定到运行时契约。
背景：同一副本在训练和采样期间复用原精度模型，缓存和量化影子各有固定生命周期。
前因：图捕获后替换缓存或影子会使已有解码图读到过期指针。
过程：先构造权重和优化器，再按需恢复并刷新，训练与采样分别提供无模型依赖的回调。
后果：调度器只管理逻辑槽位和批次，模型保持对物理张量与通信组的所有权。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from math import prod
from pathlib import Path

import torch

from b300_ops.comm.train_ar import create_train_ar
from b300_ops.grpo_head import bind_grpo_head
from b300_ops.libraries import KernelLibraries
from rl_runtime import (
    Batch, ModelSpec, NumericsPolicy, OptimizerAdapter, PackedBatch, Policy, RolloutBackend,
    RolloutCache, RuntimeBundle, Topology, TrainBackend,
)
from rl_runtime.rollout import sample_tokens
from . import Cache, HEAD, QWEN35_SPEC, SHARD_BYTES, Weights, create_topology, operator_dir
from . import decode, packed
from .ep_grad import bind_grad
from .fusion import bind_fusion, bind_train_norm
from .mesh import Mesh, mesh_hidden, refresh_fp8
from .optimizer import ColocateAdam
from .peer import decode_peer
from .routed_train import Mxfp8TrainContext
from .weights import assemble_mesh, load_mesh

Tensor = torch.Tensor


@dataclass
class CacheArena:
    """词表以外的40层状态只有一套物理存储，所有缓存视图都保持原始行步长。"""
    cache: Cache

    @classmethod
    def allocate(cls, slots: int, capacity: int, cfg: dict, device: torch.device) -> CacheArena:
        """背景：每卡有一个KV头和八个值头。前因：逐宽度预填图可能私有化整份缓存。
        过程：在捕获前按最大物理批量建立连续KV、卷积历史和FP32递推状态。
        后果：预填及重放均只会原位写入，不会替换底层存储。"""
        assert cfg["hidden_size"] == 2048 and slots > 0 and 0 < capacity <= 65536, "需要35B的合法缓存容量"
        regions = {}
        for i, kind in enumerate(cfg["layer_types"]):
            if kind == "full_attention":
                kv = (slots, 1, capacity, 256), torch.bfloat16
                regions[f"layers.{i}.self_attn."] = kv, kv
            else:
                assert kind == "linear_attention", "未知缓存层类型"
                history = (slots, 2048, 3), torch.bfloat16
                state = (slots, 8, 128, 128), torch.float32
                regions[f"layers.{i}.linear_attn."] = history, state
        size = sum(prod(shape)*dtype.itemsize for pair in regions.values() for shape, dtype in pair)
        arena = torch.zeros(size, dtype=torch.uint8, device=device)
        cache, offset = {}, 0
        for key, pair in regions.items():
            views = []
            for shape, dtype in pair:
                end = offset + prod(shape)*dtype.itemsize
                values = arena[offset:end].view(dtype)  # [N | 33554432 | bf16或fp32 | 32字节对齐段]
                views.append(values.reshape(shape))  # [B,H,T,D | 256,1,4096,256 | bf16或fp32 | 槽位优先]
                offset = end
            cache[key] = views[0], views[1]
        assert offset == size, "缓存区未完全分配"
        return cls(cache)

    def rows(self, start: int, end: int) -> Cache:
        """背景：预填可分小块，解码只用前缀。前因：高级索引会创建独立副本。
        过程：沿槽位轴取连续区间。后果：Decoder和预填写入同一地址。"""
        return {key: (a[start:end], b[start:end]) for key, (a, b) in self.cache.items()}

    def compact(self, keep: Tensor, position: int) -> None:
        """背景：源槽和目标槽可能重叠。前因：原位逐行重排会覆盖尚未读取的源状态。
        过程：每次仅暂存一个张量选中的行，KV只复制已经写过的位置。
        后果：图地址固定且卷积、递推和KV均按同一置换移动。"""
        for key, pair in self.cache.items():
            for tensor in pair:
                used = tensor[:, :, :position] if key.endswith("self_attn.") else tensor
                used[:len(keep)].copy_(used.index_select(0, keep))

    def reset(self, slots: Tensor) -> None:
        """背景：滚动复用可能重用任意空槽。前因：过期状态可能携带无效值。
        过程：沿槽轴将该组的KV、卷积和递推存储清零。后果：未选槽保持原状。
        """
        selected = slots.ravel()
        for pair in self.cache.values():
            for t in pair:
                t.index_fill_(0, selected, 0)

    def pointers(self) -> tuple[int, ...]:
        """背景：每层含两组状态。前因：任一视图换址都会影响解码图。
        过程：沿层序记录每个首地址。后果：图重放前即可比对地址。
        """
        return tuple(t.data_ptr() for pair in self.cache.values() for t in pair)


@dataclass
class QwenTrainBackend:
    """训练计划引用可导叶张量和可选的训练专用量化上下文。"""
    weights: Weights
    cfg: dict
    mesh: Mesh
    wire: Tensor | None = None

    @torch.no_grad()
    def freeze(self, batch: Batch, policy: Policy) -> Tensor:
        """背景：冻结策略需要与反传相同的监督词序。前因：矩形批按行列取数，打包批按紧凑行取数。
        过程：分别选择前驱隐藏态并调用同一分片词表头。后果：只返回回答词概率。
        """
        if isinstance(batch, PackedBatch):
            return packed.packed_logpi(batch, self.weights, self.cfg, self.mesh, policy.backend, policy.temperature)
        hidden = mesh_hidden(batch.inputs, self.weights, self.cfg, self.mesh)[batch.row, batch.position]
        return packed.head_logpi(hidden, self.weights[HEAD], batch.labels, self.mesh, policy.temperature)

    @torch.enable_grad()
    def backward(self, batch: Batch, denominator: int, tis: bool, policy: Policy,
                 frozen: Tensor | None) -> tuple[Tensor, Tensor]:
        """背景：全局分母由运行时在剪枝前计算。前因：逐包重算会改变DP副本间的权重。
        过程：用同一温度和裁剪宽度执行两种布局的反传。后果：主干累加梯度并单独返回FP32头梯度。
        """
        if isinstance(batch, PackedBatch):
            return packed.packed_backward(batch, self.weights, self.cfg, self.mesh, denominator, tis, policy.backend,
                                          temperature=policy.temperature, old_logpi=frozen,
                                          ppo_clip_low=policy.low, ppo_clip_high=policy.high)
        hidden = mesh_hidden(batch.inputs, self.weights, self.cfg, self.mesh)[batch.row, batch.position]
        return packed.head_backward(hidden, self.weights[HEAD], batch.labels, batch.old, batch.advantage,
                                    self.mesh, denominator, tis, policy, frozen)

    def refresh(self) -> float:
        """背景：更新后量化权重已失效。前因：训练影子独立于解码影子。
        过程：只刷新启用的MXFP8上下文。后果：返回刷新耗时，原精度路径返回零。
        """
        ctx = self.mesh.mxfp8
        return ctx.refresh(self.mesh.shards) if ctx is not None else 0.0

    def zero_grad(self) -> None:
        """背景：全局跳步时仍可能已有梯度。前因：复用旧记录会导致错误累加。
        过程：释放叶张量梯度并复位专家首写状态。后果：下一批独立开始。
        """
        for p in self.weights.values():
            p.grad = None
        if self.mesh.mxfp8 is not None:
            self.mesh.mxfp8.context.reset_grad_state()


@dataclass
class QwenRolloutBackend:
    """采样回调持有一套权重和解码计划，可串行服务不同物理缓存。"""
    weights: Weights
    cfg: dict
    mesh: Mesh
    fp8: bool = False

    def allocate(self, slots: int, capacity: int) -> RolloutCache:
        """背景：固定、缩批和滚动解码均按连续前缀捕获。前因：缓存布局由各层类型决定。
        过程：为全部层分配连续字节区并返回绑定方法。后果：缓存的生命周期覆盖所有图。
        """
        arena = CacheArena.allocate(slots, capacity, self.cfg, self.weights[HEAD].device)
        return RolloutCache(slots, capacity, arena.rows, arena.compact, arena.reset, arena.pointers)

    @torch.no_grad()
    def prefill(self, prompts: Sequence[Tensor], dest: Tensor, cache: RolloutCache) -> Tensor:
        """背景：滚动批按题分组，固定批与缩批通常每行各有一份等长提示。
        前因：矩形和紧凑投影的归约次序可能不同，变长提示还需逐段重置历史。
        过程：等宽的二维槽表保留矩形前向，滚动的一维空槽表及变长题沿用打包前向。
        后果：仅返回每题末隐藏行，独立首词采样由运行时执行。
        """
        target = cache.rows(0, cache.slots)
        lengths = list(map(len, prompts))
        assert lengths and 0 < min(lengths) <= max(lengths) <= cache.capacity, "提示超出缓存容量"
        assert dest.dtype == torch.long and dest.device == prompts[0].device, "物理槽号须为同设备整数"
        assert dest.ndim in (1, 2) and dest.numel() > 0 and dest.numel() % len(prompts) == 0, "每题需要相同数量的槽"
        assert dest.ndim == 1 or len(dest) == len(prompts), "二维目标须为逐题槽表"
        if dest.ndim == 1 or min(lengths) != max(lengths):
            return packed.packed_prefill(prompts, self.weights, self.cfg, self.mesh, target, dest)
        width = lengths[0]
        scratch = {}
        ids = torch.stack(tuple(prompts))
        hidden = mesh_hidden(ids, self.weights, dict(self.cfg, capacity=width), self.mesh, scratch)
        assert scratch.keys() == target.keys(), "预填缓存必须覆盖所有层"
        for key, pair in scratch.items():
            for src, dst in zip(pair, target[key], strict=True):
                view = dst[:, :, :width] if key.endswith("self_attn.") else dst
                assert src.shape[1:] == view.shape[1:] and src.dtype == view.dtype, "预填缓存形状或精度错误"
                view[dest] = src[:, None]  # [Q,G,H,K,V | 8,8,8,128,128 | fp32或bf16 | 每题独立写入多槽]
        return hidden[:, -1]

    @torch.no_grad()
    def decode(self, ids: Tensor, position: Tensor, alive: Tensor | None, view: object) -> Tensor:
        """背景：图内既有共享位置也有逐槽位置。前因：重放时不能读取主机侧存活计数。
        过程：对整个物理视图执行一步，位置和存活状态由调度器推进。
        后果：输出与输入行序相同，停用槽再次使用前由预填覆盖。
        """
        assert isinstance(view, dict) and (alive is None or len(alive) == len(ids)), "缓存视图或行数错误"
        capacity = view["layers.3.self_attn."][0].size(2)
        tokens = ids[:, None] if ids.ndim == 1 else ids
        hidden = mesh_hidden(tokens, self.weights, dict(self.cfg, capacity=capacity), self.mesh, view, position)
        return hidden[:, 0]

    @torch.no_grad()
    def sample(self, hidden: Tensor, greedy: bool, temperature: float) -> tuple[Tensor, Tensor]:
        """背景：每卡持有62080个候选词。前因：局部抽样会丢失完整词表的归一化。
        过程：以BF16操作数计算FP32分数，交由运行时跨TP组抽样。后果：四卡共享同一词与概率。
        """
        logits = torch.mm(hidden, self.weights[HEAD].T, out_dtype=torch.float32)
        return sample_tokens(logits, self.mesh.group, greedy, temperature, QWEN35_SPEC.vocab_size)

    def refresh(self) -> float:
        """背景：解码图读取持久地址。前因：重建量化对象会让图失去更新。
        过程：仅在开启FP8时原位刷新。后果：预填和训练仍使用自己的精度。
        """
        return refresh_fp8(self.mesh) if self.fp8 else 0.0


@dataclass
class QwenOptimizerAdapter:
    """仅将当前DP副本拥有的优化器参数、主权重和动量交给断点编解码器。"""
    adam: ColocateAdam

    def restore_progress(self, step: int, lr: float) -> None:
        """背景：Adam偏差校正依赖步号。前因：状态恢复必须保持全部张量地址不变。
        过程：仅更新进度和学习率。后果：数据同步仍在进度恢复之后执行。
        """
        self.adam.opt.step, self.adam.opt.lr = step, lr

    def bind(self) -> OptimizerAdapter:
        """背景：每个进程持有不同的有序键表。前因：重新按名称排序会交换动量归属。
        过程：直接引用构建描述符时的列表和更新函数。后果：断点始终沿原始分片顺序读写。
        """
        opt = self.adam.opt
        return OptimizerAdapter(lambda: opt.params, lambda: opt.masters, lambda: opt.moments,
                                lambda: opt.step, lambda: opt.lr, self.restore_progress,
                                self.adam.apply, self.adam.sync_experts, self.adam.zero_grad)


def load_colocated(folder: Path, groups: Topology,
                   qwen_lib_dir: Path | None = None) -> tuple[dict, Weights, torch.Tensor, Mesh, Mesh]:
    """背景：解码图固定权重地址，训练也要写回同一组张量。
    前因：创建第二个模型或复制任一专家都会使采样读到旧版本。
    过程：只加载一份分片，复用字典装配第二套执行计划，检查所有底层存储与专家别名。
    后果：两套计划只共享参数，缓存和训练状态各自独立。
    """
    cfg, weights, wire, sampler = load_mesh(folder, groups.tp_group, qwen_lib_dir=qwen_lib_dir)
    trainer = assemble_mesh(weights, groups.tp_group, qwen_lib_dir)
    trainer.training, trainer.pair = True, groups.kv_pair
    assert not sampler.training and wire.nbytes == SHARD_BYTES, "采样角色或原精度分片大小错误"
    assert all(p.untyped_storage().data_ptr() == wire.data_ptr() for p in weights.values()), "参数脱离原始分片"
    for sample, train in zip(sampler.shards, trainer.shards, strict=True):
        assert all(train.weights[k] is v for k, v in sample.weights.items()), "专家没有复用同一权重"
    return cfg, weights, wire, sampler, trainer


def build_qwen_bundle(
    model_dir: Path, topology: Topology | None = None, *, lr: float = 1e-6,
    expert_zero1: bool = True, numerics: NumericsPolicy = NumericsPolicy(),
    libraries: KernelLibraries = KernelLibraries(), qwen_lib_dir: Path | None = None,
    spec: ModelSpec = QWEN35_SPEC, train_allreduce: str = "off", trainer_side: bool = False,
    train_norm: bool = False, fast_moe: bool = False, fast_grpo_head: bool = False,
    train_moe: str = "bf16", save_x_panel: bool = True, use_m4_pair: bool = True,
    ep_fp8_v10: bool = False, decode_attn: str = "off", decode_delta: str = "off",
    decode_ab_fuse: bool = False, decode_shared_fuse: bool = False, decode_route_dsmem: bool = False,
    decode_route_gemm: bool = False, decode_reduce: str = "nccl", fusion: str = "off",
    prefill_attention: str = "sdpa", restore: Callable[[OptimizerAdapter], None] | None = None,
) -> RuntimeBundle:
    """背景：采样和训练共用设备与分片，模型选项和数值策略分别传入。
    前因：恢复时必须先写回有序主权重并同步专家，随后才能创建量化影子。
    过程：配置通信域和算子，构造优化器并执行可选恢复回调，最后绑定运行时所需函数。
    后果：采样图由运行时稍后建立，恢复回调保存的随机状态需在首图建立后再启用。
    """
    from b300_ops.attention import bind_attention, tmem_attention

    if train_moe not in ("bf16", "mxfp8", "mxfp8-sr"):
        raise ValueError("未知训练专家精度")
    if numerics.clip_mode not in ("foreach_fp32", "per_tensor_fp64") or numerics.frozen_ar_mode not in ("pool", "nccl"):
        raise ValueError("未知裁剪或冻结归约策略")
    device = torch.device("cuda", torch.cuda.current_device())
    assert spec.device in (device, torch.device("cuda")) and spec.dtype == torch.bfloat16, "模型需要本卡BF16"
    assert spec.hidden_size == 2048 and spec.vocab_size == 248320, "模型隐藏宽度或词表错误"
    assert 0 < spec.max_context <= 65536 and 0 < spec.max_decode_rows <= 512, "上下文或解码行数越界"
    assert 0 < spec.max_train_rows <= 32768 and 0 < spec.max_prefill_rows <= 32768, "训练或预填预算越界"
    spec = replace(spec, device=device)
    groups = create_topology() if topology is None else topology
    cfg, weights, wire, sampler, trainer = load_colocated(Path(model_dir), groups, qwen_lib_dir)
    cfg.update(capacity=spec.max_context, max_prefill_rows=spec.max_prefill_rows)
    sample_cfg = dict(cfg)
    if prefill_attention != "sdpa":
        lib = bind_attention(explicit=libraries.path_for("attention"))
        sample_cfg["prefill_attention"] = partial(tmem_attention, mode=prefill_attention, lib=lib)
    sampler.libraries = trainer.libraries = libraries
    sampler.decode = decode.build(decode_attn, decode_delta, decode_ab_fuse, decode_route_dsmem,
                                  decode_route_gemm, decode_shared_fuse, spec.max_decode_rows, qwen_lib_dir)
    sampler.peer = decode_peer(groups.tp_group, decode_reduce, qwen_lib_dir)
    sampler.fusion = bind_fusion(fusion, qwen_lib_dir)
    rows = max(16384, spec.max_train_rows)
    if train_allreduce != "off":
        with operator_dir(libraries, ("train_ar",)) as ar_dir:
            trainer.train_ar = create_train_ar(groups.tp_group, train_allreduce, max_elements=rows * spec.hidden_size,
                                               frozen_ar_mode=numerics.frozen_ar_mode, lib_dir=ar_dir)
    if trainer_side:
        trainer.side = torch.cuda.Stream()
    if train_norm:
        trainer.learn_norm = bind_train_norm(qwen_lib_dir)
    if train_moe == "bf16" and (fast_moe or train_allreduce == "direct"):
        trainer.grad = bind_grad(qwen_lib_dir)
    if fast_grpo_head:
        trainer.head_lib = bind_grpo_head(explicit=libraries.path_for("grpo_head"))
    adam = ColocateAdam(weights, groups, lr, expert_zero1, numerics, libraries)
    optimizer = QwenOptimizerAdapter(adam).bind()
    if restore is not None:
        restore(optimizer)
    rollout = QwenRolloutBackend(weights, sample_cfg, sampler, ep_fp8_v10)
    rollout.refresh()
    if train_moe != "bf16":
        trainer.mxfp8 = Mxfp8TrainContext(trainer.shards, rows, use_sr=train_moe == "mxfp8-sr",
                                          save_x_panel=save_x_panel, use_m4_pair=use_m4_pair, libraries=libraries)
    train = QwenTrainBackend(weights, cfg, trainer, wire)
    stream = sampler.peer.stream if sampler.peer is not None else None
    return RuntimeBundle(spec, groups, TrainBackend(train.freeze, train.backward, train.refresh, train.zero_grad),
                         RolloutBackend(rollout.allocate, rollout.prefill, rollout.decode, rollout.sample,
                                        rollout.refresh, stream), optimizer)
