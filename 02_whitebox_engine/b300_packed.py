"""【建议Review阅读顺序第1/1步】保持原分段接口和实时路由钩子，复用运行时打包与Qwen注意力。"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

import _legacy_root
from models.qwen35_35b_a3b import Weights, packed
from models.qwen35_35b_a3b.blocks import varlen_attention
from models.qwen35_35b_a3b.packed import PREFILL_ROWS, Prefill, packed_phase
from rl_runtime import PackedBatch as RuntimePackedBatch, packing
from rl_runtime.packing import Prompts, gather_hidden
from b300_compact_routed import CompactRouted, compact_routed

if TYPE_CHECKING:
    from b300_mesh import Mesh
    from b300_train_ar import TrainAllReducePool

Tensor = torch.Tensor


@dataclass(frozen=True)
class PackedBatch:
    """旧分段兼容容器，不修改规范运行时数据类，按需附加预填目标并转发注意力。"""
    tokens: Tensor
    offsets: tuple[int, ...] | Tensor
    cu_seqlens: Tensor
    cu_seqlens32: Tensor
    seq_idx: Tensor
    positions: Tensor
    response_hidden_idx: Tensor
    response_labels: Tensor
    response_old_logp: Tensor
    response_adv: Tensor
    real_rows: int
    max_seqlen: int
    prefill: Prefill | None = None

    def gather(self, hidden: Tensor) -> Tensor:
        """背景：每段第一个回答由最后一个提示词预测。前因：包尾可能全是对齐行。
        过程：复用运行时通用提取器。后果：自动微分只写回这些位置。"""
        return gather_hidden(self, hidden)

    def attention(self, q: Tensor, k: Tensor, v: Tensor, backend: str = "auto") -> Tensor:
        """背景：旧调用方在包上调用分段注意力。前因：规范包不包含模型注意力分派。
        过程：按原参数转交Qwen算子。后果：未启用加速时使用通用分段SDPA。"""
        raw = self.offsets if isinstance(self.offsets, Tensor) else torch.tensor(self.offsets, device="cpu")
        batch = RuntimePackedBatch(self.tokens, raw, self.cu_seqlens, self.cu_seqlens32, self.seq_idx, self.positions,
                                   self.response_hidden_idx, self.response_labels, self.response_old_logp,
                                   self.response_adv, self.real_rows, self.max_seqlen)
        return varlen_attention(batch, q, k, v, backend)


AnyPacked = PackedBatch | RuntimePackedBatch


def _to_runtime(pack: AnyPacked) -> tuple[RuntimePackedBatch, Prefill | None]:
    """背景：规范包无模型预填字段且段界为张量。前因：旧入口同时接受两类包实例。
    过程：规范实例原样透传，旧实例转换段界并提取预填目标。后果：不污染规范类型定义。"""
    if isinstance(pack, RuntimePackedBatch):
        return pack, None
    raw = pack.offsets if isinstance(pack.offsets, Tensor) else torch.tensor(pack.offsets, device="cpu")
    batch = RuntimePackedBatch(pack.tokens, raw, pack.cu_seqlens, pack.cu_seqlens32, pack.seq_idx, pack.positions,
                               pack.response_hidden_idx, pack.response_labels, pack.response_old_logp,
                               pack.response_adv, pack.real_rows, pack.max_seqlen)
    return batch, pack.prefill


def boundaries(tokens: Tensor, segments: list[int]) -> tuple[tuple[int, ...], Tensor, Tensor, Tensor]:
    """背景：预填与训练都需要逐段位置。前因：旧调用方逐项比较主机段界。
    过程：仅将主机边界还原为元组。后果：设备上的段号和位置不变。"""
    offsets, cu, idx, positions = packed.boundaries(tokens, segments)
    return tuple(offsets.tolist()), cu, idx, positions


@torch.no_grad()
def pack_sequences(prompts: Prompts, responses: Tensor, lengths: Tensor, old_logp: Tensor,
                   advantage: Tensor, prompt_lengths: Tensor | None = None) -> PackedBatch:
    """背景：逐题变长提示可能右填充。前因：填充值不能进入因果序列。
    过程：按真实长度截取提示，交给运行时构造唯一的对齐包再包装为旧容器。后果：保留元组段界及原标签顺序。"""
    if prompt_lengths is not None:
        widths = prompt_lengths.tolist()
        if len(widths) != len(prompts) or any(not 0 <= n <= len(p) for p, n in zip(prompts, widths, strict=True)):
            raise ValueError("invalid prompt lengths")
        prompts = [p[:n] for p, n in zip(prompts, widths, strict=True)]
    packs = packing.pack_batches(prompts, responses, lengths, old_logp, advantage, 32768)
    if len(packs) != 1:
        raise ValueError("expected one nonempty pack with at most 32768 rows")
    p = packs[0]
    return PackedBatch(p.tokens, tuple(p.offsets.tolist()), p.cu_seqlens, p.cu_seqlens32, p.seq_idx, p.positions,
                       p.response_hidden_idx, p.response_labels, p.response_old_logp, p.response_adv,
                       p.real_rows, p.max_seqlen)


def pack_batches(prompts: Prompts, responses: Tensor, lengths: Tensor, old_logp: Tensor,
                 advantage: Tensor, max_rows: int = 16384, best_fit: bool = False) -> Iterator[PackedBatch]:
    """背景：逻辑采样批次可大于单包行数。前因：切断一条轨迹会丢失因果历史，顺序装包易留空洞。
    过程：委托规划器划分顺序或降序最优适配微批并逐箱打包。后果：所有回答标签与分母不变。"""
    from b300_pack_plan import plan_packs
    sizes = lengths.tolist()
    if any(not 0 <= n <= responses.size(1) for n in sizes):
        raise ValueError("response length exceeds configured limit")
    spans = [len(prompts[i]) + n - 1 if n else 0 for i, n in enumerate(sizes)]
    for idxs in plan_packs(spans, max_rows, best_fit=best_fit):
        sel = lengths.new_tensor(idxs)
        yield pack_sequences([prompts[i] for i in idxs], responses[sel], lengths[sel], old_logp[sel], advantage[sel])


def packed_delta(x: Tensor, w: Weights, key: str, pack: AnyPacked,
                 pool: TrainAllReducePool | None = None) -> Tensor:
    """背景：卷积和递推共用预填缓存。前因：规范模型显式接收目标槽。
    过程：转换包视图并显式传入目标槽。后果：训练包不更新缓存。"""
    batch, dest = _to_runtime(pack)
    return packed.packed_delta(x, w, key, batch, pool, dest)


def packed_full(x: Tensor, w: Weights, key: str, pack: AnyPacked, phase: tuple[Tensor, Tensor],
                pool: TrainAllReducePool | None = None, backend: str = "auto") -> Tensor:
    """背景：分段前向亦可由独立核验直接调用。前因：历史段界是主机元组。
    过程：转换段界再转交规范模型。后果：缓存和归约仍使用调用方的存储。"""
    batch, dest = _to_runtime(pack)
    return packed.packed_full(x, w, key, batch, phase, pool, backend, dest)


@torch.no_grad()
def packed_prefill(prompts: Sequence[Tensor], w: Weights, cfg: dict, mesh: Mesh,
                   cache: dict[str, tuple[Tensor, Tensor]], slots: Tensor) -> Tensor:
    """背景：64题只需一次40层前向。前因：补齐段会额外产生一份递推状态。
    过程：只拼真实词，按段尾取卷积历史和末隐藏行。后果：八槽各自可写，抽样前每题只返回一行。"""
    assert slots.shape == (len(prompts), 8) and slots.dtype == torch.long, "每题需要八个物理槽号"
    assert not mesh.training and mesh.method == "nccl" and mesh.train_ar is None, "预填需要推理通信域"
    assert not slots.is_cuda or mesh.group.size() == 4, "预填需要TP4副本"
    assert all(p.ndim == 1 and p.device == slots.device and p.dtype == torch.long for p in prompts), "提示须为同卡一维词号"
    lengths = list(map(len, prompts))
    assert lengths and min(lengths) > 0 and sum(lengths) <= PREFILL_ROWS, "整题须放入预填行预算"
    tokens = torch.cat(tuple(prompts))  # [T | 16384 | int64 | 原题序无填充]
    offsets, cu, idx, positions = packed.boundaries(tokens, lengths)
    # 第二题占第1、2行时，末三行候选为0、1、2。第0行属于前题，写历史前须清零。
    rows = cu[1:, None] + torch.arange(-3, 0, device=slots.device)  # [Q,K | 64,3 | int64 | 段尾倒数三行]
    dest = Prefill(cache, slots, slots[idx], rows.clamp_min(0), (rows < cu[:-1, None])[..., None])
    empty = tokens[:0]
    pack = PackedBatch(tokens, offsets, cu, cu.int(), idx.int()[None], positions, cu[1:] - 1,
                       empty, empty.float(), empty.float(), len(tokens), max(lengths), dest)
    return gather_hidden(pack, packed_hidden(pack, w, cfg, mesh))  # [Q,H | 64,2048 | bf16 | 每题末行]


def packed_hidden(pack: AnyPacked, w: Weights, cfg: dict, mesh: Mesh, backend: str = "auto",
                  stats: list[CompactRouted] | None = None, embeddings: Tensor | None = None) -> Tensor:
    """背景：每个DP副本独立执行TP4和EP4。前因：沿用全局组会混合不同副本的轨迹。
    过程：共享注意力和残差，按用途选专家。后果：预填写缓存，训练保留可导复制边界。"""
    from b300_ep_grad import bind_grad
    from b300_mesh import _exchange, experts, skip
    from b300_routed_train import routed_train_layer
    from b300_tp import embed
    batch, dest = _to_runtime(pack)
    if dest is None:
        assert mesh.training and mesh.group.size() == 4 and mesh.method == "nccl", "需要四卡训练Mesh"
        assert mesh.fusion is None and cfg["hidden_size"] == 2048 and batch.tokens.is_cuda, "仅支持35B训练权重"
        if mesh.grad is None and mesh.mxfp8 is None:
            mesh.grad = bind_grad()
    x = embed(batch.tokens, w["embed_tokens.weight"], mesh.group) if embeddings is None else embeddings
    assert x.shape == (len(batch.tokens), 2048) and x.device == batch.tokens.device and x.dtype == torch.bfloat16, "嵌入形状错误"
    phase = packed_phase(batch)
    x, norm = skip(x.unsqueeze(0), None, w["layers.0.input_layernorm.weight"], mesh)
    kinds = cfg["layer_types"]
    for i, kind in enumerate(kinds):
        prefix = f"layers.{i}."
        norm = _exchange(norm, mesh, True)
        if kind == "linear_attention":
            y = packed.packed_delta(norm, w, prefix + "linear_attn.", batch, mesh.train_ar, dest)
        else:
            assert kind == "full_attention", "未知注意力类型"
            y = packed.packed_full(norm, w, prefix + "self_attn.", batch, phase, mesh.train_ar, backend, dest)
        y = _exchange(y, mesh, False)
        x, norm = skip(x, y, w[prefix + "post_attention_layernorm.weight"], mesh)
        if dest is not None:
            contribution = experts(norm, mesh, i, switch=None, peer=None, decode=False)
        else:
            local = _exchange(norm[0], mesh, True)
            routed = routed_train_layer(local, mesh.shards[i], mesh.grad, mesh.side, mesh.train_ar, stats, mesh.mxfp8)
            contribution = _exchange(routed, mesh, False).unsqueeze(0)
        key = "norm.weight" if i + 1 == len(kinds) else f"layers.{i + 1}.input_layernorm.weight"
        x, norm = skip(x, contribution, w[key], mesh)
    return norm[0]


@torch.no_grad()
def packed_logpi(pack: AnyPacked, w: Weights, cfg: dict, mesh: Mesh, backend: str = "auto",
                 temperature: float = 1.0) -> Tensor:
    """背景：同一批回答可触发多次更新。前因：采样概率不能代替更新前的训练策略。
    过程：沿用整包前向和回答前驱，只求选中词概率。后果：反传与冻结结果逐词同序。"""
    from b300_grpo_head import selected_logpi
    hidden = gather_hidden(pack, packed_hidden(pack, w, cfg, mesh, backend))
    return selected_logpi(hidden, w["lm_head.weight"], pack.response_labels, mesh.group, temperature, mesh.head_lib)


def packed_backward(pack: AnyPacked, w: Weights, cfg: dict, mesh: Mesh, total_tokens: int | None = None,
                    tis: bool = False, backend: str = "auto",
                    stats: list[CompactRouted] | None = None, temperature: float = 1.0,
                    old_logpi: Tensor | None = None, ppo_clip_low: float = 0.0,
                    ppo_clip_high: float = 0.0) -> tuple[Tensor, Tensor]:
    """背景：独立头分块求导。前因：按包长归一化会放大短包。
    过程：取回答前驱并按整次更新归一化。后果：主干累加梯度，另返回逐词概率和FP32头梯度。"""
    from ablation import v0, v9
    from b300_train import policy_head, policy_head_fast

    count = len(pack.response_labels)
    assert total_tokens is None or total_tokens >= count, "全局有效回答数小于本包"
    with torch.enable_grad():
        hidden = gather_hidden(pack, packed_hidden(pack, w, cfg, mesh, backend, stats))
    with torch.no_grad():
        args = (hidden, w["lm_head.weight"], pack.response_labels, pack.response_old_logp,
                pack.response_adv, mesh.group, v9 if tis else v0)
        policy = (total_tokens, temperature, old_logpi, ppo_clip_low, ppo_clip_high)
        if mesh.head_lib is None:
            logpi, dx, dw = policy_head(*args, *policy)
        else:
            logpi, dx, dw = policy_head_fast(*args, mesh.head_lib, *policy)
    hidden.backward(dx.bfloat16())
    return logpi, dw
