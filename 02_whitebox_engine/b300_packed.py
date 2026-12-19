"""【建议Review阅读顺序第2/2步】Qwen3.5-35B-A3B的TP4加EP4变长预填与训练入口。
背景：每个副本有自己的提示、回答和四卡通信域。
前因：卷积、递推、注意力和策略头都需要真实序列边界。
过程：预填只拼接真实提示，训练另接去尾回答与独立对齐段。
后果：预填每题写八份缓存，训练只反传回答。
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from b300_compact_routed import CompactRouted, compact_routed

if TYPE_CHECKING:
    from b300_mesh import Mesh
    from b300_train_ar import TrainAllReducePool

Tensor = torch.Tensor
Weights = dict[str, Tensor]
Prompts = Sequence[Sequence[int] | Tensor] | Tensor
PREFILL_ROWS = 16384

@dataclass(frozen=True)
class Prefill:
    """层间共用同一份槽号和末三词索引，每层仅写自己的缓存。"""
    cache: dict[str, tuple[Tensor, Tensor]]
    slots: Tensor  # [Q,G | 64,8 | int64 | 按题分组]
    kv_slots: Tensor  # [T,G | 16384,8 | int64 | 按词分组]
    history: Tensor  # [Q,K | 64,3 | int64 | 卷积前行号]
    missing: Tensor  # [Q,K,1 | 64,3,1 | bool | 通道广播]

@dataclass(frozen=True)
class PackedBatch:
    """两种前缀和均为本包新建且只读，FLA的索引缓存按张量对象身份区分各包。"""
    tokens: Tensor
    offsets: tuple[int, ...]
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
        过程：按已记录的前驱行取出隐藏值。后果：自动微分只写回这些位置。"""
        assert hidden.ndim == 2 and len(hidden) == len(self.tokens), "每个输入词须对应一行隐藏值"
        return hidden.index_select(0, self.response_hidden_idx)

    def attention(self, q: Tensor, k: Tensor, v: Tensor, backend: str = "auto") -> Tensor:
        """背景：每卡四个查询头共享一个键值头。前因：HD256专用核要求紧凑步长和32位边界。
        过程：使用FA4的因果参数和两份同址前缀和，无可用实现时逐段运行因果SDPA。
        后果：不建立全包平方掩码，也不让一段看见前段。"""
        assert backend in ("auto", "fa4", "sdpa"), "未知注意力实现"
        assert all(t.ndim == 3 and len(t) == len(self.tokens) and t.size(-1) == 256
                   and t.dtype == torch.bfloat16 for t in (q, k, v)), "仅支持紧凑BF16头"
        if backend == "fa4" or (backend == "auto" and q.is_cuda and torch.cuda.get_device_capability(q.device)[0] == 10):
            try:
                from flash_attn.cute.interface import flash_attn_varlen_func
            except (ImportError, OSError):
                if backend == "fa4":
                    raise
            else:
                y, _ = flash_attn_varlen_func(
                    q.contiguous(), k.contiguous(), v.contiguous(),
                    cu_seqlens_q=self.cu_seqlens32, cu_seqlens_k=self.cu_seqlens32,
                    max_seqlen_q=self.max_seqlen, max_seqlen_k=self.max_seqlen, causal=True)
                return y
        pieces = []
        for start, end in zip(self.offsets[:-1], self.offsets[1:], strict=True):
            parts = [t[start:end].movedim(0, 1).unsqueeze(0) for t in (q, k, v)]
            y = F.scaled_dot_product_attention(*parts, is_causal=True, enable_gqa=True)
            pieces.append(y[0].movedim(0, 1))
        return torch.cat(pieces, dim=0)  # [T,H,D | 16384,4,256 | bf16 | 原始段序]

def boundaries(tokens: Tensor, segments: list[int]) -> tuple[tuple[int, ...], Tensor, Tensor, Tensor]:
    """背景：两题长1和2时段界为0、1、3。前因：第二题位置要从0开始。
    过程：按长度重复段号并减段首。后果：卷积、递推和旋转共用一组边界。"""
    offsets = tuple(accumulate(segments, initial=0))
    cu = tokens.new_tensor(offsets)  # [Q+1 | 65 | int64 | FLA段界]
    idx = torch.repeat_interleave(torch.diff(cu), output_size=len(tokens))  # [T | 16384 | int64 | 每词段号]
    positions = torch.arange(len(tokens), device=tokens.device) - cu[idx]  # [T | 16384 | int64 | 段内位置]
    return offsets, cu, idx, positions

@torch.no_grad()
def pack_sequences(prompts: Prompts, responses: Tensor, lengths: Tensor, old_logp: Tensor,
                   advantage: Tensor, prompt_lengths: Tensor | None = None) -> PackedBatch:
    """背景：回答长度包含终止词。前因：末标签无需再次输入，段内补零会污染递推。
    过程：连接非空段，独立补齐到128行。后果：每个标签恰有一个前驱，填充行没有损失。"""
    batch, limit = responses.shape
    assert len(prompts) == batch and lengths.shape == (batch,), "提示和回答行数不符"
    assert responses.dtype == torch.long and lengths.dtype in (torch.int32, torch.long), "回答词号或长度类型错误"
    assert old_logp.shape == responses.shape and advantage.shape in ((batch,), responses.shape), "概率或优势维度错误"
    assert old_logp.device == advantage.device == responses.device, "策略统计应与回答同卡"
    device = responses.device
    widths = [len(p) for p in prompts] if prompt_lengths is None else prompt_lengths.tolist()
    sizes = lengths.tolist()
    if len(widths) != batch or any(n < 0 or n > limit for n in sizes):
        raise ValueError("invalid prompt count or response length")
    live = [i for i, n in enumerate(sizes) if n]
    if not live or any(not 0 < widths[i] <= len(prompts[i]) for i in live):
        raise ValueError("each active response needs a nonempty prompt")
    segments = [widths[i] + sizes[i] - 1 for i in live]
    real = sum(segments)
    if real > 32768:
        raise ValueError("EP supports at most 32768 rows, split with pack_batches")
    pieces = []
    for i in live:
        pieces.append(torch.as_tensor(prompts[i][:widths[i]], dtype=torch.long, device=device))
        pieces.append(responses[i, :sizes[i] - 1])
    pad = -real % 128
    if pad:
        pieces.append(responses.new_zeros(pad))
        segments.append(pad)
    tokens = torch.cat(pieces)  # [T | 16384 | i64 | 每段去尾加独立补齐段]
    offsets, cu, idx, positions = boundaries(tokens, segments)
    seq_idx = idx.int().unsqueeze(0).contiguous()
    row_ids = responses.new_tensor(live)
    counts = responses.new_tensor([sizes[i] for i in live])
    seq = torch.repeat_interleave(counts, output_size=sum(sizes))
    rows = row_ids[seq]
    cols = torch.arange(len(rows), device=device) - (counts.cumsum(0) - counts)[seq]
    pred = cu[seq + 1] - counts[seq] + cols
    adv = advantage[rows] if advantage.ndim == 1 else advantage[rows, cols]
    return PackedBatch(tokens, offsets, cu, cu.int().contiguous(), seq_idx, positions, pred,
                       responses[rows, cols], old_logp[rows, cols].float(), adv.float(), real, max(segments))

def pack_batches(prompts: Prompts, responses: Tensor, lengths: Tensor, old_logp: Tensor,
                 advantage: Tensor, max_rows: int = 16384) -> Iterator[PackedBatch]:
    """背景：逻辑采样批次可大于单包行数。前因：切断一条轨迹会丢失因果历史。
    过程：按整段输入长度划分连续微批。后果：默认包长满足训练池上限，回答顺序不变。"""
    if max_rows % 128 or not 128 <= max_rows <= 32768:
        raise ValueError("row budget must be a multiple of 128 in [128, 32768]")
    used = start = 0
    blocks = []
    for i, n in enumerate(lengths.tolist()):
        size = len(prompts[i]) + n - 1 if n else 0
        if size > max_rows or not 0 <= n <= responses.size(1):
            raise ValueError(f"trajectory {i} exceeds the configured limits")
        if used + size > max_rows:
            blocks.append(slice(start, i))
            used, start = 0, i
        used += size
    if used:
        blocks.append(slice(start, len(lengths)))
    for s in blocks:
        yield pack_sequences(prompts[s], responses[s], lengths[s], old_logp[s], advantage[s])

def packed_delta(x: Tensor, w: Weights, key: str, pack: PackedBatch,
                 pool: TrainAllReducePool | None = None) -> Tensor:
    """背景：四个键头和八个值头共用深度卷积。前因：卷积与递推必须同时重置。
    过程：卷积按段号隔离，递推传64位段界。后果：预填每题一份末状态，训练梯度不跨段。"""
    from causal_conv1d import causal_conv1d_fn
    from fla.modules.fused_norm_gate import rms_norm_gated
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from b300_infer import EPS
    assert pack.seq_idx.device == x.device and pack.seq_idx.dtype == torch.int32 and pack.seq_idx.is_contiguous(), "卷积段号布局错误"
    qkv = F.linear(x, w[key + "in_proj_qkv.weight"]).contiguous()
    channels = qkv.transpose(1, 2)  # [B,C,T | 1,2048,16384 | bf16 | 通道步长1]
    kernel = w[key + "conv1d.weight"]  # [C,1,K | 2048,1,4 | bf16 | 逐通道]
    if x.is_cuda:
        mixed = causal_conv1d_fn(channels, kernel[:, 0], seq_idx=pack.seq_idx, activation="silu")
    else:
        pieces = [F.conv1d(channels[..., a:b], kernel, padding=3, groups=len(kernel))[..., :b-a]
                  for a, b in zip(pack.offsets, pack.offsets[1:])]
        mixed = F.silu(torch.cat(pieces, -1))  # [B,C,T | 1,2048,16384 | bf16 | 分段因果卷积]
    rows = mixed.transpose(1, 2)  # [B,T,C | 1,16384,2048 | bf16 | 通道连续]
    q, k, v = rows.split((512, 512, 1024), -1)  # [B,T,C | 1,16384,512或1024 | bf16 | 三个通道段]
    q = q.unflatten(-1, (4, 128)).repeat_interleave(2, 2)  # [B,T,H,D | 1,16384,8,128 | bf16 | 相邻查询复制]
    k = k.unflatten(-1, (4, 128)).repeat_interleave(2, 2)  # [B,T,H,D | 1,16384,8,128 | bf16 | 相邻键复制]
    v = v.unflatten(-1, (8, 128))  # [B,T,H,D | 1,16384,8,128 | bf16 | 值头连续]
    a = F.linear(x, w[key + "in_proj_a.weight"])
    beta = F.linear(x, w[key + "in_proj_b.weight"]).sigmoid()
    logits = a.float() + w[key + "dt_bias"]  # [B,T,H | 1,16384,8 | fp32 | 头连续]
    rate = -w[key + "A_log"].exp()  # [H | 8 | fp32 | 每头一项]
    dest = pack.prefill
    if x.is_cuda:
        g = rate * F.softplus(logits)  # [B,T,H | 1,16384,8 | fp32 | 按词衰减]
        out, state = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, cu_seqlens=pack.cu_seqlens,
                                            output_final_state=dest is not None, use_qk_l2norm_in_kernel=True)
    else:
        # CPU逐题清零，每词先衰减再按键与值误差的外积更新，末状态保留FP32。
        q, k = (t.float() * torch.rsqrt(t.float().square().sum(-1, True) + EPS) for t in (q, k))
        out, states = torch.empty_like(v), []
        for start, end in zip(pack.offsets, pack.offsets[1:]):
            # CPU短段与整包的Softplus向量舍入不同，逐段计算才能逐位对照单题递推。
            g = rate * F.softplus(logits[0, start:end])  # [L,H | 141,8 | fp32 | 段内衰减]
            state = g.new_zeros((k.size(2), k.size(3), v.size(3)))  # [H,K,V | 8,128,128 | fp32 | 值连续]
            for t in range(start, end):
                kt = k[0, t, :, :, None]  # [H,K,1 | 8,128,1 | fp32 | 值轴广播]
                state.mul_(g[t-start, :, None, None].exp())
                error = v[0, t].float() - (kt * state).sum(1)  # [H,V | 8,128 | fp32 | 每头预测差]
                state.add_(kt * (error * beta[0, t, :, None])[:, None])
                out[0, t] = (q[0, t, :, :, None] * state).sum(1) / q.size(-1)**.5
            states.append(state)
        state = torch.stack(states)  # [Q,H,K,V | 64,8,128,128 | fp32 | 按段连续]
    if dest is not None:
        past, final = dest.cache[key]
        assert state.shape == (len(dest.slots), *final.shape[1:]) and state.dtype == torch.float32, "每题须有独立FP32末状态"
        frames = qkv[0, dest.history].masked_fill_(dest.missing, 0)  # [Q,K,C | 64,3,2048 | bf16 | 短段左补零]
        past[dest.slots] = frames.mT[:, None]  # [Q,G,C,K | 64,8,2048,3 | bf16 | 卷积前历史逐槽写入]
        final[dest.slots] = state[:, None]  # [Q,G,H,K,V | 64,8,8,128,128 | fp32 | 逐题广播]
    flat = out.reshape(-1, 128)  # [TH,D | 131072,128 | bf16 | 头连续]
    z = F.linear(x, w[key + "in_proj_z.weight"]).reshape(-1, 128)  # [TH,D | 131072,128 | bf16 | 同头序]
    gain = w[key + "norm.weight"]
    if x.is_cuda:
        y = rms_norm_gated(flat, z, gain, None, activation="silu", eps=EPS)
    else:
        y = (F.rms_norm(flat.float(), gain.shape, gain, EPS) * F.silu(z.float())).bfloat16()
    joined = y.reshape(1, len(pack.tokens), 1024)  # [B,T,V | 1,16384,1024 | bf16 | 拼回值头]
    weight = w[key + "out_proj.weight"]
    return F.linear(joined, weight) if pool is None else pool.project(joined, weight)

def packed_phase(pack: PackedBatch) -> tuple[Tensor, Tensor]:
    """背景：每头仅前64维旋转。前因：打包序号不等于原始位置。
    过程：按分段复位的位置计算频率外积。后果：相同段内位置共享同一相位。"""
    from b300_infer import ROTARY, THETA
    freq = torch.arange(0, ROTARY, 2, device=pack.tokens.device, dtype=torch.float32)
    angles = torch.outer(pack.positions.float(), 1.0 / (THETA ** (freq / ROTARY)))
    phase = torch.cat((angles, angles), -1)  # [T,R | 16384,64 | fp32 | 两半相位相同]
    return phase.cos().bfloat16(), phase.sin().bfloat16()

def packed_full(x: Tensor, w: Weights, key: str, pack: PackedBatch, phase: tuple[Tensor, Tensor],
                pool: TrainAllReducePool | None = None, backend: str = "auto") -> Tensor:
    """背景：查询投影按头交错存放查询和门。前因：先切整个投影会混合不同头。
    过程：逐头归一化和旋转，注意力后乘门。后果：缓存保留旋转后的键和原值。"""
    from b300_infer import rms, rotate
    projected = F.linear(x[0], w[key + "q_proj.weight"])
    per_head = projected.unflatten(-1, (4, 512))  # [T,H,D | 16384,4,512 | bf16 | 查询门交错]
    q, gate = per_head.chunk(2, -1)
    k = F.linear(x[0], w[key + "k_proj.weight"]).unsqueeze(1)
    v = F.linear(x[0], w[key + "v_proj.weight"]).unsqueeze(1)
    cos, sin = (p.unsqueeze(1) for p in phase)
    q = rotate(rms(q, w[key + "q_norm.weight"]), cos, sin)
    k = rotate(rms(k, w[key + "k_norm.weight"]), cos, sin)
    if pack.prefill is not None:
        # 例如第二题首词在包内第141行，写入该题八个槽的第0列，保留其余槽及各题尾部。
        for dst, src in zip(pack.prefill.cache[key], (k, v), strict=True):
            assert pack.max_seqlen <= dst.size(2), "最长提示不能超过KV容量"
            dst[pack.prefill.kv_slots, 0, pack.positions[:, None]] = src  # [T,G,D | 16384,8,256 | bf16 | 单头逐词广播]
    y = pack.attention(q, k, v, backend) * gate.sigmoid()
    joined = y.reshape(1, len(pack.tokens), 1024)  # [B,T,HD | 1,16384,1024 | bf16 | 头连续]
    weight = w[key + "o_proj.weight"]
    return F.linear(joined, weight) if pool is None else pool.project(joined, weight)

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
    offsets, cu, idx, positions = boundaries(tokens, lengths)
    # 第二题占第1、2行时，末三行候选为0、1、2。第0行属于前题，写历史前须清零。
    rows = cu[1:, None] + torch.arange(-3, 0, device=slots.device)  # [Q,K | 64,3 | int64 | 段尾倒数三行]
    dest = Prefill(cache, slots, slots[idx], rows.clamp_min(0), (rows < cu[:-1, None])[..., None])
    empty = tokens[:0]
    pack = PackedBatch(tokens, offsets, cu, cu.int(), idx.int()[None], positions, cu[1:] - 1,
                       empty, empty.float(), empty.float(), len(tokens), max(lengths), dest)
    return pack.gather(packed_hidden(pack, w, cfg, mesh))  # [Q,H | 64,2048 | bf16 | 每题末行]

def packed_hidden(pack: PackedBatch, w: Weights, cfg: dict, mesh: Mesh, backend: str = "auto",
                  stats: list[CompactRouted] | None = None, embeddings: Tensor | None = None) -> Tensor:
    """背景：每个DP副本独立执行TP4和EP4。前因：沿用全局组会混合不同副本的轨迹。
    过程：共享注意力和残差，按用途选专家。后果：预填写缓存，训练保留可导复制边界。"""
    from b300_ep_grad import bind_grad, fast_routed
    from b300_mesh import _exchange, experts, skip
    from b300_tp import embed
    if pack.prefill is None:
        assert mesh.training and mesh.group.size() == 4 and mesh.method == "nccl", "需要四卡训练Mesh"
        assert mesh.fusion is None and cfg["hidden_size"] == 2048 and pack.tokens.is_cuda, "仅支持35B训练权重"
        if mesh.grad is None:
            mesh.grad = bind_grad()
    x = embed(pack.tokens, w["embed_tokens.weight"], mesh.group) if embeddings is None else embeddings
    assert x.shape == (len(pack.tokens), 2048) and x.device == pack.tokens.device and x.dtype == torch.bfloat16, "嵌入形状错误"
    phase = packed_phase(pack)
    x, norm = skip(x.unsqueeze(0), None, w["layers.0.input_layernorm.weight"], mesh)
    kinds = cfg["layer_types"]
    for i, kind in enumerate(kinds):
        prefix = f"layers.{i}."
        norm = _exchange(norm, mesh, True)
        if kind == "linear_attention":
            y = packed_delta(norm, w, prefix + "linear_attn.", pack, mesh.train_ar)
        else:
            assert kind == "full_attention", "未知注意力类型"
            y = packed_full(norm, w, prefix + "self_attn.", pack, phase, mesh.train_ar, backend)
        y = _exchange(y, mesh, False)
        x, norm = skip(x, y, w[prefix + "post_attention_layernorm.weight"], mesh)
        if pack.prefill is not None:
            contribution = experts(norm, mesh, i, switch=None, peer=None, decode=False)
        else:
            local = _exchange(norm[0], mesh, True)
            if torch.is_grad_enabled():
                routed = compact_routed(local, mesh.shards[i], mesh.grad, mesh.side, mesh.train_ar, stats)
            else:
                # 冻结旧策略时不存激活，跳过每层读取有效行数的主机同步。
                routed = fast_routed(local, mesh.shards[i], mesh.grad, mesh.side, mesh.train_ar)
            contribution = _exchange(routed, mesh, False).unsqueeze(0)
        key = "norm.weight" if i + 1 == len(kinds) else f"layers.{i + 1}.input_layernorm.weight"
        x, norm = skip(x, contribution, w[key], mesh)
    return norm[0]

@torch.no_grad()
def packed_logpi(pack: PackedBatch, w: Weights, cfg: dict, mesh: Mesh, backend: str = "auto",
                 temperature: float = 1.0) -> Tensor:
    """背景：同一批回答可触发多次更新。前因：采样概率不能代替更新前的训练策略。
    过程：沿用整包前向和回答前驱，只求选中词概率。后果：反传与冻结结果逐词同序。"""
    from b300_grpo_head import selected_logpi
    hidden = pack.gather(packed_hidden(pack, w, cfg, mesh, backend))
    return selected_logpi(hidden, w["lm_head.weight"], pack.response_labels, mesh.group, temperature, mesh.head_lib)

def packed_backward(pack: PackedBatch, w: Weights, cfg: dict, mesh: Mesh, total_tokens: int | None = None,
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
        hidden = pack.gather(packed_hidden(pack, w, cfg, mesh, backend, stats))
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
