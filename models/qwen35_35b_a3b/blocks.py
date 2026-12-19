"""【建议Review阅读顺序第7/17步】四卡文本主干的归一化、旋转、门控递推和分组查询注意力。
背景：每四层有三层线性注意力和一层完整注意力，各卡只处理本地头。
前因：线性头的非零中心门控归一化与其余零中心RMSNorm不能混用。
过程：按本地投影切出头序，预填按需保存状态，解码按原地址更新。
后果：训练保留可导投影，采样可独立选择融合核。
"""
from collections.abc import Callable

import torch
import torch.nn.functional as F

from rl_runtime import PackedBatch
from . import Cache, Weights, QWEN35_SPEC
from .decode import DecodePlan, project_ab
from .decode_state import decode_attn, decode_conv_delta, decode_delta
from .fusion import Fusion, gates as delta_gates, phase as head_phase

VOCAB = QWEN35_SPEC.vocab_size
CAPACITY = QWEN35_SPEC.max_context
HEAD, ROTARY, LINEAR_HEAD = 256, 64, 128
EPS = 1e-6
THETA = 10_000_000
Attention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def rms(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """背景：普通RMSNorm零权重表示单位增益。前因：直接乘零会清空整行。
    过程：用FP32求末维均方的倒数平方根，再乘1加权重。后果：最后才回写BF16，DeltaNet另用门控归一化。"""
    assert x.dtype == torch.bfloat16 and x.shape[-1] == weight.numel(), "普通RMSNorm末维必须与权重相同"
    values = x.float()  # [B,T,H | 1,16,2048或每头256 | fp32 | 末维连续]
    scale = torch.rsqrt(values.square().mean(-1, keepdim=True) + EPS)  # [B,T,1 | 1,16,1 | fp32 | 末维广播]
    return (values * scale * (1.0 + weight.float())).to(x.dtype)


def delta(x: torch.Tensor, w: Weights, prefix: str, cache: Cache | None,
          decode: bool, fusion: Fusion | None = None,
          step: DecodePlan | None = None, out_ar: object | None = None) -> torch.Tensor:
    """背景：TP4本卡每行有2048个卷积通道。
    前因：卷积按通道独立执行，Q与K各占512个通道，V占1024个。
    过程：先卷积再三段切分，复制QK头匹配8个V头，按FP32衰减系数更新状态。
    后果：每头128维的输出经带SiLU门的非零中心RMSNorm后再投影。
    """
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from fla.modules.fused_norm_gate import rms_norm_gated
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    batch, tokens, _ = x.shape
    qkv = F.linear(x, w[prefix + "in_proj_qkv.weight"])  # [B,T,2K+V | 1,16,2048 | bf16 | 末维连续]
    kernel = w[prefix + "conv1d.weight"][:, 0, :]  # [C,S | 2048,4 | bf16 | 行主序]
    pair = None
    if decode and step is not None and step.ab is not None:
        pair = project_ab(x, w[prefix + "in_proj_a.weight"], w[prefix + "in_proj_b.weight"], step.ab)
    if decode and step is not None and step.delta is not None and step.delta.conv:
        if pair is None:
            pair = F.linear(x, w[prefix + "in_proj_a.weight"]), F.linear(x, w[prefix + "in_proj_b.weight"])
        z = F.linear(x, w[prefix + "in_proj_z.weight"])  # [B,T,V | 64,1,1024 | bf16 | 值头连续]
        combined = decode_conv_delta(qkv, cache[prefix][0], kernel, pair[0], pair[1], w[prefix + "dt_bias"],
                                     w[prefix + "A_log"], z, w[prefix + "norm.weight"], cache[prefix][1], step.delta)
        return F.linear(combined, w[prefix + "out_proj.weight"])
    channels = qkv.transpose(1, 2)  # [B,C,T | 1,2048,16 | bf16 | 通道连续]
    if decode:
        mixed = causal_conv1d_update(channels, cache[prefix][0], kernel, activation="silu")
    else:
        mixed = causal_conv1d_fn(channels, kernel, activation="silu")  # [B,C,T | 1,2048,16 | bf16 | 通道连续]
    heads = w[prefix + "A_log"].numel()
    half = heads // 2
    width = half * LINEAR_HEAD
    token_rows = mixed.transpose(1, 2)  # [B,T,C | 1,16,2048 | bf16 | 末维连续]
    if decode and step is not None and step.delta is not None:
        if pair is None:
            pair = F.linear(x, w[prefix + "in_proj_a.weight"]), F.linear(x, w[prefix + "in_proj_b.weight"])
        z = F.linear(x, w[prefix + "in_proj_z.weight"])  # [B,T,V | 64,1,1024 | bf16 | 值头连续]
        combined = decode_delta(token_rows, pair[0], pair[1], w[prefix + "dt_bias"], w[prefix + "A_log"],
                                z, w[prefix + "norm.weight"], cache[prefix][1], step.delta)
        return F.linear(combined, w[prefix + "out_proj.weight"])
    q, k, v = token_rows.split((width, width, 2 * width), dim=-1)  # [B,T,K或V | 1,16,512或1024 | bf16 | 三段视图]
    q = q.reshape(batch, tokens, half, LINEAR_HEAD)  # [B,T,N,D | 1,16,4,128 | bf16 | 头维连续]
    k = k.reshape(batch, tokens, half, LINEAR_HEAD)  # [B,T,N,D | 1,16,4,128 | bf16 | 头维连续]
    v = v.reshape(batch, tokens, heads, LINEAR_HEAD)  # [B,T,N,D | 1,16,8,128 | bf16 | 头维连续]
    if fusion is not None and fusion.gates:
        a = pair[0] if pair is not None else F.linear(x, w[prefix + "in_proj_a.weight"])
        b = pair[1] if pair is not None else F.linear(x, w[prefix + "in_proj_b.weight"])
        q, k, g, beta = delta_gates(token_rows, a, b, w[prefix + "dt_bias"], w[prefix + "A_log"], fusion)
    else:
        q = q.repeat_interleave(2, dim=2)  # [B,T,N,D | 1,16,8,128 | bf16 | 相邻头复制]
        k = k.repeat_interleave(2, dim=2)  # [B,T,N,D | 1,16,8,128 | bf16 | 相邻头复制]
        a = pair[0] if pair is not None else F.linear(x, w[prefix + "in_proj_a.weight"])
        beta = (pair[1] if pair is not None else F.linear(x, w[prefix + "in_proj_b.weight"])).sigmoid()
        g = -w[prefix + "A_log"].exp() * F.softplus(a.float() + w[prefix + "dt_bias"])  # [B,T,N | 1,16,8 | fp32 | 头连续]
    if decode:
        out, state = fused_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=cache[prefix][1],
                                                       output_final_state=True, use_qk_l2norm_in_kernel=True)
        cache[prefix][1].copy_(state)
    else:
        out, state = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, output_final_state=cache is not None,
                                            use_qk_l2norm_in_kernel=True)
        if cache is not None:
            # 宽4的因果卷积只需保留上次的3个位置，保存卷积前投影。图复用原始地址。
            past = F.pad(channels, (max(0, 3 - tokens), 0))[:, :, -3:].contiguous()
            if prefix not in cache:
                cache[prefix] = (past, state)
            else:
                cache[prefix][0].copy_(past)
                cache[prefix][1].copy_(state)
    out = out.reshape(-1, LINEAR_HEAD)  # [BTN,D | 128,128 | bf16 | 行主序]
    z = F.linear(x, w[prefix + "in_proj_z.weight"])  # [B,T,V | 1,16,1024 | bf16 | 末维连续]
    gates = z.reshape(-1, LINEAR_HEAD)  # [BTN,D | 128,128 | bf16 | 行主序]
    norm = w[prefix + "norm.weight"]  # [D | 128 | fp32 | 连续]
    assert norm.dtype == torch.float32 and norm.numel() == LINEAR_HEAD, "门控归一化直接乘128维FP32权重，禁止加1"
    gated = rms_norm_gated(out, gates, norm, None, activation="silu", eps=EPS)  # [BTN,D | 128,128 | bf16 | 行主序]
    combined = gated.reshape(batch, tokens, 2 * width)  # [B,T,V | 1,16,1024 | bf16 | 末维连续]
    if out_ar is not None:
        return out_ar.project(combined, w[prefix + "out_proj.weight"])
    return F.linear(combined, w[prefix + "out_proj.weight"])


def rotary_phase(x: torch.Tensor, position: torch.Tensor | None, capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
    """背景：64行单步可各有1个位置。前因：直接广播二维相位会将64行误作64个词。
    过程：按行限制位置并复制32个角度，补齐头轴和词轴。后果：逐行只跨头广播，共享位置仍用二维相位。"""
    freq = torch.arange(0, ROTARY, 2, dtype=torch.float32, device=x.device)  # [R/2 | 32 | fp32 | 连续]
    per_row = position is not None and position.numel() > 1
    if position is None:
        positions = torch.arange(x.size(1), dtype=torch.float32, device=x.device)  # [T | 141 | fp32 | 连续]
    else:
        positions = position.clamp(0, capacity - 1).float() if per_row else position.float()  # [B | 64或1 | fp32 | 连续]
    angles = torch.outer(positions, 1.0 / (THETA ** (freq / ROTARY)))  # [B或T,R/2 | 64,32 | fp32 | 行主序]
    phase = torch.cat((angles, angles), dim=-1)  # [B或T,R | 64,64 | fp32 | 两半旋转]
    if per_row:
        phase = phase[:, None, None, :]  # [B,1,1,R | 64,1,1,64 | fp32 | 头轴广播]
    return phase.cos().to(x.dtype), phase.sin().to(x.dtype)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """背景：每头只旋转前64维。前因：交换全部半头会混入无需编码的192维。
    过程：前64维拆成两个32维分量旋转并拼回。后果：Q与K使用相同相位并保留完整256维。"""
    front, tail = x.split((ROTARY, HEAD - ROTARY), dim=-1)  # [B,N,T,D | 1,4,16,64或192 | bf16 | 头内视图]
    left, right = front.chunk(2, dim=-1)  # [B,N,T,D/2 | 1,16,4,32 | bf16 | 头内视图]
    twisted = torch.cat((-right, left), dim=-1)  # [B,N,T,R | 1,16,4,64 | bf16 | 头内连续]
    return torch.cat((front * cos + twisted * sin, tail), dim=-1)  # [B,N,T,D | 1,4,16,256 | bf16 | 头内连续]


def full_attention(x: torch.Tensor, w: Weights, prefix: str, cos: torch.Tensor, sin: torch.Tensor,
                   cache: Cache | None, position: torch.Tensor | None,
                   fusion: Fusion | None = None,
                   prefill: Attention | None = None, gate_first: bool = False,
                   step: DecodePlan | None = None, out_ar: object | None = None, capacity: int = CAPACITY) -> torch.Tensor:
    """背景：每头交错存放256维查询与256维门。前因：整行对半切分会混合各头。
    过程：逐头归一化并旋转QK，按行更新缓存并计算因果注意力。后果：乘门的Sigmoid后投影回残差宽度。"""
    batch, tokens, _ = x.shape
    projected = F.linear(x, w[prefix + "q_proj.weight"])  # [B,T,2ND | 1,16,2048 | bf16 | 逐头交错]
    heads = projected.size(-1) // (HEAD * 2)
    per_head = projected.view(batch, tokens, heads, HEAD * 2)  # [B,T,N,2D | 1,16,4,512 | bf16 | 末维连续]
    q, gate = per_head.chunk(2, dim=-1)  # [B,T,N,D | 1,16,4,256 | bf16 | 头步长512]
    k = F.linear(x, w[prefix + "k_proj.weight"])  # [B,T,KD | 1,16,256 | bf16 | 末维连续]
    v = F.linear(x, w[prefix + "v_proj.weight"])  # [B,T,KD | 1,16,256 | bf16 | 末维连续]
    k = k.view(batch, tokens, -1, HEAD)  # [B,T,K,D | 1,16,1,256 | bf16 | 头内连续]
    v = v.view(batch, tokens, -1, HEAD)  # [B,T,K,D | 1,16,1,256 | bf16 | 头内连续]
    if fusion is not None and fusion.phase:
        q, k = head_phase(projected, k, w[prefix + "q_norm.weight"], w[prefix + "k_norm.weight"], cos, sin, fusion)
    else:
        q = rms(q, w[prefix + "q_norm.weight"]).transpose(1, 2)  # [B,N,T,D | 1,4,16,256 | bf16 | 头内连续]
        k = rms(k, w[prefix + "k_norm.weight"]).transpose(1, 2)  # [B,K,T,D | 1,1,16,256 | bf16 | 头内连续]
        q = rotate(q, cos, sin)  # [B,N,T,D | 1,4,16,256 | bf16 | 头内连续]
        k = rotate(k, cos, sin)  # [B,K,T,D | 1,1,16,256 | bf16 | 头内连续]
    v = v.transpose(1, 2)  # [B,K,T,D | 1,1,16,256 | bf16 | 头内连续]
    mask = None
    if cache is not None:
        if prefix not in cache:
            shape = (batch, k.size(1), capacity, HEAD)
            cache[prefix] = (k.new_zeros(shape), v.new_zeros(shape))  # [B,H,T,D | 64,1,256或512或768,256 | bf16 | 静态缓存]
        keys, values = cache[prefix]
        assert keys.size(2) == values.size(2) == capacity and tokens <= capacity, "缓存容量与当前批次不匹配"
        if position is None:
            keys[:, :, :tokens].copy_(k)
            values[:, :, :tokens].copy_(v)
        elif step is not None and step.attn is not None:
            joined = decode_attn(q, k, v, projected, keys, values, position, step.attn)  # [B,T,ND | 64,1,1024 | bf16 | 头内连续]
            return F.linear(joined, w[prefix + "o_proj.weight"])
        elif position.numel() == 1:
            keys.index_copy_(2, position, k)
            values.index_copy_(2, position, v)
            k, v = keys, values
            mask = torch.arange(capacity, device=x.device) <= position  # [T | 256或512或768 | bool | 屏蔽未写入位置]
            mask = mask[None, None, None, :]  # [B,H,Q,T | 1,1,1,256或512或768 | bool | 广播]
        else:
            assert position.shape == (batch,) and tokens == 1, "单步解码每行只能写入一个位置"
            rows = torch.arange(batch, device=x.device)  # [B | 64 | int64 | 连续]
            safe_pos = position.clamp(0, capacity - 1)  # [B | 64 | int64 | 逐行限界]
            valid = (position == safe_pos)[:, None, None]  # [B,1,1 | 64,1,1 | bool | 头和列广播]
            # 位置为-1或8192的行保留边界原值，整行屏蔽，避免无效槽覆盖第0或8191词。
            keys[rows, :, safe_pos, :] = torch.where(valid, k[:, :, 0, :], keys[rows, :, safe_pos, :])  # [B,K,D | 64,1,256 | bf16 | 逐行写回]
            values[rows, :, safe_pos, :] = torch.where(valid, v[:, :, 0, :], values[rows, :, safe_pos, :])  # [B,K,D | 64,1,256 | bf16 | 逐行写回]
            k, v = keys, values
            visible = torch.arange(capacity, device=x.device)[None, :] <= safe_pos[:, None]  # [B,T | 64,8192 | bool | 词连续]
            mask = visible[:, None, None, :] & valid[..., None]  # [B,1,1,T | 64,1,1,8192 | bool | 头轴广播]
    # 手写预填充核只支持256词，长提示回到因果SDPA，单步解码独立使用完整缓存。
    if prefill is not None and position is None and 1 < tokens <= 256:
        attention = prefill(q, k, v)
    else:
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=tokens > 1, enable_gqa=True)
    output = attention.transpose(1, 2)  # [B,T,N,D | 1,16,4,256 | bf16 | 头内连续]
    # 同精度乘法将连续的门放在左边，可改变逐元素核选择的输出步长，避免后续重排。
    if gate_first and tokens > 1:
        assert not torch.is_grad_enabled(), "门优先布局仅用于采样预填充对照"
        weighted = gate.sigmoid() * output  # [B,T,N,D | 64,141,4,256 | bf16 | 词优先]
    else:
        weighted = output * gate.sigmoid()  # [B,T,N,D | 1,16,4,256 | bf16 | 头内连续]
    joined = weighted.reshape(batch, tokens, heads * HEAD)  # [B,T,ND | 1,16,1024 | bf16 | 行主序]
    if out_ar is not None:
        return out_ar.project(joined, w[prefix + "o_proj.weight"])
    return F.linear(joined, w[prefix + "o_proj.weight"])


def varlen_attention(pack: PackedBatch, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     backend: str = "auto") -> torch.Tensor:
    """背景：四个查询头共享一个KV头。前因：FA4要求连续的头维和32位前缀。
    过程：按策略选用FA4或运行时提供的分段因果SDPA。后果：每段只读取自己的历史。
    """
    from rl_runtime.packing import packed_attention

    assert backend in ("auto", "fa4", "sdpa"), "未知注意力实现"
    assert all(t.ndim == 3 and len(t) == len(pack.tokens) and t.size(-1) == HEAD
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
                cu_seqlens_q=pack.cu_seqlens32, cu_seqlens_k=pack.cu_seqlens32,
                max_seqlen_q=pack.max_seqlen, max_seqlen_k=pack.max_seqlen, causal=True)
            return y
    return packed_attention(pack, q, k, v)
