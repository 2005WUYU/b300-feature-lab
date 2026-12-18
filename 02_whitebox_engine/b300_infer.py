"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：Qwen3.5的4B文本模型有24层DeltaNet和8层完整注意力。
前因：权重加载错误与低精度误差都能导致下一Token分布漂移。
过程：单卡直读文本权重，以BF16执行无填充的稠密Prefill，最后一步对照Transformers。
后果：单卡保留数值参考，TP4共用主干，采样时按层复用卷积、DeltaNet和KV缓存。
"""

import argparse
import json
from pathlib import Path

from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from fla.modules.fused_norm_gate import rms_norm_gated
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from safetensors import safe_open
import torch
import torch.nn.functional as F

from ablation import DENSE
from b300_rl import CAPACITY
from b300_tp import PREFIX, embed, exchange
from b300_decode import DecodePlan
from b300_decode_ab import project_ab
from b300_decode_delta import decode_conv_delta, decode_delta
from b300_decode_attn import decode_attn
from b300_attention import Attention, attend
from b300_fusion import Fusion, gates as delta_gates, phase as head_phase
from b300_mlp import Plan, mlp
from b300_linear import Projections, linear, pack_input
from prepare_assets import LAB

VOCAB = 248320
HEADS = 16
HEAD = 256
ROTARY = 64
LINEAR_HEAD = 128
KEY_HEADS = 16
VALUE_HEADS = 32
KEYS = KEY_HEADS * LINEAR_HEAD
VALUES = VALUE_HEADS * LINEAR_HEAD
DENSE_WIDTH = 2560
DENSE_MLP = 9216
DENSE_LAYERS = 32
DENSE_KV = 4
EPS = 1e-6
THETA = 10_000_000
Weights = dict[str, torch.Tensor]
Cache = dict[str, tuple[torch.Tensor, torch.Tensor]]


def load_text(folder: Path, device: torch.device) -> tuple[dict, Weights]:
    """背景：4B文本主干有426个张量，两个35B各有693个。
    前因：视觉与MTP权重不参与文本前向，35B的输出词表与嵌入分别存储。
    过程：按索引逐个打开分片，只取文本键，统一衰减和门控归一化的FP32权重。
    后果：4B输出投影复用同一显存地址，35B保留独立权重，异常格式立即失败。
    """
    cfg = json.loads((folder / "config.json").read_text())["text_config"]
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    assert cfg["vocab_size"] == VOCAB and cfg["head_dim"] == HEAD, "词表或FullAttention头宽偏离Qwen3.5契约"
    assert cfg["rms_norm_eps"] == EPS and cfg["attn_output_gate"], "归一化常量或注意力输出门控不匹配"
    rope = cfg["rope_parameters"]
    assert rope["rope_theta"] == THETA and HEAD * rope["partial_rotary_factor"] == ROTARY, "仅旋转每头前64维"
    assert cfg["linear_key_head_dim"] == cfg["linear_value_head_dim"] == LINEAR_HEAD, "线性注意力每头必须128维"
    assert (cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]) == (KEY_HEADS, VALUE_HEADS), "QK与V头数不匹配"
    assert cfg["linear_conv_kernel_dim"] == 4, "DeltaNet因果卷积需连续4个Token"
    by_file: dict[str, list[str]] = {}
    for key, name in index.items():
        if key.startswith(PREFIX) or key == "lm_head.weight":
            assert Path(name).name == name and name.endswith(".safetensors"), "只允许分片索引中的本地安全张量文件"
            by_file.setdefault(name, []).append(key)
    weights = {}
    for name, keys in by_file.items():
        with safe_open(folder / name, framework="pt", device=device.index) as shard:
            for key in keys:
                logical = key.removeprefix(PREFIX)
                value = shard.get_tensor(key)  # [N,H | 8192,2048或8192,2560 | bf16或fp32 | 文件行主序]
                assert value.dtype in (torch.bfloat16, torch.float32), f"{key}为{value.dtype}，禁止INT8与FP64权重"
                if logical.endswith(("linear_attn.A_log", "linear_attn.norm.weight")):
                    value = value.float()  # [V或D | 32或128 | fp32 | 连续]
                weights[logical] = value
    tied = cfg.get("tie_word_embeddings", False)
    assert ("lm_head.weight" in weights) != tied, "独立输出头与共享词表标记冲突"
    assert len(weights) == (426 if tied else 693), "文本张量数量不匹配，检查缺片或模型版本"
    if tied:
        weights["lm_head.weight"] = weights["embed_tokens.weight"]  # [V,H | 248320,2560 | bf16 | 共享存储]
    return cfg, weights


def rms(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """背景：普通RMSNorm的零权重表示单位增益。
    前因：把零权重直接相乘会把整行归零。
    过程：沿最后一维用FP32算均方与倒数平方根，再乘1加权重。
    后果：只在最后回写BF16，DeltaNet内部使用另一种归一化。
    """
    assert x.dtype == torch.bfloat16 and x.shape[-1] == weight.numel(), "普通RMSNorm末维必须与权重相同"
    values = x.float()  # [B,T,H | 1,16,2560或每头256 | fp32 | 末维连续]
    scale = torch.rsqrt(values.square().mean(-1, keepdim=True) + EPS)  # [B,T,1 | 1,16,1 | fp32 | 末维广播]
    return (values * scale * (1.0 + weight.float())).to(x.dtype)


def delta(x: torch.Tensor, w: Weights, prefix: str, cache: Cache | None,
          decode: bool, projections: Projections | None = None, fusion: Fusion | None = None,
          step: DecodePlan | None = None, out_ar: object | None = None) -> torch.Tensor:
    """背景：1条16个Token的输入投影后每行有8192个通道。
    前因：卷积按通道独立执行，Q与K各占2048个通道，V占4096个。
    过程：先卷积再三段切分，复制QK头匹配32个V头，按FP32衰减系数更新状态。
    后果：每头128维的输出经带SiLU门的非零中心RMSNorm后再投影。
    """
    batch, tokens, _ = x.shape
    common = pack_input(x, projections) if projections and projections.reuse else None
    qkv = linear(x, w, prefix + "in_proj_qkv.weight", projections, common)  # [B,T,2K+V | 1,16,8192 | bf16 | 末维连续]
    kernel = w[prefix + "conv1d.weight"][:, 0, :]  # [C,S | 8192,4 | bf16 | 行主序]
    pair = None
    if decode and step is not None and step.ab is not None:
        pair = project_ab(x, w[prefix + "in_proj_a.weight"], w[prefix + "in_proj_b.weight"], step.ab)
    if decode and step is not None and step.delta is not None and step.delta.conv:
        if pair is None:
            pair = F.linear(x, w[prefix + "in_proj_a.weight"]), F.linear(x, w[prefix + "in_proj_b.weight"])
        z = linear(x, w, prefix + "in_proj_z.weight", projections, common)  # [B,T,V | 64,1,1024 | bf16 | 值头连续]
        combined = decode_conv_delta(qkv, cache[prefix][0], kernel, pair[0], pair[1], w[prefix + "dt_bias"],
                                     w[prefix + "A_log"], z, w[prefix + "norm.weight"], cache[prefix][1], step.delta)
        return linear(combined, w, prefix + "out_proj.weight", projections)
    channels = qkv.transpose(1, 2)  # [B,C,T | 1,8192,16 | bf16 | 通道连续]
    if decode:
        mixed = causal_conv1d_update(channels, cache[prefix][0], kernel, activation="silu")
    else:
        mixed = causal_conv1d_fn(channels, kernel, activation="silu")  # [B,C,T | 1,8192,16 | bf16 | 通道连续]
    heads = w[prefix + "A_log"].numel()
    half = heads // 2
    width = half * LINEAR_HEAD
    token_rows = mixed.transpose(1, 2)  # [B,T,C | 1,16,8192 | bf16 | 末维连续]
    if decode and step is not None and step.delta is not None:
        if pair is None:
            pair = F.linear(x, w[prefix + "in_proj_a.weight"]), F.linear(x, w[prefix + "in_proj_b.weight"])
        z = linear(x, w, prefix + "in_proj_z.weight", projections, common)  # [B,T,V | 64,1,1024 | bf16 | 值头连续]
        combined = decode_delta(token_rows, pair[0], pair[1], w[prefix + "dt_bias"], w[prefix + "A_log"],
                                z, w[prefix + "norm.weight"], cache[prefix][1], step.delta)
        return linear(combined, w, prefix + "out_proj.weight", projections)
    q, k, v = token_rows.split((width, width, 2 * width), dim=-1)  # [B,T,K或V | 1,16,2048或4096 | bf16 | 三段视图]
    q = q.reshape(batch, tokens, half, LINEAR_HEAD)  # [B,T,N,D | 1,16,16,128 | bf16 | 头维连续]
    k = k.reshape(batch, tokens, half, LINEAR_HEAD)  # [B,T,N,D | 1,16,16,128 | bf16 | 头维连续]
    v = v.reshape(batch, tokens, heads, LINEAR_HEAD)  # [B,T,N,D | 1,16,32,128 | bf16 | 头维连续]
    if fusion is not None and fusion.gates:
        a = pair[0] if pair is not None else F.linear(x, w[prefix + "in_proj_a.weight"])
        b = pair[1] if pair is not None else F.linear(x, w[prefix + "in_proj_b.weight"])
        q, k, g, beta = delta_gates(token_rows, a, b, w[prefix + "dt_bias"], w[prefix + "A_log"], fusion)
    else:
        q = q.repeat_interleave(2, dim=2)  # [B,T,N,D | 1,16,32,128 | bf16 | 相邻头复制]
        k = k.repeat_interleave(2, dim=2)  # [B,T,N,D | 1,16,32,128 | bf16 | 相邻头复制]
        a = pair[0] if pair is not None else F.linear(x, w[prefix + "in_proj_a.weight"])  # [B,T,N | 1,16,32 | bf16 | 头连续]
        beta = (pair[1] if pair is not None else F.linear(x, w[prefix + "in_proj_b.weight"])).sigmoid()  # [B,T,N | 1,16,32 | bf16 | 头连续]
        g = -w[prefix + "A_log"].exp() * F.softplus(a.float() + w[prefix + "dt_bias"])  # [B,T,N | 1,16,32 | fp32 | 头连续]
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
    out = out.reshape(-1, LINEAR_HEAD)  # [BTN,D | 512,128 | bf16 | 行主序]
    z = linear(x, w, prefix + "in_proj_z.weight", projections, common)  # [B,T,V | 1,16,4096 | bf16 | 末维连续]
    gates = z.reshape(-1, LINEAR_HEAD)  # [BTN,D | 512,128 | bf16 | 行主序]
    norm = w[prefix + "norm.weight"]  # [D | 128 | fp32 | 连续]
    assert norm.dtype == torch.float32 and norm.numel() == LINEAR_HEAD, "门控归一化直接乘128维FP32权重，禁止加1"
    gated = rms_norm_gated(out, gates, norm, None, activation="silu", eps=EPS)  # [BTN,D | 512,128 | bf16 | 行主序]
    combined = gated.reshape(batch, tokens, 2 * width)  # [B,T,V | 1,16,4096 | bf16 | 末维连续]
    if out_ar is not None and projections is None:
        return out_ar.project(combined, w[prefix + "out_proj.weight"])
    return linear(combined, w, prefix + "out_proj.weight", projections)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """背景：每个256维头只旋转前64维。
    前因：若交换全部128维半头，会把无需编码的192维混进旋转。
    过程：前64维拆成两个32维分量，应用旋转矩阵，其余值直接拼回。
    后果：每个位置仍保留完整256维，Q与K使用相同相位。
    """
    front, tail = x.split((ROTARY, HEAD - ROTARY), dim=-1)  # [B,N,T,D | 1,16,16,64或192 | bf16 | 头内视图]
    left, right = front.chunk(2, dim=-1)  # [B,N,T,D/2 | 1,16,16,32 | bf16 | 头内视图]
    twisted = torch.cat((-right, left), dim=-1)  # [B,N,T,R | 1,16,16,64 | bf16 | 头内连续]
    return torch.cat((front * cos + twisted * sin, tail), dim=-1)  # [B,N,T,D | 1,16,16,256 | bf16 | 头内连续]


def full_attention(x: torch.Tensor, w: Weights, prefix: str, cos: torch.Tensor, sin: torch.Tensor,
                   cache: Cache | None, position: torch.Tensor | None,
                   projections: Projections | None = None, fusion: Fusion | None = None,
                   prefill: Attention | None = None, gate_first: bool = False,
                   step: DecodePlan | None = None, out_ar: object | None = None, capacity: int = CAPACITY) -> torch.Tensor:
    """背景：Q投影每头512维，前256维是查询，后256维是输出门。
    前因：先在整行对半切分会把不同头的门与查询混合。
    过程：逐头分离并归一化Q与K，做部分旋转和因果注意力，再乘原始门的Sigmoid。
    后果：16个头合成4096维，最后投影回残差宽度。
    """
    batch, tokens, _ = x.shape
    common = pack_input(x, projections) if projections and projections.reuse else None
    projected = linear(x, w, prefix + "q_proj.weight", projections, common)  # [B,T,2ND | 1,16,8192 | bf16 | 逐头交错]
    heads = projected.size(-1) // (HEAD * 2)
    per_head = projected.view(batch, tokens, heads, HEAD * 2)  # [B,T,N,2D | 1,16,16,512 | bf16 | 末维连续]
    q, gate = per_head.chunk(2, dim=-1)  # [B,T,N,D | 1,16,16,256 | bf16 | 头步长512]
    k = linear(x, w, prefix + "k_proj.weight", projections, common)  # [B,T,KD | 1,16,1024 | bf16 | 末维连续]
    v = linear(x, w, prefix + "v_proj.weight", projections, common)  # [B,T,KD | 1,16,1024 | bf16 | 末维连续]
    k = k.view(batch, tokens, -1, HEAD)  # [B,T,K,D | 1,16,4,256 | bf16 | 头内连续]
    v = v.view(batch, tokens, -1, HEAD)  # [B,T,K,D | 1,16,4,256 | bf16 | 头内连续]
    if fusion is not None and fusion.phase:
        q, k = head_phase(projected, k, w[prefix + "q_norm.weight"], w[prefix + "k_norm.weight"], cos, sin, fusion)
    else:
        q = rms(q, w[prefix + "q_norm.weight"]).transpose(1, 2)  # [B,N,T,D | 1,16,16,256 | bf16 | 头内连续]
        k = rms(k, w[prefix + "k_norm.weight"]).transpose(1, 2)  # [B,K,T,D | 1,4,16,256 | bf16 | 头内连续]
        q = rotate(q, cos, sin)  # [B,N,T,D | 1,16,16,256 | bf16 | 头内连续]
        k = rotate(k, cos, sin)  # [B,K,T,D | 1,4,16,256 | bf16 | 头内连续]
    v = v.transpose(1, 2)  # [B,K,T,D | 1,4,16,256 | bf16 | 头内连续]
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
            return linear(joined, w, prefix + "o_proj.weight", projections)
        else:
            keys.index_copy_(2, position, k)
            values.index_copy_(2, position, v)
            k, v = keys, values
            mask = torch.arange(capacity, device=x.device) <= position  # [T | 256或512或768 | bool | 屏蔽未写入位置]
            mask = mask[None, None, None, :]  # [B,H,Q,T | 1,1,1,256或512或768 | bool | 广播]
    # 手写预填充核只支持256词，长提示回到因果SDPA，单步解码独立使用完整缓存。
    if prefill is not None and position is None and 1 < tokens <= 256:
        attention = attend(q, k, v, prefill)
    else:
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=tokens > 1, enable_gqa=True)
    output = attention.transpose(1, 2)  # [B,T,N,D | 1,16,16,256 | bf16 | 头内连续]
    # 同精度乘法将连续的门放在左边，可改变逐元素核选择的输出步长，避免后续重排。
    if gate_first and tokens > 1:
        assert not torch.is_grad_enabled(), "门优先布局仅用于采样预填充对照"
        weighted = gate.sigmoid() * output  # [B,T,N,D | 64,141,4,256 | bf16 | 词优先]
    else:
        weighted = output * gate.sigmoid()  # [B,T,N,D | 1,16,16,256 | bf16 | 头内连续]
    joined = weighted.reshape(batch, tokens, heads * HEAD)  # [B,T,ND | 1,16,4096 | bf16 | 行主序]
    if out_ar is not None and projections is None:
        return out_ar.project(joined, w[prefix + "o_proj.weight"])
    return linear(joined, w, prefix + "o_proj.weight", projections)


def dense_hidden(ids: torch.Tensor, w: Weights, cfg: dict, group: torch.distributed.ProcessGroup | None = None,
                 cache: Cache | None = None, position: torch.Tensor | None = None,
                 plan: Plan | Projections | None = None, switch: tuple | None = None) -> torch.Tensor:
    """背景：4B有32层，每4层依次执行3次DeltaNet和1次FullAttention。
    前因：35B每层需要专家路由，不能进入此稠密MLP路径。
    过程：先校验结构，再按真实顺序执行两次归一化、子层与残差相加。
    后果：只返回隐藏状态，调用者自行选择需要投影的Token以限制词表显存。
    """
    assert cfg["model_type"] == "qwen3_5_text" and cfg["hidden_size"] == DENSE_WIDTH, "只支持4B稠密文本主干"
    assert cfg["intermediate_size"] == DENSE_MLP and cfg["num_key_value_heads"] == DENSE_KV, "4B要求9216维MLP和4个KV头"
    assert cfg["layer_types"] == (["linear_attention"] * 3 + ["full_attention"]) * (DENSE_LAYERS // 4), "注意力顺序必须为3比1"
    assert ids.ndim == 2 and ids.size(1) and ids.dtype == torch.long, "只接受非空无填充的二维Token编号"
    assert position is None or (ids.size(1) == 1 and cache and position.shape == (1,)), "单步需要有效缓存及1个位置"
    assert cache is None or (ids.size(1) <= cfg.get("capacity", CAPACITY) and not torch.is_grad_enabled()), "缓存只用于限长采样"
    x = embed(ids, w["embed_tokens.weight"], group)  # [B,T,H | 1,16,2560 | bf16 | 末维连续]
    frequencies = torch.arange(0, ROTARY, 2, device=x.device, dtype=torch.float32)  # [R/2 | 32 | fp32 | 连续]
    inv = 1.0 / (THETA ** (frequencies / ROTARY))  # [R/2 | 32 | fp32 | 连续]
    positions = torch.arange(ids.size(1), dtype=torch.float32, device=x.device) if position is None else position.float()
    angles = torch.outer(positions, inv)  # [T,R/2 | 16,32 | fp32 | 行主序]
    phase = torch.cat((angles, angles), dim=-1)  # [T,R | 16,64 | fp32 | 末维连续]
    cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)  # [T,R | 16,64 | bf16 | 广播]
    projections = plan if isinstance(plan, Projections) else None
    for layer, kind in enumerate(cfg["layer_types"]):
        prefix = f"layers.{layer}."
        norm = rms(x, w[prefix + "input_layernorm.weight"])  # [B,T,H | 1,16,2560 | bf16 | 末维连续]
        norm = exchange(norm, group, True)
        if kind == "linear_attention":
            projected = delta(norm, w, prefix + "linear_attn.", cache, position is not None, projections)
        else:
            projected = full_attention(norm, w, prefix + "self_attn.", cos, sin, cache, position, projections,
                                       prefill=cfg.get("prefill_attention"), gate_first=cfg.get("gate_first", False),
                                       capacity=cfg.get("capacity", CAPACITY))
        x = x + exchange(projected, group, False, switch)
        norm = rms(x, w[prefix + "post_attention_layernorm.weight"])  # [B,T,H | 1,16,2560 | bf16 | 末维连续]
        norm = exchange(norm, group, True)
        if not isinstance(plan, Plan):
            common = pack_input(norm, projections) if projections and projections.reuse else None
            gate = F.silu(linear(norm, w, prefix + "mlp.gate_proj.weight", projections, common))  # [B,T,I | 64,1,2304 | bf16 | TP4列分片]
            up = linear(norm, w, prefix + "mlp.up_proj.weight", projections, common)  # [B,T,I | 64,1,2304 | bf16 | TP4列分片]
            down = linear(gate * up, w, prefix + "mlp.down_proj.weight", projections)  # [B,T,H | 64,1,2560 | bf16 | 部分和]
        else:
            down = mlp(norm, prefix, plan)
        x = x + exchange(down, group, False, switch)
    return rms(x, w["norm.weight"])


if __name__ == "__main__":
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

    parser = argparse.ArgumentParser(description="用本地4B权重对照最后位置的全部248320个logits")
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--prompt", action="append", help="可重复传入多条独立的无填充输入")
    args = parser.parse_args()
    folder = args.model_dir
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    prompts = args.prompt or ["1", "Using 3, 7, 9, make 30.", "3 + 7 = 10. " * 8]
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.inference_mode():
        config, weights = load_text(folder, device)
        assert config["model_type"] == "qwen3_5_text", "此入口仅核对4B稠密基座"
        assert weights["lm_head.weight"] is weights["embed_tokens.weight"], "共享词表不得分配第二份权重"
        text_cfg = Qwen3_5TextConfig.from_pretrained(folder, local_files_only=True)
        official = Qwen3_5ForCausalLM.from_pretrained(
            folder, config=text_cfg, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map={"": device},
        ).eval()
        # 背景：24层各有32个A_log和128个norm权重，共3840个原生FP32元素。
        # 前因：统一BF16加载时其中的归一化值会发生舍入，转换回FP32也无法恢复。
        # 过程：先保留默认BF16参考，再独立从文件重读全部FP32参数，仅替换参考端对应权重。
        # 后果：分别报告跨精度差异与同精度实现误差，后者必须小于1e-3。
        inputs = [tokenizer(p, return_tensors="pt").input_ids.to(device) for p in prompts]
        bf16_refs = [official(ids, use_cache=False, logits_to_keep=1).logits.float() for ids in inputs]
        restored = {}
        for path in sorted(folder.glob("*.safetensors")):
            with safe_open(path, framework="pt", device=device.index) as shard:
                for name in shard.keys():
                    if name.startswith(PREFIX) and shard.get_slice(name).get_dtype() == "F32":
                        assert name.endswith(("linear_attn.A_log", "linear_attn.norm.weight")), "发现未知FP32层"
                        restored[name.removeprefix(PREFIX)] = shard.get_tensor(name)  # [N | 32或128 | fp32 | 独立存储]
        assert len(restored) == 48, "4B原始检查点的24层各需两项FP32参数"
        state = official.model.state_dict()
        state.update(restored)
        official.model.load_state_dict(state, strict=True, assign=True)
        for ids, cast in zip(inputs, bf16_refs, strict=True):
            hidden = dense_hidden(ids, weights, config)  # [B,T,H | 1,16,2560 | bf16 | 末维连续]
            last = hidden[:, -1:, :]  # [B,1,H | 1,1,2560 | bf16 | 末维连续]
            logits = F.linear(last, weights["lm_head.weight"]).float()  # [B,1,V | 1,1,248320 | fp32 | 词表连续]
            reference = official(ids, use_cache=False, logits_to_keep=1).logits.float()  # [B,1,V | 1,1,248320 | fp32 | 词表连续]
            error = (reference - logits).abs().max().item()
            print(json.dumps({"tokens": ids.size(1), "vocab": logits.size(-1), "native_max_abs_error": error,
                              "bf16_cast_max_delta": (cast - logits).abs().max().item(),
                              "next_token": logits.argmax(-1).item(), "reference_token": reference.argmax(-1).item()}))
            assert error < 1e-3, "原始精度下白盒与官方最后位置logits最大绝对误差须小于1e-3"
