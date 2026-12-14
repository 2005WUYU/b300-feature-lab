"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
背景：两套35B都有40层、256个路由专家、两个KV头和独立词表头。
前因：直接复用4B切分会将一个KV头拆开，也会把路由专家的同一部分重复计算四次。
过程：只读本卡专家，保留完整路由器与按层轮转的共享分支，注意力和词表按TP4分片。
后果：每个角色只保留一个连续权重区，可用同一地址执行预填充、捕获解码和热更新。
"""

import ctypes as ct
from dataclasses import dataclass
import json
from pathlib import Path

from safetensors import safe_open
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ablation import TP
from b300_ep import Exchange, LOCAL, Shard, WIDTH, allocate, bind, count_layout, local, reduce, select, shared
from b300_infer import CAPACITY, EPS, HEAD, PREFIX, ROTARY, THETA, VOCAB, Cache, Weights, delta, full_attention, rms
from b300_ep_grad import fast_routed
from b300_ep_nvfp4 import LayerNvfp4
from b300_decode import DecodePlan
from b300_fusion import Fusion, skip_norm
from b300_norm_grad import TrainNorm
from b300_peer import FusedPeer, Peer, fused_skip, publish
from b300_tp import PER_HEAD, REPLICATED, embed, exchange
from b300_tp import select as split_attention
from b300_train_ar import TrainAllReducePool

SHARD_BYTES = 17372518816
KV = (".self_attn.k_proj.weight", ".self_attn.v_proj.weight")
SENSITIVE = ("linear_attn.A_log", "linear_attn.norm.weight")
PATTERN = ["linear_attention"] * 3 + ["full_attention"]


@dataclass
class Mesh:
    """TP4与EP4共用进程组，组内各层权重视图以及多播缓冲在图重放期间保持有效。"""
    group: dist.ProcessGroup
    shards: list[Shard]
    buffers: dict[int, Exchange]
    method: str = "nccl"
    route: str = "warp"
    training: bool = False
    states: list | None = None
    pair: dist.ProcessGroup | None = None
    fusion: Fusion | None = None
    learn_norm: ct.CDLL | None = None
    side: torch.cuda.Stream | None = None
    peer: Peer | FusedPeer | None = None
    grad: ct.CDLL | None = None
    decode: DecodePlan | None = None
    route_ends: list | None = None
    head_lib: ct.CDLL | None = None
    train_ar: TrainAllReducePool | None = None


def load_parts(folder: Path, rank: int) -> tuple[dict, Weights]:
    """背景：每层专家的前两种矩阵按专家编号连续存放，KV按头连续存放。
    前因：整模型先上卡再切分会在启动时短暂分配超过实际分片四倍的显存。
    过程：在CPU内存映射上取本卡切片，保留两份独立词表，按文件原值升精度。
    后果：每卡40组本地专家、10个共享专家，视图只在打包时传入显存。
    """
    cfg = json.loads((folder / "config.json").read_text())["text_config"]
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    assert cfg["model_type"] == "qwen3_5_moe_text" and cfg["layer_types"] == PATTERN * 10, "需要两种35B之一"
    assert cfg["hidden_size"] == WIDTH and cfg["num_key_value_heads"] == 2 and cfg["head_dim"] == HEAD, "头维度错误"
    assert cfg["num_experts"] == 256 and cfg["num_experts_per_tok"] == 8 and cfg["moe_intermediate_size"] == 512, "专家配置错误"
    assert (cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]) == (16, 32), "DeltaNet分片错误"
    assert cfg["linear_key_head_dim"] == cfg["linear_value_head_dim"] == 128 and cfg["linear_conv_kernel_dim"] == 4, "线性头配置错误"
    assert cfg["num_attention_heads"] == 16 and cfg["shared_expert_intermediate_size"] == 512, "查询头或共享专家配置错误"
    assert cfg["vocab_size"] == VOCAB and not cfg.get("tie_word_embeddings", False), "35B词表头必须独立"
    assert cfg["rms_norm_eps"] == EPS and cfg["rope_parameters"]["rope_theta"] == THETA, "位置或归一化常量不符"
    assert cfg["rope_parameters"]["partial_rotary_factor"] * HEAD == ROTARY and cfg["attn_output_gate"], "旋转和门控错误"
    assert 0 <= rank < TP, "分片编号超界"
    by_file = {}
    for key, file in index.items():
        if key.startswith(PREFIX) or key == "lm_head.weight":
            assert Path(file).name == file and file.endswith(".safetensors"), "禁止外部权重路径"
            by_file.setdefault(file, []).append(key)
    assert sum(map(len, by_file.values())) == 693, "缺少文本参数"
    parts = {}
    for file, names in by_file.items():
        with safe_open(folder / file, framework="pt", device="cpu") as shard:
            for key in names:
                name = key.removeprefix(PREFIX)
                if ".mlp.shared_expert" in name and int(name.split(".")[1]) % TP != rank:
                    continue
                if ".mlp.experts." in name:
                    x = shard.get_slice(key)[rank * LOCAL:(rank + 1) * LOCAL]
                    assert x.shape in ((64, 1024, 2048), (64, 2048, 512)), "专家分片形状不符"
                elif name.endswith(KV):
                    first = rank // 2 * HEAD
                    x = shard.get_slice(key)[first:first + HEAD]
                    assert x.shape == (HEAD, WIDTH), "每对卡复制一个完整KV头"
                elif ".mlp." in name:
                    x = shard.get_tensor(key)
                elif name == "lm_head.weight":
                    x = split_attention("embed_tokens.weight", shard.get_tensor(key), rank)
                else:
                    x = split_attention(name, shard.get_tensor(key), rank)
                if name.endswith(SENSITIVE):
                    x = x.float()
                assert x.dtype == (torch.float32 if name.endswith(SENSITIVE) else torch.bfloat16), "分片精度不符"
                parts[name] = x
    assert len(parts) == 573, "本卡应省去其余30个共享专家的120个张量"
    return cfg, parts


@torch.no_grad()
def load_mesh(folder: Path, group: dist.ProcessGroup,
              wire: torch.Tensor | None = None) -> tuple[dict, Weights, torch.Tensor, Mesh]:
    """背景：同一分片在训练组和采样组必须有完全相同的字节顺序。
    前因：不同文件遍历顺序、FP32小张量和短偏置会改变IPC区的偏移。
    过程：按长度对齐再按全名排序，连续写入分片，构建40层的局部别名。
    后果：更新只覆盖连续缓冲内容，不替换Python权重或专家库捕获的指针。
    """
    rank = group.rank()
    assert group.size() == TP, "35B需要四卡TP加EP"
    cfg, parts = load_parts(folder, rank)
    size = sum(x.nbytes for x in parts.values())
    assert size == SHARD_BYTES, "35B分片字节数错误"
    if wire is None:
        wire = torch.empty(size, dtype=torch.uint8, device="cuda")  # [B | 17372518816 | uint8 | 逐参数连续]
    assert wire.get_device() == torch.cuda.current_device() and wire.shape == (size,), "权重区设备或长度错误"
    assert wire.dtype == torch.uint8 and wire.is_contiguous(), "权重区需连续字节"
    w, offset = {}, 0
    for name in sorted(parts, key=lambda k: (parts[k].nbytes % 32, k)):
        x = parts[name]
        span = wire[offset:offset + x.nbytes].view(x.dtype)  # [E | 134217728 | bf16或fp32 | 同址]
        dst = span.reshape(x.shape)  # [X,N,K | 64,1024,2048 | bf16 | 专家连续]
        assert dst.data_ptr() % 16 == 0, "分片地址必须16字节对齐"
        dst.copy_(x.contiguous())
        w[name] = dst.detach()
        offset += x.nbytes
    assert offset == size and w["lm_head.weight"].data_ptr() != w["embed_tokens.weight"].data_ptr(), "传输区错误"
    return cfg, w, wire, assemble_mesh(w, group)


def assemble_mesh(w: Weights, group: dist.ProcessGroup, packed: list[LayerNvfp4] | None = None) -> Mesh:
    """背景：训练或原版采样持有573份张量，压缩采样只保留493份和40组量化视图。
    前因：保留原专家视图会使完整BF16分片常驻采样卡。
    过程：按层取路由器和所属共享专家，仅在压缩分支附上对应的量化视图。
    后果：预填充和单步解码复用同一份地址，训练仍取原精度权重。
    """
    rank = group.rank()
    assert group.size() == TP and (packed is None or len(packed) == 40), "需要完整40层EP4分片"
    assert len(w) == (573 if packed is None else 493), "专家权重和压缩布局不匹配"
    layers, lib = [], bind()
    for i in range(40):
        base = f"layers.{i}.mlp."
        weights = {k.removeprefix(base): v for k, v in w.items() if k.startswith(base)}
        expected = 1 + 4 * int(i % TP == rank) + 2 * int(packed is None)
        assert len(weights) == expected, "共享分支归属错误"
        layers.append(Shard(rank, i, weights, {}, lib, None if packed is None else packed[i]))
    return Mesh(group, layers, {})


def routed_grad(x: torch.Tensor, shard: Shard) -> torch.Tensor:
    """背景：本地64个专家每批命中的总行数不同，梯度还要能回传给门控概率。
    前因：推理的裸指针融合核不会登记自动微分，保留8倍行容量又会放大训练显存。
    过程：在GPU生成稳定路由表，只读回一次本地行数，截取有效行做两次可导分组乘法。
    后果：保留各层激活和路由梯度，反向不重跑前向，未选专家得到零梯度。
    """
    w = shard.weights
    ids, prob = select(x, w["gate.weight"])
    layout = count_layout(ids, shard.rank, shard.lib)
    count = int(layout.ends[-1].item())
    order = layout.order[:count].long()  # [A | 22400 | int64 | 只取有效槽]
    tokens = order // 8
    rows = x.index_select(0, tokens)
    up = w["experts.gate_up_proj"].transpose(1, 2)  # [E,K,N | 64,2048,1024 | bf16 | K连续]
    down = w["experts.down_proj"].transpose(1, 2)  # [E,K,N | 64,512,2048 | bf16 | K连续]
    both = F.grouped_mm(rows, up, offs=layout.ends)
    a, b = both.chunk(2, dim=1)
    out = F.grouped_mm(F.silu(a) * b, down, offs=layout.ends)
    mass = prob.flatten()  # [S | 89600 | bf16 | 词号优先]
    scale = mass.index_select(0, order)
    weighted = out.float() * scale[:, None].float()
    combined = torch.zeros_like(x, dtype=torch.float32).index_add_(0, tokens, weighted)
    extra = shared(x, shard)
    if extra is not None:
        combined = combined + extra.float()
    return combined.bfloat16()


def _exchange(x: torch.Tensor, mesh: Mesh, reverse: bool) -> torch.Tensor:
    """背景：训练可选择原生NCCL或32通道保序NVLink5全归约。
    前因：前向与反向均须按同一边界语义分发，关闭时保持原调用链。
    过程：若mesh.train_ar已启用则走保序对称池，否则调用原exchange。
    后果：统一收口训练层内全部160次张量并行全归约边界。
    """
    return mesh.train_ar.exchange(x, reverse) if mesh.train_ar is not None else exchange(x, mesh.group, reverse)


def experts(x: torch.Tensor, mesh: Mesh, layer: int, switch: Exchange | None,
            peer: Peer | FusedPeer | None = None) -> torch.Tensor:
    """背景：完整隐状态在四卡复制，路由器按全部256个专家选择本卡槽。
    前因：分组投影后仍需合并各卡的局部和，每个词只加入一次共享专家。
    过程：训练采用可导紧凑行，采样采用全设备动态图，按开关选择归约原语。
    后果：整层无跨卡专家行重排，训练梯度在输入的复制边界相加。
    """
    batch, length, width = x.shape
    flat = x.reshape(-1, width)  # [T,H | 9024,2048 | bf16 | 词优先]
    shard = mesh.shards[layer]
    if mesh.training:
        local_x = _exchange(flat, mesh, True)
        if mesh.grad is None:
            contribution = routed_grad(local_x, shard)
        else:
            contribution = fast_routed(local_x, shard, mesh.grad, mesh.side, mesh.train_ar)
        out = _exchange(contribution, mesh, False)
    elif switch is None:
        out = torch.empty_like(flat)
        dec = mesh.decode if (mesh.decode is not None and flat.size(0) <= 64) else None
        layout = local(flat, shard, mesh.route, out, mesh.side,
                       None if dec is None else dec.dsmem,
                       False if dec is None else dec.route_gemm,
                       None if dec is None else dec.shared)
        if mesh.route_ends is not None:
            mesh.route_ends.append(layout.ends)
        if peer is None:
            dist.all_reduce(out, group=mesh.group)
        elif isinstance(peer, Peer):
            out = publish(out, peer)
    else:
        dec = mesh.decode if (mesh.decode is not None and flat.size(0) <= 64) else None
        local(flat, shard, mesh.route, switch.row, mesh.side,
              None if dec is None else dec.dsmem,
              False if dec is None else dec.route_gemm,
              None if dec is None else dec.shared)
        reduce(switch, "mc")
        out = switch.row
    return out.reshape(batch, length, width)  # [B,T,H | 64,141,2048 | bf16 | 连续]


def skip(x: torch.Tensor, y: torch.Tensor | None, w: torch.Tensor, mesh: Mesh,
         peer: Peer | FusedPeer | None = None) -> tuple:
    """背景：专家层的输出与下一层的归一化只有一次残差相加的间隔。
    前因：把两步拆开放在循环末与循环首，无法合并相加和求均方。
    过程：首层只归一化，融合解码归约直出双结果，训练可另开有序反向。
    后果：返回可独立用于残差和投影的张量，全路径保持逐位对齐。
    """
    if isinstance(peer, FusedPeer) and y is not None:
        return fused_skip(x, y, w, peer)
    if mesh.learn_norm is not None:
        return TrainNorm.apply(x, y, w, mesh.learn_norm)
    plan = mesh.fusion
    if plan is not None and plan.norm != "off":
        return skip_norm(x, y, w, plan)
    residual = x if y is None else x + y
    return residual, rms(residual, w)


def mesh_hidden(ids: torch.Tensor, w: Weights, cfg: dict, mesh: Mesh,
                cache: Cache | None = None, position: torch.Tensor | None = None) -> torch.Tensor:
    """背景：40层由30个线性注意力和10个完整注意力组成，每层都有独立MoE。
    前因：复用前一层的动态路由、静态KV位置或错误的共享专家会改变后续所有预测。
    过程：逐层执行TP4注意力和EP4稀疏前馈，各自一次前向归约。解码复用缓存地址。
    后果：只返回最终隐藏值，训练和采样再分别使用分片词表头。
    """
    assert ids.ndim == 2 and 0 < ids.size(1) <= CAPACITY and ids.dtype == torch.long, "只接受无填充的二维词号"
    assert not mesh.training or cache is None, "训练禁止采样缓存"
    assert position is None or (ids.size(1) == 1 and cache and position.shape == (1,)), "单步解码缓存错误"
    assert mesh.method in ("nccl", "mc", "hybrid"), "未知通信方式"
    assert not mesh.training or mesh.method == "nccl", "训练需可导归约"
    group = mesh.group
    x = embed(ids, w["embed_tokens.weight"], group)
    if mesh.states is not None:
        mesh.states.append(x[:, -1].clone())
    switch = None
    if mesh.method == "mc" or mesh.method == "hybrid" and position is None:
        rows = ids.numel()
        if rows not in mesh.buffers:
            assert not torch.cuda.is_current_stream_capturing(), "多播区需在图外预热"
            mesh.buffers[rows] = allocate(x.reshape(rows, WIDTH), mesh.shards[0], group)  # [T,H | 9024,2048 | bf16 | 连续]
        switch = mesh.buffers[rows]
    freq = torch.arange(0, ROTARY, 2, dtype=torch.float32, device=ids.device)
    positions = torch.arange(ids.size(1), dtype=torch.float32, device=ids.device) if position is None else position.float()
    angles = torch.outer(positions, 1.0 / (THETA ** (freq / ROTARY)))
    phase = torch.cat((angles, angles), dim=-1)  # [T,R | 141,64 | fp32 | 两半旋转]
    cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
    assert mesh.learn_norm is None or mesh.training, "反传融合只用于训练"
    peer = mesh.peer if position is not None else None
    step = mesh.decode if position is not None else None
    assert peer is None or switch is None and not mesh.training, "对端交换仅用于独立解码"
    fusion = mesh.fusion
    assert fusion is None or not mesh.training and not torch.is_grad_enabled(), "融合仅供无梯度前向"
    x, norm = skip(x, None, w["layers.0.input_layernorm.weight"], mesh)
    for i, kind in enumerate(cfg["layer_types"]):
        prefix = f"layers.{i}."
        norm = _exchange(norm, mesh, True)
        if kind == "linear_attention":
            y = delta(norm, w, prefix + "linear_attn.", cache, position is not None, fusion=fusion, step=step, out_ar=mesh.train_ar)
        else:
            y = full_attention(norm, w, prefix + "self_attn.", cos, sin, cache, position, fusion=fusion, step=step,
                               prefill=cfg.get("prefill_attention"), gate_first=cfg.get("gate_first", False), out_ar=mesh.train_ar)
        if isinstance(peer, Peer):
            y = publish(y, peer)
        elif peer is None and switch is None:
            y = _exchange(y, mesh, False)
        elif peer is None:
            switch.row.copy_(y.flatten(0, 1))  # [T,H | 9024,2048 | bf16 | 词优先]
            reduce(switch, "mc")
            y = switch.row.reshape_as(x)  # [B,T,H | 64,141,2048 | bf16 | 连续]
        x, norm = skip(x, y, w[prefix + "post_attention_layernorm.weight"], mesh, peer)
        key = f"layers.{i + 1}.input_layernorm.weight" if i < 39 else "norm.weight"
        x, norm = skip(x, experts(norm, mesh, i, switch, peer), w[key], mesh, peer)
        if mesh.states is not None and i < 39:
            mesh.states.append(x[:, -1].clone())
    output = norm
    if mesh.states is not None:
        mesh.states.append(output[:, -1].clone())
    return output


@torch.no_grad()
def check_replicas(w: Weights, mesh: Mesh) -> dict:
    """背景：35B的K和V投影各有两份，其他按头共享的归一化与路由器有四份。
    前因：模型的KV投影按头存储，k_norm却是共用的单条256维向量。
    过程：将相同通信域的复制权重打包为字节，分别与该组第0卡广播的副本对比。
    后果：任意复制参数更新后发生分裂都使本次实验失败。
    """
    assert mesh.training and mesh.pair is not None, "仅检查四卡训练组"
    common = [v for k, v in w.items() if k == "norm.weight" or k.endswith(PER_HEAD + REPLICATED + (".mlp.gate.weight",))]
    pair = [v for k, v in w.items() if k.endswith(KV)]
    assert len(common) == 171 and len(pair) == 20, "复制权重数不符"
    counts = {}
    for name, params, group in (("tp4", common, mesh.group), ("kv2", pair, mesh.pair)):
        raw = [p.view(torch.uint8) for p in params]  # [H,B | 256,4096 | uint8 | 按行字节]
        parts = [p.flatten() for p in raw]  # [B | 1048576 | uint8 | 权重原始字节]
        actual = torch.cat(parts)  # [B | 20971520 | uint8 | 同组拼接]
        expected = actual.clone()
        dist.broadcast(expected, group=group, group_src=0)
        assert torch.equal(actual, expected), f"{name}组复制参数发生分裂"
        counts[name] = dict(tensors=len(params), bytes=actual.nbytes)
    return counts
