"""【建议Review阅读顺序第6/17步】串联四卡35B主干、专家贡献与解码通信。
背景：训练和解码共用叶张量，注意力与专家层各产生一次局部和。
前因：训练需要在输入梯度与前向输出两端分别归约，采样则可在相邻算子间直接交换。
过程：分开执行计划，按各层顺序更新残差与缓存，解码影子只在图外刷新。
后果：保留每个子层的舍入位置和采样图已捕获的地址。
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
import time
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F

from b300_ops.comm import exchange
from b300_ops.libraries import KernelLibraries
from . import Cache, Weights
from .blocks import CAPACITY, delta, full_attention, rms, rotary_phase
from .decode import DecodePlan
from .ep import Exchange, Shard, WIDTH, allocate, count_layout, local, reduce, select, shared
from .ep_grad import fast_routed
from .ep_fp8 import DecodeFp8, MAX_TOKENS, allocate_workspace, bind_fp8, pack_layer
from .fusion import Fusion, TrainNorm, skip_norm
from .peer import FusedPeer, Peer, fused_skip, publish

if TYPE_CHECKING:
    from b300_ops.comm.train_ar import TrainAllReducePool
    from .routed_train import Mxfp8TrainContext


@dataclass
class Mesh:
    """背景：TP4与EP4共用进程组。前因：解码图绑定权重和通信缓冲。
    过程：持续持有每层的分片与执行计划。后果：多轮更新期间地址保持有效。
    """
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
    mxfp8: Mxfp8TrainContext | None = None
    qwen_lib_dir: Path | None = None
    libraries: KernelLibraries = KernelLibraries()


def embed(ids: torch.Tensor, table: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    """背景：第62080号词只属于第1卡。
    前因：夹紧局部索引但不屏蔽越界行会把首尾行错误加到其他词上。
    过程：本卡取有效词向量，其余置零，按位置求和。
    后果：反向时同一词仅在所属卡收到输入梯度。
    """
    if group is None:
        return F.embedding(ids, table)
    size = table.size(0)
    indices = ids - group.rank() * size  # [B,T | 64,141 | int64 | 本地编号]
    mask = (indices >= 0) & (indices < size)  # [B,T | 64,141 | bool | 属于本卡]
    local = F.embedding(indices.clamp(0, size - 1), table) * mask.unsqueeze(-1)
    return exchange(local, group, False)


@torch.no_grad()
def refresh_fp8(mesh: Mesh) -> float:
    """背景：采样和训练共享原始分片。前因：替换量化地址会使既有图读到旧版本。
    过程：首次量化40层并分配一份临时区，以后在当前流原位刷新两组投影。
    后果：训练与预填充始终读原参数，返回实际刷新毫秒数。"""
    assert not mesh.training and len(mesh.shards) == 40, "影子只属于完整采样计划"
    stream = torch.cuda.current_stream()
    stream.synchronize()
    start = time.perf_counter()
    initial = mesh.shards[0].fp8 is None
    if initial:
        lib = bind_fp8(qwen_lib_dir=mesh.qwen_lib_dir)
        work = allocate_workspace(mesh.shards[0].weights["gate.weight"].new_empty((MAX_TOKENS, WIDTH)))
    for shard in mesh.shards:
        assert shard.packed is None and (shard.fp8 is None) == initial, "不允许混用专家格式或部分刷新"
        up, down = shard.weights["experts.gate_up_proj"], shard.weights["experts.down_proj"]
        if initial:
            shard.fp8 = DecodeFp8(pack_layer(up, down, lib), work)
        else:
            pack_layer(up, down, out=shard.fp8.layer)
    stream.synchronize()
    return (time.perf_counter() - start) * 1000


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
            peer: Peer | FusedPeer | None = None, decode: bool = False) -> torch.Tensor:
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
        if mesh.mxfp8 is not None:
            from .routed_train import routed_train_layer
            contribution = routed_train_layer(local_x, shard, mesh.grad, mesh.side, mesh.train_ar, None, mesh.mxfp8)
        elif mesh.grad is None:
            contribution = routed_grad(local_x, shard)
        else:
            contribution = fast_routed(local_x, shard, mesh.grad, mesh.side, mesh.train_ar)
        out = _exchange(contribution, mesh, False)
    else:
        out = torch.empty_like(flat) if switch is None else switch.row
        dec = mesh.decode if flat.size(0) <= 64 else None
        fused = dec.shared if dec is not None and decode and batch == 64 else None
        layout = local(flat, shard, mesh.route, out, mesh.side,
                       None if dec is None else dec.dsmem,
                       False if dec is None else dec.route_gemm,
                       fused, decode=decode)
        if switch is None and mesh.route_ends is not None:
            mesh.route_ends.append(layout.ends)
        if switch is not None:
            reduce(switch, "mc")
        elif peer is None:
            dist.all_reduce(out, group=mesh.group)
        elif isinstance(peer, Peer):
            out = publish(out, peer)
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
    if mesh.learn_norm is not None and x.numel() >= 16 * WIDTH:
        return TrainNorm.apply(x, y, w, mesh.learn_norm)
    plan = mesh.fusion
    if plan is not None and plan.norm != "off" and x.numel() >= 16 * WIDTH:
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
    assert ids.ndim == 2 and 0 < ids.size(1) <= cfg.get("capacity", CAPACITY) and ids.dtype == torch.long, "只接受无填充的二维词号"
    assert not mesh.training or cache is None, "训练禁止采样缓存"
    assert position is None or (ids.size(1) == 1 and cache and position.shape in ((1,), (len(ids),))), "单步需要缓存和共享或逐行位置"
    if position is not None and any(shard.fp8 is not None for shard in mesh.shards):
        assert len(ids) <= MAX_TOKENS, f"FP8解码工作区仅容纳{MAX_TOKENS}行，禁止超限回退BF16"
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
            mesh.buffers[rows] = allocate(x.reshape(rows, WIDTH), mesh.shards[0], group, mesh.libraries)  # [T,H | 9024,2048 | bf16 | 连续]
        switch = mesh.buffers[rows]
    cos, sin = rotary_phase(x, position, cfg.get("capacity", CAPACITY))
    assert mesh.learn_norm is None or mesh.training, "反传融合只用于训练"
    peer = mesh.peer if position is not None and len(ids) == 64 else None
    step = mesh.decode if position is not None else None
    assert peer is None or switch is None and not mesh.training, "对端交换仅用于独立解码"
    fusion = mesh.fusion
    assert fusion is None or not mesh.training and not torch.is_grad_enabled(), "融合仅供无梯度前向"
    # 相位融合按词号读取[T,64]，逐行解码的[B,1,1,64]需由rotate沿头轴广播。
    if ids.numel() < 16 or (position is not None and position.numel() > 1):
        fusion = None
    x, norm = skip(x, None, w["layers.0.input_layernorm.weight"], mesh)
    for i, kind in enumerate(cfg["layer_types"]):
        prefix = f"layers.{i}."
        norm = _exchange(norm, mesh, True)
        if kind == "linear_attention":
            y = delta(norm, w, prefix + "linear_attn.", cache, position is not None, fusion=fusion, step=step, out_ar=mesh.train_ar)
        else:
            y = full_attention(norm, w, prefix + "self_attn.", cos, sin, cache, position, fusion=fusion, step=step,
                               prefill=cfg.get("prefill_attention"), gate_first=cfg.get("gate_first", False),
                               out_ar=mesh.train_ar, capacity=cfg.get("capacity", CAPACITY))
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
        x, norm = skip(x, experts(norm, mesh, i, switch, peer, position is not None), w[key], mesh, peer)
        if mesh.states is not None and i < 39:
            mesh.states.append(x[:, -1].clone())
    output = norm
    if mesh.states is not None:
        mesh.states.append(output[:, -1].clone())
    return output
