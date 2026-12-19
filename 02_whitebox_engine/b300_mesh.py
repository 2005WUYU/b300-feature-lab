"""【建议Review阅读顺序第1/1步】复用模型分片与权重装配，保留旧解码、归约和FP8刷新回调。"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

import _legacy_root
from models.qwen35_35b_a3b import SHARD_BYTES, TP, weights as weights_api
from models.qwen35_35b_a3b.mesh import Mesh, _exchange, routed_grad, skip
from models.qwen35_35b_a3b.weights import PATTERN, check_replicas, load_mesh, load_parts
from b300_ep import Exchange, Shard, WIDTH, allocate, bind, local, reduce
from b300_ep_fp8 import DecodeFp8, MAX_TOKENS, allocate_workspace, bind_fp8, pack_layer
from b300_ep_grad import fast_routed
from b300_infer import CAPACITY, Cache, Weights, delta, full_attention, rotary_phase
from b300_peer import FusedPeer, Peer, publish
from b300_tp import embed

if TYPE_CHECKING:
    from b300_ep_nvfp4 import LayerNvfp4


def assemble_mesh(w: Weights, group: dist.ProcessGroup, packed: list[LayerNvfp4] | None = None) -> Mesh:
    """背景：训练或原版采样持有573份张量，压缩采样只保留493份和40组量化视图。
    前因：保留原专家视图会使完整BF16分片常驻采样卡。
    过程：按层取路由器和所属共享专家，仅在压缩分支附上对应的量化视图。
    后果：预填充和单步解码复用同一份地址，训练仍取原精度权重。
    """
    if packed is None:
        return weights_api.assemble_mesh(w, group)
    rank = group.rank()
    assert group.size() == TP and len(packed) == 40, "需要完整40层EP4分片"
    assert len(w) == 493, "专家权重和压缩布局不匹配"
    layers, lib = [], bind()
    for i in range(40):
        base = f"layers.{i}.mlp."
        weights = {k.removeprefix(base): v for k, v in w.items() if k.startswith(base)}
        expected = 1 + 4 * int(i % TP == rank)
        assert len(weights) == expected, "共享分支归属错误"
        layers.append(Shard(rank, i, weights, {}, lib, packed[i]))
    return Mesh(group, layers, {})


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
        lib = bind_fp8()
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
            from b300_routed_train import routed_train_layer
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
                       fused, None if dec is None else dec.ep_v9, decode=decode)
        if switch is None and mesh.route_ends is not None:
            mesh.route_ends.append(layout.ends)
        if switch is not None:
            reduce(switch, "mc")
        elif peer is None:
            dist.all_reduce(out, group=mesh.group)
        elif isinstance(peer, Peer):
            out = publish(out, peer)
    return out.reshape(batch, length, width)  # [B,T,H | 64,141,2048 | bf16 | 连续]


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
            mesh.buffers[rows] = allocate(x.reshape(rows, WIDTH), mesh.shards[0], group)  # [T,H | 9024,2048 | bf16 | 连续]
        switch = mesh.buffers[rows]
    cos, sin = rotary_phase(x, position, cfg.get("capacity", CAPACITY))
    assert mesh.learn_norm is None or mesh.training, "反传融合只用于训练"
    peer = mesh.peer if position is not None and len(ids) == 64 else None
    step = mesh.decode if position is not None else None
    assert peer is None or switch is None and not mesh.training, "对端交换仅用于独立解码"
    fusion = mesh.fusion
    assert fusion is None or not mesh.training and not torch.is_grad_enabled(), "融合仅供无梯度前向"
    # 相位融合按词号读取[T,64]，逐行解码的[B,1,1,64]需由rotate沿头轴广播。
    if position is not None and position.numel() > 1:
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
