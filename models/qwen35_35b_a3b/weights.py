"""【建议Review阅读顺序第2/17步】加载四路分片并建立采样与训练共用的权重视图。
背景：四路共享参数、成对KV头与轮转共享专家有不同的复制规则。
前因：键序决定传输区地址、优化器描述符和断点参数序。
过程：先切分原始权重，再按字节尾数和键排序，从同一连续区建立两份执行计划。
后果：两条路径持有相同的叶张量，优化器原位更新即可供下一轮采样。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from safetensors import safe_open
import torch
import torch.distributed as dist

from . import EXPERT_OWNERS, HEAD, PREFIX, SHARD_BYTES, TP, Weights
from .blocks import EPS, HEAD as HEAD_DIM, ROTARY, THETA, VOCAB
from .ep import Shard, WIDTH, bind

if TYPE_CHECKING:
    from .mesh import Mesh

PATTERN = ["linear_attention"] * 3 + ["full_attention"]
KV = (".self_attn.k_proj.weight", ".self_attn.v_proj.weight")
SENSITIVE = ("linear_attn.A_log", "linear_attn.norm.weight")
PER_HEAD = (".linear_attn.norm.weight", ".self_attn.q_norm.weight", ".self_attn.k_norm.weight")
REPLICATED = (".input_layernorm.weight", ".post_attention_layernorm.weight")
COLUMNS = (".down_proj.weight", ".out_proj.weight", ".o_proj.weight")
ROWS = ("embed_tokens.weight", ".gate_proj.weight", ".up_proj.weight", ".q_proj.weight", ".k_proj.weight",
        ".v_proj.weight", ".in_proj_z.weight", ".in_proj_a.weight", ".in_proj_b.weight", ".A_log", ".dt_bias")


def copies(name: str, tied: bool = False) -> int:
    """背景：词表按行切分，35B双KV头各有两份，其余共享归一化和路由各有四份。
    前因：全局平方和只应计入每个逻辑参数一次。
    过程：按同步后的副本数返回除数，共享专家由单卡持有。
    后果：分片范数与合并成完整模型后的范数一致。
    """
    if name == "norm.weight" or name.endswith(PER_HEAD + REPLICATED + (".mlp.gate.weight",)):
        return TP
    if not tied and name.endswith(KV):
        return 2
    return 1


def read_mesh_part(shard: safe_open, key: str, rank: int) -> torch.Tensor | None:
    """背景：35B的共享专家按层分配，路由专家按编号分片，双KV头成对复制。
    前因：先读出整块专家或以普通TP规则切KV会破坏内存或头布局。
    过程：在CPU文件映射上选本卡区间，其余投影复用按头切分。
    后果：导出验证与实际加载使用同一个分片入口，未归属的参数不占存储。
    """
    name = key.removeprefix(PREFIX)
    if ".mlp.shared_expert" in name and int(name.split(".")[1]) % TP != rank:
        return None
    if ".mlp.experts." in name:
        x = shard.get_slice(key)[rank * 64:(rank + 1) * 64]
        assert x.shape in ((64, 1024, 2048), (64, 2048, 512)), "专家分片形状不符"
    elif name.endswith(KV):
        first = rank // 2 * 256
        x = shard.get_slice(key)[first:first + 256]
        assert x.shape == (256, 2048), "每对卡复制一个完整KV头"
    else:
        x = shard.get_tensor(key)
    if ".mlp." in name or name.endswith(KV):
        assert x.dtype == torch.bfloat16, "专家和KV投影必须为BF16"
        return x
    if name.endswith((".in_proj_qkv.weight", ".conv1d.weight")):
        assert x.size(0) == 8192, "QKV与卷积通道必须同为8192"
        q = x[rank * 512:(rank + 1) * 512]  # [K,H | 512,2048 | bf16 | 第1段]
        k = x[2048 + rank * 512:2048 + (rank + 1) * 512]  # [K,H | 512,2048 | bf16 | 第2段]
        v = x[4096 + rank * 1024:4096 + (rank + 1) * 1024]  # [V,H | 1024,2048 | bf16 | 第3段]
        x = torch.cat((q, k, v), dim=0)  # [2K+V,H | 2048,2048或2048,1,4 | bf16 | 连续]
    elif name != "norm.weight" and not name.endswith(REPLICATED + PER_HEAD):
        assert name == HEAD or name.endswith(ROWS + COLUMNS), f"未定义分片规则{name}"
        dim = 1 if name.endswith(COLUMNS) else 0
        width, rem = divmod(x.size(dim), TP)
        assert rem == 0, f"{name}不能被TP4整除"
        x = x.narrow(dim, rank * width, width)
    if name.endswith(SENSITIVE):
        x = x.float()
    assert x.dtype == (torch.float32 if name.endswith(SENSITIVE) else torch.bfloat16), "分片精度不符"
    return x


def load_parts(folder: Path, rank: int) -> tuple[dict, Weights]:
    """背景：每层专家的前两种矩阵按专家编号连续存放，KV按头连续存放。
    前因：整模型先上卡再切分会在启动时短暂分配超过实际分片四倍的显存。
    过程：在CPU内存映射上取本卡切片，保留两份独立词表，按文件原值升精度。
    后果：每卡40组本地专家、10个共享专家，视图只在打包时传入显存。
    """
    cfg = json.loads((folder / "config.json").read_text())["text_config"]
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    assert cfg["model_type"] == "qwen3_5_moe_text" and cfg["layer_types"] == PATTERN * 10, "需要两种35B之一"
    assert cfg["hidden_size"] == WIDTH and cfg["num_key_value_heads"] == 2 and cfg["head_dim"] == HEAD_DIM, "头维度错误"
    assert cfg["num_experts"] == 256 and cfg["num_experts_per_tok"] == 8 and cfg["moe_intermediate_size"] == 512, "专家配置错误"
    assert (cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]) == (16, 32), "DeltaNet分片错误"
    assert cfg["linear_key_head_dim"] == cfg["linear_value_head_dim"] == 128 and cfg["linear_conv_kernel_dim"] == 4, "线性头配置错误"
    assert cfg["num_attention_heads"] == 16 and cfg["shared_expert_intermediate_size"] == 512, "查询头或共享专家配置错误"
    assert cfg["vocab_size"] == VOCAB and not cfg.get("tie_word_embeddings", False), "35B词表头必须独立"
    assert cfg["rms_norm_eps"] == EPS and cfg["rope_parameters"]["rope_theta"] == THETA, "位置或归一化常量不符"
    assert cfg["rope_parameters"]["partial_rotary_factor"] * HEAD_DIM == ROTARY and cfg["attn_output_gate"], "旋转和门控错误"
    assert 0 <= rank < TP, "分片编号超界"
    by_file = {}
    for key, file in index.items():
        if key.startswith(PREFIX) or key == HEAD:
            assert Path(file).name == file and file.endswith(".safetensors"), "禁止外部权重路径"
            by_file.setdefault(file, []).append(key)
    assert sum(map(len, by_file.values())) == 693, "缺少文本参数"
    parts = {}
    for file, names in by_file.items():
        with safe_open(folder / file, framework="pt", device="cpu") as shard:
            for key in names:
                x = read_mesh_part(shard, key, rank)
                if x is not None:
                    parts[key.removeprefix(PREFIX)] = x
    assert len(parts) == 573, "本卡应省去其余30个共享专家的120个张量"
    return cfg, parts


@torch.no_grad()
def load_mesh(folder: Path, group: dist.ProcessGroup,
              wire: torch.Tensor | None = None, qwen_lib_dir: Path | None = None) -> tuple[dict, Weights, torch.Tensor, Mesh]:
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
    assert offset == size and w[HEAD].data_ptr() != w["embed_tokens.weight"].data_ptr(), "传输区错误"
    return cfg, w, wire, assemble_mesh(w, group, qwen_lib_dir)


def assemble_mesh(w: Weights, group: dist.ProcessGroup, qwen_lib_dir: Path | None = None) -> Mesh:
    """背景：同一传输区同时服务两套执行计划。前因：复制各层张量会使优化更新不可见。
    过程：只截去层前缀，复用路由库和原始参数。后果：每套计划独立管理流、工作区和量化影子。
    """
    from .mesh import Mesh

    rank = group.rank()
    assert group.size() == TP and len(w) == 573, "需要完整40层EP4原精度分片"
    layers, lib = [], bind(qwen_lib_dir)
    for i in range(40):
        base = f"layers.{i}.mlp."
        weights = {k.removeprefix(base): v for k, v in w.items() if k.startswith(base)}
        assert len(weights) == 3 + 4 * int(i % TP == rank), "共享分支归属错误"
        layers.append(Shard(rank, i, weights, {}, lib))
    return Mesh(group, layers, {}, qwen_lib_dir=qwen_lib_dir)


def owned_parameters(weights: Weights, dp_rank: int, expert_zero1: bool = True) -> Weights:
    """背景：共享专家按TP层号轮换，路由专家在每个TP分片都有偶层和奇层。
    前因：两种专家不能共用归属规则，非本卡更新的参数也要参与反传。
    过程：只筛选路由专家的优化器视图，保留模型字典原顺序。
    后果：开启分片后每卡持有493个普通参数和40个专家张量的状态。
    """
    assert dp_rank in (0, 1) and len(weights) == 573 and EXPERT_OWNERS.keys() <= weights.keys(), "需要完整35B分片"
    return {k: p for k, p in weights.items() if not expert_zero1 or EXPERT_OWNERS.get(k, dp_rank) == dp_rank}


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
