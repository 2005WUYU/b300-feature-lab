"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/4步】
背景：35B的256个路由专家由4张卡均分，每词激活8个专家。
前因：上一层已在每卡生成相同的隐藏值，按专家发送输入会重复传输。
过程：设备端重算路由，只展开本卡命中的行，分组投影后按原词顺序直接合并。
后果：每层仅归约一次部分和，共享专家只由层号模4对应的卡计算。
"""

import ctypes as ct
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import torch.nn.functional as F

from ablation import TP, v12
from multimem import BARRIER_MS, LIBRARY, tp4_sum
from b300_infer import PREFIX, Weights
from b300_decode_shared import shared_decode_fused
from b300_ep_dsmem import route_dsmem
import b300_ep_fp8
from b300_ep_nvfp4 import LayerNvfp4, merge_v9, project_nvfp4, project_v9
from prepare_assets import LAB

LOCAL, WIDTH, INNER, TOP = 64, 2048, 512, 8
LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "ep_route.so"
MODES = ("torch", "vector", "hist", "warp")


@dataclass
class Shard:
    """每卡只驻留本层本片，路由权重复制，完整共享专家按层轮转。"""
    rank: int
    layer: int
    weights: Weights
    hashes: dict[str, str]
    lib: ct.CDLL
    packed: LayerNvfp4 | None = None
    fp8: object | None = None


@dataclass
class Layout:
    """正向表只有前ends[-1]行有效，逆向表包含每个槽位，负数表示本卡无贡献。"""
    order: torch.Tensor
    inverse: torch.Tensor
    ends: torch.Tensor


def bind() -> ct.CDLL:
    """背景：设备端输入、前缀和与多播目标都由PyTorch管理。前因：未声明64位指针参数会截断地址。
    过程：在调用或捕获前预先绑定CUDA入口。后果：传播CUDA发射错误，无需从设备读取行数。
    """
    lib = ct.CDLL(str(LIB))
    ptr, size = ct.c_void_p, ct.c_int
    lib.top_ep.argtypes = [ptr, ptr, ptr, size, ptr]
    lib.top_ep.restype = ct.c_int
    lib.route_ep.argtypes = [ptr, size, size] + [ptr] * 6
    lib.move_ep.argtypes = [ptr] * 4 + [size, ptr]
    lib.combine_ep.argtypes = [ptr] * 5 + [size, ptr]
    lib.route_ep.restype = lib.move_ep.restype = lib.combine_ep.restype = ct.c_int
    return lib


def load_shard(folder: Path, rank: int, layer: int = 0) -> Shard:
    """背景：每个路由专家的两个矩阵共3145728个BF16参数。前因：在每张卡加载所有256个专家后再切分会虚增显存占用。
    过程：先在文件中选本卡64个专家，只把命中的视图传到本卡并保留输入摘要。后果：本片两组矩阵合计384MiB，共享专家不复制。
    """
    assert 0 <= rank < TP and 0 <= layer < 40, "只支持35B的40层和单机EP4"
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    shapes = {"gate.weight": (256, WIDTH), "experts.gate_up_proj": (LOCAL, INNER * 2, WIDTH),
              "experts.down_proj": (LOCAL, WIDTH, INNER)}
    if rank == layer % TP:
        shapes.update({"shared_expert_gate.weight": (1, WIDTH), "shared_expert.gate_proj.weight": (INNER, WIDTH),
                       "shared_expert.up_proj.weight": (INNER, WIDTH), "shared_expert.down_proj.weight": (WIDTH, INNER)})
    weights, hashes = {}, {}
    for key, shape in shapes.items():
        name = PREFIX + f"layers.{layer}.mlp." + key
        path = index[name]
        assert Path(path).name == path and path.endswith(".safetensors"), "权重必须来自模型本地分片"
        with safe_open(folder / path, framework="pt", device="cpu") as f:
            if key.startswith("experts."):
                x = f.get_slice(name)[rank * LOCAL:(rank + 1) * LOCAL]
            else:
                x = f.get_tensor(name)
            assert x.dtype == torch.bfloat16 and x.shape == shape, f"{key}维度或精度不符"
            raw = x.view(torch.uint8)  # [E,N,2K | 64,1024,4096 | uint8 | 每专家原始字节]
            hashes[key] = hashlib.sha256(raw.numpy()).hexdigest()
            weights[key] = x.cuda()
    return Shard(rank, layer, weights, hashes, bind())


def warp_top8(mass: torch.Tensor, lib: ct.CDLL) -> tuple[torch.Tensor, torch.Tensor]:
    """背景：门控线性层产生256列，原生FP32软最大后可能有多个权重同分。前因：稳定排序保留集合但可能改变Top8的槽位顺序。
    过程：每个Warp按阈值取8列，保留本机原生核的同分顺序。后果：仅适用有限输入的连续FP32概率，返回FP32值和原始64位列号。
    """
    n = mass.size(0)
    assert mass.shape == (n, 256) and mass.dtype == torch.float32 and mass.is_contiguous(), "需要256列FP32概率"
    assert mass.get_device() == torch.cuda.current_device() and 0 < n <= 32768, "路由设备或词数不符"
    out = mass.new_empty((n, TOP))
    ids = mass.new_empty((n, TOP), dtype=torch.long)
    status = lib.top_ep(mass.data_ptr(), out.data_ptr(), ids.data_ptr(), n, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"Top8发射失败{status}")
    return out, ids


def select(x: torch.Tensor, gate: torch.Tensor, lib: ct.CDLL | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """背景：门控权重与输入在4卡复制。前因：本地Top8会错误增加专家数量，局部归一化会改变贡献。
    过程：全体256列做FP32概率计算，保留8列，再归一化和舍入。后果：每次重放随输入更新专家分布，保持与原生路由相同的计算顺序。
    """
    assert x.is_contiguous() and x.ndim == 2 and x.size(1) == WIDTH, "需要连续的2048列隐藏值"
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.get_device() == torch.cuda.current_device(), "需要本卡BF16"
    assert 0 < x.size(0) <= 32768, "本次图限定最多32768个词"
    scores = F.linear(x, gate)
    p = scores.softmax(-1, dtype=torch.float32)
    mass, ids = p.topk(TOP, dim=-1) if lib is None else warp_top8(p, lib)
    if lib is not None and p.requires_grad:
        # 每行8个列号互异，反向按列写回FP32梯度，不经过原子散加。
        from b300_ep_grad import Selected
        mass = Selected.apply(p, ids, mass)
    prob = (mass / mass.sum(-1, keepdim=True)).bfloat16()
    return ids, prob


def sorted_layout(ids: torch.Tensor, rank: int) -> Layout:
    """背景：非本卡专家在排序后必须落到有效段之后。前因：直接按全局专家编号排序时每片都要读取自己的动态起始位置。
    过程：把其它编号统一映射到64，稳定排序并查找64个本地段的结束位置。后果：正向表按专家分组，逆向表能查到原始Top8槽对应的本地行号。
    """
    flat = ids.flatten().int() - rank * LOCAL  # [A | 72192 | int32 | 每词8个槽位]
    mask = (flat < 0) | (flat >= LOCAL)
    keys, order = flat.masked_fill(mask, LOCAL).sort(stable=True)
    bounds = torch.arange(LOCAL, dtype=torch.int32, device=ids.device)
    ends = torch.searchsorted(keys, bounds, right=True, out_int32=True)
    row = torch.arange(flat.numel(), device=ids.device, dtype=torch.int32)
    inverse = torch.empty_like(flat).scatter_(0, order, row)
    return Layout(order.int(), inverse.masked_fill_(mask, -1), ends)


def count_layout(ids: torch.Tensor, rank: int, lib: ct.CDLL) -> Layout:
    """背景：每个块覆盖256个槽位，每卡只需区分64个目标专家。前因：完整通用排序会处理其它卡的槽位，额外分配键和值的临时空间。
    过程：用Warp内同值匹配计算局部序号，按专家和块顺序做一次整型前缀和。后果：得到与稳定排序相同的有效行、结束位置和全量逆向表。
    """
    tokens = ids.size(0)
    assert ids.shape == (tokens, TOP) and ids.dtype == torch.long and ids.is_contiguous(), "需要连续Top8索引"
    assert ids.get_device() == torch.cuda.current_device(), "索引须在本卡"
    items = ids.numel()
    order = ids.new_empty(items, dtype=torch.int32)  # [A | 72192 | int32 | 仅使用有效前缀]
    inverse = torch.empty_like(order)
    ends = order.new_empty(LOCAL)
    bins = order.new_empty(LOCAL * ((items + 255) // 256))  # [E×C | 18048 | int32 | 专家优先]
    prefix = (ids.data_ptr(), rank, tokens, bins.data_ptr())
    suffix = (order.data_ptr(), inverse.data_ptr(), ends.data_ptr(), torch.cuda.current_stream().cuda_stream)
    code = lib.route_ep(*prefix, None, *suffix)
    if code:
        raise RuntimeError(f"专家计数发射失败{code}")
    sums = bins.cumsum(dim=0, dtype=torch.int32)
    code = lib.route_ep(*prefix, sums.data_ptr(), *suffix)
    if code:
        raise RuntimeError(f"路由排列生成失败{code}")
    return Layout(order, inverse, ends)


def shared(x: torch.Tensor, shard: Shard, fused: ct.CDLL | None = None) -> torch.Tensor | None:
    """背景：共享专家结果要归约。前因：4卡都加入会将贡献放大4倍。
    过程：只在指定卡计算共享分支，单步解码开启融合时改走两核零SplitK路径。后果：每词共享贡献恰好加入一次且与原生逐位一致。
    """
    if shard.rank != shard.layer % TP:
        return None
    w = shard.weights
    if fused is not None and x.size(0) == 64:
        return shared_decode_fused(x, w["shared_expert.gate_proj.weight"], w["shared_expert.up_proj.weight"],
                                   w["shared_expert.down_proj.weight"], w["shared_expert_gate.weight"], fused)
    gate = F.linear(x, w["shared_expert.gate_proj.weight"])
    up = F.linear(x, w["shared_expert.up_proj.weight"])
    return F.linear(x, w["shared_expert_gate.weight"]).sigmoid() * F.linear(F.silu(gate) * up, w["shared_expert.down_proj.weight"])


def move(source: torch.Tensor, layout: Layout, lib: ct.CDLL, dispatch: bool,
         out: torch.Tensor | None = None) -> torch.Tensor:
    """背景：同一图的有效行数由每轮Top8决定。前因：读取最大容量末尾的门控值会引入旧结果或未初始化内容。
    过程：派发时按原行复制2048列，激活时仅消费512列门控及对应的值。
    后果：两次输出按最大容量预留，实际写入由设备端末尾偏移控制。
    """
    tokens = layout.inverse.numel() // TOP
    shape = (tokens, WIDTH) if dispatch else (tokens * TOP, 2 * INNER)
    assert source.shape == shape and source.is_contiguous() and source.dtype == torch.bfloat16, "输入布局不符"
    dest_shape = (tokens * TOP, WIDTH if dispatch else INNER)
    if out is None:
        out = source.new_empty(dest_shape)  # [A,K | 72192,2048 | bf16 | 专家顺序]
    assert out.shape == dest_shape and out.is_contiguous() and out.device == source.device, "输出布局不符"
    assert out.dtype == source.dtype and out.data_ptr() != source.data_ptr(), "输出类型或地址不符"
    status = lib.move_ep(source.data_ptr(), layout.order.data_ptr() if dispatch else None, layout.ends.data_ptr(),
                         out.data_ptr(), tokens, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"派发或激活发射失败{status}")
    return out


def project(x: torch.Tensor, layout: Layout, shard: Shard, vector: bool) -> torch.Tensor:
    """背景：两次乘法共用64段结束位置。前因：尾行必须屏蔽。
    过程：依次派发、上投影、激活和下投影。后果：仅压缩采样读取NVFP4专家。
    """
    if shard.packed is not None:
        assert not torch.is_grad_enabled(), "压缩路由仅支持采样"
        return project_nvfp4(x, layout, shard.packed, shard.lib if vector else None)
    up = shard.weights["experts.gate_up_proj"].transpose(1, 2)  # [E,K,N | 64,2048,1024 | bf16 | K连续]
    down = shard.weights["experts.down_proj"].transpose(1, 2)  # [E,K,N | 64,512,2048 | bf16 | K连续]
    if vector:
        rows = move(x, layout, shard.lib, True)
    else:
        rows = x.index_select(0, layout.order // TOP)
    both = F.grouped_mm(rows, up, offs=layout.ends)
    if vector:
        hidden = move(both, layout, shard.lib, False)
    else:
        active = torch.arange(rows.size(0), device=x.device) < layout.ends[-1]
        valid = both.masked_fill(~active[:, None], 0)
        gate, values = valid.chunk(2, dim=1)  # [A,K | 72192,512 | bf16 | 两个行内分片]
        hidden = F.silu(gate) * values
    return F.grouped_mm(hidden, down, offs=layout.ends)


def merge(rows: torch.Tensor, layout: Layout, prob: torch.Tensor, extra: torch.Tensor | None,
          dest: torch.Tensor, lib: ct.CDLL, vector: bool) -> None:
    """背景：合并按Top8逆表还原本卡行。前因：负号表示无贡献。
    过程：按槽位以FP32累加。后果：未命中且无共享专家的行等于零。
    """
    n = prob.size(0)
    assert dest.shape == (n, WIDTH) and rows.shape == (n * TOP, WIDTH), "需要原始词数的输出和8倍行容量"
    assert prob.shape == (n, TOP) and layout.inverse.numel() == n * TOP, "路由权重与槽位未对齐"
    assert extra is None or extra.shape == dest.shape, "共享分支形状不符"
    operands = [rows, prob, dest] if extra is None else [rows, prob, dest, extra]
    assert all(t.is_contiguous() and t.dtype == torch.bfloat16 and t.device == rows.device for t in operands), "合并布局不符"
    if vector:
        code = lib.combine_ep(rows.data_ptr(), layout.inverse.data_ptr(), prob.data_ptr(),
                              extra.data_ptr() if extra is not None else None, dest.data_ptr(), n, torch.cuda.current_stream().cuda_stream)
        if code:
            raise RuntimeError(f"本地合并发射失败{code}")
    else:
        ids = layout.inverse
        selected = rows.index_select(0, ids.clamp_min(0))
        selected.masked_fill_((ids < 0)[:, None], 0)
        view = selected.view(n, TOP, WIDTH)  # [T,A,H | 9024,8,2048 | bf16 | 每词8个槽]
        value = (view.float() * prob[:, :, None].float()).sum(dim=1)
        if extra is not None:
            value.add_(extra)
        dest.copy_(value)


@torch.no_grad()
def local(x: torch.Tensor, shard: Shard, mode: str, dest: torch.Tensor,
          side: torch.cuda.Stream | None = None, dsmem: ct.CDLL | None = None,
          route_gemm: bool = False, shared_lib: ct.CDLL | None = None, ep_v9: ct.CDLL | None = None,
          decode: bool = True) -> Layout:
    """背景：路由每步变化。前因：64词压缩采样可在路由时直接生成片表。
    过程：仅解码用FP8原词直读，合并前等待共享侧流。后果：预填充保留原精度。
    """
    assert mode in MODES and dest.data_ptr() != x.data_ptr(), "不允许未知路径或覆盖输入"
    main = torch.cuda.current_stream()
    overlap = side is not None and shard.rank == shard.layer % TP
    if overlap:
        assert side.device == x.device and side != main, "侧流须独立且在本卡"
        side.wait_stream(main)
        with torch.cuda.stream(side):
            extra = shared(x, shard, shared_lib)
    use_vector = mode != "torch"
    v9 = ep_v9 if shard.packed is not None and use_vector and x.size(0) == 64 else None
    work = x.new_empty((120,), dtype=torch.int32) if v9 is not None else None  # [J | 120 | i32 | 有效片表]
    clustered = dsmem is not None and x.size(0) <= 64 and mode in ("hist", "warp")
    if clustered:
        prob, _, order, inv, ends = route_dsmem(x, shard.weights["gate.weight"], shard.rank, dsmem, route_gemm, v9, work)
        layout = Layout(order, inv, ends)
    else:
        ids, prob = select(x, shard.weights["gate.weight"], shard.lib if mode == "warp" else None)
        layout = count_layout(ids, shard.rank, shard.lib) if mode in ("hist", "warp") else sorted_layout(ids, shard.rank)
    fp8 = shard.fp8 if decode and len(x) <= b300_ep_fp8.MAX_TOKENS else None
    if fp8 is not None:
        rows = b300_ep_fp8.project_fp8_v10(x, layout.order, layout.ends, fp8.layer, fp8.workspace.prefix(len(x)), bm=16)
    elif v9 is not None:
        rows = project_v9(x, layout.order, layout.ends, shard.packed, work, clustered, v9)
    else:
        rows = project(x, layout, shard, use_vector)
    if overlap:
        main.wait_stream(side)
        extra.record_stream(main)
    else:
        extra = shared(x, shard, shared_lib)
    if fp8 is not None:
        b300_ep_fp8.combine_fp8_v10(rows, layout.inverse, prob, extra, dest, fp8.layer.lib)
    elif v9 is None:
        merge(rows, layout, prob, extra, dest, shard.lib, use_vector)
    else:
        merge_v9(rows, layout.inverse, prob, extra, dest, v9)
    return layout


@dataclass
class Exchange:
    """输入在4张卡复制，输出在整个图生命周期中保留同一对称多播映射。"""
    row: torch.Tensor
    group: dist.ProcessGroup
    mapping: symm._SymmetricMemory
    lib: ct.CDLL
    wide: ct.CDLL


def allocate(x: torch.Tensor, shard: Shard, group: dist.ProcessGroup) -> Exchange:
    """背景：归约应直接消费合并核写出的对称缓冲区。
    前因：普通张量地址没有绑定NVSwitch多播映射，显式复制会增加一轮访存。
    过程：只分配一份连续输出，核验4卡组序号、起点、容量与多播支持。
    后果：同一目标可交替测试NCCL、单向量多播与四向量多播。
    """
    assert group.size() == TP and group.rank() == shard.rank, "专家分片与通信组不符"
    assert x.dtype == torch.bfloat16 and x.ndim == 2 and x.size(1) == WIDTH and 0 < x.size(0) <= 32768, "EP4形状不符"
    assert x.get_device() == torch.cuda.current_device(), "输入须在本卡"
    row = symm.empty(tuple(x.shape), dtype=x.dtype, device=x.device)
    mapping = symm.rendezvous(row, group)
    assert mapping.multicast_ptr and mapping.world_size == TP and mapping.rank == shard.rank, "对称映射不匹配"
    assert not mapping.offset and row.nbytes <= mapping.buffer_size, "多播映射范围不足"
    assert row.data_ptr() == mapping.buffer_ptrs[shard.rank], "写回地址与对称区不匹配"
    lib = ct.CDLL(str(LIBRARY))
    lib.launch_tp4.argtypes, lib.launch_tp4.restype = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_void_p], ct.c_int
    shard.lib.reduce_ep.argtypes, shard.lib.reduce_ep.restype = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p], ct.c_int
    return Exchange(row, group, mapping, lib, shard.lib)


def reduce(exchange: Exchange, method: str) -> None:
    """背景：每张卡已在相同位置写出自己的BF16部分和。
    前因：一张卡提前覆盖仍被其它卡读取的位置会污染下一轮。
    过程：NCCL使用原地求和，两种多播都由对称区屏障包围读写。
    后果：返回后同一流可读取完整MLP结果，重放下一轮必须先重新写入部分和。
    """
    row, group, mapping = exchange.row, exchange.group, exchange.mapping
    if method == "nccl":
        dist.all_reduce(row, group=group)
    elif method == "mc":
        tp4_sum(row, group, v12, mapping, exchange.lib, [], 0)
    else:
        assert method == "mc4" and row.data_ptr() == mapping.buffer_ptrs[group.rank()], "无效归约方式或地址"
        mapping.barrier(timeout_ms=BARRIER_MS)
        status = exchange.wide.reduce_ep(mapping.multicast_ptr, row.size(0), group.rank(), torch.cuda.current_stream(row.device).cuda_stream)
        if status:
            raise RuntimeError(f"四向量多播失败{status}")
        mapping.barrier(timeout_ms=BARRIER_MS)
