"""【建议Review阅读顺序第16/17步】
背景：35B采样的单步解码归约固定为64行2048列，组内四卡。
前因：交换机直接加和与本机环形BF16的舍入点不同，跨流重用信号页也可能读到旧值。
过程：对称区各保留两页载荷及对应代号，固定一个流和CTA划分，在当前组校验原生顺序。
后果：可分别选择点对点或多播发布。预填充和训练仍走原生通信。
"""

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from . import bind_native, native_path
from .fusion import bind_fusion, skip_norm

WORDS = 2 * 4 * 64 * 2048 + 2 * 128
FUSED_PACKETS = 2 * 4 * 64 * 1024
MODES = ("nccl", "unicast", "multicast", "fused_mc", "fused_uc")


@dataclass(frozen=True)
class Peer:
    """映射、双页、流和动态库句柄的生命周期均长于解码图。"""
    storage: torch.Tensor
    mapping: symm._SymmetricMemory
    lib: ct.CDLL
    variant: int
    multicast: bool
    stream: torch.cuda.Stream


@dataclass(frozen=True)
class FusedPeer:
    """融合解码全归约与残差归一化的双页对称缓冲与设备代号状态。"""
    storage: torch.Tensor
    mapping: symm._SymmetricMemory
    state: torch.Tensor
    lib: ct.CDLL
    multicast: bool
    stream: torch.cuda.Stream


def _peer(lib: ct.CDLL) -> None:
    """背景：对端通信传入四卡基址。前因：默认指针会被截断。
    过程：声明发布入口签名。后果：对端读写使用完整地址。
    """
    lib.publish.argtypes = [ct.c_void_p] * 7 + [ct.c_int, ct.c_int, ct.c_void_p]
    lib.publish.restype = ct.c_int


def _fused(lib: ct.CDLL) -> None:
    """背景：对端归约和残差融合需要独立状态。前因：融合入口额外接收代号指针。
    过程：声明融合入口签名。后果：跨卡的双页通信可在图中重放。
    """
    ptr, num = ct.c_void_p, ct.c_int
    lib.tagged_decode.argtypes = [ptr] * 11 + [num, num, ptr]
    lib.tagged_decode.restype = num


def create_peer(group: dist.ProcessGroup, multicast: bool, variant: int, qwen_lib_dir: Path | None = None) -> Peer:
    """背景：不同粒度的压力测试需要相互独立的代号区。
    前因：若在一份缓冲区上切换行数，CTA可能复用别的块仍在读取的页。
    过程：在图外独立分配并清零控制字，等待全组就绪，绑定固定的发布入口。
    后果：正数指定整页信号的行数，负数表示逐字校验。负8和负16分别使用64和128个并发读块。
    """
    assert group.size() == 4 and variant in (1, 2, 4, 8, -1, -2, -4, -8, -16), "四卡固定行数"
    assert not torch.cuda.is_current_stream_capturing(), "通信区必须在图外建立"
    stream = torch.cuda.current_stream()
    region = symm.empty((WORDS,), dtype=torch.int32, device=stream.device)
    region.zero_()
    mapping = symm.rendezvous(region, group)
    assert mapping.world_size == 4 and mapping.rank == group.rank(), "对称区编号错误"
    assert mapping.buffer_size >= region.nbytes and not mapping.offset, "对称区不足或带偏移"
    assert mapping.buffer_ptrs[group.rank()] == region.data_ptr() and len(set(mapping.buffer_ptrs)) == 4, "指针不匹配"
    assert not multicast or mapping.multicast_ptr, "缺少多播地址"
    mapping.barrier(timeout_ms=30000)
    stream.synchronize()
    lib = bind_native(native_path("peer_sum", qwen_lib_dir), _peer)
    return Peer(region, mapping, lib, variant, multicast, stream)


def publish(x: torch.Tensor, peer: Peer) -> torch.Tensor:
    """背景：注意力投影是三维，专家局部和是二维，底层地址均连续。
    前因：在另一条流交叉提交会破坏世代推进，捕获后也不支持切换地址。
    过程：核验同卡同流、元素数和精度，将同一组的地址按本地编号传给CUDA。
    后果：返回独立结果，不覆盖原始输入，下一层可立即消费。
    """
    assert x.device == peer.storage.device and peer.stream == torch.cuda.current_stream(), "不能跨卡或跨流"
    assert not torch.is_grad_enabled() and x.dtype == torch.bfloat16 and x.is_contiguous(), "仅支持连续BF16推理"
    assert x.shape in ((64, 2048), (64, 1, 2048)), "仅处理单步64行"
    result = torch.empty_like(x)
    m = peer.mapping
    ptr = m.multicast_ptr if peer.multicast else 0
    status = peer.lib.publish(x.data_ptr(), result.data_ptr(), *m.buffer_ptrs, ptr, m.rank, peer.variant,
                              peer.stream.cuda_stream)
    if status:
        raise RuntimeError(f"对端归约发射失败{status}")
    return result


def create_fused_peer(group: dist.ProcessGroup, multicast: bool, qwen_lib_dir: Path | None = None) -> FusedPeer:
    """背景：融合归约加归一化直接消费局部投影结果并写出新残差和归一化激活。
    前因：双页64位带代号包需在图捕获前完成对称内存会合和设备代号清零。
    过程：分配524288个64位包与64行设备代号并绑定decode_ar_norm.so入口。
    后果：返回可供CUDA图长期重放的融合对端句柄，支持多播和纯单播两种模式。
    """
    assert group.size() == 4 and not torch.cuda.is_current_stream_capturing(), "融合归约区需四卡且在图外建立"
    stream = torch.cuda.current_stream()
    region = symm.empty((FUSED_PACKETS,), dtype=torch.int64, device=stream.device)
    region.zero_()
    mapping = symm.rendezvous(region, group)
    assert mapping.world_size == 4 and mapping.rank == group.rank(), "融合对称区编号错误"
    assert mapping.buffer_size >= region.nbytes and not mapping.offset, "融合对称区不足或带偏移"
    assert not multicast or mapping.multicast_ptr, "融合多播模式缺少多播地址"
    state = torch.zeros(64, dtype=torch.int32, device=stream.device)
    mapping.barrier(timeout_ms=30000)
    stream.synchronize()
    lib = bind_native(native_path("decode_ar_norm", qwen_lib_dir), _fused)
    return FusedPeer(region, mapping, state, lib, multicast, stream)


def fused_skip(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, peer: FusedPeer) -> tuple:
    """背景：单步解码每层残差与投影局部和均为64行2048列连续BF16。
    前因：分离全归约与归一化会额外写回256KiB中间结果并多一次核发射。
    过程：核验同流、形状与32字节对齐后直接发射带代号保序归约加RMSNorm单核。
    后果：单次发射同时返回新残差和归一化输出，与分离路径逐位一致。
    """
    assert not torch.is_grad_enabled() and peer.stream == torch.cuda.current_stream(), "融合归约仅支持同流无梯度推理"
    assert x.shape == y.shape and x.shape in ((64, 2048), (64, 1, 2048)) and w.shape == (2048,), "融合归约张量形状不符"
    dev = peer.storage.device
    assert all(t.device == dev and t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 32 == 0
               for t in (x, y, w)), "融合归约要求同卡32字节对齐连续BF16"
    skip_out = torch.empty_like(x)
    norm_out = torch.empty_like(x)
    m = peer.mapping
    p = m.buffer_ptrs
    rc = peer.lib.tagged_decode(
        y.data_ptr(), x.data_ptr(), w.data_ptr(), skip_out.data_ptr(), norm_out.data_ptr(),
        p[0], p[1], p[2], p[3], m.multicast_ptr if peer.multicast else 0,
        peer.state.data_ptr(), m.rank, int(peer.multicast), peer.stream.cuda_stream,
    )
    if rc:
        raise RuntimeError(f"融合解码归约归一化发射失败{rc}")
    return skip_out, norm_out


@torch.no_grad()
def _verify_fused(group: dist.ProcessGroup, peer: FusedPeer, qwen_lib_dir: Path | None = None) -> FusedPeer:
    """背景：融合归约归一化须同时保证跨卡求和序与平方和规约树均与原路径逐位一致。
    前因：任一位差都会在31步自回归解码中被放大并偏离原轨迹。
    过程：以独立随机输入在立即执行与CUDA图重放两种模式下对比原生NCCL加融合归一化。
    后果：验证全部残差与归一化输出零位差后方允许投入采样图使用。
    """
    plan = bind_fusion("all", qwen_lib_dir)
    dev = peer.storage.device
    gen = torch.Generator(device=dev).manual_seed(9100 + group.rank())
    x = torch.empty((64, 1, 2048), dtype=torch.bfloat16, device=dev)
    y = torch.empty((64, 1, 2048), dtype=torch.bfloat16, device=dev)
    w = torch.empty((2048,), dtype=torch.bfloat16, device=dev)
    w.normal_(generator=gen)
    dist.broadcast(w, group=group, group_src=0)
    graph = torch.cuda.CUDAGraph()
    for i in range(6):
        x.normal_(generator=gen)
        y.normal_(generator=gen)
        dist.broadcast(x, group=group, group_src=0)
        if i < 2:
            yr = y.clone()
            dist.all_reduce(yr, group=group)
            rs, rn = skip_norm(x, yr, w, plan)
            fs, fn = fused_skip(x, y, w, peer)
        elif i == 2:
            torch.cuda.synchronize()
            with torch.cuda.graph(graph, stream=peer.stream):
                yr = y.clone()
                dist.all_reduce(yr, group=group)
                rs, rn = skip_norm(x, yr, w, plan)
                fs, fn = fused_skip(x, y, w, peer)
        if i >= 2:
            graph.replay()
        ra = rs.view(torch.int16)  # [B,T,H | 64,1,2048 | i16 | 原生残差位模式]
        fa = fs.view(torch.int16)  # [B,T,H | 64,1,2048 | i16 | 融合残差位模式]
        rb = rn.view(torch.int16)  # [B,T,H | 64,1,2048 | i16 | 原生归一化位模式]
        fb = fn.view(torch.int16)  # [B,T,H | 64,1,2048 | i16 | 融合归一化位模式]
        changed = (ra != fa).sum() + (rb != fb).sum()
        dist.all_reduce(changed, group=group)
        assert not changed.item(), "融合解码归约归一化与原生路径存在位差"
    graph.reset()
    return peer


@torch.no_grad()
def decode_peer(group: dist.ProcessGroup, method: str, qwen_lib_dir: Path | None = None) -> Peer | FusedPeer | None:
    """背景：原生环形算法和分段大小可能因机器及进程组而变。
    前因：若卡序、数据类型或块边界改变，本机测得的加法顺序不能直接迁移。
    过程：在实际通信组对比独立随机输入，分别核对立即执行与图重放，避免消耗采样随机流。
    后果：不兼容时全组拒绝启用，不会把已知不等价路径当成相同的实验。
    """
    if method == "nccl":
        return None
    assert method in MODES[1:], "未知解码交换方式"
    if method in ("fused_mc", "fused_uc"):
        return _verify_fused(group, create_fused_peer(group, method == "fused_mc", qwen_lib_dir), qwen_lib_dir)
    peer = create_peer(group, method == "multicast", -8, qwen_lib_dir)
    gen = torch.Generator(device=peer.storage.device)
    gen.manual_seed(8900 + group.rank())
    x = torch.empty((64, 2048), dtype=torch.bfloat16, device=peer.storage.device)
    graph = torch.cuda.CUDAGraph()
    for i in range(10):
        x.normal_(generator=gen)
        if i < 2:
            y = x.clone()
            dist.all_reduce(y, group=group)
            z = publish(x, peer)
        elif i == 2:
            torch.cuda.synchronize()
            with torch.cuda.graph(graph, stream=peer.stream):
                y = x.clone()
                dist.all_reduce(y, group=group)
                z = publish(x, peer)
        if i >= 2:
            graph.replay()
        a = y.view(torch.int16)  # [T,H | 64,2048 | i16 | BF16原位模式]
        b = z.view(torch.int16)  # [T,H | 64,2048 | i16 | BF16原位模式]
        changed = (a != b).sum()
        dist.all_reduce(changed, group=group)
        assert not changed.item(), "本组NCCL与逐行环形顺序不符，请保留默认归约"
    graph.reset()
    return peer
