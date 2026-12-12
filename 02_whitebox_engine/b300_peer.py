"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：35B采样的单步解码归约固定为64行2048列，组内四卡。
前因：交换机直接加和与本机环形BF16的舍入点不同，跨流重用信号页也可能读到旧值。
过程：对称区各保留两页载荷及对应代号，固定一个流和CTA划分，在当前组校验原生顺序。
后果：可分别选择点对点或多播发布。预填充和训练仍走原生通信。
"""

import ctypes as ct
from dataclasses import dataclass
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from prepare_assets import LAB

LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "peer_sum.so"
WORDS = 2 * 4 * 64 * 2048 + 2 * 128


@dataclass(frozen=True)
class Peer:
    """映射、双页、流和动态库句柄的生命周期均长于解码图。"""
    storage: torch.Tensor
    mapping: symm._SymmetricMemory
    lib: ct.CDLL
    variant: int
    multicast: bool
    stream: torch.cuda.Stream


def create_peer(group: dist.ProcessGroup, multicast: bool, variant: int) -> Peer:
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
    lib = ct.CDLL(str(LIB))
    lib.publish.argtypes = [ct.c_void_p] * 7 + [ct.c_int, ct.c_int, ct.c_void_p]
    lib.publish.restype = ct.c_int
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


@torch.no_grad()
def decode_peer(group: dist.ProcessGroup, method: str) -> Peer | None:
    """背景：原生环形算法和分段大小可能因机器及进程组而变。
    前因：若卡序、数据类型或块边界改变，本机测得的加法顺序不能直接迁移。
    过程：在实际通信组对比独立随机输入，分别核对立即执行与图重放，避免消耗采样随机流。
    后果：不兼容时全组拒绝启用，不会把已知不等价路径当成相同的实验。
    """
    if method == "nccl":
        return None
    assert method in ("unicast", "multicast"), "未知解码交换方式"
    peer = create_peer(group, method == "multicast", -8)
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
