"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：35B单卡BF16分片占17372518816字节，其中40层路由专家占16106127360字节，493个非专家张量占1266391456字节。
前因：按BF16同步4对NVLink5需搬运69.49GB，且采样端收完再重排会破坏CUDA图固定地址并增加额外延迟。
过程：构建确定性压缩布局，先放1.266GB非专家段，补齐96字节后放40层256字节对齐的NVFP4专家块，并支持整块与分块流水同步。
后果：单卡压缩至5796260352字节，采样端持久地址零重排直连CUDA图，并支持独立逐字节校验与交替计时。
"""
import ctypes as ct, time
from dataclasses import dataclass, field
from cuda.bindings import runtime as rt
import torch
import torch.distributed as dist

from b300_ep_nvfp4 import INNER, LAYERS, LOCAL, SHARD_BF16_BYTES, WIDTH, LayerNvfp4, QuantWeight, pack_layer
from b300_micro_rl import HANDLE_BYTES, TP, cuda_result, exported

UP_FP4, UP_SF, UP_GN = LOCAL * 2 * INNER * (WIDTH // 2), LOCAL * 2 * INNER * (WIDTH // 16), LOCAL * 4
DN_FP4, DN_SF, DN_GN = LOCAL * WIDTH * (INNER // 2), LOCAL * WIDTH * (INNER // 16), LOCAL * 4
LAYER_NVFP4_BYTES = UP_FP4 + UP_SF + UP_GN + DN_FP4 + DN_SF + DN_GN
ROUTED_BF16_BYTES, ROUTED_NVFP4_BYTES = LAYERS * LOCAL * (2 * INNER * WIDTH + WIDTH * INNER) * 2, LAYERS * LAYER_NVFP4_BYTES
NON_EXPERT_BYTES = SHARD_BF16_BYTES - ROUTED_BF16_BYTES
EXPERT_OFFSET = (NON_EXPERT_BYTES + 255) // 256 * 256
COMPACT_BYTES, NON_EXPERT_COUNT, ROUTED_COUNT = EXPERT_OFFSET + ROUTED_NVFP4_BYTES, 493, 80


@dataclass(frozen=True)
class TensorSpec:
    """单个非专家张量在压缩传输区第0段中的确定性偏移、形状与精度。"""
    name: str; offset: int; nbytes: int; shape: tuple[int, ...]; dtype: torch.dtype


@dataclass(frozen=True)
class LayerSpan:
    """单层64个本地路由专家NVFP4块的基址及6个256字节对齐子张量偏移。"""
    layer: int; offset: int; nbytes: int; offsets: tuple[int, int, int, int, int, int]


@dataclass
class CompactWire:
    """确定性压缩IPC布局及绑定的持久非专家视图与40层NVFP4专家视图。"""
    group_rank: int; total_bytes: int; non_expert_bytes: int; expert_offset: int
    specs: list[TensorSpec]; spans: list[LayerSpan]
    wire: torch.Tensor | None = None
    weights: dict[str, torch.Tensor] = field(default_factory=dict)
    layers: list[LayerNvfp4] = field(default_factory=list)
    source: int = 0
    verify_ms: float = 0.0


def build_compact_layout(weights: dict[str, torch.Tensor], group_rank: int) -> CompactWire:
    """背景：训练组0..3与采样组4..7同号分片须完全对齐。前因：非专家区1266391456字节模256余160，直接拼接会失对齐。
    过程：核对573张量，按长度模32与名排布493非专家张量，补96字节后连续排列40层NVFP4块。后果：返回精确5796260352字节布局。"""
    assert 0 <= group_rank < TP and len(weights) == NON_EXPERT_COUNT + ROUTED_COUNT, "分片号或573张量数不符"
    for layer in range(LAYERS):
        up, dn = weights[f"layers.{layer}.mlp.experts.gate_up_proj"], weights[f"layers.{layer}.mlp.experts.down_proj"]
        assert up.shape == (LOCAL, 2 * INNER, WIDTH) and up.dtype == torch.bfloat16, f"第{layer}层上投影异常"
        assert dn.shape == (LOCAL, WIDTH, INNER) and dn.dtype == torch.bfloat16, f"第{layer}层下投影异常"
    non_experts = {k: v for k, v in weights.items() if ".mlp.experts." not in k}
    assert len(non_experts) == NON_EXPERT_COUNT, f"非专家张量数应为493，实际{len(non_experts)}"
    specs, offset = [], 0
    for name in sorted(non_experts, key=lambda k: (non_experts[k].nbytes % 32, k)):
        assert ".mlp.shared_expert" not in name or int(name.split(".")[1]) % TP == group_rank, f"共享专家{name}归属错"
        t = non_experts[name]
        assert offset % (32 if t.nbytes % 32 == 0 else 16) == 0, f"非专家{name}字节偏移未对齐"
        specs.append(TensorSpec(name, offset, t.nbytes, tuple(t.shape), t.dtype)); offset += t.nbytes
    assert offset == NON_EXPERT_BYTES and EXPERT_OFFSET % 256 == 0, "非专家段长度或专家基址对齐错"
    spans = []
    for layer in range(LAYERS):
        b = EXPERT_OFFSET + layer * LAYER_NVFP4_BYTES
        offs = (b, b + UP_FP4, b + UP_FP4 + UP_SF, b + UP_FP4 + UP_SF + UP_GN,
                b + UP_FP4 + UP_SF + UP_GN + DN_FP4, b + UP_FP4 + UP_SF + UP_GN + DN_FP4 + DN_SF)
        assert all(x % 256 == 0 for x in offs) and offs[5] + DN_GN == b + LAYER_NVFP4_BYTES, f"第{layer}层块偏移错"
        spans.append(LayerSpan(layer, b, LAYER_NVFP4_BYTES, offs))
    assert spans[-1].offset + spans[-1].nbytes == COMPACT_BYTES, "压缩分片总字节数校验失败"
    return CompactWire(group_rank, COMPACT_BYTES, NON_EXPERT_BYTES, EXPERT_OFFSET, specs, spans)


def bind_compact_views(compact: CompactWire, wire: torch.Tensor, ep_lib: ct.CDLL | None, source: int = 0) -> CompactWire:
    """背景：采样端CUDA图绑定固定地址，训练端也须直接原地量化入导出区。前因：热更新重切片或二次重排破坏静态图。
    过程：清零96字节填充，在连续uint8区原地构建493非专家视图与40层LayerNvfp4视图。后果：采样端拉取后零重排直连重放。"""
    assert wire.dtype == torch.uint8 and wire.is_contiguous() and wire.shape == (compact.total_bytes,), "缓冲布局不符"
    assert not wire.is_cuda or wire.data_ptr() % 256 == 0, "GPU压缩传输区基址须256字节对齐"
    wire[compact.non_expert_bytes:compact.expert_offset].zero_()
    views, layers = {}, []
    for s in compact.specs:
        raw = wire[s.offset:s.offset + s.nbytes].view(s.dtype)  # [E | 127139840 | bf16或fp32 | 原始连续段]
        dst = raw.reshape(s.shape)  # [N,K | 62080,2048 | bf16或fp32 | 非专家持久视图]
        assert not wire.is_cuda or dst.data_ptr() % (32 if s.nbytes % 32 == 0 else 16) == 0, f"{s.name}未对齐"
        views[s.name] = dst.detach()
    for sp in compact.spans:
        o0, o1, o2, o3, o4, o5 = sp.offsets
        u_fp4 = wire[o0:o1].reshape(LOCAL, 2 * INNER, WIDTH // 2)  # [E,N,K/2 | 64,1024,1024 | u8 | 上投影码]
        u_sf = wire[o1:o2].reshape(LOCAL, 2 * INNER, WIDTH // 16)  # [E,N,G | 64,1024,128 | u8 | 上投影刻度]
        u_gn = wire[o2:o3].view(torch.float32)  # [E | 64 | fp32 | 上投影增益]
        d_fp4 = wire[o3:o4].reshape(LOCAL, WIDTH, INNER // 2)  # [E,N,K/2 | 64,2048,256 | u8 | 下投影码]
        d_sf = wire[o4:o5].reshape(LOCAL, WIDTH, INNER // 16)  # [E,N,G | 64,2048,32 | u8 | 下投影刻度]
        d_gn = wire[o5:sp.offset + sp.nbytes].view(torch.float32)  # [E | 64 | fp32 | 下投影增益]
        assert not wire.is_cuda or all(t.data_ptr() % 256 == 0 for t in (u_fp4, u_sf, u_gn, d_fp4, d_sf, d_gn)), "专家块未对齐"
        layers.append(LayerNvfp4(QuantWeight(u_fp4, u_sf, u_gn, 2 * INNER, WIDTH),
                                 QuantWeight(d_fp4, d_sf, d_gn, WIDTH, INNER), ep_lib))
    compact.wire, compact.weights, compact.layers, compact.source = wire, views, layers, source
    return compact


def open_compact_pair(rank: int, device: torch.device, size: int = COMPACT_BYTES, reverse: bool = False) -> int:
    """背景：标准拉取由训练卡导出，直推流水由采样卡导出持久区。前因：PyTorch子块不可导出IPC句柄。
    过程：按reverse方向用cudaMalloc分配精确长度并交换64字节句柄。后果：返回对端或本地基址，可用exported包装。"""
    exporter, peer = ((rank >= TP) if reverse else (rank < TP)), (rank - TP if rank >= TP else rank + TP)
    wire = torch.empty(HANDLE_BYTES, dtype=torch.uint8, device=device)  # [B | 64 | u8 | IPC句柄字节]
    if exporter:
        ptr, = cuda_result(rt.cudaMalloc(size))
        handle, = cuda_result(rt.cudaIpcGetMemHandle(ptr))
        wire.copy_(torch.tensor(list(ct.string_at(handle.getPtr(), HANDLE_BYTES)), dtype=torch.uint8))
    for work in dist.batch_isend_irecv([dist.P2POp(dist.isend if exporter else dist.irecv, wire, peer)]): work.wait()
    if not exporter:
        handle = rt.cudaIpcMemHandle_t(); ct.memmove(handle.getPtr(), bytes(wire.tolist()), HANDLE_BYTES)
        ptr, = cuda_result(rt.cudaIpcOpenMemHandle(handle, rt.cudaIpcMemLazyEnablePeerAccess))
    return ptr


def close_compact_pair(rank: int, ptr: int, reverse: bool = False) -> None:
    """背景：导入端仍访问导出区时提前释放会非法访存。前因：须先关导入句柄并8卡会合。
    过程：同步本卡，关闭导入映射，屏障后再由导出端cudaFree。后果：安全清理持久IPC映射。"""
    exporter = (rank >= TP) if reverse else (rank < TP)
    torch.cuda.synchronize()
    if not exporter: cuda_result(rt.cudaIpcCloseMemHandle(ptr))
    dist.barrier()
    if exporter: cuda_result(rt.cudaFree(ptr))


def copy_non_experts(compact: CompactWire, bf16_weights: dict[str, torch.Tensor], stream: torch.cuda.Stream) -> str:
    """背景：493个非专家张量共1.266GB，原分片中与专家交错存放。前因：逐个复制会触发493次核发射开销。
    过程：优先同址零拷贝或整段单次DMA，否则按BF16与FP32分两组融合批量复制。后果：最多2次发射完成打包。"""
    assert compact.wire is not None and compact.wire.is_cuda and len(compact.weights) == NON_EXPERT_COUNT, "视图未绑定CUDA"
    if all(bf16_weights[s.name].data_ptr() == compact.weights[s.name].data_ptr() for s in compact.specs): return "alias"
    src0 = bf16_weights[compact.specs[0].name].data_ptr()
    if all(bf16_weights[s.name].is_contiguous() and bf16_weights[s.name].data_ptr() == src0 + s.offset for s in compact.specs):
        cuda_result(rt.cudaMemcpyAsync(compact.wire.data_ptr(), src0, compact.non_expert_bytes,
                                       rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, rt.cudaStream_t(stream.cuda_stream)))
        return "bulk"
    with torch.cuda.stream(stream):
        for pred in (lambda dt: dt != torch.float32, lambda dt: dt == torch.float32):
            torch._foreach_copy_([compact.weights[s.name] for s in compact.specs if pred(s.dtype)],
                                 [bf16_weights[s.name] for s in compact.specs if pred(s.dtype)])
    return "foreach"


def quant_range(compact: CompactWire, bf16_weights: dict[str, torch.Tensor], ep_lib: ct.CDLL,
                l0: int, l1: int, stream: torch.cuda.Stream,
                event: torch.cuda.Event | None = None) -> torch.cuda.Event:
    """背景：每层路由专家含上投影与下投影两个三维BF16张量。前因：整块与分块流水共用层段量化逻辑。
    过程：在compute_stream上原位量化第l0到l1层并记录完成事件。后果：输出直接落入导出区并返回轻量事件。"""
    with torch.cuda.stream(stream):
        for layer in range(l0, l1):
            pack_layer(bf16_weights[f"layers.{layer}.mlp.experts.gate_up_proj"],
                       bf16_weights[f"layers.{layer}.mlp.experts.down_proj"], ep_lib, compact.layers[layer])
    ev = torch.cuda.Event() if event is None else event
    ev.record(stream)
    return ev


class AdamPush:
    """背景：训练卡导入采样卡导出的IPC地址。前因：整片更新结束再量化会暴露全部刷新延迟。
    过程：六个段尾事件依次放行前缀复制和五段量化，复制流串行向同号采样卡直推。
    后果：最后一个复制事件覆盖整片，训练流在返回训练统计后才等待它。
    """

    def __init__(self, rank: int, compact: CompactWire, weights: dict[str, torch.Tensor],
                 compute: torch.cuda.Stream, copy: torch.cuda.Stream) -> None:
        """背景：单机八进程的本地编号等于设备号。前因：反向导出时本地与远端地址不能相同。
        过程：核对分片、设备与指针，预建各段同步事件。后果：训练期间只复用固定地址和事件。
        """
        wire = compact.wire
        assert wire is not None and wire.is_cuda and wire.nbytes == COMPACT_BYTES, "压缩分片未绑定"
        assert 0 <= rank < TP and rank == compact.group_rank == wire.get_device(), "训练卡与压缩分片号不符"
        assert compact.source and compact.source != wire.data_ptr() and compute != copy, "直推地址或侧流无效"
        assert len(compact.layers) == LAYERS and compact.layers[0].lib is not None, "量化视图未就绪"
        self.rank, self.compact, self.weights = rank, compact, weights
        self.compute, self.copy = compute, copy
        self.adam = [torch.cuda.Event() for _ in range(6)]
        self.quant = [torch.cuda.Event() for _ in range(5)]
        self.done = torch.cuda.Event()
        self.next_chunk = 0

    def enqueue(self, chunk: int, train: torch.cuda.Stream) -> None:
        """背景：前缀包含固定的96字节零填充，专家每段八层。前因：同段读者必须等待更新写完。
        过程：前缀直接等训练事件，专家先在同一量化流复用峰值区，复制流再等量化事件。
        后果：每个字节只直推一次，末段事件同时覆盖本轮全部量化和复制。
        """
        assert chunk == self.next_chunk and 0 <= chunk < 6, "更新段号重复或跳段"
        assert train != self.copy and train != self.compute, "训练流不能与两条侧流共用"
        compact = self.compact
        self.adam[chunk].record(train)
        if chunk == 0:
            self.copy.wait_event(self.adam[0])
            offset, size = 0, compact.expert_offset
        else:
            first = (chunk - 1) * 8
            self.compute.wait_event(self.adam[chunk])
            ready = quant_range(compact, self.weights, compact.layers[0].lib, first, first + 8,
                                self.compute, self.quant[chunk - 1])
            self.copy.wait_event(ready)
            offset = compact.spans[first].offset
            size = compact.spans[first + 7].offset + compact.spans[first + 7].nbytes - offset
        cuda_result(rt.cudaMemcpyPeerAsync(compact.source + offset, self.rank + TP,
                                           compact.wire.data_ptr() + offset, self.rank, size,
                                           rt.cudaStream_t(self.copy.cuda_stream)))
        self.next_chunk += 1
        if chunk == 5:
            self.done.record(self.copy)

    def join(self) -> None:
        """背景：训练统计会在当前流回读标量。前因：提前等待复制会把尾部延迟计入训练。
        过程：训练返回后将复制尾事件接回原训练流并同步。后果：全局屏障前本卡的远端写入已结束。
        """
        assert self.next_chunk == 6, "六段更新必须全部发射后才能提交"
        train = torch.cuda.current_stream()
        train.wait_event(self.done)
        train.synchronize()
        self.next_chunk = 0


@torch.no_grad()
def publish_compact_nvfp4(rank: int, source: int, compact_wire: CompactWire,
                          bf16_weights: dict[str, torch.Tensor] | None, ep_lib: ct.CDLL | None,
                          compute_stream: torch.cuda.Stream, copy_stream: torch.cuda.Stream,
                          direct_peer_dst: int = 0, chunk_layers: int = 0, verify: bool = False) -> float:
    """背景：每轮更新需同步493非专家张量与40层NVFP4专家至采样卡持久地址。前因：串行量化再搬运会暴露全量量化时延。
    过程：支持直推事件流水、两阶段整块拉取与分块屏障拉取三种路径，并可选经NCCL逐字节校验。后果：返回同步毫秒数。"""
    assert compact_wire.wire is not None and compact_wire.wire.is_cuda and len(compact_wire.layers) == LAYERS, "视图未就绪"
    assert 0 <= chunk_layers <= LAYERS and (chunk_layers == 0 or LAYERS % chunk_layers == 0), "分块层数须整除40"
    wire, kind = compact_wire.wire, rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
    local_ptr, copy_raw = wire.data_ptr(), rt.cudaStream_t(copy_stream.cuda_stream)
    cp = lambda dst, src, n: cuda_result(rt.cudaMemcpyAsync(dst, src, n, kind, copy_raw))
    step = chunk_layers if chunk_layers > 0 else LAYERS
    chunks = [(l0, min(l0 + step, LAYERS)) for l0 in range(0, LAYERS, step)]
    dist.barrier(); torch.cuda.synchronize(); start = time.perf_counter()
    if direct_peer_dst:
        if rank < TP:
            assert bf16_weights is not None and ep_lib is not None and direct_peer_dst != local_ptr, "直推参数无效"
            copy_non_experts(compact_wire, bf16_weights, copy_stream)
            cp(direct_peer_dst, local_ptr, compact_wire.expert_offset)
            for l0, l1 in chunks:
                copy_stream.wait_event(quant_range(compact_wire, bf16_weights, ep_lib, l0, l1, compute_stream))
                off = compact_wire.spans[l0].offset
                cp(direct_peer_dst + off, local_ptr + off, (l1 - l0) * LAYER_NVFP4_BYTES)
            copy_stream.synchronize(); compute_stream.synchronize()
    elif chunk_layers == 0:
        if rank < TP:
            assert bf16_weights is not None and ep_lib is not None and source == local_ptr, "整块导出指针须一致"
            copy_non_experts(compact_wire, bf16_weights, copy_stream)
            quant_range(compact_wire, bf16_weights, ep_lib, 0, LAYERS, compute_stream)
            compute_stream.synchronize(); copy_stream.synchronize()
        dist.barrier()
        if rank >= TP: cp(local_ptr, source, compact_wire.total_bytes); copy_stream.synchronize()
    else:
        events = []
        if rank < TP:
            assert bf16_weights is not None and ep_lib is not None and source == local_ptr, "分块导出指针须一致"
            copy_non_experts(compact_wire, bf16_weights, copy_stream)
            head_ev = torch.cuda.Event(); head_ev.record(copy_stream)
            events = [quant_range(compact_wire, bf16_weights, ep_lib, l0, l1, compute_stream) for l0, l1 in chunks]
            head_ev.synchronize()
        dist.barrier()
        if rank >= TP: cp(local_ptr, source, compact_wire.expert_offset)
        for idx, (l0, l1) in enumerate(chunks):
            if rank < TP: events[idx].synchronize()
            dist.barrier()
            if rank >= TP:
                off = compact_wire.spans[l0].offset
                cp(local_ptr + off, source + off, (l1 - l0) * LAYER_NVFP4_BYTES)
        (compute_stream if rank < TP else copy_stream).synchronize()
    dist.barrier(); torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000.0
    if verify:
        verify_compact(rank, compact_wire)
    return elapsed


def verify_compact(rank: int, compact_wire: CompactWire) -> None:
    """背景：整片和分段直推使用同一字节布局。前因：二次传输必须在直推完成后独立进行。
    过程：经NCCL发送训练片并逐字节比较采样片。后果：只记录完整核对及其屏障的时间。
    """
    wire = compact_wire.wire
    assert wire is not None, "校验前必须绑定压缩分片"
    check_start = time.perf_counter()
    expected = None if rank < TP else torch.empty_like(wire)
    op = dist.P2POp(dist.isend, wire, rank + TP) if rank < TP else dist.P2POp(dist.irecv, expected, rank - TP)
    for work in dist.batch_isend_irecv([op]): work.wait()
    assert rank < TP or torch.equal(wire, expected), f"第{rank}卡的5.796GB压缩IPC副本与独立校验不一致"
    dist.barrier()
    torch.cuda.synchronize()
    compact_wire.verify_ms = (time.perf_counter()-check_start)*1000


def compare_compact_ipc(rank: int, source: int, compact_wire: CompactWire,
                        bf16_weights: dict[str, torch.Tensor] | None, ep_lib: ct.CDLL | None,
                        compute_stream: torch.cuda.Stream, copy_stream: torch.cuda.Stream,
                        direct_peer_dst: int = 0, chunk_layers: int = 8,
                        steps: int = 10, warmup: int = 2) -> list[dict[str, float]]:
    """背景：对比两阶段整块拉取与分块流水搬运需消除频率漂移。前因：顺序分段测会把升频误计为流水收益。
    过程：每轮交替测bulk与pipelined路径，预热后在首轮正式样本校验字节。后果：返回逐轮配对耗时列表。"""
    assert steps > 0 and warmup >= 0 and chunk_layers > 0 and LAYERS % chunk_layers == 0, "对比参数无效"
    samples = []
    for i in range(warmup + steps):
        row = {}
        for chunk in ((0, chunk_layers) if i % 2 == 0 else (chunk_layers, 0)):
            ms = publish_compact_nvfp4(rank, source, compact_wire, bf16_weights, ep_lib, compute_stream,
                                       copy_stream, direct_peer_dst if chunk > 0 else 0, chunk, verify=(i == warmup))
            row["pipelined_ms" if chunk > 0 else "bulk_ms"] = ms
        if i >= warmup: samples.append(row)
    return samples
