"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第4/5步】
背景：专家分组投影按128个词元对齐，输出特征数是256的倍数。
前因：沿词元配对会给块数为奇数的专家引入额外填充。
过程：交换乘加操作数，两个CTA分担特征行和词元列，在回写时转置。
后果：每对CTA恰好消费一个路由块，前向和输入梯度都输出行主序BF16。
"""

from collections.abc import Callable
from functools import lru_cache

import cutlass.torch as torch_adapter
import cutlass as cl
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05 as tc, warp
from cutlass.cute.runtime import make_fake_stream, make_ptr, nullptr
import cutlass.pipeline as pl
import cutlass.utils as cu
import torch

from .layout import BLOCK_K, check_coordinates, GRID_N, ROWS, SF_SCALE, SF_TYPE, THREADS
from .layout import make_mxf8f6f4_mma, make_pipeline, reduce_tile

_FORMATS = {"e4m3": cl.Float8E4M3FN, "e2m3": cl.Float6E2M3FN, "e3m2": cl.Float6E3M2FN}
_STRIP = 32
_HALF = ROWS // 2


@cute.jit
def _coordinates(work: cl.Int32, kb: cute.Tensor, table: cute.Tensor, cols: cl.Constexpr,
                 g: cl.Constexpr) -> tuple:
    """背景：同一专家的路由块连续，每块对应若干特征对。
    前因：尾组高度可能小于指定组高，直接按固定高度交错会越过专家边界。
    过程：从原始行块查所属专家，在组内先枚举行块，再推进特征对。
    后果：传输和回写得到一致的坐标，组高为一时省去前缀读取。
    """
    bx = cl.Int32(cl.Uint32(work) // cl.Uint32(cols))
    by = work - bx * cols
    expert = table[bx]
    if cl.const_expr(g > 1):
        lo = kb[expert]
        first = bx - ((bx - lo) & (g - 1))
        height = cute.min(g, kb[expert + 1] - first)
        offset = work - first * cols
        # 常用投影至多八个特征对，按位求商可避免运行期整数除法。
        if cl.const_expr(cols <= 8):
            by = cl.Int32(0)
            for bit in cl.range_constexpr(3):
                step = 4 >> bit
                if cl.const_expr(step < cols):
                    by += cl.Int32(offset >= (by + step) * height) * step
        else:
            by = offset // height
        bx = first + offset - by * height
    return bx, by, expert


@cute.jit
def _load_pair(args: tuple, shared: tuple, pab: pl.PipelineProducer, bx: cl.Int32, w: cl.Int32,
               rank: cl.Int32, blocks: cl.Constexpr) -> pl.PipelineProducer:
    """背景：物理A是本地128行权重，物理B是本地64行激活。
    前因：双CTA各取半块激活，但缩放复制需要完整128行指数。
    过程：仅激活数据叠加簇内偏移，四项传输都向簇首的同一屏障计数。
    后果：每级每侧在共享内存占25KiB，跨任务保留环槽与相位。
    """
    (tw, gw), (tx, gx), (tsw, gsw), (tsx, gsx) = args
    a, b, sa, sb = shared
    fw = cute.local_tile(gw, (ROWS, BLOCK_K), (w, None))  # [F,K,T | 128,128,T | FP8/6 | K连续]
    fx = cute.local_tile(gx, (_HALF, BLOCK_K), (bx * 2 + rank, None))  # [M,K,T | 64,128,T | E4M3 | K连续]
    sw = cute.local_tile(gsw, (ROWS, 4, 1), (0, None, w))  # [R,C,G,T | 128,4,1,T | UE8M0 | 交错]
    sx = cute.local_tile(gsx, (ROWS, 4, 1), (0, None, bx))  # [R,C,G,T | 128,4,1,T | UE8M0 | 交错]
    one = cute.make_layout(1)
    da, ra = cpasync.tma_partition(tw, 0, one, cute.group_modes(a, 0, 3), cute.group_modes(fw, 0, 2))
    db, rb = cpasync.tma_partition(tx, 0, one, cute.group_modes(b, 0, 3), cute.group_modes(fx, 0, 2))
    ds, rs = cpasync.tma_partition(tsw, 0, one, cute.group_modes(sa, 0, 3), cute.group_modes(sw, 0, 3))
    dt, rt = cpasync.tma_partition(tsx, 0, one, cute.group_modes(sb, 0, 3), cute.group_modes(sx, 0, 3))
    for k in cl.range(blocks, unroll=1):
        slot = pab.acquire_and_advance()
        cute.copy(tw, ra[None, k], da[None, slot.index], tma_bar_ptr=slot.barrier)
        cute.copy(tx, rb[None, k], db[None, slot.index], tma_bar_ptr=slot.barrier)
        cute.copy(tsw, rs[None, k], ds[None, slot.index], tma_bar_ptr=slot.barrier)
        cute.copy(tsx, rt[None, k], dt[None, slot.index], tma_bar_ptr=slot.barrier)
    return pab


@cute.jit
def _transpose_store(acc: cute.Tensor, out: tuple, buf: cute.Tensor, bx: cl.Int32, by: cl.Int32,
                     wid: cl.Int32, done: pl.PipelineConsumer.ImmutableResourceHandle) -> None:
    """背景：TMEM行是特征，目标行是词元，连续64个BF16正好占128字节。
    前因：直接按线程逐列写会产生大量窄存储，且不能按整行发起混排传输。
    过程：以16行乘256位读取匹配转置矩阵存储的片段，每条带分两次二维TMA写出。
    后果：两槽交替，复用前等待旧读取结束，栅栏后才向异步代理提交新条带。
    【执行线程范围】四个回写Warp共同转置，只有Warp0发起二维存储并等待提交组。
    【片上物理坐标】每槽按两个32行乘64列的独立混排块存放，特征坐标连续。
    【硬件同步不变量】最后一次TMEM加载结束才归还累加槽，屏障3保护共享槽的读写切换。
    """
    atom, dst = out
    tx, _, _ = cute.arch.thread_idx()
    tile = cute.local_tile(dst, (ROWS, ROWS), (by, bx))  # [F,M | 128,128 | BF16 | 特征连续]
    g = cute.flat_divide(tile, (_HALF, _STRIP))
    s = cute.flat_divide(buf, (_HALF, _STRIP))
    src, glob = cpasync.tma_partition(atom, 0, cute.make_layout(1), cute.group_modes(s, 0, 2),
                                     cute.group_modes(g, 0, 2))
    parts = cute.flat_divide(acc[(None, None), 0, 0], (ROWS, _STRIP))
    ld = cute.make_copy_atom(tc.Ld16x256bOp(tc.Repetition.x4), cl.Float32)
    read = tc.make_tmem_copy(ld, parts[None, None, 0, 0])
    write = cute.make_tiled_copy_D(cute.make_copy_atom(warp.StMatrix8x8x16bOp(True, 4), cl.BFloat16), read)
    r = read.get_slice(tx)
    t = write.get_slice(tx)
    inp = r.partition_S(parts)
    dest = t.partition_D(buf)
    shape = r.partition_D(buf[None, None, 0]).shape
    reg = cute.make_rmem_tensor(shape, cl.Float32)
    half = cute.make_rmem_tensor(shape, cl.BFloat16)
    for j in cl.range_constexpr(ROWS // _STRIP):
        st = j % 2
        cute.copy(read, inp[None, None, None, 0, j], reg)
        cute.arch.fence_view_async_tmem_load()
        if cl.const_expr(j == ROWS // _STRIP - 1):
            done.release()
        half.store(reg.load().to(cl.BFloat16))
        if wid == 0:
            cute.arch.cp_async_bulk_wait_group(1, read=True)
        cute.arch.barrier(barrier_id=3, number_of_threads=ROWS)
        cute.copy(write, t.retile(half), dest[None, None, None, st])
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier(barrier_id=3, number_of_threads=ROWS)
        if wid == 0:
            cute.copy(atom, src[None, None, 0, st], glob[None, None, j])
            cute.arch.cp_async_bulk_commit_group()


@cute.kernel
def pair_kernel(mma: cute.TiledMma, args: tuple, out: tuple, kb: cute.Tensor, table: cute.Tensor,
                blocks: cl.Constexpr, cols: cl.Constexpr, stages: cl.Constexpr, g: cl.Constexpr,
                bits: cl.Constexpr) -> None:
    """背景：74个常驻簇循环领取逻辑128行乘256列的任务。
    前因：各簇任务数可能不同，且最后一轮可能没有工作。
    过程：三组线程独立按相同步长遍历，簇首推进乘加，两个CTA各写一半特征。
    后果：空簇只初始化并释放资源，无需主机读取路由长度。
    【执行线程范围】每侧Warp5发TMA，簇首Warp4发乘加，每侧Warp0至3转置回写。
    【片上物理坐标】TMEM前256列存两份结果，随后两组缩放各占每级4列，SMEM回写占16KiB。
    【硬件同步不变量】簇首等待两侧传输，256个读者共同归还累加槽，退出前排空回写。
    """
    wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bid, _, _ = cute.arch.block_idx()
    rank, start = bid % 2, bid // 2
    total, stride = kb[cute.size(kb) - 1] * cols, GRID_N // 2
    if wid == 5:
        for atom, _ in args:
            cpasync.prefetch_descriptor(atom)
        cpasync.prefetch_descriptor(out[0])
    # 公共流水按128行八位加64行可变位宽计数，交换后等效位宽为2倍权重位宽减8。
    pab, cab, pac, cac, tm, shared = make_pipeline(mma, 2, ROWS, stages, 2, bits * 2 - 8)
    layout = cute.make_layout(((_HALF, 2), _STRIP, 2), stride=((1, _HALF * _STRIP), _HALF, ROWS * _STRIP))
    buf = cu.SmemAllocator().allocate_tensor(cl.BFloat16, layout, 1024, swizzle=cute.make_swizzle(3, 4, 3))
    if wid != 5:
        tm.wait_for_alloc()
    base = tm.retrieve_ptr(cl.Float32)
    frag = mma.make_fragment_C(mma.partition_shape_C((2 * ROWS, ROWS))).layout
    if wid == 5:
        for work in range(start, total, stride):
            bx, by, e = _coordinates(work, kb, table, cols, g)
            pab = _load_pair(args, shared, pab, bx, (e * cols + by) * 2 + rank, rank, blocks)
        pab.tail()
    if wid == 4 and rank == 0:
        for work in range(start, total, stride):
            slot = pac.acquire_and_advance()
            acc = cute.make_tensor(base + slot.index * ROWS, frag)  # [F,M | 128,128 | FP32 | TMEM分槽]
            cab = reduce_tile(mma, acc, shared, base + 256, cab, blocks, ROWS, stages)
            slot.commit()
        pac.tail()
    if wid < 4:
        for work in range(start, total, stride):
            bx, by, _ = _coordinates(work, kb, table, cols, g)
            done = cac.wait_and_advance()
            acc = cute.make_tensor(base + cute.assume(done.index * ROWS, divby=ROWS), frag)  # [F,M | 128,128 | FP32 | TMEM分槽]
            _transpose_store(acc, out, buf, bx, by * 2 + rank, wid, done)
        if wid == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=False)
    pl.sync(barrier_id=2)
    tm.relinquish_alloc_permit()
    tm.free(base)


@cute.jit
def _maps(ptr: cute.Pointer, sf: cute.Pointer, rows: cl.Int32, k: cl.Constexpr,
          width: cl.Constexpr, dtype: cl.Constexpr) -> tuple:
    """背景：权重按专家叠放，激活按路由块叠放。
    前因：FP6需由TMA展开，指数已经交错且两侧传输尺寸相同。
    过程：数据按逻辑位宽描述，指数每128行组成一个独立平面。
    后果：两种数据都按K连续读入，缩放按原始字节序抵达共享内存。
    """
    read = cpasync.CopyBulkTensorTileG2SOp(tc.CtaGroup.TWO)
    data = cute.make_tensor(cute.recast_ptr(ptr, dtype=dtype), cute.make_layout((rows, k), stride=(k, 1)))
    tile = (width, BLOCK_K)
    sw = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(tile, stride=(BLOCK_K, 1)))
    scales = cute.make_layout((ROWS, k // SF_SCALE, rows // ROWS))
    x = cute.make_tensor(cute.recast_ptr(sf, dtype=SF_TYPE), scales)  # [R,C,G | 128,K/32,G | UE8M0 | 交错]
    box = (ROWS, 4, 1)
    return (cpasync.make_tiled_tma_atom(read, data, sw, tile, internal_type=cl.Uint8),
            cpasync.make_tiled_tma_atom(read, x, cute.make_layout(box), box, internal_type=cl.Uint8))


@cute.jit
def _launch(a: cute.Pointer, b: cute.Pointer, sa: cute.Pointer, sb: cute.Pointer, kb: cute.Pointer,
            table: cute.Pointer, c: cute.Pointer, cap: cl.Int32, stream: torch_adapter.cuda.CUstream,
            n: cl.Constexpr, k: cl.Constexpr, stages: cl.Constexpr, g: cl.Constexpr, fmt: cl.Constexpr,
            local_experts: cl.Constexpr) -> None:
    """背景：外部接口以激活为左操作数，指令以权重为左操作数。
    前因：交换后输出特征必须沿物理第一维连续。
    过程：按特征连续视图构造二维输出描述符，输入按物理顺序传给内核。
    后果：同一份编译产物适配不同路由容量，输出无需额外转置内核。
    """
    rows = cap * ROWS
    dtype = _FORMATS[fmt]
    mma = make_mxf8f6f4_mma(dtype, cl.Float8E4M3FN, 256, 128, True)
    tw, sw = _maps(b, sb, local_experts * n, k, ROWS, dtype)
    tx, sx = _maps(a, sa, rows, k, _HALF, cl.Float8E4M3FN)
    dst = cute.make_tensor(c, cute.make_layout((n, rows), stride=(1, n)))  # [F,M | 256C,128B | BF16 | 特征连续]
    box = (_HALF, _STRIP)
    layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(box))
    store, coord = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), dst, layout, box)
    prefix = cute.make_tensor(kb, cute.make_layout(local_experts + 1))
    owners = cute.make_tensor(table, cute.make_layout(cap))
    pair_kernel(mma, (tw, tx, sw, sx), (store, coord), prefix, owners, k // BLOCK_K, n // 256, stages, g, dtype.width).launch(
        grid=(GRID_N, 1, 1), block=(THREADS, 1, 1), cluster=(2, 1, 1), stream=stream)


@lru_cache(maxsize=None)
def compile_mxfp8_mgrouped_pair(N: int, K: int, stages: int = 8, swizzle_g: int = 4,
                                b_fmt: str = "e4m3", *, local_experts: int) -> Callable:
    """背景：投影维度和调度参数在编译期固定。
    前因：双CTA需要完整特征对和完整归约块，共享内存最多容纳八级输入。
    过程：校验静态参数，按目标架构缓存带占位流的可执行函数。
    后果：调用时依次传入七个指针、行块容量及当前CUDA流。
    """
    check_coordinates(local_experts, N, K, 1)
    if N <= 0 or N % 256 or K <= 0 or K % BLOCK_K:
        raise ValueError("N must be a positive multiple of 256 and K of 128")
    if b_fmt not in _FORMATS or not 1 <= stages <= 8 or swizzle_g not in (1, 2, 4, 8):
        raise ValueError("invalid weight format, stage count or expert group height")
    u8 = nullptr(cl.Uint8, cute.AddressSpace.gmem, 32)
    bf = nullptr(cl.BFloat16, cute.AddressSpace.gmem, 32)
    i32 = nullptr(cl.Int32, cute.AddressSpace.gmem, 4)
    return cute.compile(_launch, u8, u8, u8, u8, i32, i32, bf, cl.Int32(1), make_fake_stream(),
                        N, K, stages, swizzle_g, b_fmt, local_experts, options="--gpu-arch=sm_103a")


@lru_cache(maxsize=128)
def _launch_args(fn: Callable, addresses: tuple, cap: int, stream: int, local_experts: int) -> tuple:
    """背景：训练中同一组已分配缓冲区会反复出现在同一条流上。
    前因：每次生成七份指针包装和启动参数会增加主机开销。
    过程：以编译结果、地址、容量、流和专家数为键，保留参数及其适配对象直到调用结束。
    后果：仅缓存主机端的参数描述，不持有张量，也不缓存元数据内容。
    """
    dtypes = (cl.Uint8,) * 4 + (cl.Int32, cl.Int32, cl.BFloat16)
    ptrs = [make_ptr(t, p, cute.AddressSpace.gmem, assumed_align=4 if t == cl.Int32 else 32)
            for t, p in zip(dtypes, addresses)]
    args = (*ptrs, cl.Int32(cap), torch_adapter.cuda.CUstream(stream))
    packed, owners = fn.generate_execution_args(*args)
    return packed, args, owners


@lru_cache(maxsize=64)
def _executor(fn: Callable, index: int, local_experts: int) -> Callable:
    """背景：编译结果可以跨卡共享，执行上下文则与设备绑定。
    前因：直接复用首次调用创建的默认执行器可能误用其他卡的上下文。
    过程：每个编译结果按逻辑卡号和本地专家数选择独立执行器。
    后果：多卡共享进程时仍按输入所在设备启动。
    """
    return fn.to(index)


def mxfp8_mgrouped_pair(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
                         kb: torch.Tensor, table: torch.Tensor, c: torch.Tensor, *,
                         stages: int = 8, swizzle_g: int = 4, b_fmt: str = "e4m3",
                         local_experts: int | None = None) -> None:
    """背景：连续字节输入为激活[P,K]和权重[E,N,K字节数]，对应指数为[P,K/32]和[E,N,K/32]。
    前因：P为128倍容量，指数按128行交错，权重每行占K或3K/4字节。
    过程：校验同卡缓冲区，在当前流读取整型块前缀[E+1]与专家表[P/128]。
    后果：仅覆盖BF16输出[P,N]的有效块，调用方保证前缀不越界、表与前缀一致且填充行为零。
    """
    if a.ndim != 2 or b.ndim != 3 or not a.is_cuda:
        raise ValueError("expected CUDA activations [P,K] and weights [E,N,K_bytes]")
    p, k = a.shape
    n, device = b.shape[1], a.device
    if p <= 0 or p % ROWS:
        raise ValueError("P must be a positive multiple of 128")
    local_experts = b.size(0) if local_experts is None else local_experts
    check_coordinates(local_experts, n, k, (p // ROWS) * (n // 256), p // ROWS)
    fn = compile_mxfp8_mgrouped_pair(n, k, stages, swizzle_g, b_fmt, local_experts=local_experts)
    row_bytes = k * _FORMATS[b_fmt].width // 8
    cap = p // ROWS
    shapes = ((p, k), (local_experts, n, row_bytes), (p, k // SF_SCALE), (local_experts, n, k // SF_SCALE),
              (local_experts + 1,), (cap,), (p, n))
    types = (torch.uint8,) * 4 + (torch.int32, torch.int32, torch.bfloat16)
    addresses = []
    for tensor, shape, dtype in zip((a, b, sa, sb, kb, table, c), shapes, types):
        if tensor is None or tensor.device != device or tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(f"expected contiguous {shape} with dtype {dtype} on {device}")
        ptr = tensor.data_ptr()
        if ptr % (4 if dtype == torch.int32 else 32):
            raise ValueError("expected 32-byte data alignment and 4-byte index alignment")
        addresses.append(ptr)
    stream = torch.cuda.current_stream(device.index).cuda_stream
    executor = _executor(fn, device.index, local_experts)
    packed, _args, _owners = _launch_args(executor, tuple(addresses), cap, stream, local_experts)
    executor.run_compiled_program(packed)
