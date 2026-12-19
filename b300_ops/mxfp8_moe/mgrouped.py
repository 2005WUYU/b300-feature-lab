"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/5步】
背景：路由后每128行属于同一专家，实际行块数由GPU上的前缀和确定。
前因：将实际长度传回主机会打断异步执行，逐块同步又限制流水重叠。
过程：固定148个常驻CTA，三组线程按网格步长轮转同一任务表。
后果：前向与输入梯度共用一条流水，权重可选MXFP8或紧密打包的FP6。
"""

from collections.abc import Callable
from functools import lru_cache

import cutlass.torch as torch_adapter
import cutlass as cl
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05 as tc
from cutlass.cute.runtime import make_fake_stream, nullptr
import cutlass.pipeline as pl
import torch

from .convert import store_bf16_tile, store_up_train_mxfp8
from .layout import BLOCK_K, check_coordinates, GRID_N, ROWS, SF_SCALE, SF_TYPE, THREADS
from .layout import buffer_ptr, make_mxf8f6f4_mma, make_pipeline, reduce_tile
from .layout import drain_tma, output_map, output_stage, store_tma

_FORMATS = {"e4m3": cl.Float8E4M3FN, "e2m3": cl.Float6E2M3FN, "e3m2": cl.Float6E3M2FN}
_UP = ("up_fprop_train", "up_fprop_freeze")


SWIZZLE_GROUPS = (1, 2, 4, 8)


@cute.jit
def cyclic_grid(kb: cute.Tensor, cols: cl.Constexpr) -> tuple:
    """背景：一个任务覆盖一个行块和一个输出列块。
    前因：实际行块数保存在设备前缀和的末项。
    过程：返回常驻CTA的起始序号、排他终点和固定步长。
    后果：三个角色无需主机回读即可按相同顺序推进。
    """
    bid, _, _ = cute.arch.block_idx()
    return bid, kb[cute.size(kb) - 1] * cols, GRID_N


@cute.jit
def expert_tile(work: cl.Int32, kb: cute.Tensor, table: cute.Tensor, cols: cl.Constexpr,
                swizzle_g: cl.Constexpr) -> tuple:
    """背景：每个专家的任务区间由行块前缀乘以列块数确定。
    前因：专家最后一组的实际高度可能小于G，不能直接对G取余。
    过程：从原始行块找到所属专家，在组内先遍历行块再切换列块。
    后果：每个有效坐标只出现一次，G等于1时省去前缀读取。
    """
    row = work // cols
    expert = table[row]
    if cl.const_expr(swizzle_g == 1):
        bx, by = row, work % cols
    else:
        start = kb[expert]
        first = start + ((row - start) // swizzle_g) * swizzle_g
        remaining = kb[expert + 1] - first
        height = remaining if remaining < swizzle_g else swizzle_g
        within = work - first * cols
        by = within // height
        bx = first + (within - by * height)
    return bx, by, expert


@cute.jit
def _load_rows(args: tuple, shared: tuple, pab: pl.PipelineProducer, bx: cl.Int32, weight: cl.Int32,
               blocks: cl.Constexpr, tile_n: cl.Constexpr) -> pl.PipelineProducer:
    """背景：激活按全局行号排列，权重则按专家叠放。
    前因：N256一次读两个相邻权重行块，缩放块间隔为完整K维。
    过程：分别构造数据与交错缩放的局部视图，四次传输共用一个事务屏障。
    后果：运行期K循环只推进数据环，不等待上一输出块的回写。
    """
    (ta, ga), (tb, gb), (tx, gx), (tw, gw) = args
    a, b, sa, sb = shared
    fa = cute.local_tile(ga, (ROWS, BLOCK_K), (bx, None))  # [M,K,T | 128,128,T | E4M3 | 行主序]
    fb = cute.local_tile(gb, (tile_n, BLOCK_K), (weight, None))  # [N,K,T | N,128,T | FP8/6 | K连续]
    fx = cute.local_tile(gx, (ROWS, 4, 1), (0, None, bx))  # [R,C,G,T | 128,4,1,T | UE8M0 | 交错]
    fw = cute.local_tile(gw, (ROWS, 4, tile_n // ROWS), (0, None, weight))  # [R,C,G,T | 128,4,G,T | UE8M0 | 交错]
    one = cute.make_layout(1)
    da, ra = cpasync.tma_partition(ta, 0, one, cute.group_modes(a, 0, 3), cute.group_modes(fa, 0, 2))
    db, rb = cpasync.tma_partition(tb, 0, one, cute.group_modes(b, 0, 3), cute.group_modes(fb, 0, 2))
    dx, rx = cpasync.tma_partition(tx, 0, one, cute.group_modes(sa, 0, 3), cute.group_modes(fx, 0, 3))
    dw, rw = cpasync.tma_partition(tw, 0, one, cute.group_modes(sb, 0, 3), cute.group_modes(fw, 0, 3))
    for k in cl.range(blocks, unroll=1):
        slot = pab.acquire_and_advance()
        cute.copy(ta, ra[None, k], da[None, slot.index], tma_bar_ptr=slot.barrier)
        cute.copy(tb, rb[None, k], db[None, slot.index], tma_bar_ptr=slot.barrier)
        cute.copy(tx, rx[None, k], dx[None, slot.index], tma_bar_ptr=slot.barrier)
        cute.copy(tw, rw[None, k], dw[None, slot.index], tma_bar_ptr=slot.barrier)
    return pab


@cute.kernel
def mgrouped_kernel(mma: cute.TiledMma, args: tuple, c: cute.Tensor, s_q: cute.Tensor, s_sf: cute.Tensor,
                     kb: cute.Tensor, table: cute.Tensor, blocks: cl.Constexpr, cols: cl.Constexpr,
                     tile_n: cl.Constexpr, stages: cl.Constexpr, acc_stages: cl.Constexpr,
                     mode: cl.Constexpr, b_bits: cl.Constexpr, swizzle_g: cl.Constexpr,
                     strict: cl.Constexpr, dest: tuple, slots: cl.Constexpr) -> None:
    """背景：相邻常驻CTA同步推进时可复用激活与专家权重。
    前因：路由可能为空或实际行块数不足以覆盖全部CTA。
    过程：按网格宽度跨步，生产和回写在同一专家内重排，乘加仅依赖顺序。
    后果：上投影可直接生成下投影输入，其他方向用屏障3保护BF16暂存槽。
    【执行线程范围】Warp5发TMA，Warp4消费数据并乘加，Warp0至3各写32行。
    【片上物理坐标】TMEM前256列容纳一或两份累加器，后续依次存放SFA和SFB环。
    【硬件同步不变量】三个循环任务序相同，读者归还后才覆盖槽位，退出前全CTA会合。
    """
    wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bid, total_tasks, stride = cyclic_grid(kb, cols)
    if wid == 5:
        for atom, _ in args:
            cpasync.prefetch_descriptor(atom)
    pab, cab, pac, cac, tm, shared = make_pipeline(mma, 1, tile_n, stages, acc_stages, b_bits)
    stage = output_stage(cl.BFloat16, slots)
    if wid != 5:
        tm.wait_for_alloc()
    base = tm.retrieve_ptr(cl.Float32)
    layout = mma.make_fragment_C(mma.partition_shape_C((ROWS, tile_n))).layout
    if wid == 5:
        for work in range(bid, total_tasks, stride):
            bx, by, expert = expert_tile(work, kb, table, cols, swizzle_g)
            pab = _load_rows(args, shared, pab, bx, by + expert * cols, blocks, tile_n)
        pab.tail()
    if wid == 4:
        sf_base = base + tile_n * acc_stages
        for work in range(bid, total_tasks, stride):
            slot = pac.acquire_and_advance()
            acc = cute.make_tensor(base + slot.index * tile_n, layout)  # [M,N | 128,N | FP32 | TMEM分槽]
            cab = reduce_tile(mma, acc, shared, sf_base, cab, blocks, tile_n, stages)
            slot.commit()
        pac.tail()
    if wid < 4:
        for work in range(bid, total_tasks, stride):
            bx, by, expert = expert_tile(work, kb, table, cols, swizzle_g)
            done = cac.wait_and_advance()
            acc = cute.make_tensor(base + done.index * tile_n, layout)  # [M,N | 128,N | FP32 | TMEM分槽]
            if cl.const_expr(mode in _UP):
                store_up_train_mxfp8(acc, c, s_q, s_sf, bx, by, tile_n, cols * tile_n // 2,
                                     save_both=mode == "up_fprop_train", strict=strict)
            elif cl.const_expr(slots > 0):
                store_tma(acc, dest, stage, bx, by, tile_n, slots)
            else:
                store_bf16_tile(acc, c, bx, by, tile_n, mode == "up_fprop_bf16")
            cute.arch.fence_view_async_tmem_load()
            done.release()
        drain_tma(wid, slots)
    pl.sync(barrier_id=2)
    tm.relinquish_alloc_permit()
    tm.free(base)


@cute.jit
def _row_maps(ptr: cute.Pointer, sf: cute.Pointer, rows: cl.Int32, k: cl.Constexpr,
              width: cl.Constexpr, dtype: cl.Constexpr) -> tuple:
    """背景：A和B都沿K量化，数据可为八位或六位。
    前因：FP6每16项打包成12字节，SMEM端由TMA展开。
    过程：按逻辑元素类型建立数据描述符，按每128行一组建立指数描述符。
    后果：B可选两种FP6编码，缩放布局始终与MXFP8相同。
    """
    read = cpasync.CopyBulkTensorTileG2SOp(tc.CtaGroup.ONE)
    row = cute.make_layout((rows, k), stride=(k, 1))
    data = cute.make_tensor(cute.recast_ptr(ptr, dtype=dtype), row)  # [R,K | R,128T | FP8/6 | K连续]
    tile = (width, BLOCK_K)
    smem = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(tile, stride=(BLOCK_K, 1)))
    scales = cute.make_layout((ROWS, k // SF_SCALE, rows // ROWS))
    x = cute.make_tensor(cute.recast_ptr(sf, dtype=SF_TYPE), scales)  # [R,C,G | 128,K/32,G | UE8M0 | 交错]
    box = (ROWS, 4, width // ROWS)
    return (cpasync.make_tiled_tma_atom(read, data, smem, tile, internal_type=cl.Uint8),
            cpasync.make_tiled_tma_atom(read, x, cute.make_layout(box), box, internal_type=cl.Uint8))


@cute.jit
def launch_mxfp8_mgrouped(a: cute.Pointer, b: cute.Pointer, sa: cute.Pointer, sb: cute.Pointer,
                           c: cute.Pointer, s_q: cute.Pointer, s_sf: cute.Pointer, kb: cute.Pointer,
                           table: cute.Pointer, cap: cl.Int32, stream: torch_adapter.cuda.CUstream, N: cl.Constexpr,
                           K: cl.Constexpr, tile_n: cl.Constexpr, stages: cl.Constexpr,
                           acc_stages: cl.Constexpr, mode: cl.Constexpr, b_fmt: cl.Constexpr,
                           swizzle_g: cl.Constexpr, strict: cl.Constexpr, tma_store: cl.Constexpr,
                           local_experts: cl.Constexpr) -> None:
    """背景：容量随批次变化，投影宽度与步幅固定。
    前因：动态列步幅会妨碍向量化，实际行数还未在主机可见。
    过程：按容量构造静态行步幅的张量视图和四份TMA描述符。
    后果：同一编译产物可在多个容量间复用，实际任务数完全由设备决定。
    """
    rows = cap * ROWS
    b_type = _FORMATS[b_fmt]
    mma = make_mxf8f6f4_mma(cl.Float8E4M3FN, b_type, ROWS, tile_n, False)
    ta, tx = _row_maps(a, sa, rows, K, ROWS, cl.Float8E4M3FN)
    tb, tw = _row_maps(b, sb, local_experts * N, K, tile_n, b_type)
    out_n = N // 2 if mode == "up_fprop_bf16" else N
    out = cute.make_tensor(c, cute.make_layout((rows, out_n), stride=(out_n, 1)))  # [P,N | P,1024等 | BF16 | 行主序]
    q = cute.make_tensor(s_q, cute.make_layout((rows, N // 2), stride=(N // 2, 1)))  # [P,I | P,512等 | E4M3 | 行主序]
    sf = cute.make_tensor(s_sf, cute.make_layout(cl.Int64(rows) * (N // 2 // SF_SCALE)))  # [S | P*I/32 | UE8M0 | 交错]
    prefix = cute.make_tensor(kb, cute.make_layout(local_experts + 1))  # [E | E+1 | int32 | 前缀和]
    owners = cute.make_tensor(table, cute.make_layout(cap))  # [B | B_cap | int32 | 行块所属专家]
    slots = 1 if tma_store and mode not in _UP and mode != "up_fprop_bf16" else 0
    dest = output_map(out, False, slots)
    mgrouped_kernel(mma, (ta, tb, tx, tw), out, q, sf, prefix, owners, K // BLOCK_K, N // tile_n,
                    tile_n, stages, acc_stages, mode, b_type.width, swizzle_g, strict, dest, slots).launch(
        grid=(GRID_N, 1, 1), block=(THREADS, 1, 1), cluster=(1, 1, 1), stream=stream)


@lru_cache(maxsize=None)
def compile_mxfp8_mgrouped(N: int, K: int, tile_n: int, stages: int, acc_stages: int,
                           mode: str, b_fmt: str = "e4m3", swizzle_g: int = 1,
                           strict: bool = False, tma_store: bool = True, *, local_experts: int) -> Callable:
    """背景：同一投影在多个批次复用相同的静态参数。
    前因：实际路由数、指针和流不能进入编译键。
    过程：检查块形状与资源预算，使用空指针和占位流按静态参数编译。
    后果：返回接收九个指针、面板容量和CUDA流的可执行函数。
    """
    check_coordinates(local_experts, N, K, 1)
    if swizzle_g not in SWIZZLE_GROUPS:
        raise ValueError("swizzle_g must be 1, 2, 4 or 8")
    if mode not in _UP + ("up_fprop_bf16", "down_fprop", "dn_dgrad", "up_dgrad", "dgrad") or b_fmt not in _FORMATS:
        raise ValueError("unsupported projection or weight format")
    if tile_n not in (128, 256) or N <= 0 or N % tile_n or K <= 0 or K % BLOCK_K:
        raise ValueError("N and K must cover complete tiles")
    if mode in _UP and N % 256:
        raise ValueError("S requires complete 128-column scale groups")
    if not 1 <= stages <= (6 if tile_n == 128 else 4) or acc_stages * tile_n != 256:
        raise ValueError("invalid AB depth or accumulator allocation")
    u8 = nullptr(cl.Uint8, cute.AddressSpace.gmem, 32)
    bf = nullptr(cl.BFloat16, cute.AddressSpace.gmem, 32)
    i32 = nullptr(cl.Int32, cute.AddressSpace.gmem, 4)
    return cute.compile(launch_mxfp8_mgrouped, u8, u8, u8, u8, bf, u8, u8, i32, i32,
                        cl.Int32(1), make_fake_stream(), N, K, tile_n, stages, acc_stages, mode, b_fmt,
                        swizzle_g, strict, tma_store, local_experts, options="--gpu-arch=sm_103a")


def mxfp8_mgrouped(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
                   kb: torch.Tensor, table: torch.Tensor, c: torch.Tensor | None, *,
                   mode: str, s_q: torch.Tensor | None = None, s_sf: torch.Tensor | None = None,
                   tile_n: int = 128, stages: int | None = None, b_fmt: str = "e4m3",
                   swizzle_g: int = 1, strict: bool = False, tma_store: bool = True,
                   local_experts: int | None = None) -> None:
    """背景：上层传入连续的字节数据、交错指数和预分配输出。
    前因：冻结模式无需分配中间量，普通投影无需激活量化缓冲。
    过程：冻结时传入空的c，上投影权重按半块交错，输入梯度权重由标准行序独立转置量化。
    后果：在当前流写入有效前缀，调用方保证kb末项不超过容量且填充行为零。
    swizzle_g限定专家内行块组高，strict保留量化激活的精确除法，tma_store控制普通BF16输出。
    数据与指数均用连续uint8，A和SA为[P,K]和[P,K/32]，B和SB为[E,N,K字节数]和[E,N,K/32]。
    P为128倍容量，量化激活和指数为[P,N/2]和[P,N/64]。
    普通BF16输出为[P,N]，up_fprop_bf16直接输出融合激活[P,N/2]。
    """
    p, k = a.shape
    local_experts = b.size(0) if local_experts is None else local_experts
    _, n, _ = b.shape  # [E,N,B | E,N,K或3K/4 | uint8 | 权重沿K打包]
    device, cap = a.device, p // ROWS
    if p <= 0 or p % ROWS or tile_n not in (128, 256):
        raise ValueError("invalid row capacity or tile width")
    depth = (6 if tile_n == 128 else 4) if stages is None else stages
    check_coordinates(local_experts, n, k, cap * (n // tile_n), cap)
    fn = compile_mxfp8_mgrouped(n, k, tile_n, depth, 256 // tile_n, mode, b_fmt, swizzle_g,
                               strict, tma_store, local_experts=local_experts)
    row_bytes = k * _FORMATS[b_fmt].width // 8
    out = (p, n // 2 if mode == "up_fprop_bf16" else n)
    with torch.cuda.device(device):
        fn(buffer_ptr(a, cl.Uint8, (p, k), device),
           buffer_ptr(b, cl.Uint8, (local_experts, n, row_bytes), device),
           buffer_ptr(sa, cl.Uint8, (p, k // SF_SCALE), device),
           buffer_ptr(sb, cl.Uint8, (local_experts, n, k // SF_SCALE), device),
           buffer_ptr(c, cl.BFloat16, () if mode == "up_fprop_freeze" else out, device),
           buffer_ptr(s_q, cl.Uint8, (p, n // 2) if mode in _UP else (), device),
           buffer_ptr(s_sf, cl.Uint8, (p, n // 64) if mode in _UP else (), device),
           buffer_ptr(kb, cl.Int32, (local_experts + 1,), device),
           buffer_ptr(table, cl.Int32, (cap,), device),
           cl.Int32(cap), torch_adapter.current_stream())
