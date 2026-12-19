"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第5/5步】
背景：权重梯度按专家归约，内积长度取决于该专家的路由行数。
前因：不同专家共用一片容量固定的128项面板，空专家没有可读面板。
过程：按专家降序表循环分发输出块，只对非空区间推进三条线程路径。
后果：单CTA与双CTA复用同一面板格式，覆盖或累加均在回写时完成。
"""

from collections.abc import Callable
from functools import lru_cache

import cutlass.torch as torch_adapter
import cutlass as cl
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05 as tc
from cutlass.cute.runtime import make_fake_stream, make_ptr, nullptr
import cutlass.pipeline as pl
import torch

from .layout import BLOCK_K, check_coordinates, GRID_N, ROWS, SF_SCALE, SF_TYPE, THREADS
from .layout import buffer_ptr, make_mxf8f6f4_mma, make_panel_tma, make_pipeline, reduce_tile
from .layout import drain_tma, output_map, output_stage, store_tma

# 每项为簇宽、输出列数、AB阶段数、累加器阶段数及回写槽数。
_VARIANTS = {
    "W1": (1, 128, 6, 2, 0), "W2": (1, 256, 4, 1, 0),
    "W3": (2, 256, 6, 1, 0), "W4": (2, 128, 8, 2, 0),
    "W3R": (2, 256, 6, 1, 1), "W4R": (2, 128, 8, 2, 1),
    "W3R5": (2, 256, 5, 1, 2), "W4R7": (2, 128, 7, 2, 2),
}


@cute.jit
def _load_panels(args: tuple, shared: tuple, pab: pl.PipelineProducer, bx: cl.Int32, by: cl.Int32,
                 lo: cl.Int32, hi: cl.Int32, pair: cl.Constexpr, tile_n: cl.Constexpr) -> pl.PipelineProducer:
    """背景：同一专家的所有面板在最慢轴上连续。
    前因：W4两侧各读64行B，但每侧都要读完整128行的512字节SFB。
    过程：数据按簇内序号切分，B缩放仅按输出列块定位，四次传输一起计数。
    后果：区间为空时不获取输入槽，后续任务沿用原来的相位。
    """
    (ta, ga), (tb, gb), (tx, gx), (tw, gw) = args
    a, b, sa, sb = shared
    local_n = tile_n // pair
    b_part = by * pair + bx % pair
    fa = cute.local_tile(ga, (ROWS, BLOCK_K, 1), (bx, 0, None))  # [M,K,I,B | 128,128,1,B | E4M3 | K连续]
    fb = cute.local_tile(gb, (local_n, BLOCK_K, 1), (b_part, 0, None))  # [N,K,I,B | N,128,1,B | E4M3 | K连续]
    fx = cute.local_tile(gx, (ROWS, 4, 1), (0, bx, None))  # [R,C,I,B | 128,4,1,B | UE8M0 | 交错]
    fw = cute.local_tile(gw, (ROWS, tile_n // SF_SCALE, 1), (0, by, None))  # [R,C,I,B | 128,4/8,1,B | UE8M0 | 交错]
    one = cute.make_layout(1)
    da, ra = cpasync.tma_partition(ta, 0, one, cute.group_modes(a, 0, 3), cute.group_modes(fa, 0, 3))
    db, rb = cpasync.tma_partition(tb, 0, one, cute.group_modes(b, 0, 3), cute.group_modes(fb, 0, 3))
    dx, rx = cpasync.tma_partition(tx, 0, one, cute.group_modes(sa, 0, 3), cute.group_modes(fx, 0, 3))
    dw, rw = cpasync.tma_partition(tw, 0, one, cute.group_modes(sb, 0, 3), cute.group_modes(fw, 0, 3))
    for panel in cl.range(lo, hi, 1, unroll=1):
        slot = pab.acquire_and_advance()
        cute.copy(ta, ra[None, panel], da[None, slot.index], tma_bar_ptr=slot.barrier)
        cute.copy(tb, rb[None, panel], db[None, slot.index], tma_bar_ptr=slot.barrier)
        cute.copy(tx, rx[None, panel], dx[None, slot.index], tma_bar_ptr=slot.barrier)
        cute.copy(tw, rw[None, panel], dw[None, slot.index], tma_bar_ptr=slot.barrier)
    return pab


@cute.jit
def _store_dw(acc: cute.Tensor, block: cute.Tensor, tile_n: cl.Constexpr, accumulate: cl.Constexpr) -> None:
    """背景：每个权重块只有一个写者，跨微批累加无需原子指令。
    前因：生产路径先舍入本批梯度，再与旧的BF16梯度相加。
    过程：每次加载32列FP32，舍入后可选向量读取旧值，提升精度相加再舍入。
    后果：写回覆盖全部局部行，省去独立的加法内核和中间梯度缓冲。
    """
    tx, _, _ = cute.arch.thread_idx()
    src = cute.flat_divide(acc[(None, None), 0, 0], (ROWS, 32))  # [R,C,I,J | 128,32,1,J | FP32 | TMEM]
    dst = cute.flat_divide(block, (ROWS, 32))  # [R,C,I,J | 128,32,1,J | BF16 | 行主序]
    atom = cute.make_copy_atom(tc.Ld32x32bOp(tc.Repetition.x32), cl.Float32)
    copier = tc.make_tmem_copy(atom, src[None, None, 0, 0])
    thr = copier.get_slice(tx)
    part, out = thr.partition_S(src), thr.partition_D(dst)
    reg = cute.make_rmem_tensor(out[None, None, None, 0, 0].shape, cl.Float32)  # [C | 32 | FP32 | 私有寄存器]
    half = cute.make_rmem_tensor(reg.shape, cl.BFloat16)
    for j in cl.range_constexpr(tile_n // 32):
        target = out[None, None, None, 0, j]  # [C | 32 | BF16 | 连续权重列]
        cute.copy(copier, part[None, None, None, 0, j], reg)
        partial = reg.load().to(cl.BFloat16)
        if cl.const_expr(accumulate):
            cute.autovec_copy(target, half)
            total = half.load().to(cl.Float32) + partial.to(cl.Float32)
            half.store(total.to(cl.BFloat16))
        else:
            half.store(partial)
        cute.autovec_copy(half, target)


@cute.jit
def _zero_dw(block: cute.Tensor, tile_n: cl.Constexpr) -> None:
    """背景：空专家的首个微批仍要定义全部权重梯度。
    前因：此时没有已提交的累加器，读取TMEM会得到旧值。
    过程：每个线程按连续16列写出一行目标类型的正零。
    后果：覆盖模式无需预清零，累加模式不调用本函数。
    """
    tx, _, _ = cute.arch.thread_idx()
    zero = cute.make_rmem_tensor(16, block.element_type)
    zero.fill(0.0)
    for j in cl.range_constexpr(tile_n // 16):
        dst = cute.local_tile(block, (1, 16), (tx, j))  # [R,C | 1,16 | BF16 | 连续列]
        cute.autovec_copy(zero, dst[0, None])


@cute.kernel
def wgrad_kernel(mma: cute.TiledMma, args: tuple, dw: cute.Tensor, kb: cute.Tensor, desc_order: cute.Tensor,
                 m_tiles: cl.Constexpr, n_tiles: cl.Constexpr, pair: cl.Constexpr, tile_n: cl.Constexpr,
                 stages: cl.Constexpr, acc_stages: cl.Constexpr, accumulate: cl.Constexpr,
                 dest: tuple, slots: cl.Constexpr) -> None:
    """背景：每个簇循环领取按专家归约长度降序排列的输出任务。
    前因：空专家必须同时跳过传输、乘加与累加器等待。
    过程：三个角色独立解码同一任务序号，局部行按簇内序号偏移。
    后果：非空块只写一次，空块仅在覆盖模式写零。
    【执行线程范围】两侧Warp5发TMA，仅簇首Warp4发UTCCP及MMA，各侧Warp0至3回写。
    【片上物理坐标】每CTA负责128行，前256列存结果，缩放环在W3占72列，在W4占64列。
    【硬件同步不变量】AB每面板推进一次，累加环每非空任务推进一次，成对释放TMEM。
    """
    wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bid, _, _ = cute.arch.block_idx()
    rank, start = bid % pair, bid // pair
    per_expert = m_tiles * n_tiles
    total, stride = cute.size(desc_order) * per_expert, GRID_N // pair
    if wid == 5:
        for atom, _ in args:
            cpasync.prefetch_descriptor(atom)
    pab, cab, pac, cac, tm, shared = make_pipeline(mma, pair, tile_n, stages, acc_stages, 8)
    stage = output_stage(dw.element_type, slots)
    if wid != 5:
        tm.wait_for_alloc()
    base = tm.retrieve_ptr(cl.Float32)
    layout = mma.make_fragment_C(mma.partition_shape_C((ROWS * pair, tile_n))).layout
    if wid == 5:
        for work in range(start, total, stride):
            e = desc_order[work // per_expert]
            bx = (work // n_tiles % m_tiles) * pair + rank
            pab = _load_panels(args, shared, pab, bx, work % n_tiles, kb[e], kb[e + 1], pair, tile_n)
        pab.tail()
    if wid == 4 and rank == 0:
        sf_base = base + tile_n * acc_stages
        for work in range(start, total, stride):
            e = desc_order[work // per_expert]
            count = kb[e + 1] - kb[e]
            if count > 0:
                slot = pac.acquire_and_advance()
                acc = cute.make_tensor(base + slot.index * tile_n, layout)  # [M,N | 128,N | FP32 | TMEM分槽]
                cab = reduce_tile(mma, acc, shared, sf_base, cab, count, tile_n, stages)
                slot.commit()
        pac.tail()
    if wid < 4:
        for work in range(start, total, stride):
            e = desc_order[work // per_expert]
            bx = (e * m_tiles + work // n_tiles % m_tiles) * pair + rank
            block = cute.local_tile(dw, (ROWS, tile_n), (cl.Int64(bx), work % n_tiles))  # [M,N | 128,N | BF16或FP32 | 专家行主序]
            if kb[e] < kb[e + 1]:
                done = cac.wait_and_advance()
                acc = cute.make_tensor(base + done.index * tile_n, layout)  # [M,N | 128,N | FP32 | TMEM分槽]
                if cl.const_expr(slots > 0):
                    store_tma(acc, dest, stage, bx, work % n_tiles, tile_n, slots)
                else:
                    _store_dw(acc, block, tile_n, accumulate)
                cute.arch.fence_view_async_tmem_load()
                done.release()
            else:
                if cl.const_expr(not accumulate):
                    _zero_dw(block, tile_n)
        drain_tma(wid, slots)
    pl.sync(barrier_id=2)
    tm.relinquish_alloc_permit()
    tm.free(base)


@cute.jit
def _panel_maps(ptr: cute.Pointer, scales: cute.Pointer, cap: cl.Int32, features: cl.Constexpr,
                width: cl.Constexpr, sf_width: cl.Constexpr, two_cta: cl.Constexpr) -> tuple:
    """背景：所有专家的面板共用同一对基址。
    前因：数据按K连续，缩放已经排好交错顺序，不能再次施加硬件混排。
    过程：分别指定K_SW128数据块和无混排缩放块，保留面板轴。
    后果：W3的两侧均可独立读取完整的B缩放与本地数据。
    """
    payload = cute.make_layout((cap, features, BLOCK_K), stride=(features * BLOCK_K, BLOCK_K, 1))
    data = cute.make_tensor(cute.recast_ptr(ptr, dtype=cl.Float8E4M3FN), payload)  # [B,F,K | B,F,128 | E4M3 | 行主序]
    shape = cute.make_layout((cap, features // ROWS, 512), stride=(features * 4, 512, 1))
    sf = cute.make_tensor(cute.recast_ptr(scales, dtype=SF_TYPE), shape)  # [B,G,S | B,F/128,512 | UE8M0 | 交错]
    row = cute.make_layout((width, BLOCK_K, 1), stride=(BLOCK_K, 1, width * BLOCK_K))
    sw = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, row)
    linear = cute.make_layout((ROWS, sf_width // SF_SCALE, 1))
    return make_panel_tma(data, sw, width, two_cta), make_panel_tma(sf, linear, sf_width, two_cta)


@cute.jit
def launch_mxfp8_wgrad(a: cute.Pointer, b: cute.Pointer, sa: cute.Pointer, sb: cute.Pointer,
                       dw: cute.Pointer, kb: cute.Pointer, desc_order: cute.Pointer, cap: cl.Int32,
                       stream: torch_adapter.cuda.CUstream, M_out: cl.Constexpr, N_out: cl.Constexpr,
                       variant: cl.Constexpr, accumulate: cl.Constexpr, local_experts: cl.Constexpr) -> None:
    """背景：W1至W4及其TMA变体使用同一输入面板格式。
    前因：簇宽改变MMA行数和每侧B传输宽度，输出行号仍按专家排列。
    过程：按静态变体构造四份描述符与行主序目标视图。
    后果：固定148个CTA，双CTA时组成74个独立常驻簇。
    """
    pair, tile_n, stages, acc_stages, slots = _VARIANTS[variant]
    tile_m = ROWS * pair
    mma = make_mxf8f6f4_mma(cl.Float8E4M3FN, cl.Float8E4M3FN, tile_m, tile_n, pair == 2)
    ta, tx = _panel_maps(a, sa, cap, M_out, ROWS, ROWS, pair == 2)
    tb, tw = _panel_maps(b, sb, cap, N_out, tile_n // pair, tile_n, pair == 2)
    layout = cute.make_layout((local_experts * M_out, N_out), stride=(N_out, 1))
    out = cute.make_tensor(dw, layout)  # [EM,N | E*M,N | BF16或FP32 | 行主序]
    prefix = cute.make_tensor(kb, cute.make_layout(local_experts + 1))  # [E | E+1 | int32 | 面板前缀]
    order = cute.make_tensor(desc_order, cute.make_layout(local_experts))  # [E | E | int32 | 长度降序]
    dest = output_map(out, accumulate, slots)
    wgrad_kernel(mma, (ta, tb, tx, tw), out, prefix, order, M_out // tile_m, N_out // tile_n,
                 pair, tile_n, stages, acc_stages, accumulate, dest, slots).launch(
        grid=(GRID_N, 1, 1), block=(THREADS, 1, 1), cluster=(pair, 1, 1), stream=stream)


@lru_cache(maxsize=None)
def compile_mxfp8_wgrad(M_out: int, N_out: int, variant: str, accumulate: bool,
                       out_dtype: str = "bf16", *, local_experts: int) -> Callable:
    """背景：权重形状与微批容量无关。
    前因：覆盖和累加对空专家及旧梯度有不同访问要求。
    过程：按两个特征宽度、变体和累加开关缓存独立编译产物。
    后果：返回接收七个指针、容量和流的可执行函数，路由变化无需重编译。
    """
    variant = variant.replace("-R", "R")
    if variant not in _VARIANTS:
        raise ValueError(f"expected one of {tuple(_VARIANTS)}")
    pair, width, _, _, slots = _VARIANTS[variant]
    tasks = local_experts * (M_out // (ROWS * pair)) * (N_out // width)
    check_coordinates(local_experts, M_out, N_out, tasks)
    if out_dtype not in ("bf16", "fp32") or (out_dtype == "fp32" and not slots):
        raise ValueError("expected bf16 or fp32 (TMA variants only)")
    if M_out <= 0 or M_out % (ROWS * pair) or N_out <= 0 or N_out % width:
        raise ValueError("wgrad requires complete output tiles")
    u8 = nullptr(cl.Uint8, cute.AddressSpace.gmem, 32)
    out = nullptr(cl.Float32 if out_dtype == "fp32" else cl.BFloat16, cute.AddressSpace.gmem, 32)
    i32 = nullptr(cl.Int32, cute.AddressSpace.gmem, 4)
    return cute.compile(launch_mxfp8_wgrad, u8, u8, u8, u8, out, i32, i32, cl.Int32(1), make_fake_stream(),
                        M_out, N_out, variant, accumulate, local_experts, options="--gpu-arch=sm_103a")


def mxfp8_wgrad(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, kb: torch.Tensor,
                desc_order: torch.Tensor, dw: torch.Tensor, *, variant: str, accumulate: bool,
                out_dtype: str = "bf16", local_experts: int | None = None) -> None:
    """背景：上层已生成两个方向所需的数据面板和专家降序表。
    前因：容量必须相同，kb末项不能超过容量，每个专家只能出现一次。
    过程：仅在主机检查物理形状与类型，前缀及顺序由设备端直接读取。
    后果：在当前流原地更新梯度，R变体可选FP32以保留未舍入的乘加结果，调用方负责保证元数据有效和尾部补零。
    累加按同一流串行提交，空专家仅在覆盖模式写正零。W3R5和W4R7各用两个回写槽。
    两侧连续uint8数据和指数分别为[B,F,128]和[B,F/128,512]，F依次为M、N，输出为[E,M,N]。
    """
    cap, m, _ = a.shape
    n, device = b.shape[1], a.device
    if cap <= 0:
        raise ValueError("panel capacity must be positive")
    local_experts = dw.size(0) if local_experts is None else local_experts
    check_coordinates(local_experts, m, n, 1, cap)
    fn = compile_mxfp8_wgrad(m, n, variant, accumulate, out_dtype, local_experts=local_experts)
    if out_dtype == "fp32":
        if not dw.is_cuda or dw.device != device or dw.dtype != torch.float32 or dw.shape != (local_experts, m, n):
            raise ValueError("expected CUDA float32 dW with shape [E,M,N] on input device")
        if not dw.is_contiguous() or dw.data_ptr() % 32:
            raise ValueError("expected contiguous dW with 32-byte alignment")
        out = make_ptr(cl.Float32, dw.data_ptr(), cute.AddressSpace.gmem, assumed_align=32)
    else:
        out = buffer_ptr(dw, cl.BFloat16, (local_experts, m, n), device)
    with torch.cuda.device(device):
        fn(buffer_ptr(a, cl.Uint8, (cap, m, BLOCK_K), device),
           buffer_ptr(b, cl.Uint8, (cap, n, BLOCK_K), device),
           buffer_ptr(sa, cl.Uint8, (cap, m // ROWS, 512), device),
           buffer_ptr(sb, cl.Uint8, (cap, n // ROWS, 512), device),
           out,
           buffer_ptr(kb, cl.Int32, (local_experts + 1,), device),
           buffer_ptr(desc_order, cl.Int32, (local_experts,), device),
           cl.Int32(cap), torch_adapter.current_stream())
