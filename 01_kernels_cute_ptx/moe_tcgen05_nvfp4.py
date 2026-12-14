"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：35B预填充与中大批量专家投影若走W4A16张量核会受限于逐元素解包与HMMA吞吐。
前因：传统256乘256双CTA方案使每专家补齐至256行且带集群同步，而动态步幅会破坏向量写回。
过程：采用sm_103a单CTA非对称128乘256乘96的tcgen05块缩放指令、静态步幅重构、CLC调度与x32零溢出融合SwiGLU。
后果：寄存器压至198个且零局部溢出，恢复256位STG写回，在T64至9024全段超越PyTorch原生缩放分组乘。
"""
import cuda.bindings.driver as cuda
import cutlass as cl
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05 as tc
import cutlass.pipeline as pl
import cutlass.utils as cu

from blackwell_gemm import BLOCK_K, ROWS, SCALE, SF_BUFFERS, SF_COLS, SF_TYPE, THREADS, TMEM_COLS, scale_copy


@cute.jit
def dot_128x256(
    mma: cute.TiledMma, acc: cute.Tensor, a: cute.Tensor, b: cute.Tensor,
    sa: tuple, sb: tuple, ab: pl.PipelineConsumer, scales: pl.PipelineConsumer,
    count: cl.Constexpr, step: cl.Constexpr, ahead: cl.Constexpr = 2,
) -> None:
    """背景：单个768元素周期含3个数据块与12组UE4M3刻度。
    前因：步长96跨过256元素数据块边界，过早释放前一块会破坏硬件读取。
    过程：提前将ahead组刻度经UTCCP送入TMEM，再按K96或K64步进发射SM103块缩放UMMA。
    后果：K96较SM100的K64在up和down投影分别减少31.25%和25%的MMA指令发射。
    """
    full = scales.wait_and_advance()
    length = count * BLOCK_K
    groups = ((length + step - 1) // step * step + 63) // 64
    for p in cl.range_constexpr(min(ahead, groups)):
        for copy, src, dst in (sa, sb):
            cute.copy(copy, src[None, None, None, p, full.index], dst[None, None, None, p])
    if cl.const_expr(ahead >= groups):
        full.release()
    cur = ab.wait_and_advance()
    for i in cl.range_constexpr((length + step - 1) // step):
        end = (i + 1) * step
        first, last = min(ahead + (i * step + 63) // 64, groups), min(ahead + (end + 63) // 64, groups)
        for p in cl.range_constexpr(first, last):
            for copy, src, dst in (sa, sb):
                cute.copy(copy, src[None, None, None, p, full.index], dst[None, None, None, p])
        if cl.const_expr(first < groups and last == groups):
            full.release()
        crosses = i * step // BLOCK_K != (end - 1) // BLOCK_K and end < length
        stage = cur.index
        after = stage
        if cl.const_expr(crosses):
            nxt = ab.wait_and_advance()
            after = nxt.index
        pos = i * step % BLOCK_K // 32
        a0, b0 = a[None, 0, pos, stage], b[None, 0, pos, stage]
        if cl.const_expr(step == 96):
            da = tc.make_umma_smem_desc(a0.iterator, a0.layout, "k", next_src=a[None, 0, 0, after].iterator)
            db = tc.make_umma_smem_desc(b0.iterator, b0.layout, "k", next_src=b[None, 0, 0, after].iterator)
        else:
            da, db = tc.make_umma_smem_desc(a0.iterator, a0.layout, "k"), tc.make_umma_smem_desc(b0.iterator, b0.layout, "k")
        scalar = cute.make_layout(1, stride=0)
        at, bt = cute.make_tensor(da, scalar), cute.make_tensor(db, scalar)
        offset = i * step // SCALE
        mma.set(tc.Field.SFA, cute.recast_ptr(acc.iterator + 256 + offset // 4 * 4, dtype=SF_TYPE) + offset % 4)
        mma.set(tc.Field.SFB, cute.recast_ptr(acc.iterator + 256 + SF_COLS + offset // 4 * 8, dtype=SF_TYPE) + offset % 4)
        tile = acc[None, 0, 0]
        cute.mma_atom_call(mma, tile, at, bt, tile)
        mma.set(tc.Field.ACCUMULATE, True)
        if cl.const_expr(crosses):
            cur.release()
            cur = nxt
        if cl.const_expr(end % BLOCK_K == 0 or end >= length):
            cur.release()
            if cl.const_expr(end < length):
                cur = ab.wait_and_advance()


@cute.jit
def transfer_128x256(
    args: tuple, shared: tuple, ab: pl.PipelineProducer, scales: pl.PipelineProducer,
    blocks: cl.Constexpr, bx: cl.Int32, by_global: cl.Int32,
) -> None:
    """背景：128乘256瓦片每级需搬运16KiB激活A、32KiB权重B与18KiB刻度。
    前因：由独立生产者Warp5以TMA异步预取可完全隐藏片外延迟。
    过程：按768元素周期先发刻度TMA，再发3个256元素数据块TMA并更新流水屏障。
    后果：单CTA无需2CTA集群同步即可供给后端UMMA，且比128乘128减半A流量。
    """
    (ta, ga), (tb, gb), (tx, gx), (tw, gw) = args
    a, b, sa, sb = shared
    fa, fb = cute.local_tile(ga, (ROWS, BLOCK_K // 2), (bx, None)), cute.local_tile(gb, (2 * ROWS, BLOCK_K // 2), (by_global, None))
    da, ra = cpasync.tma_partition(ta, 0, cute.make_layout(1), cute.group_modes(a, 0, 3), cute.group_modes(fa, 0, 2))
    db, rb = cpasync.tma_partition(tb, 0, cute.make_layout(1), cute.group_modes(b, 0, 3), cute.group_modes(fb, 0, 2))
    fx, fw = cute.local_tile(gx, (ROWS, SF_COLS, 1), (0, None, bx)), cute.local_tile(gw, (ROWS, SF_COLS, 2), (0, None, by_global))
    dx, rx = cpasync.tma_partition(tx, 0, cute.make_layout(1), cute.group_modes(sa, 0, 3), cute.group_modes(fx, 0, 3))
    dw, rw = cpasync.tma_partition(tw, 0, cute.make_layout(1), cute.group_modes(sb, 0, 3), cute.group_modes(fw, 0, 3))
    for tile in cl.range_constexpr((blocks + 2) // 3):
        sf_slot = scales.acquire_and_advance()
        cute.copy(tx, rx[None, tile], dx[None, sf_slot.index], tma_bar_ptr=sf_slot.barrier)
        cute.copy(tw, rw[None, tile], dw[None, sf_slot.index], tma_bar_ptr=sf_slot.barrier)
        for i in cl.range_constexpr(tile * 3, min(tile * 3 + 3, blocks)):
            slot = ab.acquire_and_advance()
            cute.copy(ta, ra[None, i], da[None, slot.index], tma_bar_ptr=slot.barrier)
            cute.copy(tb, rb[None, i], db[None, slot.index], tma_bar_ptr=slot.barrier)
    ab.tail()
    scales.tail()


@cute.jit
def store_128x256(
    acc: cute.Tensor, c: cute.Tensor, gain_val: cl.Float32,
    bx: cl.Int32, by: cl.Int32, fused_swiglu: cl.Constexpr,
) -> None:
    """背景：累加器以128行256列FP32驻留TMEM，上投影需融合SwiGLU而下投影直接写出。
    前因：融合路径同时持gate与up两段64列会触及255寄存器上线并产生288B栈溢出。
    过程：融合路径改为Ld32x32bOp的x32半宽加载分4趟处理，配合静态行步幅触发256位写回。
    后果：寄存器降至198个且STL/LDL归零，上投影写出字节减半且省去独立SwiGLU核。
    """
    tx, _, _ = cute.arch.thread_idx()
    if cl.const_expr(fused_swiglu):
        src = cute.flat_divide(acc[(None, None), 0, 0], (ROWS, 32))
        dst = cute.flat_divide(cute.local_tile(c, (ROWS, ROWS), (bx, by)), (ROWS, 32))
        copier = tc.make_tmem_copy(cute.make_copy_atom(tc.Ld32x32bOp(tc.Repetition.x32), cl.Float32), src[None, None, 0, 0])
        thr = copier.get_slice(tx)
        part, out = thr.partition_S(src), thr.partition_D(dst)
        reg_g = cute.make_rmem_tensor(out[None, None, None, 0, 0].shape, cl.Float32)
        reg_u, half = cute.make_rmem_tensor(reg_g.shape, cl.Float32), cute.make_rmem_tensor(reg_g.shape, cl.BFloat16)
        for j in cl.range_constexpr(4):
            cute.copy(copier, part[None, None, None, 0, j], reg_g)
            cute.copy(copier, part[None, None, None, 0, j + 4], reg_u)
            gv, uv = reg_g.load() * gain_val, reg_u.load() * gain_val
            sig = cl.Float32(1.0) / (cl.Float32(1.0) + cute.math.exp(-gv, fastmath=True))
            half.store((gv * sig * uv).to(cl.BFloat16))
            cute.autovec_copy(half, out[None, None, None, 0, j])
    else:
        src = cute.flat_divide(acc[(None, None), 0, 0], (ROWS, 64))
        dst = cute.flat_divide(cute.local_tile(c, (ROWS, 2 * ROWS), (bx, by)), (ROWS, 64))
        copier = tc.make_tmem_copy(cute.make_copy_atom(tc.Ld32x32bOp(tc.Repetition.x64), cl.Float32), src[None, None, 0, 0])
        thr = copier.get_slice(tx)
        part, out = thr.partition_S(src), thr.partition_D(dst)
        reg = cute.make_rmem_tensor(out[None, None, None, 0, 0].shape, cl.Float32)
        half = cute.make_rmem_tensor(reg.shape, cl.BFloat16)
        for j in cl.range_constexpr(4):
            cute.copy(copier, part[None, None, None, 0, j], reg)
            half.store((reg.load() * gain_val).to(cl.BFloat16))
            cute.autovec_copy(half, out[None, None, None, 0, j])


@cute.jit
def advance_pipes(
    pab: pl.PipelineProducer, cab: pl.PipelineConsumer,
    psf: pl.PipelineProducer, csf: pl.PipelineConsumer,
    pac: pl.PipelineProducer, cac: pl.PipelineConsumer,
    blocks: cl.Constexpr, periods: cl.Constexpr,
) -> tuple:
    """背景：持久CTA每处理完一块专家瓦片需推进全部三条流水状态。
    前因：各Warp按克隆副本消费流水，块末若不同步相位将导致下一块死锁。
    过程：按固定K块数与周期数统一推进数据、刻度与累加器读写指针。
    后果：下一轮CLC或步进任务从正确环形槽位与相位继续执行。
    """
    for _ in cl.range_constexpr(blocks):
        pab.advance()
        cab.advance()
    for _ in cl.range_constexpr(periods):
        psf.advance()
        csf.advance()
    pac.advance()
    cac.advance()
    return pab, cab, psf, csf, pac, cac


@cute.jit
def make_pipes(sm: cu.SmemAllocator, mma: cute.TiledMma, stages: cl.Constexpr) -> tuple:
    """背景：单CTA内核需数据TMA、刻度TMA与UMMA累加器三条独立异步流水。
    前因：全部初始化代码堆入主核会降低可读性并挤占函数行数上限。
    过程：在共享内存分配屏障数组并构建三条延迟同步流水参与者与TMEM分配器。
    后果：主核集中表达三角色Warp分工与CLC动态瓦片循环。
    """
    layout = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id.shape,))
    one = pl.CooperativeGroup(pl.Agent.Thread)
    pab, cab = pl.PipelineTmaUmma.create(
        num_stages=stages, producer_group=one, consumer_group=one,
        tx_count=3 * ROWS * (BLOCK_K // 2), barrier_storage=sm.allocate_array(cl.Int64, stages * 2),
        cta_layout_vmnk=layout, defer_sync=True,
    ).make_participants()
    psf, csf = pl.PipelineTmaUmma.create(
        num_stages=SF_BUFFERS, producer_group=one, consumer_group=one,
        tx_count=3 * ROWS * SF_COLS, barrier_storage=sm.allocate_array(cl.Int64, SF_BUFFERS * 2),
        cta_layout_vmnk=layout, defer_sync=True,
    ).make_participants()
    pac, cac = pl.PipelineUmmaAsync.create(
        num_stages=1, producer_group=one, consumer_group=pl.CooperativeGroup(pl.Agent.Thread, ROWS),
        barrier_storage=sm.allocate_array(cl.Int64, 2), cta_layout_vmnk=layout, defer_sync=True,
    ).make_participants()
    tm = cu.TmemAllocator(sm.allocate_array(cl.Int32), barrier_for_retrieve=pl.NamedBarrier(1, THREADS - 32), is_two_cta=False)
    return pab, cab, psf, csf, pac, cac, tm


@cute.kernel
def grouped_128x256_kernel(
    mma: cute.TiledMma, args: tuple, c: cute.Tensor, gains: cute.Tensor, table: cute.Tensor,
    total_tasks: cl.Int32, stride: cl.Int32, blocks: cl.Constexpr, cols: cl.Constexpr,
    step: cl.Constexpr, policy: cl.Constexpr, ab_depth: cl.Constexpr, ahead: cl.Constexpr, fused_swiglu: cl.Constexpr,
) -> None:
    """背景：偏斜路由下各专家有效行数差异极大，静态网格容易出现长尾空闲。
    前因：64个专家按128行对齐后，需单核统一完成查表、双流TMA、UMMA与尾声写回。
    过程：Warp5走TMA、Warp4发tcgen05块缩放乘加、Warp0至3从TMEM读出并融合SwiGLU写回，可选CLC抢占。
    后果：400列TMEM与180KiB共享内存零溢出驻留，消除大批量预填充回归。
    【执行线程范围】单CTA共192线程即6个Warp：Warp5管TMA，Warp4管UMMA，Warp0至3管尾声。
    【片上物理坐标】共享区按SW128存放3级A/B和2级刻度；TMEM前256列存FP32累加器，256至399列存SFA/SFB。
    【硬件同步不变量】三条异步流水与命名屏障2界定块内阶段，CLC响应前以async.shared栅栏保序。
    """
    wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tx, _, _ = cute.arch.thread_idx()
    work, _, _ = cute.arch.block_idx()
    if wid == 5:
        for atom, _ in args:
            cpasync.prefetch_descriptor(atom)
    stages, periods = min(ab_depth, blocks), (blocks + 2) // 3
    sm = cu.SmemAllocator()
    pab, cab, psf, csf, pac, cac, tm = make_pipes(sm, mma, stages)
    bar, reply = sm.allocate_array(cl.Int64, 1), sm.allocate_array(cl.Int128, 1, byte_alignment=16)
    if cl.const_expr(policy == "clc"):
        if tx == 0:
            cute.arch.mbarrier_init(bar, 1)
        cute.arch.mbarrier_init_fence()
    pl.pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
    sw = tc.make_smem_layout_atom(tc.SmemLayoutAtomKind.K_SW128, cl.Uint8)
    a_lay, b_lay = tc.tile_to_mma_shape(sw, ((ROWS, 16), 1, 8, stages), order=(0, 1, 2)), tc.tile_to_mma_shape(sw, ((2 * ROWS, 16), 1, 8, stages), order=(0, 1, 2))
    a, b = sm.allocate_tensor(cl.Uint8, a_lay.outer, 1024, swizzle=a_lay.inner), sm.allocate_tensor(cl.Uint8, b_lay.outer, 1024, swizzle=b_lay.inner)
    sa, sb = sm.allocate_tensor(SF_TYPE, cute.make_layout((ROWS, SF_COLS, 1, SF_BUFFERS)), 128), sm.allocate_tensor(SF_TYPE, cute.make_layout((ROWS, SF_COLS, 2, SF_BUFFERS)), 128)
    pl.pipeline_init_wait(cluster_shape_mn=(1, 1))
    tm.allocate(TMEM_COLS)
    if wid != 5:
        tm.wait_for_alloc()
    base = tm.retrieve_ptr(cl.Float32)
    acc, phase = cute.make_tensor(base, mma.make_fragment_C(mma.partition_shape_C((ROWS, 2 * ROWS))).layout), cl.Int32(0)
    while work >= 0:
        if cl.const_expr(policy == "clc") and tx == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(bar, 16)
            cute.arch.issue_clc_query(bar, reply, multicast=False)
        bx, by = work // cols, work % cols
        expert = table[bx]
        pab_c, cab_c, psf_c, csf_c, pac_c, cac_c = pab.clone(), cab.clone(), psf.clone(), csf.clone(), pac.clone(), cac.clone()
        if wid == 5:
            transfer_128x256(args, (a, b, sa, sb), pab_c, psf_c, blocks, bx, by + expert * cols)
        if wid == 4:
            sx, swt = scale_copy(mma, sa, acc.iterator + 256, 1, False), scale_copy(mma, sb, acc.iterator + 256 + SF_COLS, 2, True)
            empty = pac_c.acquire_and_advance()
            mma.set(tc.Field.ACCUMULATE, False)
            for tile in cl.range_constexpr(periods):
                dot_128x256(mma, acc, a, b, sx, swt, cab_c, csf_c, min(3, blocks - tile * 3), step, ahead)
            empty.commit()
            pac_c.tail()
        if wid < 4:
            done = cac_c.wait_and_advance()
            store_128x256(acc, c, gains[expert], bx, by, fused_swiglu)
            done.release()
        pl.sync(barrier_id=2)
        nxt = cl.Int32(-1)
        if cl.const_expr(policy == "clc"):
            cute.arch.mbarrier_wait(bar, phase)
            index, _, _, valid = cute.arch.clc_response(reply)
            if valid != 0:
                nxt = index
            cute.arch.fence_proxy("async.shared", space="cta")
        if cl.const_expr(policy == "stride") and work + stride < total_tasks:
            nxt = work + stride
        cute.arch.sync_threads()
        work, phase = nxt, phase ^ 1
        pab, cab, psf, csf, pac, cac = advance_pipes(pab, cab, psf, csf, pac, cac, blocks, periods)
    tm.relinquish_alloc_permit()
    tm.free(base)


@cute.jit
def launch_grouped_128x256(
    a_in: cute.Tensor, b: cute.Tensor, sx: cute.Tensor, sw: cute.Tensor,
    c_in: cute.Tensor, gain: cute.Tensor, table: cute.Tensor,
    m_rows: cl.Int32, n_tiles: cl.Int32, stream: cuda.CUstream,
    n_dim: cl.Constexpr, k_dim: cl.Constexpr, step: cl.Constexpr = 96,
    policy: cl.Constexpr = "clc", resident: cl.Constexpr = 148,
    ab_depth: cl.Constexpr = 3, ahead: cl.Constexpr = 2, fused_swiglu: cl.Constexpr = False,
) -> None:
    """背景：动态行数输入经from_dlpack的mark_layout_dynamic会把行步幅标为运行期未知。
    前因：未知行步幅使autovec_copy静默退化为256条标量STG.E.U16，导致L2写饱和且延时恶化5倍以上。
    过程：在@cute.jit内按编译期已知的k_bytes与out_n重构静态行步幅视图，再编码TMA与发射网格。
    后果：保留一次编译复用任意m_rows的能力，同时恢复256位STG.E.ENL2.256写回。
    """
    k_bytes = k_dim // 2
    out_n = n_dim // 2 if fused_swiglu else n_dim
    a = cute.make_tensor(a_in.iterator, cute.make_layout((m_rows, k_bytes), stride=(k_bytes, 1)))
    c = cute.make_tensor(c_in.iterator, cute.make_layout((m_rows, out_n), stride=(out_n, 1)))
    group = tc.CtaGroup.ONE
    op = (tc.SM103MmaMXF4NVF4Op if step == 96 else tc.MmaMXF4NVF4Op)(SF_TYPE, (ROWS, 2 * ROWS, step), group, tc.OperandSource.SMEM)
    mma = cute.make_tiled_mma(op)
    read = cpasync.CopyBulkTensorTileG2SOp(group)
    ab_a = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((ROWS, 128), stride=(128, 1)))
    ab_b = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((2 * ROWS, 128), stride=(128, 1)))
    ta, ga = cpasync.make_tiled_tma_atom(read, a, ab_a, (ROWS, 128))
    tb, gb = cpasync.make_tiled_tma_atom(read, b, ab_b, (2 * ROWS, 128))
    x = cute.make_tensor(cute.recast_ptr(sx.iterator, dtype=SF_TYPE), cute.make_layout((ROWS, k_dim // SCALE, m_rows // ROWS)))
    w = cute.make_tensor(cute.recast_ptr(sw.iterator, dtype=SF_TYPE), cute.make_layout((ROWS, k_dim // SCALE, b.shape[0] // ROWS)))
    tx, gx = cpasync.make_tiled_tma_atom(read, x, cute.make_layout((ROWS, SF_COLS, 1)), (ROWS, SF_COLS, 1), internal_type=cl.Uint8)
    tw, gw = cpasync.make_tiled_tma_atom(read, w, cute.make_layout((ROWS, SF_COLS, 2)), (ROWS, SF_COLS, 2), internal_type=cl.Uint8)
    cols = n_dim // (2 * ROWS)
    total = n_tiles * cols
    stride = resident if (policy == "stride" and total > resident) else total
    grouped_128x256_kernel(
        mma, ((ta, ga), (tb, gb), (tx, gx), (tw, gw)), c, gain, table,
        total, stride, k_dim // BLOCK_K, cols, step, policy, ab_depth, ahead, fused_swiglu,
    ).launch(grid=(stride, 1, 1), block=(THREADS, 1, 1), cluster=(1, 1, 1), stream=stream)
