"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：35B第0层专家down的K为512，分组后每个行块只对应一位专家。
前因：路由偏斜、尾行填充、调度开销是三个不同的问题，需要固定计算再切换调度。
过程：把专家权重按行叠放，激活按路由排序，直接复用已有白盒TMA、MMA与TMEM回写。
后果：同一张任务表可以逐块发射、静态跨步或通过硬件CLC领取后续块。
"""

import cuda.bindings.driver as cuda
import cutlass as cl
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05 as tc
import cutlass.pipeline as pl
import cutlass.utils as cu

from blackwell_gemm import BLOCK_K, ROWS, SCALE, SF_BUFFERS, SF_COLS, SF_TYPE, THREADS, TMEM_COLS
from blackwell_gemm import dot, scale_copy, store, transfer


@cute.jit
def compute(mma: cute.TiledMma, args: tuple, shared: tuple, pipes: tuple, acc: cute.Tensor, c: cute.Tensor,
            gains: cute.Tensor, entry: cl.Int32, row: cl.Int32, by: cl.Int32, lane: cl.Int32,
            pair: cl.Constexpr, step: cl.Constexpr, indexed: cl.Constexpr, early: cl.Constexpr) -> None:
    """背景：单专家输出2048列，双CTA为8个列块，单CTA为16个。
    前因：A和C使用整张路由表行号，B和SFB要额外平移至专家起点。
    过程：传入本轮流水线状态的副本，完成2次数据传输和1次缩放表传输后等待释放。
    后果：每个任务的流水线计数在外围统一前进，提交和尾部等待只发生在所属Warp。
    """
    wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    pab, cab, psf, csf, pac, cac = pipes
    a, b, sa, sb = shared
    expert, bx = entry, row * pair + lane
    if cl.const_expr(indexed):
        expert, bx = entry % 64, entry // 64 + lane
    if wid == 5:
        if cl.const_expr(indexed and pair == 2):
            # 压紧后双CTA可始于奇数行块。B按物理簇内编号分半，抵消公共搬运函数中按行号取余的偏移。
            ta, (tb, gb), tx, tw = args
            gb = cute.domain_offset(((lane - bx % pair) * ROWS, 0), gb)  # [N,K/2 | 131072,256 | uint8 | TMA坐标]
            src = (ta, (tb, gb), tx, tw)
        else:
            src = args
        transfer(src, shared, pab, psf, 2, pair, bx, by + expert * (16 // pair))
    if wid == 4 and lane == 0:
        sx = scale_copy(mma, sa, acc.iterator + ROWS * pair, 1, False)
        swt = scale_copy(mma, sb, acc.iterator + ROWS * pair + SF_COLS, pair, True)
        empty = pac.acquire_and_advance()
        mma.set(tc.Field.ACCUMULATE, False)
        dot(mma, acc, a, b, sx, swt, cab, csf, 2, step, pair)
        empty.commit()
        pac.tail()
    if wid < 4:
        if cl.const_expr(early):
            # 本任务的专家编号已经确定，先发全局读取，避免在TMEM完成后才等增益。
            gain = cute.make_rmem_tensor(1, cl.Float32)  # [G | 1 | fp32 | 单线程寄存器]
            gain[0] = gains[expert]
        else:
            gain = cute.make_tensor(gains.iterator + expert, cute.make_layout(1))  # [G | 1 | fp32 | 每专家独立]
        done = cac.wait_and_advance()
        store(acc, c, (gain,), pair, bx, by)
        done.release()
    pl.sync(barrier_id=2)


@cute.jit
def advance_pipes(pab: pl.PipelineProducer, cab: pl.PipelineConsumer, psf: pl.PipelineProducer,
                  csf: pl.PipelineConsumer, pac: pl.PipelineProducer, cac: pl.PipelineConsumer) -> tuple:
    """背景：每轮512个输入元素恰好占用2个数据阶段与1个缩放阶段。
    前因：尾部等待会临时推进生产者索引，直接复用会跨错代。
    过程：全部Warp都按真实消耗量推进计数，双缓冲与单缓冲各自维护相位。
    后果：下一任务重新读取正确的空槽位。
    """
    for _ in cl.range_constexpr(2):
        pab.advance()
        cab.advance()
    psf.advance()
    csf.advance()
    pac.advance()
    cac.advance()
    return pab, cab, psf, csf, pac, cac


@cute.jit
def advance(bar: cute.Pointer, reply: cute.Pointer, work: cl.Int32, phase: cl.Int32, total: cl.Constexpr,
            stride: cl.Constexpr, policy: cl.Constexpr, pair: cl.Constexpr) -> tuple:
    """背景：跨步策略按常驻簇数递增，CLC由硬件返回簇首的物理块编号。
    前因：反复读取上一代响应或失败后继续取消会破坏任务覆盖。
    过程：等异步回复，读取成功标志后做代理栅栏和簇内同步。
    后果：负数统一表示退出，下一轮使用相反的屏障相位。
    """
    nxt = cl.Int32(-1)
    if cl.const_expr(policy == "clc"):
        cute.arch.mbarrier_wait(bar, phase)
        index, _, _, valid = cute.arch.clc_response(reply)
        if valid != 0:
            nxt = index // pair
        cute.arch.fence_proxy("async.shared", space="cta")
    if cl.const_expr(policy == "stride"):
        if work + stride < total:
            nxt = work + stride
    if cl.const_expr(pair == 2):
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
    else:
        cute.arch.sync_threads()
    return nxt, phase ^ 1


@cute.kernel
def grouped(mma: cute.TiledMma, args: tuple, c: cute.Tensor, gains: cute.Tensor, table: cute.Tensor,
            owners: cute.Tensor, step: cl.Constexpr, pair: cl.Constexpr, policy: cl.Constexpr,
            stride: cl.Constexpr, trace: cl.Constexpr, prefetch: cl.Constexpr, indexed: cl.Constexpr, early: cl.Constexpr, ahead: cl.Constexpr) -> None:
    """背景：单个二维网格可线性化为行块数乘以16或8个列块。
    前因：只有跨步模式能提前确定下一索引，末轮预取折回表内但不消费。
    过程：跨步可在本轮计算前预取下一条。CLC由簇首异步请求任务，等16字节回复，失败则退出。
    后果：工作窃取只改变块归属，输出、专家号与路由表都按原始任务寻址。
    【执行线程范围】Warp5发TMA，Warp4的簇首发MMA，Warp0至3回写，线程0管理取消。
    【片上物理坐标】共享内存保存独立的16字节CLC响应和8字节屏障，TMEM占256或512列。
    【硬件同步不变量】每代响应经全簇消费后才允许覆写，收到失败后不再查询。
    """
    wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tx, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    lane, work = block % pair, block // pair
    cols = 16 // pair
    if cl.const_expr(prefetch):
        if wid == 5:
            for atom, _ in args:
                cpasync.prefetch_descriptor(atom)
    stages = 2
    sm = cu.SmemAllocator()
    layout = cute.tiled_divide(cute.make_layout((pair, 1, 1)), (mma.thr_id.shape,))
    one = pl.CooperativeGroup(pl.Agent.Thread)
    pab, cab = pl.PipelineTmaUmma.create(num_stages=stages, producer_group=one, consumer_group=one,
        tx_count=ROWS * BLOCK_K * pair, barrier_storage=sm.allocate_array(cl.Int64, stages * 2),
        cta_layout_vmnk=layout, defer_sync=True).make_participants()
    psf, csf = pl.PipelineTmaUmma.create(num_stages=SF_BUFFERS, producer_group=one, consumer_group=one,
        tx_count=ROWS * SF_COLS * (1 + pair) * pair, barrier_storage=sm.allocate_array(cl.Int64, SF_BUFFERS * 2),
        cta_layout_vmnk=layout, defer_sync=True).make_participants()
    pac, cac = pl.PipelineUmmaAsync.create(num_stages=1, producer_group=one,
        consumer_group=pl.CooperativeGroup(pl.Agent.Thread, ROWS * pair), barrier_storage=sm.allocate_array(cl.Int64, 2),
        cta_layout_vmnk=layout, defer_sync=True).make_participants()
    tm = cu.TmemAllocator(sm.allocate_array(cl.Int32), barrier_for_retrieve=pl.NamedBarrier(1, THREADS - 32),
                          is_two_cta=pair == 2, two_cta_tmem_dealloc_mbar_ptr=sm.allocate_array(cl.Int64))
    bar = sm.allocate_array(cl.Int64, 1)
    reply = sm.allocate_array(cl.Int128, 1, byte_alignment=16)
    if cl.const_expr(policy == "clc"):
        if tx == 0:
            cute.arch.mbarrier_init(bar, 1)
        cute.arch.mbarrier_init_fence()
    pl.pipeline_init_arrive(cluster_shape_mn=(pair, 1), is_relaxed=True)
    sw = tc.make_smem_layout_atom(tc.SmemLayoutAtomKind.K_SW128, cl.Uint8)
    ab = tc.tile_to_mma_shape(sw, ((ROWS, 16), 1, 8, stages), order=(0, 1, 2))
    a = sm.allocate_tensor(cl.Uint8, ab.outer, 1024, swizzle=ab.inner)  # [M,B,S | 128,128,2 | uint8 | K_SW128]
    b = sm.allocate_tensor(cl.Uint8, ab.outer, 1024, swizzle=ab.inner)  # [N,B,S | 128,128,2 | uint8 | K_SW128]
    sa = sm.allocate_tensor(SF_TYPE, cute.make_layout((ROWS, SF_COLS, 1, SF_BUFFERS)), 128)  # [B,C,G,S | 128,48,1,2 | UE4M3 | 交错]
    sb = sm.allocate_tensor(SF_TYPE, cute.make_layout((ROWS, SF_COLS, pair, SF_BUFFERS)), 128)  # [B,C,G,S | 128,48,2,2 | UE4M3 | 交错]
    pl.pipeline_init_wait(cluster_shape_mn=(pair, 1))
    tm.allocate(TMEM_COLS if pair == 2 else TMEM_COLS // 2)
    if wid != 5:
        tm.wait_for_alloc()
    base = tm.retrieve_ptr(cl.Float32)
    fmt = mma.make_fragment_C(mma.partition_shape_C((ROWS * pair, ROWS * pair)))
    acc = cute.make_tensor(base, fmt.layout)  # [M,N | 128,256 | fp32 | TMEM]
    phase = cl.Int32(0)
    if cl.const_expr(ahead):
        queued = table[work // cols]
    while work >= 0:
        if cl.const_expr(policy == "clc"):
            if tx == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(bar, 16)
                if lane == 0:
                    cute.arch.issue_clc_query(bar, reply, multicast=pair == 2)
        bx, by = work // cols, work % cols
        if cl.const_expr(ahead):
            entry = queued
            queued = table[((work + stride) // cols) % table.shape[0]]
        else:
            entry = table[bx]
        if cl.const_expr(trace):
            if tx == 0 and lane == 0:
                cute.arch.atomic_add(owners.iterator + work, cl.Int32(1), sem="relaxed", scope="gpu")
                owners[work + table.shape[0] * cols] = block // pair
        pipes = (pab.clone(), cab.clone(), psf.clone(), csf.clone(), pac.clone(), cac.clone())
        compute(mma, args, (a, b, sa, sb), pipes, acc, c, gains, entry, bx, by, lane, pair, step, indexed, early)
        work, phase = advance(bar, reply, work, phase, table.shape[0] * cols, stride, policy, pair)
        pab, cab, psf, csf, pac, cac = advance_pipes(pab, cab, psf, csf, pac, cac)
    tm.relinquish_alloc_permit()
    tm.free(base)


@cute.jit
def project(a: cute.Tensor, b: cute.Tensor, sx: cute.Tensor, sw: cute.Tensor, c: cute.Tensor, gain: cute.Tensor,
            table: cute.Tensor, owners: cute.Tensor, stream: cuda.CUstream, step: cl.Constexpr,
            pair: cl.Constexpr, policy: cl.Constexpr, resident: cl.Constexpr, trace: cl.Constexpr,
            prefetch: cl.Constexpr, indexed: cl.Constexpr = False, early: cl.Constexpr = False, ahead: cl.Constexpr = False) -> None:
    """背景：EP4分片的64个专家共用一个A和一个叠放的B，内积固定为512。
    前因：启动数必须与整行块的二维任务总数一致，簇不允许跨专家边界。
    过程：将M与列块展平成簇编号，预先建立四份TMA描述符，按调度方式选择网格。
    后果：每张表一次发射，混合布局两张表共享相同的输入、输出与交错缩放。
    """
    assert step in (64, 96) and pair in (1, 2) and policy in ("grid", "stride", "clc"), "不支持的步长、分块或调度"
    assert a.shape[1] == b.shape[1] == 256 and b.shape[0] == 2048 * 64, "每片64个专家，K为512"
    assert c.shape == (a.shape[0], 2048) and cute.size(gain) == 64, "专家输出或增益数量错误"
    if cl.const_expr(indexed):
        # 主机先校验行块覆盖，再编码为起始行块号×64+分片内专家号，表可只含主体或尾部。
        assert a.shape[0] % ROWS == 0 and a.shape[0] >= table.shape[0] * ROWS * pair, "索引表超过激活范围"
    else:
        assert a.shape[0] == table.shape[0] * ROWS * pair, "行块必须与专家表对应"
    assert sx.shape == (a.shape[0] * 32,) and sw.shape == (b.shape[0] * 32,), "缩放字节数不符"
    assert table.element_type == owners.element_type == cl.Int32, "任务表与审计缓冲区均为32位整数"
    assert not ahead or policy == "stride", "只能提前读取固定跨步的下一任务"
    k = 512
    group = tc.CtaGroup.TWO if pair == 2 else tc.CtaGroup.ONE
    size = ROWS * pair
    if cl.const_expr(step == 96):
        op = tc.SM103MmaMXF4NVF4Op(SF_TYPE, (size, size, step), group, tc.OperandSource.SMEM)
    else:
        op = tc.MmaMXF4NVF4Op(SF_TYPE, (size, size, step), group, tc.OperandSource.SMEM)
    mma = cute.make_tiled_mma(op)
    read = cpasync.CopyBulkTensorTileG2SOp(group)
    tile = (ROWS, BLOCK_K // 2)
    row = cute.make_layout(tile, stride=(BLOCK_K // 2, 1))
    ab = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, row)
    ta, ga = cpasync.make_tiled_tma_atom(read, a, ab, tile)
    tb, gb = cpasync.make_tiled_tma_atom(read, b, ab, tile)
    # [B,C,G | 128,32,160 | UE4M3 | 每512字节包含4个连续缩放列]
    x = cute.make_tensor(cute.recast_ptr(sx.iterator, dtype=SF_TYPE), cute.make_layout((ROWS, k // SCALE, a.shape[0] // ROWS)))
    # [B,C,G | 128,32,1024 | UE4M3 | 每512字节包含4个连续缩放列]
    w = cute.make_tensor(cute.recast_ptr(sw.iterator, dtype=SF_TYPE), cute.make_layout((ROWS, k // SCALE, b.shape[0] // ROWS)))
    tx, gx = cpasync.make_tiled_tma_atom(read, x, cute.make_layout((ROWS, SF_COLS, 1)), (ROWS, SF_COLS, 1), internal_type=cl.Uint8)
    tw, gw = cpasync.make_tiled_tma_atom(read, w, cute.make_layout((ROWS, SF_COLS, pair)), (ROWS, SF_COLS, pair), internal_type=cl.Uint8)
    args = ((ta, ga), (tb, gb), (tx, gx), (tw, gw))
    total = table.shape[0] * (16 // pair)
    stride = min(total, resident) if policy == "stride" else total
    assert owners.shape[0] == 2 * total and stride > 0, "每个任务需要执行计数与所有者两个位置"
    grouped(mma, args, c, gain, table, owners, step, pair, policy, stride, trace, prefetch, indexed, early, ahead).launch(
        grid=(stride * pair, 1, 1), block=(THREADS, 1, 1), cluster=(pair, 1, 1), stream=stream)
