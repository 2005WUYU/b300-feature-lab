"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：35B专家down_proj为512维内积，K=96每步取48字节，TMA每行取128字节。
前因：从0计数时MMA2和MMA5跨过256元素分界，按单一描述符递增会混入另一个缓冲区。
过程：每256个元素传输A和B，每768个元素传输缩放表，分别记录消费结束。
后果：共用一套搬运、累加与回写代码，可独立比较64步长、96步长及尾部退出。
"""

import cuda.bindings.driver as cuda
import cutlass as cl
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05 as tc
import cutlass.pipeline as pl
import cutlass.utils as cu
import cutlass.utils.blockscaled_layout as sf

ROWS = 128
BLOCK_K = 256
PERIOD = 768
SCALE = 16
SF_TYPE = cl.Float8E4M3FN
SF_COLS = PERIOD // SCALE
SF_BUFFERS = 2
THREADS = 192
TMEM_COLS = 512


@cute.jit
def scale_copy(mma: cute.TiledMma, data: cute.Tensor, base: cute.Pointer, groups: cl.Constexpr,
               operand_b: cl.Constexpr, sf_depth: cl.Constexpr = SF_BUFFERS) -> tuple:
    """背景：每组128行的4个缩放列共512字节，按32行分区复制到TMEM。
    前因：双CTA的B有256行，源端第二组跨6144字节，目标端每4列跨8个TMEM列。
    过程：显式标记16个元素共享1字节的零步长，再让UTCCP在4个分区广播。
    后果：返回同一组复制指令所需的SMEM描述符和TMEM目标坐标。
    """
    shape = (((32, 4 * groups), (SCALE, 4)), 1, SF_COLS // 4, sf_depth)
    stride = (((16, 4), (0, 1)), 0, 512, ROWS * SF_COLS * groups)
    if cl.const_expr(groups == 2):
        shape = (((32, 4, 2), (SCALE, 4)), 1, SF_COLS // 4, sf_depth)
        stride = (((16, 4, ROWS * SF_COLS), (0, 1)), 0, 512, ROWS * SF_COLS * groups)
    source = cute.make_tensor(data.iterator, cute.make_layout(shape, stride=stride))  # [R,K,G,S | 128,768,2,2 | UE4M3 | 每16项广播]
    layout = cute.slice_(source.layout, (None, None, None, 0))
    tile = (mma.shape_mnk[0], mma.shape_mnk[1], PERIOD)
    if cl.const_expr(operand_b):
        t_layout = sf.make_tmem_layout_sfb(mma, tile, SCALE, layout)
    else:
        t_layout = sf.make_tmem_layout_sfa(mma, tile, SCALE, layout)
    target = cute.make_tensor(cute.recast_ptr(base, dtype=SF_TYPE), t_layout)  # [G,C | 2,48 | UE4M3 | TMEM分区广播]
    target = cute.filter_zeros(target)  # [G,C | 2,48 | UE4M3 | 去除零步长]
    first = target[None, 0, 0]  # [R,C | 256,4 | UE4M3 | TMEM起始块]
    unit = cute.make_tensor(target.iterator, cute.append(cute.append(first.layout, cute.make_layout(1)), cute.make_layout(1)))
    atom = cute.make_copy_atom(tc.Cp4x32x128bOp(mma.op.cta_group), SF_TYPE)
    copy = tc.make_s2t_copy(atom, unit)
    thread = copy.get_slice(0)
    src = thread.partition_S(cute.filter_zeros(source))  # [U,P,S | 512,12,2 | UE4M3 | 描述符源]
    return copy, tc.get_s2t_smem_desc_tensor(copy, src), thread.partition_D(target)


@cute.jit
def dot(mma: cute.TiledMma, acc: cute.Tensor, a: cute.Tensor, b: cute.Tensor, sa: tuple, sb: tuple,
        ab: pl.PipelineConsumer, scales: pl.PipelineConsumer, count: cl.Constexpr, step: cl.Constexpr,
        pair: cl.Constexpr, ahead: cl.Constexpr = 0) -> None:
    """背景：完整768周期有3个数据块，K=512的末周期只有2个有效块。
    前因：提前归还第0块会损坏第2次乘加，等待不存在的第2块会死锁。
    过程：按步长展开单个周期，仅在第一次引用时等待，在最后一次引用后归还。
    后果：尾部跨界复用仍被占用的当前地址，多读部分由TMA越界补零的缩放列屏蔽。
    """
    full = scales.wait_and_advance()
    length = count * BLOCK_K
    groups = ((length + step - 1) // step * step + 63) // 64
    # 先将ahead组刻度送入TMEM，再等待首块A和B。每组覆盖64个K元素，短尾不能多读。
    for p in cl.range_constexpr(min(ahead, groups)):
        for copy, src, dst in (sa, sb):
            part = src[None, None, None, p, full.index]  # [U | 512或1024 | UE4M3 | SMEM描述符]
            dest = dst[None, None, None, p]  # [U | 512或1024 | UE4M3 | TMEM分区]
            cute.copy(copy, part, dest)
    if cl.const_expr(ahead >= groups):
        full.release()
    cur = ab.wait_and_advance()
    for i in cl.range_constexpr((length + step - 1) // step):
        end = (i + 1) * step
        # 每4个缩放字节控制64个FP4元素。K=96时相邻两次依次新取2组和1组，末尾仅取实际消费组。
        first = min(ahead + (i * step + 63) // 64, groups)
        last = min(ahead + (end + 63) // 64, groups)
        for p in cl.range_constexpr(first, last):
            for copy, src, dst in (sa, sb):
                part = src[None, None, None, p, full.index]  # [U | 512或1024 | UE4M3 | SMEM描述符]
                dest = dst[None, None, None, p]  # [U | 512或1024 | UE4M3 | TMEM分区]
                cute.copy(copy, part, dest)
        if cl.const_expr(first < groups and last == groups):
            full.release()
        crosses = i * step // BLOCK_K != (end - 1) // BLOCK_K and end < length
        stage = cur.index
        after = stage
        if cl.const_expr(crosses):
            nxt = ab.wait_and_advance()
            after = nxt.index
        # 按0计数时MMA2从字节96跨到下一块字节0，MMA5从字节112跨到下一块字节0。
        pos = i * step % BLOCK_K // 32
        a0 = a[None, 0, pos, stage]  # [M,B | 128,16 | uint8 | K_SW128]
        b0 = b[None, 0, pos, stage]  # [N,B | 128,16 | uint8 | K_SW128]
        if cl.const_expr(step == 96):
            an = a[None, 0, 0, after]  # [M,B | 128,16 | uint8 | 下一阶段首地址]
            bn = b[None, 0, 0, after]  # [N,B | 128,16 | uint8 | 下一阶段首地址]
            da = tc.make_umma_smem_desc(a0.iterator, a0.layout, "k", next_src=an.iterator)
            db = tc.make_umma_smem_desc(b0.iterator, b0.layout, "k", next_src=bn.iterator)
        else:
            da = tc.make_umma_smem_desc(a0.iterator, a0.layout, "k")
            db = tc.make_umma_smem_desc(b0.iterator, b0.layout, "k")
        scalar = cute.make_layout(1, stride=0)
        at = cute.make_tensor(da, scalar)  # [D | 1 | SMEM描述符 | A]
        bt = cute.make_tensor(db, scalar)  # [D | 1 | SMEM描述符 | B]
        offset = i * step // SCALE
        addr_a = acc.iterator + ROWS * pair + offset // 4 * 4
        addr_b = acc.iterator + ROWS * pair + SF_COLS + offset // 4 * 4 * pair
        mma.set(tc.Field.SFA, cute.recast_ptr(addr_a, dtype=SF_TYPE) + offset % 4)
        mma.set(tc.Field.SFB, cute.recast_ptr(addr_b, dtype=SF_TYPE) + offset % 4)
        tile = acc[None, 0, 0]  # [M,N | 128,256 | fp32 | TMEM单指令视图]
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
def store(acc: cute.Tensor, c: cute.Tensor, factor: tuple, pair: cl.Constexpr,
          bx: cl.Int32, by: cl.Int32) -> None:
    """背景：双CTA时每个SM各写128行、256列BF16结果。
    前因：一次读出256列FP32会耗尽单线程寄存器。
    过程：每次取64列，在寄存器内乘两个全局缩放的乘积，按行向量化写回。
    后果：最终输出只做一次BF16舍入，不额外启动全矩阵缩放内核。
    """
    tx, _, _ = cute.arch.thread_idx()
    if cl.const_expr(cute.size(factor[0]) == 2):
        # 联合网格的前18个CTA写gate，后18个写up。将两张128×2304矩阵按行叠放。
        stacked = cute.make_tensor(c.iterator, cute.make_layout((256, 2304), stride=(2304, 1)))  # [M,N | 256,2304 | bf16 | 上下连续]
        block = cute.local_tile(stacked, (ROWS, ROWS), (by // 18, by % 18))  # [M,N | 128,128 | bf16 | 连续子块]
    else:
        block = cute.local_tile(c, (ROWS, ROWS * pair), (bx, by))  # [M,N | 128,256 | bf16 | 行主序]
    src = cute.flat_divide(acc[(None, None), 0, 0], (ROWS, 64))  # [M,N,I,J | 128,64,1,4 | fp32 | TMEM]
    dst = cute.flat_divide(block, (ROWS, 64))  # [M,N,I,J | 128,64,1,4 | bf16 | GMEM]
    atom = cute.make_copy_atom(tc.Ld32x32bOp(tc.Repetition.x64), cl.Float32)
    copier = tc.make_tmem_copy(atom, src[None, None, 0, 0])  # [M,N | 128,64 | fp32 | TMEM]
    thr = copier.get_slice(tx)
    part = thr.partition_S(src)  # [V,I,J | 64,1,4 | fp32 | 线程分片]
    out = thr.partition_D(dst)  # [V,I,J | 64,1,4 | bf16 | 线程分片]
    reg = cute.make_rmem_tensor(out[None, None, None, 0, 0].shape, cl.Float32)  # [V | 64 | fp32 | 寄存器]
    half = cute.make_rmem_tensor(reg.shape, cl.BFloat16)  # [V | 64 | bf16 | 寄存器]
    # 每个投影有2304列或18个单CTA列块。联合投影保留gate和up的独立增益。
    scales = factor[0]
    if cl.const_expr(cute.size(scales) == 2):
        gain = scales[by // 18]
    else:
        gain = scales[0]
    if cl.const_expr(len(factor) == 2):
        gain = gain * factor[1][0]
    for j in cl.range_constexpr(2 * pair):
        cute.copy(copier, part[None, None, None, 0, j], reg)  # [V | 64 | fp32 | 寄存器]
        half.store((reg.load() * gain).to(cl.BFloat16))
        cute.autovec_copy(half, out[None, None, None, 0, j])  # [V | 64 | bf16 | 行主序]


@cute.jit
def transfer(args: tuple, shared: tuple, ab: pl.PipelineProducer, scales: pl.PipelineProducer,
             blocks: cl.Constexpr, pair: cl.Constexpr, bx: cl.Int32, by: cl.Int32,
             producer: cl.Constexpr = 0) -> None:
    """背景：双CTA的两个SM分别负责A的128行和B的128行，各自需要全部B缩放。
    前因：使用相同的B起始行会把一半输出列错误复制。
    过程：根据CTA在簇内的编号分配B的不同半块，A按行切分，B缩放按整个列块读取。
    后果：数据和缩放表分别推进环形队列，短内积无需多传256列数据。
    """
    (ta, ga), (tb, gb), (tx, gx), (tw, gw) = args
    a, b, sa, sb = shared
    fa = cute.local_tile(ga, (ROWS, BLOCK_K // 2), (bx, None))  # [M,B,T | 128,128,2 | uint8 | K连续]
    fb = cute.local_tile(gb, (ROWS, BLOCK_K // 2), (by * pair + bx % pair, None))  # [N,B,T | 128,128,2 | uint8 | K连续]
    da, ra = cpasync.tma_partition(ta, 0, cute.make_layout(1), cute.group_modes(a, 0, 3), cute.group_modes(fa, 0, 2))
    db, rb = cpasync.tma_partition(tb, 0, cute.make_layout(1), cute.group_modes(b, 0, 3), cute.group_modes(fb, 0, 2))
    fx = cute.local_tile(gx, (ROWS, SF_COLS, 1), (0, None, bx))  # [B,C,G,P | 128,48,1,3 | UE4M3 | 列主序]
    fw = cute.local_tile(gw, (ROWS, SF_COLS, pair), (0, None, by))  # [B,C,G,P | 128,48,2,3 | UE4M3 | 列主序]
    dx, rx = cpasync.tma_partition(tx, 0, cute.make_layout(1), cute.group_modes(sa, 0, 3), cute.group_modes(fx, 0, 3))
    dw, rw = cpasync.tma_partition(tw, 0, cute.make_layout(1), cute.group_modes(sb, 0, 3), cute.group_modes(fw, 0, 3))
    for tile in cl.range_constexpr((blocks + 2) // 3):
        if cl.const_expr(producer != 1):
            sf_slot = scales.acquire_and_advance()
            cute.copy(tx, rx[None, tile], dx[None, sf_slot.index], tma_bar_ptr=sf_slot.barrier)  # [B | 6144 | UE4M3 | 交错]
            cute.copy(tw, rw[None, tile], dw[None, sf_slot.index], tma_bar_ptr=sf_slot.barrier)  # [B | 12288 | UE4M3 | 交错]
        if cl.const_expr(producer != 2):
            for i in cl.range_constexpr(tile * 3, min(tile * 3 + 3, blocks)):
                slot = ab.acquire_and_advance()
                cute.copy(ta, ra[None, i], da[None, slot.index], tma_bar_ptr=slot.barrier)  # [B | 16384 | uint8 | K_SW128]
                cute.copy(tb, rb[None, i], db[None, slot.index], tma_bar_ptr=slot.barrier)  # [B | 16384 | uint8 | K_SW128]
    if cl.const_expr(producer != 2):
        ab.tail()
    if cl.const_expr(producer != 1):
        scales.tail()


@cute.kernel
def blackwell(mma: cute.TiledMma, args: tuple, c: cute.Tensor, factor: tuple,
              blocks: cl.Constexpr, step: cl.Constexpr, pair: cl.Constexpr, group_m: cl.Constexpr,
              ab_depth: cl.Constexpr, sf_depth: cl.Constexpr, ahead: cl.Constexpr,
              separate: cl.Constexpr) -> None:
    """背景：256×256双CTA每个SM每阶段持有32KiB的A加B。
    前因：K=512仅需2个阶段，K=9216需要反复复用共享内存。
    过程：用两个独立的TMA完成屏障和一个累加完成屏障分离不同粒度的读写。
    后果：CTA间只共享屏障和硬件指令，不需要全局中间张量。
    【执行线程范围】Warp5发TMA，可分离Warp6独立搬刻度，簇首CTA的Warp4发MMA，Warp0至3取回本CTA累加结果。
    【片上物理坐标】双CTA时TMEM列0至255为累加，256至303为A缩放，304至399为B缩放。
    【硬件同步不变量】消费完成才提交归还，所有回写线程完成TMEM读取后才由Warp0释放。
    """
    wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bx, by, bz = cute.arch.block_idx()
    leader = bx % pair == 0
    # z轴每组包含整数个完整簇。簇内CTA序号不变，激活、缩放和输出共用重排后的行号。
    if cl.const_expr(group_m > 0):
        bx = bx + bz * (group_m * pair)
    if wid == 5:
        for atom, _ in args:
            cpasync.prefetch_descriptor(atom)
    # 每SM保留两份18KiB缩放表，5份32KiB数据合计196KiB，6份则达228KiB且还未计屏障。
    stages = min(ab_depth, blocks)
    sm = cu.SmemAllocator()
    layout = cute.tiled_divide(cute.make_layout((pair, 1, 1)), (mma.thr_id.shape,))
    one = pl.CooperativeGroup(pl.Agent.Thread)
    pab, cab = pl.PipelineTmaUmma.create(num_stages=stages, producer_group=one, consumer_group=one,
        tx_count=ROWS * BLOCK_K * pair, barrier_storage=sm.allocate_array(cl.Int64, stages * 2),
        cta_layout_vmnk=layout, defer_sync=True).make_participants()
    psf, csf = pl.PipelineTmaUmma.create(num_stages=sf_depth, producer_group=one, consumer_group=one,
        tx_count=ROWS * SF_COLS * (1 + pair) * pair, barrier_storage=sm.allocate_array(cl.Int64, sf_depth * 2),
        cta_layout_vmnk=layout, defer_sync=True).make_participants()
    pac, cac = pl.PipelineUmmaAsync.create(num_stages=1, producer_group=one,
        consumer_group=pl.CooperativeGroup(pl.Agent.Thread, ROWS * pair), barrier_storage=sm.allocate_array(cl.Int64, 2),
        cta_layout_vmnk=layout, defer_sync=True).make_participants()
    tm = cu.TmemAllocator(sm.allocate_array(cl.Int32), barrier_for_retrieve=pl.NamedBarrier(1, THREADS - 32),
                          is_two_cta=pair == 2, two_cta_tmem_dealloc_mbar_ptr=sm.allocate_array(cl.Int64))
    pl.pipeline_init_arrive(cluster_shape_mn=(pair, 1), is_relaxed=True)
    sw = tc.make_smem_layout_atom(tc.SmemLayoutAtomKind.K_SW128, cl.Uint8)
    ab = tc.tile_to_mma_shape(sw, ((ROWS, 16), 1, 8, stages), order=(0, 1, 2))
    a = sm.allocate_tensor(cl.Uint8, ab.outer, 1024, swizzle=ab.inner)  # [M,B,S | 128,128,5 | uint8 | K_SW128]
    b = sm.allocate_tensor(cl.Uint8, ab.outer, 1024, swizzle=ab.inner)  # [N,B,S | 128,128,5 | uint8 | K_SW128]
    sa = sm.allocate_tensor(SF_TYPE, cute.make_layout((ROWS, SF_COLS, 1, sf_depth)), 128)  # [B,C,G,S | 128,48,1,2 | UE4M3 | 交错]
    sb = sm.allocate_tensor(SF_TYPE, cute.make_layout((ROWS, SF_COLS, pair, sf_depth)), 128)  # [B,C,G,S | 128,48,2,2 | UE4M3 | 交错]
    pl.pipeline_init_wait(cluster_shape_mn=(pair, 1))
    # 单CTA只需128+48+48=224列，分配256列。双CTA需256+48+96=400列，分配512列。
    tm.allocate(TMEM_COLS if pair == 2 else TMEM_COLS // 2)
    # 只有消费TMEM的5个Warp在编号1的屏障会合，Warp5可以提前发出首组TMA。
    if cl.const_expr(separate):
        if wid == 5:
            transfer(args, (a, b, sa, sb), pab, psf, blocks, pair, bx, by, 1)
        elif wid == 6:
            transfer(args, (a, b, sa, sb), pab, psf, blocks, pair, bx, by, 2)
        else:
            tm.wait_for_alloc()
    else:
        if wid == 5:
            transfer(args, (a, b, sa, sb), pab, psf, blocks, pair, bx, by)
        else:
            tm.wait_for_alloc()
    base = tm.retrieve_ptr(cl.Float32)
    fmt = mma.make_fragment_C(mma.partition_shape_C((ROWS * pair, ROWS * pair)))
    acc = cute.make_tensor(base, fmt.layout)  # [M,N | 128,256 | fp32 | TMEM]
    if wid == 4 and leader:
        sx = scale_copy(mma, sa, base + ROWS * pair, 1, False, sf_depth)
        swt = scale_copy(mma, sb, base + ROWS * pair + SF_COLS, pair, True, sf_depth)
        empty = pac.acquire_and_advance()
        mma.set(tc.Field.ACCUMULATE, False)
        for tile in cl.range_constexpr((blocks + 2) // 3):
            dot(mma, acc, a, b, sx, swt, cab, csf, min(3, blocks - tile * 3), step, pair, ahead)
        empty.commit()
        pac.tail()
    if wid < 4:
        done = cac.wait_and_advance()
        store(acc, c, factor, pair, bx, by)
        done.release()
    pl.sync(barrier_id=2)
    tm.relinquish_alloc_permit()
    tm.free(base)


@cute.jit
def gemm(a: cute.Tensor, b: cute.Tensor, sx: cute.Tensor, sw: cute.Tensor, c: cute.Tensor, gain: cute.Tensor | tuple,
         stream: cuda.CUstream, step: cl.Constexpr, early: cl.Constexpr, pair: cl.Constexpr,
         group_m: cl.Constexpr = 0, ab_depth: cl.Constexpr = 5, sf_depth: cl.Constexpr = SF_BUFFERS,
         ahead: cl.Constexpr = 0, separate: cl.Constexpr = False) -> None:
    """背景：4B投影有2560个输入特征，35B专家输出投影有512个。
    前因：两者都整除256，均不能整除768，额外补齐整行会改变计时与输入占用。
    过程：直接给TMA逻辑边界，越界读取补零，按步长和物理阶段数量生成静态指令。
    后果：A和B共用原始打包地址，完整周期与短尾路径无需重新量化。
    """
    group = tc.CtaGroup.TWO if pair == 2 else tc.CtaGroup.ONE
    size = ROWS * pair
    k = a.shape[1] * 2
    assert step in (64, 96) and pair in (1, 2), "仅允许64或96深度及1或2个CTA"
    # 深度6与双刻度缓冲会超过每CTA预算。跨256边界时至少要同时持有两份数据。
    assert 2 <= ab_depth <= 6 and 1 <= sf_depth <= 3, "数据与刻度阶段数超出实验范围"
    assert 0 <= ahead <= SF_COLS // 4, "提前搬运的刻度组数不能跨越768周期"
    assert 32 * ab_depth + 6 * (1 + pair) * sf_depth <= 226, "共享内存还需为屏障和对齐保留空间"
    assert a.shape[1] == b.shape[1] and k > 0 and k % BLOCK_K == 0, "K必须一致且为256的倍数"
    assert a.element_type == b.element_type == cl.Uint8, "每字节必须是按K维打包的2个FP4元素"
    # 旧接口接收已合并的增益。解码可分别传入权重与激活增益，在回写时相乘。
    factors = gain if cl.const_expr(isinstance(gain, tuple)) else (gain,)
    assert c.element_type == cl.BFloat16 and factors[0].element_type == cl.Float32, "输出BF16，全局缩放FP32"
    assert len(factors) in (1, 2), "仅允许预乘增益或独立的权重与激活增益"
    if cl.const_expr(len(factors) == 2):
        assert factors[1].element_type == cl.Float32 and cute.size(factors[1]) == 1, "激活需要一个FP32增益"
    if cl.const_expr(cute.size(factors[0]) == 2):
        assert pair == 1 and c.shape == (128, 4608) and k == 2560, "双增益仅用于解码联合投影"
    assert a.stride == b.stride == (k // 2, 1) and c.stride == (b.shape[0], 1), "矩阵必须为连续行主序"
    assert sx.element_type == sw.element_type == cl.Uint8 and cute.size(factors[0]) in (1, 2), "缩放表按字节传入，每个权重独立缩放"
    assert sx.shape == (a.shape[0] * k // SCALE,) and sw.shape == (b.shape[0] * k // SCALE,), "缩放表须按原始K交错"
    assert sx.stride == sw.stride == (1,), "连续缩放表不允许跳过字节"
    assert c.shape == (a.shape[0], b.shape[0]), "输出行列数必须与A和B相符"
    assert c.shape[0] % size == c.shape[1] % size == 0, "当前回写需要完整输出块"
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
    # [B,C,G | 128,32,16 | UE4M3 | 每512字节包含4个连续缩放列]
    x = cute.make_tensor(cute.recast_ptr(sx.iterator, dtype=SF_TYPE), cute.make_layout((ROWS, k // SCALE, a.shape[0] // ROWS)))
    # [B,C,G | 128,32,16 | UE4M3 | 每512字节包含4个连续缩放列]
    w = cute.make_tensor(cute.recast_ptr(sw.iterator, dtype=SF_TYPE), cute.make_layout((ROWS, k // SCALE, b.shape[0] // ROWS)))
    tx, gx = cpasync.make_tiled_tma_atom(read, x, cute.make_layout((ROWS, SF_COLS, 1)), (ROWS, SF_COLS, 1), internal_type=cl.Uint8)
    tw, gw = cpasync.make_tiled_tma_atom(read, w, cute.make_layout((ROWS, SF_COLS, pair)), (ROWS, SF_COLS, pair), internal_type=cl.Uint8)
    blocks = k // BLOCK_K if early else (k + PERIOD - 1) // PERIOD * 3
    args = ((ta, ga), (tb, gb), (tx, gx), (tw, gw))
    # 32768×2560双CTA原网格为256×10×1。组宽8对应16×10×16，使相邻列块先复用2048行激活。
    assert group_m >= 0, "行分组数不能为负"
    span = group_m * pair if group_m > 0 else c.shape[0] // ROWS
    assert c.shape[0] % (ROWS * span) == 0, "每个z分组必须包含相同数量的完整CTA簇"
    grid = (span, c.shape[1] // size, c.shape[0] // (ROWS * span))
    blackwell(mma, args, c, factors, blocks, step, pair, group_m, ab_depth, sf_depth, ahead, separate).launch(
        grid=grid, block=(THREADS + (32 if separate else 0), 1, 1), cluster=(pair, 1, 1), stream=stream)
