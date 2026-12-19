"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/5步】
背景：B300专家前向按行分组，权重梯度按内积面板分组。
前因：两种分组的全局步幅不同，但每次乘加都消耗连续32项和一个指数。
过程：统一描述128项数据、交错缩放、共享内存环和单或双CTA的乘加。
后果：调用方只需确定任务边界，所有阶段都以同一顺序释放数据与缩放。
"""

import cutlass as cl
import cutlass.cute as cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05 as tc
from cutlass.cute.runtime import make_ptr
import cutlass.pipeline as pl
import cutlass.utils as cu
import cutlass.utils.blockscaled_layout as sf_util
import torch

ROWS = 128
BLOCK_K = 128
SF_SCALE = 32
SF_COLS_STAGE = BLOCK_K // SF_SCALE
SF_TYPE = cl.Float8E8M0FNU
THREADS = 192
TMEM_COLS = 512
GRID_N = 148


def interleave_gate_up_blocks(w_up: torch.Tensor, block_half: int) -> torch.Tensor:
    """背景：原始权重先存全部门控行，再存全部上投影行。
    前因：一个输出块必须同时读到对应的两段特征。
    过程：先分离两半，再把块编号移到投影编号之前。
    后果：每块内门控在前，上投影在后，可直接按新行序量化。
    """
    e, n, h = w_up.shape
    if block_half not in (64, 128) or n % (2 * block_half):
        raise ValueError("gate/up rows must form complete 128- or 256-row tiles")
    blocks = n // (2 * block_half)
    split = w_up.reshape(e, 2, blocks, block_half, h)  # [E,D,T,R,H | E,2,T,64/128,H | BF16 | 分投影]
    grouped = split.transpose(1, 2).contiguous()  # [E,T,D,R,H | E,T,2,64/128,H | BF16 | 分块]
    return grouped.view(e, blocks, 2 * block_half, h)  # [E,T,N,H | E,T,128/256,H | BF16 | 行主序]


def buffer_ptr(tensor: torch.Tensor | None, dtype: type, shape: tuple, device: torch.device) -> cute.Pointer:
    """背景：编译缓存只依赖静态特征维，指针和容量在启动时传入。
    前因：裸指针不会携带类型、连续性或对齐信息。
    过程：校验同卡连续缓冲区及物理尺寸，空形状仅用于编译期裁掉的输出。
    后果：数据可做256位访问，元数据仅要求自然对齐，全程无需读回GPU标量。
    """
    align = 4 if dtype == cl.Int32 else 32
    if not shape:
        if tensor is not None:
            raise ValueError("pass None for unused outputs")
        return make_ptr(dtype, 0, cute.AddressSpace.gmem, assumed_align=align)
    expected = {cl.Uint8: torch.uint8, cl.Int32: torch.int32, cl.BFloat16: torch.bfloat16}[dtype]
    if tensor is None or tensor.device != device or not tensor.is_cuda or tensor.dtype != expected:
        raise ValueError(f"expected CUDA {expected} {shape} on {device}")
    if tensor.shape != shape or not tensor.is_contiguous() or tensor.data_ptr() % align:
        raise ValueError(f"expected contiguous {shape} with {align}-byte alignment")
    return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


@cute.jit
def make_mxf8f6f4_mma(a_dtype: cl.Constexpr, b_dtype: cl.Constexpr, tile_m: cl.Constexpr,
                      tile_n: cl.Constexpr, two_cta: cl.Constexpr) -> cute.TiledMma:
    """背景：MXFP8和W6A8共用硬件块缩放乘加。
    前因：双CTA必须选择覆盖两份局部行块的指令。
    过程：固定两侧SMEM来源、K主序及32项归约宽度。
    后果：指令组宽也决定缩放复制与流水屏障的参与范围。
    """
    group = tc.CtaGroup.TWO if two_cta else tc.CtaGroup.ONE
    op = tc.MmaMXF8F6F4Op(a_dtype, b_dtype, (tile_m, tile_n, SF_SCALE), group,
                          tc.OperandSource.SMEM, OperandMajorMode.K, OperandMajorMode.K)
    return cute.make_tiled_mma(op)


@cute.jit
def make_panel_tma(tensor_3d: cute.Tensor, smem_layout: cute.Layout, box_mn: cl.Constexpr,
                   two_cta: cl.Constexpr) -> tuple:
    """背景：数据物理形状为[B,F,128]，缩放为[B,F/128,512]。
    前因：面板号由设备端前缀和决定，传输不能跨入相邻面板。
    过程：把面板号放在最慢轴，缩放按连续128字节分成四列一组。
    后果：每个操作数仅需一个覆盖容量B的描述符，所有专家按面板号寻址。
    """
    cap, features, width = tensor_3d.shape
    read = cpasync.CopyBulkTensorTileG2SOp(tc.CtaGroup.TWO if two_cta else tc.CtaGroup.ONE)
    if cl.const_expr(width == BLOCK_K):
        tile = (box_mn, BLOCK_K, 1)
        layout = cute.make_layout((features, BLOCK_K, cap), stride=(BLOCK_K, 1, features * BLOCK_K))
        data = cute.make_tensor(tensor_3d.iterator, layout)  # [F,K,B | F,128,B | E4M3 | K连续]
    else:
        assert width == 512, "每128行的缩放必须有512字节"
        tile = (ROWS, box_mn // SF_SCALE, 1)
        layout = cute.make_layout((ROWS, features * SF_COLS_STAGE, cap))
        data = cute.make_tensor(tensor_3d.iterator, layout)  # [R,S,B | 128,F/32,B | UE8M0 | 列主序]
    return cpasync.make_tiled_tma_atom(read, data, smem_layout, tile, internal_type=cl.Uint8)


@cute.jit
def make_sf_copy_mx(mma: cute.TiledMma, data: cute.Tensor, tmem_base: cute.Pointer,
                    groups: cl.Constexpr, operand_b: cl.Constexpr, stages: cl.Constexpr) -> tuple:
    """背景：每32个K值共享一个UE8M0字节，每128行占512字节。
    前因：双CTA的SFA各取本地128行，SFB每侧需要完整256行。
    过程：用零步幅描述广播，再按原指令组宽构造四分区UTCCP。
    后果：返回复制原子、分阶段源描述符和单阶段目标布局。
    """
    if cl.const_expr(groups == 2):
        shape = (((32, 4, 2), (SF_SCALE, 4)), 1, 1, stages)
        stride = (((16, 4, 512), (0, 1)), 0, 512, 1024)
    else:
        shape = (((32, 4), (SF_SCALE, 4)), 1, 1, stages)
        stride = (((16, 4), (0, 1)), 0, 512, 512)
    source = cute.make_tensor(data.iterator, cute.make_layout(shape, stride=stride))  # [R,K,S | 128/256,128,S | UE8M0 | 交错]
    one = cute.slice_(source.layout, (None, None, None, 0))
    tile = (mma.shape_mnk[0], mma.shape_mnk[1], BLOCK_K)
    if cl.const_expr(operand_b):
        layout = sf_util.make_tmem_layout_sfb(mma, tile, SF_SCALE, one)
    else:
        layout = sf_util.make_tmem_layout_sfa(mma, tile, SF_SCALE, one)
    dst = cute.filter_zeros(cute.make_tensor(cute.recast_ptr(tmem_base, dtype=SF_TYPE), layout))
    unit_layout = cute.append(cute.append(dst[None, 0, 0].layout, cute.make_layout(1)), cute.make_layout(1))
    unit = cute.make_tensor(dst.iterator, unit_layout)  # [R,S | 128/256,4 | UE8M0 | TMEM广播]
    copy = tc.make_s2t_copy(cute.make_copy_atom(tc.Cp4x32x128bOp(mma.op.cta_group), SF_TYPE), unit)
    src = copy.get_slice(0).partition_S(cute.filter_zeros(source))
    return copy, tc.get_s2t_smem_desc_tensor(copy, src), layout


@cute.jit
def make_pipeline(mma: cute.TiledMma, pair: cl.Constexpr, tile_n: cl.Constexpr, stages: cl.Constexpr,
                  acc_stages: cl.Constexpr, b_bits: cl.Constexpr) -> tuple:
    """背景：每CTA有独立的AB环，成对执行时共用簇首的完成计数。
    前因：FP6传输按压缩字节计数，双CTA的B数据平分而缩放重复。
    过程：按全簇传输字节设置事务屏障，按所有回写线程设置累加器归还屏障。
    后果：W3每级等待68608字节，两个CTA的256个读者都完成后才覆盖TMEM。
    """
    sm = cu.SmemAllocator()
    local_n = tile_n // pair
    groups = tile_n // ROWS
    tx = (ROWS + local_n * b_bits // 8) * BLOCK_K + ROWS * SF_COLS_STAGE * (1 + groups)
    cluster = cute.tiled_divide(cute.make_layout((pair, 1, 1)), (mma.thr_id.shape,))
    one = pl.CooperativeGroup(pl.Agent.Thread)
    pab, cab = pl.PipelineTmaUmma.create(
        num_stages=stages, producer_group=one, consumer_group=one, tx_count=tx * pair,
        barrier_storage=sm.allocate_array(cl.Int64, stages * 2), cta_layout_vmnk=cluster, defer_sync=True,
    ).make_participants()
    pac, cac = pl.PipelineUmmaAsync.create(
        num_stages=acc_stages, producer_group=one, consumer_group=pl.CooperativeGroup(pl.Agent.Thread, ROWS * pair),
        barrier_storage=sm.allocate_array(cl.Int64, acc_stages * 2), cta_layout_vmnk=cluster, defer_sync=True,
    ).make_participants()
    tm = cu.TmemAllocator(sm.allocate_array(cl.Int32), barrier_for_retrieve=pl.NamedBarrier(1, THREADS - 32),
                          is_two_cta=pair == 2, two_cta_tmem_dealloc_mbar_ptr=sm.allocate_array(cl.Int64))
    pl.pipeline_init_arrive(cluster_shape_mn=(pair, 1), is_relaxed=True)
    sw = tc.make_smem_layout_atom(tc.SmemLayoutAtomKind.K_SW128, cl.Uint8)
    la = tc.tile_to_mma_shape(sw, ((ROWS, 32), 1, 4, stages), order=(0, 1, 2))
    lb = tc.tile_to_mma_shape(sw, ((local_n, 32), 1, 4, stages), order=(0, 1, 2))
    a = sm.allocate_tensor(cl.Uint8, la.outer, 1024, swizzle=la.inner)  # [M,K,S | 128,128,S | E4M3 | K_SW128]
    b = sm.allocate_tensor(cl.Uint8, lb.outer, 1024, swizzle=lb.inner)  # [N,K,S | N,128,S | FP8/6 | 展开至字节]
    sa = sm.allocate_tensor(SF_TYPE, cute.make_layout((ROWS, 4, 1, stages)), 128)  # [R,C,G,S | 128,4,1,S | UE8M0 | 交错]
    sb = sm.allocate_tensor(SF_TYPE, cute.make_layout((ROWS, 4, groups, stages)), 128)  # [R,C,G,S | 128,4,G,S | UE8M0 | 交错]
    pl.pipeline_init_wait(cluster_shape_mn=(pair, 1))
    tm.allocate(TMEM_COLS)
    return pab, cab, pac, cac, tm, (a, b, sa, sb)


@cute.jit
def reduce_tile(mma: cute.TiledMma, acc: cute.Tensor, shared: tuple, sf_base: cute.Pointer,
                cab: pl.PipelineConsumer, count: cl.Int32, tile_n: cl.Constexpr,
                stages: cl.Constexpr) -> pl.PipelineConsumer:
    """背景：每个非空输出块要消费若干个128项内积阶段。
    前因：不同任务复用同一累加器，前一阶段的缩放也可能仍在读取。
    过程：首条指令覆盖累加器，缩放随环槽寻址，仅展开阶段内四次K32。
    后果：最后一次乘加发出后才归还输入槽，并将消费者相位带到下一任务。
    """
    a, b, sa, sb = shared
    groups = tile_n // ROWS
    sb_base = sf_base + 4 * stages
    scalar = cute.make_layout(1, stride=0)
    tile = acc[None, 0, 0]  # [M,N | 128,N | FP32 | TMEM本地行]
    mma.set(tc.Field.ACCUMULATE, False)
    # 复制原子在循环内构造，避免把TiledCopy作为运行期循环变量传递。
    for k in cl.range(count, unroll=1):
        copy_a, src_a, la = make_sf_copy_mx(mma, sa, sf_base, 1, False, stages)
        copy_b, src_b, lb = make_sf_copy_mx(mma, sb, sb_base, groups, True, stages)
        cur = cab.wait_and_advance()
        st = cur.index
        pa = cute.recast_ptr(sf_base + st * 4, dtype=SF_TYPE)
        pb = cute.recast_ptr(sb_base + st * (4 * groups), dtype=SF_TYPE)
        da = copy_a.get_slice(0).partition_D(cute.filter_zeros(cute.make_tensor(pa, la)))
        db = copy_b.get_slice(0).partition_D(cute.filter_zeros(cute.make_tensor(pb, lb)))
        cute.copy(copy_a, src_a[None, None, None, 0, st], da[None, None, None, 0])
        cute.copy(copy_b, src_b[None, None, None, 0, st], db[None, None, None, 0])
        for pos in cl.range_constexpr(4):
            a0 = a[None, 0, pos, st]  # [M,K | 128,32 | E4M3 | K_SW128]
            b0 = b[None, 0, pos, st]  # [N,K | N,32 | FP8/6 | K_SW128]
            at = cute.make_tensor(tc.make_umma_smem_desc(a0.iterator, a0.layout, "k"), scalar)
            bt = cute.make_tensor(tc.make_umma_smem_desc(b0.iterator, b0.layout, "k"), scalar)
            mma.set(tc.Field.SFA, pa + pos)
            mma.set(tc.Field.SFB, pb + pos)
            cute.mma_atom_call(mma, tile, at, bt, tile)
            mma.set(tc.Field.ACCUMULATE, True)
        cur.release()
    return cab


@cute.jit
def output_map(out: cute.Tensor, accumulate: cl.Constexpr, slots: cl.Constexpr) -> tuple:
    """背景：目标是按专家顺序展开的二维行主序矩阵。
    前因：混排以字节为单位，BF16每64列和FP32每32列各占128字节。
    过程：构造与共享槽完全匹配的描述符，覆盖与加法仅切换传输原子。
    后果：每次传输覆盖完整128行，直接回写路径不创建描述符。
    """
    result = ()
    if cl.const_expr(slots > 0):
        width = 1024 // out.element_type.width
        shape = (ROWS, width)
        layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
                                           cute.make_layout(shape, stride=(width, 1)))
        if cl.const_expr(accumulate):
            op = cpasync.CopyReduceBulkTensorTileS2GOp(cute.ReductionKind.ADD)
        else:
            op = cpasync.CopyBulkTensorTileS2GOp()
        atom, data = cpasync.make_tiled_tma_atom(op, out, layout, shape)
        result = (atom, data)
    return result


@cute.jit
def output_stage(dtype: cl.Constexpr, slots: cl.Constexpr) -> tuple:
    """背景：输入流水和输出暂存使用同一内核的动态共享空间。
    前因：每个槽需要独立的16KiB，且起点必须与128字节混排周期对齐。
    过程：由DSL统一分配输入环以外的静态大小张量，槽号为最慢轴。
    后果：直接回写不占额外空间，混排指针可直接分区给TMA。
    """
    stage = ()
    if cl.const_expr(slots > 0):
        width = 1024 // dtype.width
        layout = cute.make_layout((ROWS, width, slots), stride=(width, 1, ROWS * width))
        stage = (cu.SmemAllocator().allocate_tensor(dtype, layout, 1024, swizzle=cute.make_swizzle(3, 4, 3)),)
    return stage


@cute.jit
def store_tma(acc: cute.Tensor, dest: tuple, stage: tuple, bx: cl.Int32, by: cl.Int32,
              tile_n: cl.Constexpr, slots: cl.Constexpr) -> None:
    """背景：每个线程负责一行，只有首个Warp发起异步回写。
    前因：复用槽前要等硬件读完，回写前要让异步代理看到所有线程的写入。
    过程：按32列从TMEM取数并向量写入，屏障3分别保护槽复用和传输发起。
    后果：每任务整轮使用所有槽，调用者归还累加器并在退出前等待全部传输。
    【执行线程范围】仅Warp0至3参与屏障，Warp0的复制原子内部选举发起者。
    【片上物理坐标】每个槽是128行乘64列BF16或32列FP32，按128字节混排。
    【硬件同步不变量】槽数整除子块数，每个槽对应一个独立提交组。
    """
    atom, global_out = dest
    buf = stage[0]
    width = 1024 // buf.element_type.width
    assert tile_n % (width * slots) == 0, "每个结果块必须用完整轮暂存槽"
    tx, _, _ = cute.arch.thread_idx()
    wid = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    barrier = pl.NamedBarrier(3, ROWS)
    src = cute.flat_divide(acc[(None, None), 0, 0], (ROWS, 32))  # [M,C,I,J | 128,32,1,J | FP32 | TMEM]
    load = cute.make_copy_atom(tc.Ld32x32bOp(tc.Repetition.x32), cl.Float32)
    copier = tc.make_tmem_copy(load, src[None, None, 0, 0])
    thr = copier.get_slice(tx)
    part = thr.partition_S(src)
    chunks = cute.flat_divide(buf, (ROWS, 32))  # [M,C,I,J,S | 128,32,1,J,S | BF16/FP32 | 混排]
    out = thr.partition_D(chunks)
    reg = cute.make_rmem_tensor(out[None, None, None, 0, 0, 0].shape, cl.Float32)
    converted = cute.make_rmem_tensor(reg.shape, buf.element_type)
    tile = cute.local_tile(global_out, (ROWS, tile_n), (bx, by))  # [M,N | 128,N | BF16/FP32 | 行主序]
    blocks = cute.flat_divide(tile, (ROWS, width))
    sm, gm = cpasync.tma_partition(atom, 0, cute.make_layout(1), cute.group_modes(buf, 0, 2),
                                   cute.group_modes(blocks, 0, 2))
    # 多槽或宽块展开两次读取会延长混排地址和转换结果的寄存器生命周期。
    unroll = 1 if slots == 2 or tile_n == 256 else width // 32
    for j in cl.range_constexpr(tile_n // width):
        slot = j % slots
        if wid == 0:
            cute.arch.cp_async_bulk_wait_group(slots - 1, read=True)
        barrier.arrive_and_wait()
        for k in cl.range(width // 32, unroll=unroll):
            cute.copy(copier, part[None, None, None, 0, j * (width // 32) + k], reg)
            converted.store(reg.load().to(buf.element_type))
            cute.autovec_copy(converted, out[None, None, None, 0, k, slot])
        cute.arch.fence_proxy("async.shared", space="cta")
        barrier.arrive_and_wait()
        if wid == 0:
            cute.copy(atom, sm[None, slot], gm[None, 0, j])
            cute.arch.cp_async_bulk_commit_group()


@cute.jit
def drain_tma(wid: cl.Int32, slots: cl.Constexpr) -> None:
    """背景：最后一组回写没有后续槽复用等待。
    前因：仅等待共享内存读取结束不能保证目标更新完成。
    过程：发起组等待全部异步操作完成，再进入调用方的退出屏障。
    后果：释放共享空间和结束内核时没有未完成的写回。
    """
    if cl.const_expr(slots > 0):
        if wid == 0:
            cute.arch.cp_async_bulk_wait_group(0, read=False)

def check_coordinates(local_experts: int, rows: int, width: int, tasks: int, cap: int = 1) -> None:
    """背景：TMA使用有符号坐标而常驻网格以固定步长跨任务。
    前因：行坐标或末轮步进越过INT32上界时会错误寻址。
    过程：限制专家维、行列坐标、块号和总任务，并以FP32上界核对字节偏移。
    后果：不满足描述符与调度限制的几何在编译或启动前报错。
    """
    limit = (1 << 31) - 1
    if not 1 <= local_experts <= 65535 or not 1 <= cap <= limit // ROWS:
        raise ValueError("expert count or padded row count exceeds CUDA limits")
    if not 1 <= local_experts * rows <= limit or not 1 <= width <= limit // ROWS:
        raise ValueError("invalid TMA coordinate or panel stride")
    if tasks > limit - GRID_N or 4 * local_experts * rows * width >= 1 << 63:
        raise ValueError("work count or byte offset exceeds kernel limits")
