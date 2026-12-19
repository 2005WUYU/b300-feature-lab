"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第4/6步】
背景：普通投影与权重梯度都按行写出128行局部结果。
前因：累加旧梯度需要额外读取全局内存，且加法前必须先舍入本批结果。
过程：用整行128字节混排的共享槽暂存结果，由TMA覆盖或原位加到目标。
后果：每个16KiB子块只需一次传输，双槽可重叠写回与下一块转换。
"""

import cutlass as cl
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05 as tc
import cutlass.pipeline as pl
import cutlass.utils as cu

from moe_mxfp8_layout import ROWS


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
