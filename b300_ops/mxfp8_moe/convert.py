"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/5步】
背景：上投影的每个线程可从TMEM直接读出一行连续32个门控值和对应上投影值。
前因：反向依赖标准顺序的BF16中间量，下投影只需量化激活和交错指数。
过程：在寄存器内按生产路径舍入、归约、打包，按独立地址写出三种结果。
后果：训练和冻结前向共享数值路径，冻结时编译器裁掉中间量写回。
"""

import cutlass as cl
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute.nvgpu import tcgen05 as tc

from .layout import ROWS, SF_SCALE


@dsl_user_op
def ptx_ue8m0_rp(val_f32: cl.Float32, *, amax: cl.Float32 | None = None,
                 loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None) -> cl.Uint32:
    """背景：每个块的正比例因子必须向上舍入为二的幂。
    前因：零块应存指数127，除以448之前的幅值决定微小块边界。
    过程：$1为比例，$2为原幅值或直接输入，低八位指数写入$0。
    后果：每线程独立得到一个字节，无跨线程同步。
    """
    magnitude = val_f32 if amax is None else amax
    return cl.Uint32(llvm.inline_asm(
        T.i32(), [val_f32.ir_value(loc=loc, ip=ip), magnitude.ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 p;
            .reg .pred tiny;
            setp.lt.f32 tiny, $2, 0f0DA24260;
            cvt.rp.satfinite.ue8m0x2.f32 p, 0f00000000, $1;
            cvt.u32.u16 $0, p;
            and.b32 $0, $0, 255;
            selp.u32 $0, 127, $0, tiny;
        }""", "=r,f,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def ptx_pack4_e4m3(a: cl.Float32, b: cl.Float32, c: cl.Float32, d: cl.Float32, *,
                   loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None) -> cl.Uint32:
    """背景：每条E4M3转换指令生成两个饱和舍入字节。
    前因：指令的第二个输入对应低字节。
    过程：$1至$4为按列递增的四个值，反向传入每对后拼成$0。
    后果：一个线程的八个32位字可按小端序直接写回连续32列。
    """
    return cl.Uint32(llvm.inline_asm(
        T.i32(), [x.ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
        """{
            .reg .b16 lo, hi;
            cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;
            cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;
            mov.b32 $0, {lo, hi};
        }""", "=r,f,f,f,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def inv_ue8m0_scale(sf_u32: cl.Uint32, amax: cl.Float32, *, loc: ir.Location | None = None,
                    ip: ir.InsertionPoint | None = None) -> cl.Float32:
    """背景：UE8M0与FP32的指数偏置均为127。
    前因：逐元素除法会重复计算同一比例的倒数。
    过程：$1为指数码，$2为幅值，按位构造倒数并对小于1e-30的块清零。
    后果：$0为线程私有的FP32乘数，指数254的倒数单独表示为非规格化数。
    """
    return cl.Float32(llvm.inline_asm(
        T.f32(), [sf_u32.ir_value(loc=loc, ip=ip), amax.ir_value(loc=loc, ip=ip)],
        """{
            .reg .u32 bits;
            .reg .pred tiny, subnormal;
            setp.eq.u32 subnormal, $1, 254;
            sub.u32 bits, 254, $1;
            shl.b32 bits, bits, 23;
            selp.b32 bits, 0x00400000, bits, subnormal;
            setp.lt.f32 tiny, $2, 0f0DA24260;
            selp.b32 bits, 0, bits, tiny;
            mov.b32 $0, bits;
        }""", "=f,r,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@cute.jit
def store_bf16_tile(acc: cute.Tensor, c: cute.Tensor, bx: cl.Int32, by: cl.Int32,
                    tile_n: cl.Constexpr, fused_swiglu: cl.Constexpr) -> None:
    """背景：下投影和输入梯度直接输出BF16，参考路径还可融合FP32激活。
    前因：同时加载门控和上投影时需要控制寄存器占用。
    过程：直接路径每次读64列，融合路径分两次各读32列后计算SwiGLU。
    后果：每个线程按原始行步幅向量化写出自己的连续列。
    """
    tx, _, _ = cute.arch.thread_idx()
    width = 32 if fused_swiglu else 64
    out_n = tile_n // 2 if fused_swiglu else tile_n
    iters = out_n // width
    rep = tc.Repetition.x32 if fused_swiglu else tc.Repetition.x64
    src = cute.flat_divide(acc[(None, None), 0, 0], (ROWS, width))  # [M,W,I,J | 128,W,1,J | FP32 | TMEM]
    dst = cute.flat_divide(cute.local_tile(c, (ROWS, out_n), (cl.Int64(bx), by)), (ROWS, width))  # [M,W,I,J | 128,W,1,J | BF16 | 行主序]
    atom = cute.make_copy_atom(tc.Ld32x32bOp(rep), cl.Float32)
    copier = tc.make_tmem_copy(atom, src[None, None, 0, 0])
    thr = copier.get_slice(tx)
    part, out = thr.partition_S(src), thr.partition_D(dst)
    reg = cute.make_rmem_tensor(out[None, None, None, 0, 0].shape, cl.Float32)  # [W | 32/64 | FP32 | 寄存器]
    half = cute.make_rmem_tensor(reg.shape, cl.BFloat16)
    for j in cl.range_constexpr(iters):
        cute.copy(copier, part[None, None, None, 0, j], reg)
        if cl.const_expr(fused_swiglu):
            up = cute.make_rmem_tensor(reg.shape, cl.Float32)
            cute.copy(copier, part[None, None, None, 0, j + iters], up)
            gv = reg.load()
            sig = cl.Float32(1.0) / (cl.Float32(1.0) + cute.math.exp(-gv, fastmath=True))
            half.store((gv * sig * up.load()).to(cl.BFloat16))
        else:
            half.store(reg.load().to(cl.BFloat16))
        cute.autovec_copy(half, out[None, None, None, 0, j])


@cute.jit
def _quantize_block(values: cute.Tensor, words: cute.Tensor) -> cl.Uint32:
    """背景：每线程拥有一整组已舍入的32个激活值。
    前因：指数必须与输出字节使用同一个绝对最大值。
    过程：在寄存器求绝对最大值，生成指数，再按四列一组打包。
    后果：一次向量写出32字节，并把指数交回调用方合并写出。
    """
    amax = cl.Float32(0)
    for i in cl.range_constexpr(SF_SCALE):
        amax = cute.arch.fmax(amax, abs(values[i]))
    sf = ptx_ue8m0_rp(amax * cl.Float32(1.0 / 448.0), amax=amax)
    inv = inv_ue8m0_scale(sf, amax)
    packed = cute.make_rmem_tensor(8, cl.Uint32)  # [W | 8 | uint32 | 每字四列]
    for i in cl.range_constexpr(8):
        p = 4 * i
        word = ptx_pack4_e4m3(values[p] * inv, values[p + 1] * inv, values[p + 2] * inv, values[p + 3] * inv)
        # 零块全部写正零，避免负值乘零留下E4M3符号位。
        packed[i] = cl.Uint32(0) if amax < 1e-30 else word
    cute.autovec_copy(packed, words)
    return sf


@cute.jit
def silu_bf16(gv: cute.TensorSSA, strict: cl.Constexpr) -> cute.TensorSSA:
    """背景：门控输入为32个已按BF16舍入再提升的值。
    前因：逐元素精确除法会生成慢路径，且增加寄存器占用。
    过程：严格对照保留原指数和除法，快速路径逐项求近似倒数后相乘。
    后果：两条路径都在乘上投影前将SiLU结果舍入到BF16。
    快速倒数会把非规格化结果清零，输入为负87.5、负88或负88.5时应按需选用严格路径。
    """
    if cl.const_expr(strict):
        result = gv / (cl.Float32(1.0) + cute.math.exp(-gv))
    else:
        den = cl.Float32(1.0) + cute.math.exp(-gv, fastmath=True)
        rcp = cute.make_rmem_tensor(32, cl.Float32)
        rcp.store(den)
        for r in cl.range_constexpr(32):
            rcp[r] = cute.arch.rcp_approx(rcp[r])
        result = gv * rcp.load()
    return result.to(cl.BFloat16)


@cute.jit
def store_up_train_mxfp8(acc: cute.Tensor, c_both_bf16: cute.Tensor, s_q: cute.Tensor, s_sf: cute.Tensor,
                         bx: cl.Int32, by: cl.Int32, tile_n: cl.Constexpr, I: cl.Constexpr,
                         save_both: cl.Constexpr = True, strict: cl.Constexpr = False) -> None:
    """背景：交错权重产生块内相邻的门控与上投影两半。
    前因：反向需要标准列序的两份BF16，下投影要求每32列共享指数。
    过程：逐次取回对应的两组32列，分别舍入输入、SiLU及乘积，再量化。
    后果：每线程连续写两或四个缩放字节，冻结时完全省去两份BF16存储。
    """
    tx, _, _ = cute.arch.thread_idx()
    # 在特征步幅乘法前提升行号，避免大中间维的元素偏移先在INT32溢出。
    row = cl.Int64(bx) * ROWS + tx
    iters = tile_n // 64
    q = by * iters
    src = cute.flat_divide(acc[(None, None), 0, 0], (ROWS, 32))  # [M,K,I,J | 128,32,1,J | FP32 | TMEM]
    atom = cute.make_copy_atom(tc.Ld32x32bOp(tc.Repetition.x32), cl.Float32)
    copier = tc.make_tmem_copy(atom, src[None, None, 0, 0])
    part = copier.get_slice(tx).partition_S(src)
    # [R,C,I,J | 128,32,1,J | E4M3 | 仅取线程分区形状]
    dst_tile = cute.flat_divide(cute.local_tile(s_q, (ROWS, tile_n // 2), (bx, by)), (ROWS, 32))
    out_shape = copier.get_slice(tx).partition_D(dst_tile)[None, None, None, 0, 0].shape
    reg_g = cute.make_rmem_tensor(out_shape, cl.Float32)  # [K | 32 | FP32 | 线程私有]
    reg_u = cute.make_rmem_tensor(reg_g.shape, cl.Float32)
    half = cute.make_rmem_tensor(32, cl.BFloat16)
    values = cute.make_rmem_tensor(32, cl.Float32)
    words = cute.recast_ptr(s_q.iterator, dtype=cl.Uint32)
    sf_pack = cl.Uint32(0)
    for j in cl.range_constexpr(iters):
        cute.copy(copier, part[None, None, None, 0, j], reg_g)
        cute.copy(copier, part[None, None, None, 0, j + iters], reg_u)
        # [K | 32 | BF16 | 连续寄存器]按相同列序读取门控和上投影。
        g = cute.make_tensor(reg_g.iterator, cute.make_layout(32)).load().to(cl.BFloat16)
        u = cute.make_tensor(reg_u.iterator, cute.make_layout(32)).load().to(cl.BFloat16)
        if cl.const_expr(save_both):
            dst = c_both_bf16.iterator + cute.assume(row * (2 * I) + (q + j) * 32, divby=32)
            half.store(g)
            cute.autovec_copy(half, cute.make_tensor(dst, cute.make_layout(32)))  # [G | 32 | BF16 | 连续门控]
            half.store(u)
            cute.autovec_copy(half, cute.make_tensor(dst + I, cute.make_layout(32)))  # [U | 32 | BF16 | 连续上投影]
        gv = g.to(cl.Float32)
        silu = silu_bf16(gv, strict)
        s = (silu.to(cl.Float32) * u.to(cl.Float32)).to(cl.BFloat16)
        f = s.to(cl.Float32)
        values.store(cute.where(cute.math.absf(f) < cl.Float32(float("inf")), f, cl.Float32(0)))
        word_offset = cute.assume(row * (I // 4) + (q + j) * 8, divby=8)
        out = cute.make_tensor(words + word_offset, cute.make_layout(8))  # [S | 8 | uint32 | 连续E4M3]
        sf_pack = sf_pack | (_quantize_block(values, out) << (8 * j))
    offset = cl.Int64(bx) * (ROWS * I // SF_SCALE) + (q // 4) * 512 + (tx & 31) * 16 + (tx >> 5) * 4 + (q & 3)
    dtype = cl.Uint16 if iters == 2 else cl.Uint32
    scales = cute.make_tensor(cute.recast_ptr(s_sf.iterator, dtype=dtype), cute.make_layout(cute.size(s_sf) // iters))
    scales[offset // iters] = dtype(sf_pack)  # [S | 2/4 | UE8M0 | SWIZZLE_32_4_4]
