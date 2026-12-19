// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
// 背景：35B单步解码中FullAttention每卡为4个Q头共享1个KV头，头宽256且各行可有独立缓存位置。
// 前因：原生带掩码SDPA退化为未融合FP32路径，重复展开KV四倍并额外发起28个内核。
// 过程：融合KV缓存原位更新、256位宽加载、转置洗牌Softmax与BF16门控，提供单CTA与分片KV双路径。
// 后果：整层解码收敛至1或2次启动并兼容CUDA图重放，可在B300上直接做ABBA对照。
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <type_traits>
#include <cstdint>
namespace decode_attn {
using B2 = __nv_bfloat162;
using Wide = ulonglong4_32a;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr int TILE_T = 8, MAX_SPLITS = 16;
constexpr float SCALE_LOG2E = 0.0625f * 1.4426950408889634f, NEG_LOG2E = -1.4426950408889634f;
// 【执行线程范围】各线程独立计算以2为底的近似指数，用于在线Softmax缩放与门控Sigmoid。
// 【片上物理坐标】输入与输出各占1个FP32寄存器，直接映射到B300的MUFU.EX2单元。
// 【硬件同步不变量】无跨线程依赖，Softmax分支仅传入非正差值，门控分支对溢出饱和归零。
__device__ __forceinline__ float exp2_fast(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;"
                 : "=f"(y) // %0为以2为底的FP32指数结果
                 : "f"(x)  // %1为以2为底的FP32指数输入
    );
    return y;
}
// 【执行线程范围】各线程独立计算FP32近似倒数，用于Softmax归一化与门控Sigmoid。
// 【片上物理坐标】输入与输出各占1个FP32寄存器，直接发射单条MUFU.RCP指令。
// 【硬件同步不变量】输入严格大于等于1或正无穷，输出满足BF16输出精度且不产生NaN。
__device__ __forceinline__ float rcp_fast(float x) {
    float y;
    asm volatile("rcp.approx.ftz.f32 %0, %1;"
                 : "=f"(y) // %0为FP32倒数结果
                 : "f"(x)  // %1为正的FP32分母输入
    );
    return y;
}
// 【执行线程范围】多KV组CTA中同一组的4个Warp共128线程执行组内同步。
// 【片上物理坐标】每组独占编号1至4的命名屏障，与CTA级0号屏障隔离。
// 【硬件同步不变量】写入共享KV片后与覆盖前分别调用，确保组内4个Q头Warp可见且各组互不阻塞。
__device__ __forceinline__ void sync_group(int barrier_id) {
    asm volatile("bar.sync %0, 128;"
                 :
                 : "r"(barrier_id) // %0为1至4的组内命名屏障编号
                 : "memory");
}
// 背景：32线程各读8列。前因：KV共享片分置高低128位。过程：按半束重排查询并乘缩放。后果：点积直接使用以2为底的指数。
__device__ __forceinline__ void load_q_scaled(
    const uint4* __restrict__ q, int b, int h, int nh, int lane, float (&q_f)[8]) {
    const uint4 q_u4 = q[(b * nh + h) * 32 + (lane & 15) * 2 + (lane >> 4)];
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(&q_u4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_f[2 * i] = __uint_as_float(qp[i] << 16) * SCALE_LOG2E;
        q_f[2 * i + 1] = __uint_as_float(qp[i] & 0xffff0000u) * SCALE_LOG2E;
    }
}
// 背景：缓存含过去位置。前因：本词尚未写入。过程：当词号等于pos时直接读取新值。后果：仅第0组查询写回，无跨块读写竞争。
template<typename Row>
__device__ __forceinline__ void load_kv_tile(
    Wide* kc, Wide* vc, const Wide* __restrict__ kn, const Wide* __restrict__ vn,
    Row b, int cap, int pos, int tile, int lt, int lc, bool wr, Wide& kb, Wide& vb) {
    // 4096行×65536词×16段的末段编号为2^32-1，标量用32位无符号数，逐行用64位避免单分片溢出寄存器。
    const int t = tile * TILE_T + lt;
    const Row idx = (b * cap + t) * 16 + lc;
    if (t < pos) { kb = kc[idx]; vb = vc[idx]; }
    else if (t == pos) {
        kb = kn[b * 16 + lc]; vb = vn[b * 16 + lc];
        if (wr) { kc[idx] = kb; vc[idx] = vb; }
    }
}
// 背景：每次处理8个键。前因：末片未必满8个词。过程：每4线程负责1个词，跨束内分组做最大值与指数和。后果：无效词不参与归一化或加权。
template<bool Full>
__device__ __forceinline__ void compute_tile_step(
    const uint4 (*sk)[32], const uint4 (*sv)[32], int n_tok, int lane,
    const float (&q_f)[8], float (&o_f)[8], float& m_val, float& l_val) {
    float s[TILE_T];
    #pragma unroll
    for (int j = 0; j < TILE_T; ++j) {
        if (Full || j < n_tok) {
            const uint4 kv = sk[j][lane];
            const uint32_t* kp = reinterpret_cast<const uint32_t*>(&kv);
            float d0 = 0.0f, d1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                d0 = fmaf(q_f[2 * i], __uint_as_float(kp[i] << 16), d0);
                d1 = fmaf(q_f[2 * i + 1], __uint_as_float(kp[i] & 0xffff0000u), d1);
            }
            s[j] = d0 + d1;
        } else s[j] = 0.0f;
    }
    const int b4 = (lane >> 4) & 1, b3 = (lane >> 3) & 1, b2 = (lane >> 2) & 1;
    float t[4], u[2];
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        t[k] = (b4 ? s[k + 4] : s[k]) + __shfl_xor_sync(FULL_MASK, b4 ? s[k] : s[k + 4], 16);
    #pragma unroll
    for (int k = 0; k < 2; ++k)
        u[k] = (b3 ? t[k + 2] : t[k]) + __shfl_xor_sync(FULL_MASK, b3 ? t[k] : t[k + 2], 8);
    float v = (b2 ? u[1] : u[0]) + __shfl_xor_sync(FULL_MASK, b2 ? u[0] : u[1], 4);
    v += __shfl_xor_sync(FULL_MASK, v, 2); v += __shfl_xor_sync(FULL_MASK, v, 1);
    const int tok_j = lane >> 2;
    if constexpr (!Full) { if (tok_j >= n_tok) v = -INFINITY; }
    float mt = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, 16));
    mt = fmaxf(mt, __shfl_xor_sync(FULL_MASK, mt, 8));
    mt = fmaxf(mt, __shfl_xor_sync(FULL_MASK, mt, 4));
    const float m_new = fmaxf(m_val, mt);
    const float alpha = (l_val > 0.0f) ? exp2_fast(m_val - m_new) : 0.0f;
    const float pv = (Full || tok_j < n_tok) ? exp2_fast(v - m_new) : 0.0f;
    float lt = pv + __shfl_xor_sync(FULL_MASK, pv, 16);
    lt += __shfl_xor_sync(FULL_MASK, lt, 8); lt += __shfl_xor_sync(FULL_MASK, lt, 4);
    l_val = fmaf(l_val, alpha, lt); m_val = m_new;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o_f[i] *= alpha;
    #pragma unroll
    for (int j = 0; j < TILE_T; ++j) {
        if (Full || j < n_tok) {
            const float pj = __shfl_sync(FULL_MASK, pv, j * 4);
            const uint4 vv = sv[j][lane];
            const uint32_t* vp = reinterpret_cast<const uint32_t*>(&vv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                o_f[2 * i] = fmaf(pj, __uint_as_float(vp[i] << 16), o_f[2 * i]);
                o_f[2 * i + 1] = fmaf(pj, __uint_as_float(vp[i] & 0xffff0000u), o_f[2 * i + 1]);
            }
        }
    }
}
// 背景：两片指数基准不同。前因：直接加分母会放大较小片。过程：取共同最大值并缩放。后果：分子分母沿用相同系数。
__device__ __forceinline__ void merge_weights(
    float& m_max, float& l_sum, float ms, float ls, float& a, float& bw) {
    const float m_new = fmaxf(m_max, ms);
    a = (l_sum > 0.0f) ? exp2_fast(m_max - m_new) : 0.0f; bw = exp2_fast(ms - m_new);
    l_sum = fmaf(l_sum, a, bw * ls); m_max = m_new;
}
// 背景：每头查询后跟256列门。前因：提前融合舍入会改变BF16乘积。过程：分别舍入注意力与门值。后果：末维连续供输出投影。
__device__ __forceinline__ void write_gated_out(
    const uint4* __restrict__ proj, uint4* __restrict__ out,
    int b, int h, int nh, int lane, float inv_l, const float (&o_f)[8]) {
    const int col_u4 = (lane & 15) * 2 + (lane >> 4), hi = b * nh + h;
    const uint4 g_u4 = proj[(hi * 2 + 1) * 32 + col_u4];
    const uint32_t* gp = reinterpret_cast<const uint32_t*>(&g_u4);
    uint4 o_u4; B2* op = reinterpret_cast<B2*>(&o_u4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float s0 = rcp_fast(1.0f + exp2_fast(__uint_as_float(gp[i] << 16) * NEG_LOG2E));
        const float s1 = rcp_fast(1.0f + exp2_fast(__uint_as_float(gp[i] & 0xffff0000u) * NEG_LOG2E));
        const B2 ob = __floats2bfloat162_rn(o_f[2 * i] * inv_l, o_f[2 * i + 1] * inv_l);
        op[i] = __hmul2_rn(ob, __floats2bfloat162_rn(s0, s1));
    }
    out[hi * 32 + col_u4] = o_u4;
}
// 背景：每组4束共享8个词。前因：单缓冲不能提前覆盖。过程：预取下一片，单缓冲覆盖前同步本组。后果：空组不读取缓存。
template<int Groups, int Stages, typename Row>
__device__ __forceinline__ void run_groups(
    Wide* kc, Wide* vc, const Wide* __restrict__ kn, const Wide* __restrict__ vn,
    uint4 (*sk)[TILE_T][32], uint4 (*sv)[TILE_T][32], Row b, int cap, int pos,
    int ts, int te, int lt, int lc, int lane, bool wr, int grp,
    const float (&q_f)[8], float (&o_f)[8], float& mv, float& lv) {
    if (ts >= te) return;
    Wide kb{}, vb{};
    load_kv_tile(kc, vc, kn, vn, b, cap, pos, ts, lt, lc, wr, kb, vb);
    for (int tile = ts; tile < te; ++tile) {
        const int st = Stages > 1 ? ((tile - ts) & 1) : 0;
        const uint4 *kp = reinterpret_cast<const uint4*>(&kb), *vp = reinterpret_cast<const uint4*>(&vb);
        sk[st][lt][lc] = kp[0]; sk[st][lt][lc + 16] = kp[1];
        sv[st][lt][lc] = vp[0]; sv[st][lt][lc + 16] = vp[1];
        if constexpr (Groups == 1) __syncthreads(); else sync_group(grp + 1);
        if (tile + 1 < te) load_kv_tile(kc, vc, kn, vn, b, cap, pos, tile + 1, lt, lc, wr, kb, vb);
        const int rem = pos + 1 - tile * TILE_T;
        if (rem >= TILE_T) compute_tile_step<true>(sk[st], sv[st], TILE_T, lane, q_f, o_f, mv, lv);
        else compute_tile_step<false>(sk[st], sv[st], rem, lane, q_f, o_f, mv, lv);
        if constexpr (Stages == 1) { if (tile + 1 < te) sync_group(grp + 1); }
    }
}
// 【执行线程范围】每CTA含Groups组共128乘Groups线程，每组4个Warp分别计算1个查询头。
// 【片上物理坐标】每组256位宽加载8词KV并拆高低128位消Bank冲突，多组CTA终段复用共享区归约。
// 【硬件同步不变量】单组用双缓冲与0号屏障，多组用命名屏障1至4；仅命中pos的唯一分片写回缓存。
// 背景：每个批行可分为多个区间。前因：两分片时强制双块驻留发生16字节溢出。过程：放宽该分支的最小驻留约束。后果：各分片独立保留FP32分子与分母。
// 【执行线程范围】阶段1全部线程完成KV扫描后触发后继，阶段2单Warp读部分和前等待。
// 【片上物理坐标】纯SM硬件依赖控制指令，不占额外寄存器与共享内存。
// 【硬件同步不变量】经cudaLaunchKernelEx的PDL属性启用，保证po/pm/pl可见后继续。
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

template<int Groups, int Stages, int FixedSplits, bool WritePartial, bool VarPos>
__global__ __launch_bounds__(Groups * 128, FixedSplits == 2 ? 1 : 8 / Groups) void decode_attn_kernel(
    const uint4* __restrict__ q, const Wide* __restrict__ kn, const Wide* __restrict__ vn,
    const uint4* __restrict__ proj, Wide* kc, Wide* vc, const int64_t* __restrict__ position,
    uint4* __restrict__ out, float4* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl,
    int nh, int cap, int splits_arg) {
    constexpr int RedG = Groups > 1 ? Groups - 1 : 1;
    union SmemBuf {
        struct { uint4 k[Groups][Stages][TILE_T][32]; uint4 v[Groups][Stages][TILE_T][32]; } kv;
        struct { float o[RedG][4][8][32]; float m[RedG][4]; float l[RedG][4]; } red;
    };
    __shared__ SmemBuf smem;
    const std::conditional_t<VarPos, int64_t, uint32_t> b = blockIdx.x;
    const int64_t pos64 = VarPos ? position[b] : *position;
    // 整个CTA同槽退出，仅第0组每头32线程清零256列，分片只清分母，归并核跳过分子。
    if (pos64 < 0 || pos64 >= cap) {
        const int h = blockIdx.z * 4 + (threadIdx.x >> 5);
        if (VarPos && threadIdx.x < 128 && h < nh) {
            if constexpr (!WritePartial) out[(b * nh + h) * 32 + threadIdx.x % 32] = uint4{};
            else if (threadIdx.x % 32 == 0) pl[(b * splits_arg + blockIdx.y) * nh + h] = 0.0f;
        }
        return;
    }
    const int pos = static_cast<int>(pos64), sp = FixedSplits == 1 ? 0 : int(blockIdx.y);
    const int splits = FixedSplits > 0 ? FixedSplits : splits_arg;
    const int grp = Groups > 1 ? (threadIdx.x >> 7) : 0, ltid = threadIdx.x & 127;
    const int hl = ltid >> 5, lane = ltid & 31, h = blockIdx.z * 4 + hl;
    float q_f[8] = {}, o_f[8] = {}, mv = -INFINITY, lv = 0.0f;
    if (h < nh) load_q_scaled(q, b, h, nh, lane, q_f);
    const int total = (pos + TILE_T) / TILE_T, nw = splits * Groups, wid = sp * Groups + grp;
    const int quo = total / nw, rem_w = total % nw;
    const int ts = wid * quo + (wid < rem_w ? wid : rem_w), te = ts + quo + (wid < rem_w ? 1 : 0);
    run_groups<Groups, Stages>(kc, vc, kn, vn, smem.kv.k[grp], smem.kv.v[grp], b, cap, pos,
                               ts, te, ltid >> 4, ltid & 15, lane, blockIdx.z == 0, grp, q_f, o_f, mv, lv);
    if constexpr (WritePartial) pdl_trigger();
    if constexpr (Groups > 1) {
        __syncthreads();
        if (grp > 0 && h < nh) {
            if (lane == 0) { smem.red.m[grp - 1][hl] = mv; smem.red.l[grp - 1][hl] = lv; }
            if (lv > 0.0f) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) smem.red.o[grp - 1][hl][i][lane] = o_f[i];
            }
        }
        __syncthreads();
        if (grp != 0) return;
        if (h < nh) {
            #pragma unroll
            for (int g = 0; g < Groups - 1; ++g) {
                const float lg = smem.red.l[g][hl];
                if (lg > 0.0f) {
                    float a, bw;
                    merge_weights(mv, lv, smem.red.m[g][hl], lg, a, bw);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_f[i] = fmaf(bw, smem.red.o[g][hl][i][lane], o_f[i] * a);
                }
            }
        }
    }
    if (h >= nh) return;
    if constexpr (!WritePartial) {
        write_gated_out(proj, out, b, h, nh, lane, rcp_fast(lv), o_f);
    } else {
        const int mi = (b * splits + sp) * nh + h;
        if (lane == 0) { pm[mi] = mv; pl[mi] = lv; }
        if (lv > 0.0f) {
            float4* dst = po + mi * 64 + lane * 2;
            dst[0] = make_float4(o_f[0], o_f[1], o_f[2], o_f[3]);
            dst[1] = make_float4(o_f[4], o_f[5], o_f[6], o_f[7]);
        }
    }
}
// 【执行线程范围】分片KV阶段2每个CTA为单Warp处理1个样本的1个查询头。
// 【片上物理坐标】在ACQBULK前先完成独立proj门控加载与8路Sigmoid，再合并分片写出。
// 【硬件同步不变量】经PDL属性与阶段1尾端重叠，读po/pm/pl前以griddepcontrol.wait同步。
template<bool VarPos>
__global__ __launch_bounds__(32, 8) void decode_combine_kernel(
    const float4* __restrict__ po, const float* __restrict__ pm, const float* __restrict__ pl,
    const uint4* __restrict__ proj, const int64_t* __restrict__ position, uint4* __restrict__ out,
    int nh, int cap, int splits) {
    const int idx = blockIdx.x, b = idx / nh, h = idx % nh, lane = threadIdx.x;
    const int col_u4 = (lane & 15) * 2 + (lane >> 4), hi = b * nh + h;
    const int64_t pos64 = VarPos ? position[b] : *position;
    if (pos64 < 0 || pos64 >= cap) {
        if constexpr (VarPos) out[hi * 32 + col_u4] = uint4{};
        return;
    }
    B2 sig_b2[4];
    const uint4 g_u4 = proj[(hi * 2 + 1) * 32 + col_u4];
    const uint32_t* gp = reinterpret_cast<const uint32_t*>(&g_u4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float s0 = rcp_fast(1.0f + exp2_fast(__uint_as_float(gp[i] << 16) * NEG_LOG2E));
        const float s1 = rcp_fast(1.0f + exp2_fast(__uint_as_float(gp[i] & 0xffff0000u) * NEG_LOG2E));
        sig_b2[i] = __floats2bfloat162_rn(s0, s1);
    }
    pdl_wait();
    float o_f[8] = {}, m_max = -INFINITY, l_sum = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const int mi = (b * splits + s) * nh + h;
        const float ls = pl[mi];
        if (ls <= 0.0f) continue;
        float a, bw;
        merge_weights(m_max, l_sum, pm[mi], ls, a, bw);
        const float4* src = po + mi * 64 + lane * 2;
        const float4 p0 = src[0], p1 = src[1];
        o_f[0] = fmaf(bw, p0.x, o_f[0] * a); o_f[1] = fmaf(bw, p0.y, o_f[1] * a);
        o_f[2] = fmaf(bw, p0.z, o_f[2] * a); o_f[3] = fmaf(bw, p0.w, o_f[3] * a);
        o_f[4] = fmaf(bw, p1.x, o_f[4] * a); o_f[5] = fmaf(bw, p1.y, o_f[5] * a);
        o_f[6] = fmaf(bw, p1.z, o_f[6] * a); o_f[7] = fmaf(bw, p1.w, o_f[7] * a);
    }
    const float inv_l = rcp_fast(l_sum);
    uint4 o_u4; B2* op = reinterpret_cast<B2*>(&o_u4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) op[i] = __hmul2_rn(__floats2bfloat162_rn(o_f[2 * i] * inv_l, o_f[2 * i + 1] * inv_l), sig_b2[i]);
    out[hi * 32 + col_u4] = o_u4;
}
// 背景：一层有4个查询头。前因：分片需要第二次归约。过程：按主机模式选择实例。后果：位置仍由每次图重放读取。
template<bool VarPos>
int launch(const uint4* q, const Wide* kn, const Wide* vn, const uint4* proj, Wide* kc, Wide* vc,
           const int64_t* pos, uint4* out, float4* po, float* pm, float* pl,
           int batch, int nh, int cap, int splits, cudaStream_t stream) {
    const auto addr = uintptr_t(q) | uintptr_t(kn) | uintptr_t(vn) | uintptr_t(proj) | uintptr_t(kc) | uintptr_t(vc) | uintptr_t(out);
    if (!q || !kn || !vn || !proj || !kc || !vc || !pos || !out || batch < 1 || batch > 4096
        || nh < 1 || nh > 64 || cap < 1 || cap > 65536 || splits < 1 || splits > MAX_SPLITS
        || (addr % 32) || (uintptr_t(pos) % 8)) return cudaErrorInvalidValue;
    const dim3 grid(batch, splits, (nh + 3) / 4);
    if (splits == 1) {
        decode_attn_kernel<4, 1, 1, false, VarPos><<<grid, 512, 0, stream>>>(
            q, kn, vn, proj, kc, vc, pos, out, nullptr, nullptr, nullptr, nh, cap, 1);
        return cudaGetLastError();
    }
    if (!po || !pm || !pl || (uintptr_t(po) % 16) || ((uintptr_t(pm) | uintptr_t(pl)) % 4))
        return cudaErrorInvalidValue;
    if (splits == 2) decode_attn_kernel<4, 1, 2, true, VarPos><<<grid, 512, 0, stream>>>(
            q, kn, vn, proj, kc, vc, pos, out, po, pm, pl, nh, cap, 2);
    else if (splits == 4) decode_attn_kernel<2, 2, 4, true, VarPos><<<grid, 256, 0, stream>>>(
            q, kn, vn, proj, kc, vc, pos, out, po, pm, pl, nh, cap, 4);
    else decode_attn_kernel<1, 2, 0, true, VarPos><<<grid, 128, 0, stream>>>(
            q, kn, vn, proj, kc, vc, pos, out, po, pm, pl, nh, cap, splits);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(batch * nh); cfg.blockDim = dim3(32); cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, decode_combine_kernel<VarPos>, po, pm, pl, proj, pos, out, nh, cap, splits);
}

extern "C" int decode_attn_launch(
    const void* q, const void* kn, const void* vn, const void* proj, void* kc, void* vc,
    const void* pos, void* out, void* po, void* pm, void* pl, int batch, int nh, int cap, int splits, cudaStream_t stream) {
    return launch<false>((const uint4*)q, (const Wide*)kn, (const Wide*)vn, (const uint4*)proj, (Wide*)kc, (Wide*)vc,
        (const int64_t*)pos, (uint4*)out, (float4*)po, (float*)pm, (float*)pl, batch, nh, cap, splits, stream);
}
extern "C" int decode_attn_launch_varpos(
    const void* q, const void* kn, const void* vn, const void* proj, void* kc, void* vc,
    const void* pos, void* out, void* po, void* pm, void* pl, int batch, int nh, int cap, int splits, cudaStream_t stream) {
    return launch<true>((const uint4*)q, (const Wide*)kn, (const Wide*)vn, (const uint4*)proj, (Wide*)kc, (Wide*)vc,
        (const int64_t*)pos, (uint4*)out, (float4*)po, (float*)pm, (float*)pl, batch, nh, cap, splits, stream);
}
} // namespace decode_attn
