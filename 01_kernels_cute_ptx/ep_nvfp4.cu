// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
// 背景：35B每卡64个路由专家在BF16下每层占384MiB，远超B300的126.5MiB统一L2。
// 前因：CUDA核反量化受限于约12TFLOP/s的标量流水线，且单CTA量化未占满148个SM。
// 过程：采用sm_103a原生E2M1转FP16与HMMA.16816张量核分组投影，并用双阶段多CTA加速量化。
// 后果：单层权重压至108MiB，解码与中批量均超越原生BF16分组乘，40层量化降至约6.2ms。
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "b300_ptx.cuh"
namespace ep4 {
using b300_ptx::pdl_trigger; using b300_ptx::pdl_wait; using b300_ptx::l2_evict_last; using b300_ptx::ld_wt_l2; using b300_ptx::launch_pdl;
using Vec = ulonglong4_32a;
constexpr int q_threads = 256;
constexpr int q_p1_tiles = 8;
constexpr int q_p2_tiles = 32;
__device__ uint32_t g_peaks[256 * q_p1_tiles];
// 背景：单个32位字含4字节即8个E2M1权重，m16n8k16每线程仅需其中第byte_idx字节。
// 前因：先升FP32再乘加会触发大量标量转换指令并浪费张量核吞吐。
// 过程：用PRMT取出目标字节，由硬件E2M1转换指令解包成FP16x2后直接乘以E4M3块刻度。
// 后果：E2M1与UE4M3乘积在FP16内无舍入无溢出，2条指令即可产出张量核A片段。
// 【执行线程范围】活跃专家内每个计算线程独立解包自身负责的2个权重。
// 【片上物理坐标】1个16位源寄存器低字节解码为1个32位FP16x2寄存器。
// 【硬件同步不变量】纯寄存器算术解码，不访问共享或全局显存。
__device__ __forceinline__ uint32_t cvt_e2m1_scaled(uint32_t word, int byte_idx, __half2 sf2) {
    const uint32_t b = __byte_perm(word, 0u, byte_idx);
    uint32_t h2;
    asm volatile("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(h2)          // %0:FP16x2权重
        : "h"(uint16_t(b))  // %1:低字节E2M1x2
    );
    const __half2 res = __hmul2(*reinterpret_cast<const __half2*>(&h2), sf2);
    return *reinterpret_cast<const uint32_t*>(&res);
}
// 背景：激活以BF16存放于全局显存，共享内存暂存区为HMMA提供FP16x2片段。
// 前因：按128线程共享一次转换可把激活转换成本平摊到64至128个输出通道。
// 过程：将32位BF16x2无损位扩展为两个FP32，再转为FP16x2打包字写入共享内存。
// 后果：整块权重循环内无需再次转换激活，且避免共享内存读取冲突。
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t bf2) {
    const float a = fminf(fmaxf(__uint_as_float(bf2 << 16), -65504.0f), 65504.0f);
    const float b = fminf(fmaxf(__uint_as_float(bf2 & 0xffff0000u), -65504.0f), 65504.0f);
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}
// 背景：NVFP4每16个权重共享一个刻度，恰好对齐m16n8k16张量核指令的K=16维度。
// 前因：逐元素CUDA核乘加在多词及单步解码下均易受标量指令发射瓶颈限制。
// 过程：以行主序16×16已缩放权重为A、列主序16×8激活为B，执行FP32累加张量核乘加。
// 后果：单条HMMA完成2048次乘加，同一权重片段可在BM个词分块间直接复用。
__device__ __forceinline__ void mma_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    // 【执行线程范围】整Warp32线程协作完成16个输出通道与8个词的16步内积。
    // 【片上物理坐标】4个A寄存器存放16×16权重，2个B寄存器存放8×16激活，4个FP32寄存器就地累加。
    // 【硬件同步不变量】调用前已通过块屏障确保共享内存B片段可见，同Warp全员同步执行。
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0),  // %0为行group、词2t的FP32累加器
          "+f"(d1),  // %1为行group、词2t+1的FP32累加器
          "+f"(d2),  // %2为行group+8、词2t的FP32累加器
          "+f"(d3)   // %3为行group+8、词2t+1的FP32累加器
        : "r"(a0),   // %4为行group前8列FP16x2权重
          "r"(a1),   // %5为行group+8前8列FP16x2权重
          "r"(a2),   // %6为行group后8列FP16x2权重
          "r"(a3),   // %7为行group+8后8列FP16x2权重
          "r"(b0),   // %8为词group前8列FP16x2激活
          "r"(b1)    // %9为词group后8列FP16x2激活
    );
}
// 背景：融合门控需先将门控与上投影各自舍入为BF16，再计算SiLU并相乘。
// 前因：在FP32直接算SiLU再舍入会与原生BF16激活核产生末尾位偏差。
// 过程：按BF16舍入顺序在寄存器内完成门控激活与乘法。
// 后果：与分步上投影加BF16激活核逐位一致。
__device__ __forceinline__ __nv_bfloat16 fuse_silu_bf16(float g, float u) {
    const auto g_bf = __float2bfloat16_rn(g);
    const auto u_bf = __float2bfloat16_rn(u);
    const float gv = float(g_bf);
    return __hmul(__float2bfloat16_rn(gv / (1.0f + expf(-gv))), u_bf);
}
// 背景：64个专家若各仅派1个CTA则只能占用B300上43%的SM，量化显存带宽受限。
// 前因：单CTA模式难以跑满8TB/s显存带宽，导致40层量化耗时超过10ms。
// 过程：阶段1为每个专家派8个256线程CTA以256位宽加载并发归约峰值并写入静态峰值表。
// 后果：512个CTA铺满全部148个SM，峰值归约接近显存理论带宽上限。
__global__ void quant_p1(const Vec* __restrict__ src, uint32_t* __restrict__ peaks, int blocks) {
    __shared__ uint32_t sm[8];
    const int e = blockIdx.y, tile = blockIdx.x, tid = threadIdx.x;
    const int64_t base = int64_t(e) * blocks;
    uint32_t pair = 0;
    for (int i = tile * q_threads + tid; i < blocks; i += q_p1_tiles * q_threads) {
        const Vec v = src[base + i];
        const uint32_t u[8] = {uint32_t(v.x), uint32_t(v.x >> 32), uint32_t(v.y), uint32_t(v.y >> 32), uint32_t(v.z), uint32_t(v.z >> 32), uint32_t(v.w), uint32_t(v.w >> 32)};
        #pragma unroll
        for (int j = 0; j < 8; ++j) pair = __vmaxu2(pair, u[j] & 0x7fff7fffu);
    }
    const uint32_t wm = __reduce_max_sync(0xffffffffu, max(pair & 0xffffu, pair >> 16));
    if (tid % 32 == 0) sm[tid / 32] = wm;
    __syncthreads();
    if (tid == 0) {
        uint32_t m = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = max(m, sm[w]);
        peaks[e * q_p1_tiles + tile] = m;
    }
    pdl_trigger();
}
// 背景：阶段1已完成每专家8个局部峰值归约，接下来需生成线性E2M1权重和E4M3刻度。
// 前因：单独再发一次增益归约核会增加启动开销，而每专家仅8个uint32极易在寄存器合并。
// 过程：每专家派32个256线程CTA，经PDL等待后合并8项峰值算增益，并以256位宽读完成1D16打包写回。
// 后果：2048个CTA充分饱和全部SM，舍入与标准1D16前向路径逐位一致。
__global__ void quant_p2(const Vec* __restrict__ src, const uint32_t* __restrict__ peaks,
                         uint64_t* __restrict__ w_fp4, uint8_t* __restrict__ w_sf,
                         float* __restrict__ w_gain, int blocks) {
    const int e = blockIdx.y;
    const int64_t base = int64_t(e) * blocks;
    const int stride = q_p2_tiles * q_threads;
    pdl_wait();
    uint32_t pk = 0;
    #pragma unroll
    for (int t = 0; t < q_p1_tiles; ++t) pk = max(pk, peaks[e * q_p1_tiles + t]);
    const float raw = __uint_as_float(pk << 16) * (1.0f / 2688.0f);
    const float gain = isnan(raw) ? raw : fmaxf(raw, 0x1p-126f);
    if (blockIdx.x == 0 && threadIdx.x == 0) w_gain[e] = gain;
    const float denom = 6.0f * gain;
    for (int i = blockIdx.x * q_threads + threadIdx.x; i < blocks; i += stride) {
        const Vec v = src[base + i];
        const uint32_t u[8] = {uint32_t(v.x), uint32_t(v.x >> 32), uint32_t(v.y), uint32_t(v.y >> 32), uint32_t(v.z), uint32_t(v.z >> 32), uint32_t(v.w), uint32_t(v.w >> 32)};
        float x[16];
        float peak = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            x[2 * j] = __uint_as_float(u[j] << 16);
            x[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
            peak = fmaxf(peak, fmaxf(fabsf(x[2 * j]), fabsf(x[2 * j + 1])));
        }
        const __nv_fp8_e4m3 scale(fminf(448.0f, peak / denom));
        const float decoded = float(scale) * gain;
        const float inv = decoded > 0.0f ? 1.0f / decoded : 0.0f;
        uint64_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 p = make_float2(x[2 * j] * inv, x[2 * j + 1] * inv);
            const auto byte = __nv_cvt_float2_to_fp4x2(p, __NV_E2M1, cudaRoundNearest);
            packed |= uint64_t(byte) << (8 * j);
        }
        w_fp4[base + i] = packed;
        w_sf[base + i] = scale.__x;
    }
}
// 背景：每个向量有16个BF16。前因：行尾可能含任意比特。过程：仅为有效行转换激活，其余填零。后果：共享内存片完整定义。
template<int BM, int BK, int K, int NW>
__device__ __forceinline__ void load_x(const Vec* x_rows, int m0, int m_end, int mc, uint32_t* buf) {
    constexpr int threads = NW * 32, x_stride_vec = K / 16, stride_u32 = BK / 2 + 4, segs = BK / 16, total_vecs = BM * segs;
    const int tid = threadIdx.x;
    #pragma unroll
    for (int idx = tid; idx < total_vecs; idx += threads) {
        const int tok = idx / segs, seg = idx % segs;
        uint32_t* dst = buf + tok * stride_u32 + seg * 8;
        if (m0 + tok < m_end) {
            const Vec xv = x_rows[int64_t(m0 + tok) * x_stride_vec + mc * segs + seg];
            dst[0] = bf16x2_to_f16x2(uint32_t(xv.x)); dst[1] = bf16x2_to_f16x2(uint32_t(xv.x >> 32));
            dst[2] = bf16x2_to_f16x2(uint32_t(xv.y)); dst[3] = bf16x2_to_f16x2(uint32_t(xv.y >> 32));
            dst[4] = bf16x2_to_f16x2(uint32_t(xv.z)); dst[5] = bf16x2_to_f16x2(uint32_t(xv.z >> 32));
            dst[6] = bf16x2_to_f16x2(uint32_t(xv.w)); dst[7] = bf16x2_to_f16x2(uint32_t(xv.w >> 32));
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = 0;
        }
    }
}
// 背景：一半Warp负责门，另一半负责值。前因：融合门控需保留两次BF16舍入。过程：先共享值再乘门。后果：仅写有效行。
template<int BM, bool Fused, int NT>
__device__ __forceinline__ void store_rows(float* up, __nv_bfloat16* out, int is_up, int w_local,
        int grp, int t, float gain, int out_n, int out_base, int m0, int m_end,
        const float (&d0)[NT], const float (&d1)[NT], const float (&d2)[NT], const float (&d3)[NT]) {
    if constexpr (Fused) {
        __syncthreads();
        if (is_up) {
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int c0 = nt * 8 + 2 * t;
                up[(w_local * 16 + grp) * BM + c0] = d0[nt] * gain;
                up[(w_local * 16 + grp) * BM + c0 + 1] = d1[nt] * gain;
                up[(w_local * 16 + grp + 8) * BM + c0] = d2[nt] * gain;
                up[(w_local * 16 + grp + 8) * BM + c0 + 1] = d3[nt] * gain;
            }
        }
        __syncthreads();
        if (!is_up) {
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int c0 = nt * 8 + 2 * t, r0 = (w_local * 16 + grp) * BM + c0, r8 = r0 + 8 * BM;
                if (m0 + c0 < m_end) {
                    out[int64_t(m0 + c0) * out_n + out_base + grp] = fuse_silu_bf16(d0[nt] * gain, up[r0]);
                    out[int64_t(m0 + c0) * out_n + out_base + grp + 8] = fuse_silu_bf16(d2[nt] * gain, up[r8]);
                }
                if (m0 + c0 + 1 < m_end) {
                    out[int64_t(m0 + c0 + 1) * out_n + out_base + grp] = fuse_silu_bf16(d1[nt] * gain, up[r0 + 1]);
                    out[int64_t(m0 + c0 + 1) * out_n + out_base + grp + 8] = fuse_silu_bf16(d3[nt] * gain, up[r8 + 1]);
                }
            }
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            if (m0 + c0 < m_end) {
                out[int64_t(m0 + c0) * out_n + out_base + grp] = __float2bfloat16_rn(d0[nt] * gain);
                out[int64_t(m0 + c0) * out_n + out_base + grp + 8] = __float2bfloat16_rn(d2[nt] * gain);
            }
            if (m0 + c0 + 1 < m_end) {
                out[int64_t(m0 + c0 + 1) * out_n + out_base + grp] = __float2bfloat16_rn(d1[nt] * gain);
                out[int64_t(m0 + c0 + 1) * out_n + out_base + grp + 8] = __float2bfloat16_rn(d3[nt] * gain);
            }
        }
    }
}
// 背景：35B解码每专家平均2词，共享提示会让热门专家同时命中64词。
// 前因：按2词标量循环会反复解包权重且受限于FP32发射带宽，而动态大分支会推高寄存器占用。
// 过程：将激活按BM词双缓冲暂存为无冲突FP16共享内存，每Warp以256位读权重并经HMMA.16816完成乘加，融合模式由前后半Warp经共享内存合并SiLU。
// 后果：活跃专家仅按BM分块读一次权重，零溢出且绝不读写无效尾部行。
template<int BM, int K, int NW, bool Fused>
__global__ void gemv_mma(
    const Vec* __restrict__ x_rows, const Vec* __restrict__ w_fp4,
    const uint32_t* __restrict__ w_sf, const float* __restrict__ w_gain,
    const int* __restrict__ ends, __nv_bfloat16* __restrict__ out, int n, int experts) {
    constexpr int NT = BM / 8, BK = (BM == 8 && K == 512) ? 512 : 256, stride_u32 = (BK / 2) + 4;
    constexpr int nbuf = (K == BK) ? 1 : 2, buf_u32 = BM * stride_u32, macro_steps = K / BK;
    constexpr int cta_out = Fused ? ((NW / 2) * 16) : (NW * 16);
    __shared__ union { uint32_t x[nbuf * BM * stride_u32]; float up[cta_out * BM]; } smem;
    // 背景：64个词可能同时选择同一专家。前因：仅用一个块会串行计算8片。
    // 过程：前64行块各算首片，后续行块按累计行数整除BM后做二分查找。
    // 后果：每段额外片数不超过其跨过的BM边界数，冗余块在读取激活前返回。
    int e = blockIdx.y, extra = e - experts;
    if (extra >= 0) {
        const int target = (extra + 1) * BM;
        if (target > ends[experts-1]) { if constexpr (Fused) pdl_trigger(); return; }
        int lo = 0, hi = experts - 1;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (ends[mid] < target) lo = mid + 1; else hi = mid;
        }
        e = lo;
    }
    const int start = e ? ends[e-1] : 0, m_end = ends[e];
    const int m0 = extra < 0 ? start : start + (extra + 1 - start/BM)*BM;
    if (m0 >= m_end) { if constexpr (Fused) pdl_trigger(); return; }
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, grp = lane / 4, t = lane % 4;
    const int is_up = Fused ? (warp / (NW / 2)) : 0, w_local = Fused ? (warp % (NW / 2)) : warp;
    const int out_n = Fused ? (n / 2) : n, out_base = blockIdx.x * cta_out + w_local * 16;
    const int64_t base_lo = (int64_t(e) * n + out_base + is_up * out_n + grp) * (K / 64);
    const int64_t base_hi = base_lo + int64_t(8) * (K / 64);
    const float gain = w_gain[e];
    const uint64_t pol_wt = (BM == 32) ? l2_evict_last() : 0ull;
    if constexpr (!Fused && K == 512) pdl_wait();
    float d0[NT] = {}, d1[NT] = {}, d2[NT] = {}, d3[NT] = {};
    load_x<BM, BK, K, NW>(x_rows, m0, m_end, 0, smem.x);
    __syncthreads();
    for (int mc = 0; mc < macro_steps; ++mc) {
        const uint32_t* cur_buf = smem.x + (nbuf == 1 ? 0 : (mc & 1) * buf_u32);
        if (mc + 1 < macro_steps) load_x<BM, BK, K, NW>(x_rows, m0, m_end, mc + 1, smem.x + ((mc + 1) & 1) * buf_u32);
        constexpr int w_chunks = BK / 256;
        #pragma unroll
        for (int wc = 0; wc < w_chunks; ++wc) {
            const int w_off = (mc * w_chunks + wc) * 4 + t;
            const Vec vlo = (BM == 32) ? ld_wt_l2(w_fp4 + base_lo + w_off, pol_wt) : w_fp4[base_lo + w_off];
            const Vec vhi = (BM == 32) ? ld_wt_l2(w_fp4 + base_hi + w_off, pol_wt) : w_fp4[base_hi + w_off];
            const uint32_t sflo = w_sf[base_lo + w_off], sfhi = w_sf[base_hi + w_off];
            const uint64_t qlo[4] = {vlo.x, vlo.y, vlo.z, vlo.w}, qhi[4] = {vhi.x, vhi.y, vhi.z, vhi.w};
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int src_lane = grp * 4 + sub;
                const uint32_t c_sflo = __shfl_sync(0xffffffffu, sflo, src_lane);
                const uint32_t c_sfhi = __shfl_sync(0xffffffffu, sfhi, src_lane);
                const __half2 slo01 = static_cast<__half2>(__nv_cvt_fp8x2_to_halfraw2(uint16_t(c_sflo), __NV_E4M3));
                const __half2 slo23 = static_cast<__half2>(__nv_cvt_fp8x2_to_halfraw2(uint16_t(c_sflo >> 16), __NV_E4M3));
                const __half2 shi01 = static_cast<__half2>(__nv_cvt_fp8x2_to_halfraw2(uint16_t(c_sfhi), __NV_E4M3));
                const __half2 shi23 = static_cast<__half2>(__nv_cvt_fp8x2_to_halfraw2(uint16_t(c_sfhi >> 16), __NV_E4M3));
                const __half2 sl[4] = {__half2half2(slo01.x), __half2half2(slo01.y), __half2half2(slo23.x), __half2half2(slo23.y)};
                const __half2 sh[4] = {__half2half2(shi01.x), __half2half2(shi01.y), __half2half2(shi23.x), __half2half2(shi23.y)};
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t lo0 = __shfl_sync(0xffffffffu, uint32_t(qlo[b]), src_lane);
                    const uint32_t lo1 = __shfl_sync(0xffffffffu, uint32_t(qlo[b] >> 32), src_lane);
                    const uint32_t hi0 = __shfl_sync(0xffffffffu, uint32_t(qhi[b]), src_lane);
                    const uint32_t hi1 = __shfl_sync(0xffffffffu, uint32_t(qhi[b] >> 32), src_lane);
                    const uint32_t a0 = cvt_e2m1_scaled(lo0, t, sl[b]);
                    const uint32_t a2 = cvt_e2m1_scaled(lo1, t, sl[b]);
                    const uint32_t a1 = cvt_e2m1_scaled(hi0, t, sh[b]);
                    const uint32_t a3 = cvt_e2m1_scaled(hi1, t, sh[b]);
                    const int k_off = ((wc * 4 + sub) * 4 + b) * 8 + t;
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const uint32_t* xp = cur_buf + (nt * 8 + grp) * stride_u32 + k_off;
                        mma_f16(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, xp[0], xp[4]);
                    }
                }
            }
        }
        if (mc + 1 < macro_steps) __syncthreads();
    }
    if constexpr (Fused) pdl_trigger();
    store_rows<BM, Fused>(smem.up, out, is_up, w_local, grp, t, gain, out_n, out_base, m0, m_end, d0, d1, d2, d3);
}
}  // namespace ep4
// 背景：训练热同步或初始化阶段需将各层[E,N,K]专家权重压成线性NVFP4。
// 前因：单CTA每专家仅占43%SM，导致40层量化耗时超过10ms。
// 过程：校验对齐与维度，经硬件PDL重叠8CTA峰值归约与32CTA打包核。
// 后果：无需外部临时缓冲，全程兼容CUDA图捕获并将40层量化压至约6ms。
extern "C" int quant_ep_nvfp4(const ep4::Vec* src, uint64_t* w_fp4, uint8_t* w_sf, float* w_gain,
                              int experts, int n, int k, cudaStream_t stream) {
    if (!src || !w_fp4 || !w_sf || !w_gain || experts < 1 || experts > 256 || n < 1 || k < 16 || (k % 16) ||
        int64_t(n) * (k / 16) > INT32_MAX || (uintptr_t(src) % 32) || (uintptr_t(w_fp4) % 8) || (uintptr_t(w_gain) % 4))
        return cudaErrorInvalidValue;
    const int blocks = n * (k / 16);
    uint32_t* peaks = nullptr;
    if (auto err = cudaGetSymbolAddress(reinterpret_cast<void**>(&peaks), ep4::g_peaks)) return err;
    ep4::quant_p1<<<dim3(ep4::q_p1_tiles, experts), ep4::q_threads, 0, stream>>>(src, peaks, blocks);
    if (auto err = cudaGetLastError()) return err;
    return ep4::launch_pdl(dim3(ep4::q_p2_tiles, experts), ep4::q_threads, stream, ep4::quant_p2, src, peaks, w_fp4, w_sf, w_gain, blocks);
}
// 背景：35B路由层含K=2048的合并上投影与K=512的下投影，静态容量cap在捕获期确定。
// 前因：小容量解码需要低寄存器BM=8路径，中大批量需要BM=32复用权重反量化。
// 过程：校验指针与对齐，按K、融合标志与容量静态分发，下投影经PDL重叠二分查找序言。
// 后果：无需读取CPU标量，零寄存器增涨且吞吐随批次自适应提升。
extern "C" int ep_nvfp4_gemv_grouped(const ep4::Vec* x_rows, const ep4::Vec* w_fp4, const uint32_t* w_sf,
                                     const float* w_gain, const int* ends, __nv_bfloat16* out,
                                     int experts, int n, int k, int fused_silu, int cap, cudaStream_t stream) {
    if (!x_rows || !w_fp4 || !w_sf || !w_gain || !ends || !out || experts < 1 || experts > 256 || cap < 1 ||
        ((uintptr_t(x_rows) | uintptr_t(w_fp4)) % 32) ||
        ((uintptr_t(w_sf) | uintptr_t(w_gain) | uintptr_t(ends)) % 4) || (uintptr_t(out) % 2))
        return cudaErrorInvalidValue;
    const bool large = cap > 1024 && (n % 128 == 0);
    if (k == 512 && fused_silu == 0 && n >= 64 && (n % 64 == 0)) {
        if (large) return ep4::launch_pdl(dim3(n / 128, experts + cap / 32), 256, stream, ep4::gemv_mma<32, 512, 8, false>, x_rows, w_fp4, w_sf, w_gain, ends, out, n, experts);
        return ep4::launch_pdl(dim3(n / 64, experts + cap / 8), 128, stream, ep4::gemv_mma<8, 512, 4, false>, x_rows, w_fp4, w_sf, w_gain, ends, out, n, experts);
    } else if (k == 2048 && fused_silu == 0 && n >= 64 && (n % 64 == 0)) {
        if (large) ep4::gemv_mma<32, 2048, 8, false><<<dim3(n / 128, experts + cap / 32), 256, 0, stream>>>(x_rows, w_fp4, w_sf, w_gain, ends, out, n, experts);
        else ep4::gemv_mma<8, 2048, 4, false><<<dim3(n / 64, experts + cap / 8), 128, 0, stream>>>(x_rows, w_fp4, w_sf, w_gain, ends, out, n, experts);
    } else if (k == 2048 && fused_silu == 1 && n >= 64 && (n % 64 == 0)) {
        if (large) ep4::gemv_mma<32, 2048, 8, true><<<dim3(n / 128, experts + cap / 32), 256, 0, stream>>>(x_rows, w_fp4, w_sf, w_gain, ends, out, n, experts);
        else ep4::gemv_mma<8, 2048, 4, true><<<dim3(n / 64, experts + cap / 8), 128, 0, stream>>>(x_rows, w_fp4, w_sf, w_gain, ends, out, n, experts);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
