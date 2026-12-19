// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/6步】
// 背景：前向与反向分别沿特征轴和词轴每32个BF16共享一个UE8M0刻度。
// 前因：微小梯度需要按实际峰值缩放，两轴量化的块边界不同。
// 过程：先独立确定块指数，再用相同字节序打包E4M3与四个连续刻度。
// 后果：两种布局可直接交给分组矩阵乘，随机舍入由输出坐标和种子复现。
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

// 公共接口。BF16矩阵起点按32字节对齐，特征宽度为128的倍数，刻度至少按4字节对齐。
// kb有E+1项，其余专家数组各E项。max_blocks必须覆盖kb[E]，不足时不能使用该计划。
// 独立量化的P为已补齐的行数。行数据至少16字节对齐，独立与派发面板数据按32字节对齐。
extern "C" {
int build_mxfp8_plan(const int* ends, int* counts, int* kb, int* pad_starts, int* row_to_pad, int* table,
                     int* desc_order, int E, int max_blocks, cudaStream_t stream);
int build_mxfp8_plan_v2(const int* ends, int* counts, int* kb, int* pad_starts, int* table, int* desc_order, int E,
                        int max_blocks, cudaStream_t stream);
int pad_inverse(const int* inverse, const int* row_to_pad, int* pad_inverse_out, int T, cudaStream_t stream);
// order仅含本卡有效前缀，输出为8T个槽位，未命中保留负一。
int pad_inverse_direct(const int* order, const int* ends, const int* kb, const int* table, int* pad_inverse_out,
                       int T, int E, int max_blocks, cudaStream_t stream);
int fused_dispatch_mxfp8_row(const void* x_bf16, const int* order, const int* ends, const int* kb, void* x_row_q,
                             void* x_row_sf, int H, int E, int max_blocks, cudaStream_t stream);
int fused_dispatch_mxfp8_row_v2(const void* x_bf16, const int* order, const int* ends, const int* kb,
                                const int* table, void* x_row_q, void* x_row_sf, int H, int E, int max_blocks,
                                cudaStream_t stream);
int fused_dispatch_mxfp8_panel(const void* x_bf16, const int* order, const int* ends, const int* kb,
                               const int* table, void* x_panel_q, void* x_panel_sf, int H, int E, int max_blocks,
                               cudaStream_t stream);
int fused_dispatch_mxfp8_dual(const void* x_bf16, const int* order, const int* ends, const int* kb,
                              const int* table, void* x_row_q, void* x_row_sf, void* x_panel_q, void* x_panel_sf,
                              int H, int E, int max_blocks, cudaStream_t stream);
int quantize_weight_mxfp8_dual(const void* w_bf16, void* w_row_q, void* w_row_sf, void* w_t_q, void* w_t_sf, int E,
                               int N, int K, cudaStream_t stream);
int fused_combine_bwd_mxfp8(const void* dy_tok_bf16, const void* out_pad_bf16, const int* order, const int* ends,
                            const int* kb, const int* table, const void* prob_bf16, void* dp_bf16, void* dy_row_q,
                            void* dy_row_sf, void* dy_panel_q, void* dy_panel_sf, int T, int H, int E,
                            int max_blocks, int use_sr, uint32_t sr_seed, cudaStream_t stream);
// 可选工作区为连续FP32[4,T*8]，H超过2048时内部使用分段累加。
int fused_combine_bwd_mxfp8_v2(const void* dy_tok_bf16, const void* out_pad_bf16, const int* order, const int* ends,
                               const int* kb, const int* table, const void* prob_bf16, void* dp_bf16,
                               float* dp_partial_f32, void* dy_row_q, void* dy_row_sf, void* dy_panel_q,
                               void* dy_panel_sf, int T, int H, int E, int max_blocks, int use_sr, uint32_t sr_seed,
                               cudaStream_t stream);
int fused_dswiglu_mxfp8(const void* both_pad_bf16, const void* ds_pad_bf16, const int* ends, const int* kb,
                        const int* table, void* dz_row_q, void* dz_row_sf, void* dz_panel_q, void* dz_panel_sf,
                        void* s_panel_q, void* s_panel_sf, int I, int E, int max_blocks, int use_sr,
                        uint32_t sr_seed, cudaStream_t stream);
// fast_rcp非零启用近似倒数，旧入口默认启用，严格倒数与快速倒数均使用__expf。
int fused_dswiglu_mxfp8_v2(const void* both_pad_bf16, const void* ds_pad_bf16, const int* ends, const int* kb,
                           const int* table, void* dz_row_q, void* dz_row_sf, void* dz_panel_q, void* dz_panel_sf,
                           void* s_panel_q, void* s_panel_sf, int I, int E, int max_blocks, int use_sr,
                           uint32_t sr_seed, int fast_rcp, cudaStream_t stream);
int quantize_bf16_to_mxfp8_row(const void* x_bf16, void* q, void* sf, int P, int F, int use_sr, uint32_t sr_seed,
                               cudaStream_t stream);
int quantize_bf16_to_mxfp8_panel(const void* x_bf16, void* q, void* sf, int P, int F, int use_sr, uint32_t sr_seed,
                                 cudaStream_t stream);

// V3的top_k控制每词槽数，与线程组和向量宽度无关。
int pad_inverse_v3(const int* inverse, const int* row_to_pad, int* padded, int T, int top_k, cudaStream_t stream);
int pad_inverse_direct_v3(const int* order, const int* ends, const int* kb, const int* table, int* padded,
                          int T, int E, int cap, int top_k, cudaStream_t stream);
int fused_dispatch_mxfp8_row_v3(const void* x, const int* order, const int* ends, const int* kb, const int* table,
                                void* q, void* sf, int H, int E, int cap, int top_k, cudaStream_t stream);
int fused_dispatch_mxfp8_panel_v3(const void* x, const int* order, const int* ends, const int* kb, const int* table,
                                  void* q, void* sf, int H, int E, int cap, int top_k, cudaStream_t stream);
int fused_dispatch_mxfp8_dual_v3(const void* x, const int* order, const int* ends, const int* kb, const int* table,
                                 void* rq, void* rs, void* pq, void* ps, int H, int E, int cap, int top_k,
                                 cudaStream_t stream);
int fused_combine_bwd_mxfp8_v3(const void* dy, const void* out, const int* order, const int* ends, const int* kb,
                               const int* table, const void* prob, void* dp, float* partial, void* rq, void* rs,
                               void* pq, void* ps, int T, int H, int E, int cap, int top_k, int use_sr,
                               uint32_t seed, cudaStream_t stream);
}

#ifdef __CUDACC__
namespace mx {
using BF = __nv_bfloat16;
using Vec = ulonglong4_32a;
union Values {
    Vec bits;
    BF x[16];
    __nv_bfloat162 pair[8];
    uint32_t word[8];
    __device__ Values() {}
    // 位移或掩码一次展开一个BF16，不经半精度浮点中转。
    __device__ float at(int j) const {
        return __uint_as_float(j & 1 ? word[j / 2] & 0xffff0000u : word[j / 2] << 16);
    }
};
struct Output {
    uint8_t *q, *sf;
    Output(void* data, void* scales) : q((uint8_t*)data), sf((uint8_t*)scales) {}
    bool valid() const { return q && sf && !(uintptr_t(q) % 16 || uintptr_t(sf) % 4); }
};
inline bool aligned(const void* p) {
    return p && uintptr_t(p) % 32 == 0;
}
inline bool width(int F) {
    return F > 0 && !(F & 127);
}
constexpr unsigned mask = 0xffffffffu;

__device__ __forceinline__ size_t sf_row_offset(int r, int k_sf, int k_sf_cols) {
    return ((size_t(r >> 7) * (k_sf_cols >> 2) + (k_sf >> 2)) << 9) + ((r & 31) << 4) + (((r & 127) >> 5) << 2) +
           (k_sf & 3);
}
__device__ __forceinline__ size_t panel_data_offset(int b, int f, int t, int F) {
    return (size_t(b) * F + f) * 128 + t;
}
__device__ __forceinline__ size_t panel_sf_offset(int b, int f, int t_sf, int F) {
    return ((size_t(b) * (F >> 7) + (f >> 7)) << 9) + ((f & 31) << 4) + (((f & 127) >> 5) << 2) + (t_sf & 3);
}

// nvcc的sm_103a同时生成通用compute_103，后者缺少两条架构专用转换指令。
__device__ __forceinline__ uint16_t ptx_cvt_ue8m0_rp(float x, float y = 0.f) {
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint16_t sf;
    // 【执行线程范围】线程内一次转换相邻两个特征的峰值与448的比值。
    // 【片上物理坐标】低字节为第一项的向上取整指数，行模式不使用高字节。
    // 【硬件同步不变量】调用前同块峰值已归约完成。
    asm volatile("cvt.rp.satfinite.ue8m0x2.f32 %0, %2, %1;"
                 : "=h"(sf) // %0为打包的UE8M0对
                 : "f"(x),  // %1为低位FP32刻度
                   "f"(y)   // %2为高位FP32刻度
    );
    return sf;
#else
    return __nv_cvt_float2_to_e8m0x2(make_float2(x, y), __NV_SATFINITE, cudaRoundPosInf);
#endif
}

__device__ __forceinline__ uint16_t ptx_cvt_e4m3x2(float a, float b) {
    uint16_t pair;
    // 【执行线程范围】每线程转换相邻两项。
    // 【片上物理坐标】低地址元素在低8位。
    // 【硬件同步不变量】缩放已在寄存器内完成。
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
                 : "=h"(pair) // %0为打包后的E4M3对
                 : "f"(a),    // %1写低字节
                   "f"(b)     // %2写高字节
    );
    return pair;
}

// Philox2x32的两轮置换。四元组编号与方向共同区分计数器，避免相邻列共用随机字。
__device__ __forceinline__ uint32_t philox_u32(uint32_t seed, uint32_t key0, uint32_t key1) {
    // 先将相邻种子的差异扩散到高位，避免两轮后高字节相同。
    seed *= 0x9e3779b9u;
    constexpr uint32_t m = 0xd256d193u;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t hi = __umulhi(m, key0) ^ key1 ^ seed;
        key1 = m * key0;
        key0 = hi;
        seed += 0x9e3779b9u;
    }
    return key0;
}

// 通用PTX兼容路径。整数低16位表示当前E4M3间隔内的位置，次正规间隔为2的负九次方。
__device__ __forceinline__ unsigned stochastic_byte(float x, unsigned rnd) {
    const unsigned bits = __float_as_uint(x), mag = bits & 0x7fffffffu;
    const unsigned fixed = mag < 0x3c800000u ? unsigned(fabsf(x) * 33554432.f) : (mag - 0x3c000000u) >> 4;
    return ((bits >> 24) & 128) | min(126u, (fixed + (rnd & 65535u)) >> 16);
}

__device__ __forceinline__ uint32_t stochastic4(float a, float b, float c, float d, uint32_t bits) {
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint32_t word;
    // 【执行线程范围】每线程独立随机舍入四个FP32。
    // 【片上物理坐标】PTX首个输入放在最高字节。
    // 【硬件同步不变量】随机字与四个数均在本线程寄存器内。
    asm volatile("cvt.rs.satfinite.e4m3x4.f32 %0, {%4,%3,%2,%1}, %5;"
                 : "=r"(word) // %0为四个连续E4M3
                 : "f"(a),    // %1写第0..7位
                   "f"(b),    // %2写第8..15位
                   "f"(c),    // %3写第16..23位
                   "f"(d),    // %4写第24..31位
                   "r"(bits)  // %5为当前四元组的随机字
    );
    return word;
#else
    const uint32_t rev = __brev(bits);
    return stochastic_byte(a, bits) | (stochastic_byte(b, rev >> 16) << 8) |
           (stochastic_byte(c, bits >> 16) << 16) | (stochastic_byte(d, rev) << 24);
#endif
}

struct Plan {
    const int *ends, *kb, *table;
    int E;
    int top_k = 8;
    template<bool Eight> __device__ int token(int slot) const {
        if constexpr (Eight) return slot >> 3;
        return slot / top_k;
    }
    __device__ int start(int e) const { return e ? ends[e - 1] : 0; }
    __device__ int first(int b, int e) const { return start(e) + (b - kb[e]) * 128; }
    __device__ int search(int b) const {
        int lo = 0, hi = E;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (kb[mid + 1] <= b)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }
    bool valid(int cap) const {
        return ends && kb && E > 0 && E <= 65535 && cap > 0 && cap <= INT32_MAX / 128 && top_k > 0;
    }
};

using Pair = __nv_bfloat162;
union Packed {
    uint32_t u;
    Pair bf;
    __device__ Packed() {}
};

// 保留NaN的双路最大值使异常输入可检测，只有异常向量需要逐个清理。
template <bool Clean = false> __device__ __forceinline__ Pair peak_pair(Values& v) {
    uint32_t a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = v.word[i];
#pragma unroll
    for (int n = 4; n; n >>= 1) {
#pragma unroll
        for (int i = 0; i < n; ++i) {
            // 【执行线程范围】线程内归约八对BF16，保留任一输入的非数标志。
            // 【片上物理坐标】两路绝对值最大值并行计算，末级统一清除符号。
            // 【硬件同步不变量】各级只读本线程上一级的结果。
            asm volatile("max.NaN.xorsign.abs.bf16x2 %0, %1, %2;"
                         : "=r"(a[i])    // %0为两路峰值与异或符号
                         : "r"(a[i]),    // %1为前半组
                           "r"(a[i + n]) // %2为后半组
            );
        }
    }
    Packed test;
    test.u = a[0] & 0x7fff7fffu;
    if (!Clean && (test.u + 0x00800080u) & 0x80008000u) {
        test.bf = __float2bfloat162_rn(0.f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (!isfinite(float(v.x[2 * i]))) v.x[2 * i] = BF(0.f);
            if (!isfinite(float(v.x[2 * i + 1]))) v.x[2 * i + 1] = BF(0.f);
            test.bf = __hmax2(test.bf, __habs2(v.pair[i]));
        }
    }
    return test.bf;
}

struct Scale {
    unsigned sf;
    float inv;
    bool zero;
    __device__ explicit Scale(float peak) : Scale(peak, ptx_cvt_ue8m0_rp(peak * (1.f / 448.f))) {}
    __device__ Scale(float peak, uint8_t exponent) {
        zero = peak < 1e-30f;
        sf = zero ? 0x7fu : exponent;
        // BF16有限值除以448后的指数小于254，倒数在FP32正规数范围内。
        inv = __uint_as_float((254u - sf) << 23);
    }
};

template <bool SR, bool Panel>
__device__ __forceinline__ unsigned encode4(float a, float b, float c, float d, size_t offset, uint32_t seed,
                                            Scale s) {
    uint32_t word;
    if constexpr (SR) {
        const size_t group = offset >> 2;
        const unsigned rnd = philox_u32(seed, uint32_t(group), (group >> 32) ^ (Panel ? 0xa511e9b3u : 0u));
        word = stochastic4(a, b, c, d, rnd);
    } else {
        word = ptx_cvt_e4m3x2(a, b) | (uint32_t(ptx_cvt_e4m3x2(c, d)) << 16);
    }
    return s.zero ? 0u : word;
}

// BF16乘二的幂保持有效位。若乘积小到BF16下溢，已经低于随机舍入的最小可见幅值。
// 相邻线程共享刻度，偶数线程写唯一字节。调用前先求峰值并清理非有限项。
template <bool SR>
__device__ __forceinline__ void write_row(Values& v, Pair p, Output out, int r, int col, int F, uint32_t seed) {
    const float peak = float(__hmax(p.x, p.y));
    const Scale scale(fmaxf(peak, __shfl_xor_sync(mask, peak, 1)));
    const size_t off = size_t(r) * F + col;
    const Pair inv = __float2bfloat162_rn(scale.inv);
#pragma unroll
    for (int i = 0; i < 8; ++i) v.pair[i] = __hmul2(v.pair[i], inv);
    union {
        uint32_t words[4];
        uint4 vec;
    } packed;
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        packed.words[i / 4] =
            encode4<SR, false>(v.at(i), v.at(i + 1), v.at(i + 2), v.at(i + 3), off + i, seed, scale);
    }
    *reinterpret_cast<uint4*>(out.q + off) = packed.vec;
    if (!(col & 31)) out.sf[sf_row_offset(r, col >> 5, F >> 5)] = scale.sf;
}

template <int Rows, bool Routed, bool Table, bool SR, int Fixed = 0, bool Eight = true>
// 【执行线程范围】每CTA八束，每束依次处理多行，每次读取512列。
// 【片上物理坐标】一束分四组，组内连续八个线程写128字节。
// 【硬件同步不变量】尾部整组退出，存活线程仅与同组线程交换数据。
__global__ void rows(const Vec* x, const int* order, Plan plan, Output out, int width, uint32_t seed) {
    const int F = Fixed ? Fixed : width;
    const int b = blockIdx.x / (128 / Rows), base = blockIdx.x * Rows;
    const int col = blockIdx.y * 512 + (threadIdx.x & 31) * 16;
    if (col >= F) return;
    int first = base, end = base + Rows;
    if constexpr (Routed) {
        if (b >= plan.kb[plan.E]) return;
        const int e = Table ? plan.table[b] : plan.search(b);
        first = plan.first(b, e) + (base & 127);
        end = plan.ends[e];
    }
#pragma unroll 1
    for (int t = threadIdx.x / 32; t < Rows; t += 8) {
        const int p = first + t;
        // 每束对应同一行，整束填零时可跳过归约和转换。
        if (p >= end) {
            *reinterpret_cast<uint4*>(out.q + size_t(base + t) * F + col) = uint4{};
            const size_t sf = sf_row_offset(base + t, col >> 5, F >> 5);
            if (!(col & 127)) *reinterpret_cast<unsigned*>(out.sf + sf) = 0x7f7f7f7f;
            continue;
        }
        const int src = Routed ? plan.token<Eight>(order[p]) : p;
        Values v;
        v.bits = x[size_t(src) * (F >> 4) + (col >> 4)];
        write_row<SR>(v, peak_pair(v), out, base + t, col, F, seed);
    }
}
} // namespace mx
#endif
