// 【建议Review阅读顺序第7/14步】
// 背景：35B解码每步30层DeltaNet仅推进1个Token，状态张量为64组8头128乘128FP32矩阵。
// 前因：拆分门控、递推、设备复制与门控归一化会产生多份缓冲，且32MiB状态往返两次HBM。
// 过程：单CTA对应1组单值头，256位单次读写原位更新状态，同核融合L2归一化、门控与RMSNorm。
// 后果：整层仅1次读与1次写状态且零溢出，消除设备复制与临时缓冲，直接输出BF16给输出投影。
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "b300_ptx.cuh"

namespace delta_v2 {
using b300_ptx::l2_evict_first;
using b300_ptx::mul2;
using b300_ptx::fma2;
using B = __nv_bfloat16;
using B2 = __nv_bfloat162;

constexpr int kHeadDim = 128;
constexpr int kValueHeads = 8;
constexpr int kQkvWidth = 2048;
constexpr float kEps = 1.0e-6f;
constexpr float kInvSqrtK = 0.08838834764831845f;
constexpr float kLog2E = 1.4426950408889634f;

// 背景：衰减系数与SiLU门控均需计算以e为底的指数。
// 前因：标准库expf引入多项式分支，而在sm_103a上SFU可直接执行以2为底近似指数。
// 过程：将输入乘LOG2E后发射ex2.approx.ftz.f32，非正规数直接归零。
// 后果：与Triton原生tl.exp采用同条硬件指令，兼顾精度与吞吐。
// 【执行线程范围】衰减门由Warp3线程0执行，SiLU门控由Warp0全部32线程执行。
// 【片上物理坐标】每线程独占标量寄存器，不访问共享内存与全局内存。
// 【硬件同步不变量】纯算术无副作用，输入为有限FP32标量。
__device__ __forceinline__ float fast_exp(float x) {
    float out;
    const float scaled = x * kLog2E;
    asm volatile("ex2.approx.ftz.f32 %0, %1;"
        : "=f"(out)     // %0:以2为底指数近似输出
        : "f"(scaled)   // %1:乘LOG2E后的指数输入
    );
    return out;
}

// 背景：30层状态合计960MiB远超L2容量，逐层流式读写会污染同层专家权重缓存。
// 前因：默认缓存策略会挤出常驻L2的路由权重，且4至7号Warp在同步前长期空转。
// 过程：创建evict_first描述符配合256字节预取，同时用双路FP32指令降低算术发射数。
// 后果：与同步前提前加载结合可把long_scoreboard停顿压低近三成，且结果逐位一致。
// 【执行线程范围】全部线程在状态读取阶段并行执行，每线程负责8个连续V列。
// 【片上物理坐标】半Warp内lane模16对应8列一组，上下半Warp对应相邻两个K行。
// 【硬件同步不变量】源地址按32字节对齐，读取期间无其他线程写同一元素。
template<bool Fast>
__device__ __forceinline__ void load256_f32(const float* src, float (&dst)[8], uint64_t pol) {
    if constexpr (Fast) {
        asm volatile("ld.global.L2::cache_hint.L2::256B.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
            : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]), // %0:第0列 // %1:第1列 // %2:第2列 // %3:第3列
              "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])  // %4:第4列 // %5:第5列 // %6:第6列 // %7:第7列
            : "l"(src), "l"(pol) : "memory" // %8:全局状态首地址 // %9:L2流式策略
        );
    } else {
        asm volatile("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]), // %0:第0列 // %1:第1列 // %2:第2列 // %3:第3列
              "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])  // %4:第4列 // %5:第5列 // %6:第6列 // %7:第7列
            : "l"(src) : "memory" // %8:全局状态首地址
        );
    }
}

// 【执行线程范围】全部线程在状态更新阶段并行执行，与读取线程一一对应。
// 【片上物理坐标】每线程独占同一批K行与连续8列V，无跨线程写冲突。
// 【硬件同步不变量】目标地址按32字节对齐，仅在全CTA完成delta归约后写回。
template<bool Fast>
__device__ __forceinline__ void store256_f32(float* dst, const float (&val)[8], uint64_t pol) {
    if constexpr (Fast) {
        asm volatile("st.global.L2::cache_hint.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;"
            :: "l"(dst), "f"(val[0]), "f"(val[1]), "f"(val[2]), "f"(val[3]), // %0:状态地址 // %1:第0列 // %2:第1列 // %3:第2列 // %4:第3列
               "f"(val[4]), "f"(val[5]), "f"(val[6]), "f"(val[7]), "l"(pol) : "memory" // %5:第4列 // %6:第5列 // %7:第6列 // %8:第7列 // %9:L2策略
        );
    } else {
        asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
            :: "l"(dst), "f"(val[0]), "f"(val[1]), "f"(val[2]), "f"(val[3]), // %0:状态地址 // %1:第0列 // %2:第1列 // %3:第2列 // %4:第3列
               "f"(val[4]), "f"(val[5]), "f"(val[6]), "f"(val[7]) : "memory" // %5:第4列 // %6:第5列 // %7:第6列 // %8:第7列
        );
    }
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, off);
    }
    return x;
}

__device__ __forceinline__ float4 load_bf16x4(const B* base, int lane) {
    const uint2 raw = reinterpret_cast<const uint2*>(base)[lane];
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const B2*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const B2*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void store_bf16x4(B* base, int lane, float a, float b, float c, float d) {
    const B2 lo = __floats2bfloat162_rn(a, b);
    const B2 hi = __floats2bfloat162_rn(c, d);
    uint2 packed;
    packed.x = *reinterpret_cast<const unsigned*>(&lo);
    packed.y = *reinterpret_cast<const unsigned*>(&hi);
    reinterpret_cast<uint2*>(base)[lane] = packed;
}

// 背景：每两个值头共用一个查询头和一个键头。前因：递推使用归一化后的FP32值。
// 过程：前3束分别加载Q、K、V，第4束首线程计算门值。后果：块同步后全部线程可读。
__device__ __forceinline__ void prepare_head(
    const B* qkv, const B* a, const B* b_in, const B* dt_bias, const float* a_log,
    float* q_smem, float* k_smem, float* v_smem, float& s_decay, float& s_beta) {
    const int cta = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int batch_i = cta >> 3;
    const int hv = cta & 7;
    const int hk = hv >> 1;

    if (warp == 0) {
        const float4 qv = load_bf16x4(qkv + batch_i * kQkvWidth + hk * kHeadDim, lane);
        const float sq = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        const float inv = (1.0f / sqrtf(sq + kEps)) * kInvSqrtK;
        reinterpret_cast<float4*>(q_smem)[lane] = make_float4(qv.x * inv, qv.y * inv, qv.z * inv, qv.w * inv);
    } else if (warp == 1) {
        const float4 kv = load_bf16x4(qkv + batch_i * kQkvWidth + 512 + hk * kHeadDim, lane);
        const float sq = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        const float inv = 1.0f / sqrtf(sq + kEps);
        reinterpret_cast<float4*>(k_smem)[lane] = make_float4(kv.x * inv, kv.y * inv, kv.z * inv, kv.w * inv);
    } else if (warp == 2) {
        reinterpret_cast<float4*>(v_smem)[lane] = load_bf16x4(qkv + batch_i * kQkvWidth + 1024 + hv * kHeadDim, lane);
    } else if (warp == 3 && lane == 0) {
        const float gate_in = float(a[cta]) + float(dt_bias[hv]);
        const float soft = gate_in > 20.0f ? gate_in : log1pf(expf(gate_in));
        const float g = -expf(a_log[hv]) * soft;
        s_decay = fast_exp(g);
        const float beta_f = 1.0f / (1.0f + expf(-float(b_in[cta])));
        s_beta = float(__float2bfloat16_rn(beta_f));
    }
}

// 背景：各束持有不同K行的部分和。前因：门控归一化必须在BF16舍入之后。
// 过程：第0束沿K维合并并做均方根归一化。后果：每线程连续写4列BF16。
template<int WARPS>
__device__ __forceinline__ void emit_head(const float (*red)[kHeadDim], const B* z, const float* norm_w, B* out) {
    const int cta = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 0) {
        float4 y_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            const float4 part = reinterpret_cast<const float4*>(red[w])[lane];
            y_sum.x += part.x;
            y_sum.y += part.y;
            y_sum.z += part.z;
            y_sum.w += part.w;
        }
        const float y0 = float(__float2bfloat16_rn(y_sum.x));
        const float y1 = float(__float2bfloat16_rn(y_sum.y));
        const float y2 = float(__float2bfloat16_rn(y_sum.z));
        const float y3 = float(__float2bfloat16_rn(y_sum.w));
        const float sq = warp_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
        const float rstd = 1.0f / sqrtf(sq * (1.0f / 128.0f) + kEps);
        const float4 zv = load_bf16x4(z + cta * kHeadDim, lane);
        const float4 nw = reinterpret_cast<const float4*>(norm_w)[lane];
        const float o0 = (((y0 * rstd) * nw.x) * zv.x) * (1.0f / (1.0f + fast_exp(-zv.x)));
        const float o1 = (((y1 * rstd) * nw.y) * zv.y) * (1.0f / (1.0f + fast_exp(-zv.y)));
        const float o2 = (((y2 * rstd) * nw.z) * zv.z) * (1.0f / (1.0f + fast_exp(-zv.z)));
        const float o3 = (((y3 * rstd) * nw.w) * zv.w) * (1.0f / (1.0f + fast_exp(-zv.w)));
        store_bf16x4(out + cta * kHeadDim, lane, o0, o1, o2, o3);
    }
}

// 背景：两半束各处理同一组的不同K行。前因：跨束归约之前需先合并两半。
// 过程：异或16交换累加器，前16线程连续写入共享区。后果：每束只发布一行128列。
__device__ __forceinline__ void publish(float (&acc)[8], float* dest, int vg, int half) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 16);
    if (half == 0) {
        reinterpret_cast<float4*>(&dest[vg * 8])[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        reinterpret_cast<float4*>(&dest[vg * 8])[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
}

// 【执行线程范围】块内前128个线程各自负责一列值通道。
// 【片上物理坐标】按Warp序累加共享区的预测值，原位替换为门控修正量。
// 【硬件同步不变量】调用前所有Warp已发布，返回后全块同步再取修正量。
template<int WARPS>
__device__ __forceinline__ void correct_value(int tid, float (&red)[WARPS][kHeadDim], float* v_smem,
                                               const float& s_beta) {
    if (tid < kHeadDim) {
        float pred = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) pred += red[w][tid];
        v_smem[tid] = s_beta * (v_smem[tid] - pred);
    }
}

// 【执行线程范围】每个CTA含WARPS个Warp对应单条样本单值头，共batch乘8个CTA。
// 【片上物理坐标】前四Warp准备QKV与门控；全员按半Warp覆盖128列V，每线程驻留K_ITERS乘8个状态元素。
// 【硬件同步不变量】四次块内屏障依次界定QKV发布、v_pred归约、delta广播与输出y归约，最后Warp0独立写出。
template<int WARPS, bool Fast>
__global__ __launch_bounds__(WARPS * 32, 2)
void decode_delta_kernel(
    const B* __restrict__ qkv, const B* __restrict__ a, const B* __restrict__ b_in,
    const B* __restrict__ dt_bias, const float* __restrict__ a_log,
    const B* __restrict__ z, const float* __restrict__ norm_w,
    float* __restrict__ state, B* __restrict__ out) {
    constexpr int kIters = kHeadDim / (WARPS * 2);
    __shared__ float q_smem[kHeadDim], k_smem[kHeadDim], v_smem[kHeadDim], red[WARPS][kHeadDim], s_decay, s_beta;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cta = blockIdx.x;
    const int half = lane >> 4, vg = lane & 15, k_base = warp * (kIters * 2) + half;
    float* s_row0 = state + static_cast<size_t>(cta) * (kHeadDim * kHeadDim) + k_base * kHeadDim + vg * 8;
    const uint64_t pol = Fast ? l2_evict_first() : 0ull;
    float s_reg[kIters][8];
    prepare_head(qkv, a, b_in, dt_bias, a_log, q_smem, k_smem, v_smem, s_decay, s_beta);
    if constexpr (Fast) {
        #pragma unroll
        for (int r = 0; r < kIters; ++r) load256_f32<true>(s_row0 + r * (2 * kHeadDim), s_reg[r], pol);
        __syncthreads();
    } else {
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < kIters; ++r) load256_f32<false>(s_row0 + r * (2 * kHeadDim), s_reg[r], pol);
    }
    const float decay = s_decay;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < kIters; ++r) {
        const float kv = k_smem[k_base + r * 2];
        if constexpr (Fast) {
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                mul2(s_reg[r][j], s_reg[r][j + 1], decay, decay, s_reg[r][j], s_reg[r][j + 1]);
                if (r == 0) mul2(s_reg[r][j], s_reg[r][j + 1], kv, kv, acc[j], acc[j + 1]);
                else fma2(s_reg[r][j], s_reg[r][j + 1], kv, kv, acc[j], acc[j + 1], acc[j], acc[j + 1]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_reg[r][j] *= decay;
                acc[j] = (r == 0) ? (s_reg[r][j] * kv) : fmaf(s_reg[r][j], kv, acc[j]);
            }
        }
    }
    publish(acc, red[warp], vg, half);
    __syncthreads();
    correct_value(tid, red, v_smem, s_beta);
    __syncthreads();
    const float4 d0 = reinterpret_cast<const float4*>(&v_smem[vg * 8])[0];
    const float4 d1 = reinterpret_cast<const float4*>(&v_smem[vg * 8])[1];
    const float delta[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
    #pragma unroll
    for (int r = 0; r < kIters; ++r) {
        const int k_row = k_base + r * 2;
        const float kv = k_smem[k_row], qv = q_smem[k_row];
        if constexpr (Fast) {
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                float sn0, sn1;
                fma2(kv, kv, delta[j], delta[j + 1], s_reg[r][j], s_reg[r][j + 1], sn0, sn1);
                s_reg[r][j] = sn0; s_reg[r][j + 1] = sn1;
                if (r == 0) mul2(sn0, sn1, qv, qv, acc[j], acc[j + 1]);
                else fma2(sn0, sn1, qv, qv, acc[j], acc[j + 1], acc[j], acc[j + 1]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float sn = fmaf(kv, delta[j], s_reg[r][j]);
                s_reg[r][j] = sn;
                acc[j] = (r == 0) ? (sn * qv) : fmaf(sn, qv, acc[j]);
            }
        }
        store256_f32<Fast>(s_row0 + r * (2 * kHeadDim), s_reg[r], pol);
    }
    publish(acc, red[warp], vg, half);
    __syncthreads();
    emit_head<WARPS>(red, z, norm_w, out);
}

extern "C" int decode_delta(
    const void* qkv, const void* a, const void* b,
    const void* dt_bias, const void* a_log,
    const void* z, const void* norm_w,
    void* state, void* out,
    int batch, int mode, cudaStream_t stream) {
    if (!qkv || !a || !b || !dt_bias || !a_log || !z || !norm_w || !state || !out) return cudaErrorInvalidValue;
    if (batch < 1 || batch > 65536) return cudaErrorInvalidValue;
    if ((uintptr_t(qkv) | uintptr_t(z) | uintptr_t(out)) % 8) return cudaErrorInvalidValue;
    if ((uintptr_t(a) | uintptr_t(b) | uintptr_t(dt_bias)) % 2) return cudaErrorInvalidValue;
    if (uintptr_t(a_log) % 4 || uintptr_t(norm_w) % 16 || uintptr_t(state) % 32) return cudaErrorInvalidValue;
    const int grid = batch * kValueHeads;
    auto qk = static_cast<const B*>(qkv), aa = static_cast<const B*>(a), bb = static_cast<const B*>(b);
    auto db = static_cast<const B*>(dt_bias), zz = static_cast<const B*>(z);
    auto al = static_cast<const float*>(a_log), nw = static_cast<const float*>(norm_w);
    auto st = static_cast<float*>(state);
    auto oo = static_cast<B*>(out);
    if (mode == 0) decode_delta_kernel<16, false><<<grid, 512, 0, stream>>>(qk, aa, bb, db, al, zz, nw, st, oo);
    else if (mode == 1) decode_delta_kernel<8, false><<<grid, 256, 0, stream>>>(qk, aa, bb, db, al, zz, nw, st, oo);
    else if (mode == 2) decode_delta_kernel<8, true><<<grid, 256, 0, stream>>>(qk, aa, bb, db, al, zz, nw, st, oo);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
} // namespace delta_v2
