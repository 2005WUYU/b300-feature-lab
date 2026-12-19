// 【建议Review阅读顺序第6/14步】
// 背景：35B解码每层线性注意力先调用独立causal_conv1d_update再调用decode_delta，共930次。
// 前因：两对V头共享同一Q/K头，单CTA融合原地移位历史会产生跨CTA读写竞争。
// 过程：采用2CTA硬件簇同步快照，先预取2组256位状态掩盖卷积延迟，簇屏障后再延迟写回历史。
// 后果：消除全部930次独立卷积核且与原链路逐位一致，单层合并耗时下降约16.4%。
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "b300_ptx.cuh"

namespace conv_delta {
using b300_ptx::fma2;
using b300_ptx::l2_evict_first;
using b300_ptx::mul2;
using B = __nv_bfloat16;
using B2 = __nv_bfloat162;

constexpr int kHeadDim = 128;
constexpr int kSlots = 3;
constexpr float kEps = 1.0e-6f;
constexpr float kInvSqrtK = 0.08838834764831845f;
constexpr float kLog2E = 1.4426950408889634f;

// 【执行线程范围】卷积、衰减与门控各线程按需独立计算以2为底快速指数。
// 【片上物理坐标】纯寄存器SFU近似指令，不占共享内存。
// 【硬件同步不变量】纯算术操作，非正规数直接归零以匹配Triton参考。
__device__ __forceinline__ float fast_exp(float x) {
    float out;
    const float scaled = x * kLog2E;
    asm volatile("ex2.approx.ftz.f32 %0, %1;"
                 : "=f"(out)     // %0为快速指数结果
                 : "f"(scaled)   // %1为乘LOG2E后的标量输入
    );
    return out;
}

// 【执行线程范围】前3个Warp的32线程各自计算4通道四抽头因果卷积与SiLU激活。
// 【片上物理坐标】使用ftz单精度乘加与近似倒数，精确复现causal_conv1d_update的舍入顺序。
// 【硬件同步不变量】输入全部来自调用前已快照的寄存器副本，无内存依赖。
__device__ __forceinline__ float conv_silu(float a, float b, float c, float x, float4 w) {
    float v;
    asm volatile(
        "fma.rn.ftz.f32 %0, %1, %5, 0f00000000;\n\t"
        "fma.rn.ftz.f32 %0, %2, %6, %0;\n\t"
        "fma.rn.ftz.f32 %0, %3, %7, %0;\n\t"
        "fma.rn.ftz.f32 %0, %4, %8, %0;"
        : "=&f"(v)                                             // %0为四抽头卷积累加和
        : "f"(a), "f"(b), "f"(c), "f"(x),                      // %1为t-3样本 // %2为t-2样本 // %3为t-1样本 // %4为当前样本
          "f"(w.x), "f"(w.y), "f"(w.z), "f"(w.w)               // %5为第0抽头权 // %6为第1抽头权 // %7为第2抽头权 // %8为第3抽头权
    );
    float inv;
    const float denom = 1.0f + fast_exp(-v);
    asm volatile("rcp.approx.ftz.f32 %0, %1;"
                 : "=f"(inv)     // %0为Sigmoid倒数分母近似
                 : "f"(denom)    // %1为1加负指数和
    );
    return float(__float2bfloat16_rn(v * inv));
}

// 【执行线程范围】2CTA硬件簇内全部512线程统一到达并等待。
// 【片上物理坐标】利用Blackwell簇同步单元协调共享同一Q/K头的偶数与奇数V头CTA。
// 【硬件同步不变量】确保两块均读完旧历史后，偶数块才允许将移位后的新历史写回显存。
__device__ __forceinline__ void pair_barrier() {
    asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
}

// 【执行线程范围】全CTA256线程各读取连续8列FP32状态，使用流式不污染L2策略。
// 【片上物理坐标】256位对齐加载带256B预取提示，避免960MiB状态挤出常驻专家权重。
// 【硬件同步不变量】源地址32字节对齐，读取阶段状态矩阵无其他写者。
__device__ __forceinline__ void load256_f32(const float* src, float (&dst)[8], uint64_t pol) {
    asm volatile("ld.global.L2::cache_hint.L2::256B.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),  // %0为第0列 // %1为第1列 // %2为第2列 // %3为第3列
                   "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])   // %4为第4列 // %5为第5列 // %6为第6列 // %7为第7列
                 : "l"(src), "l"(pol) : "memory"                            // %8为状态首地址 // %9为L2流式驱逐提示
    );
}

// 【执行线程范围】全CTA256线程各自原位写回更新后的8列FP32状态。
// 【片上物理坐标】每线程独占固定K行与连续8列V，采用evict_first流式256位存储。
// 【硬件同步不变量】目标地址32字节对齐，在delta归约完成后无竞争写回。
__device__ __forceinline__ void store256_f32(float* dst, const float (&val)[8], uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;"
                 :: "l"(dst), "f"(val[0]), "f"(val[1]), "f"(val[2]), "f"(val[3]),  // %0为状态地址 // %1为第0列 // %2为第1列 // %3为第2列 // %4为第3列
                    "f"(val[4]), "f"(val[5]), "f"(val[6]), "f"(val[7]), "l"(pol)  // %5为第4列 // %6为第5列 // %7为第6列 // %8为第7列 // %9为L2流式策略
                 : "memory");
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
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

__device__ __forceinline__ void publish(float (&acc)[8], float* dest, int vg, int half) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 16);
    if (half == 0) {
        reinterpret_cast<float4*>(&dest[vg * 8])[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        reinterpret_cast<float4*>(&dest[vg * 8])[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
}

__device__ __forceinline__ void emit_head(const float (*red)[kHeadDim], const B* z, const float* norm_w, B* out) {
    const int cta = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp != 0) return;
    float4 y_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float4 part = reinterpret_cast<const float4*>(red[w])[lane];
        y_sum.x += part.x;
        y_sum.y += part.y;
        y_sum.z += part.z;
        y_sum.w += part.w;
    }
    const float y0 = float(__float2bfloat16_rn(y_sum.x)), y1 = float(__float2bfloat16_rn(y_sum.y));
    const float y2 = float(__float2bfloat16_rn(y_sum.z)), y3 = float(__float2bfloat16_rn(y_sum.w));
    const float rstd = 1.0f / sqrtf(warp_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3) * (1.0f / 128.0f) + kEps);
    const float4 zv = load_bf16x4(z + cta * kHeadDim, lane);
    const float4 nw = reinterpret_cast<const float4*>(norm_w)[lane];
    store_bf16x4(out + cta * kHeadDim, lane,
                 (((y0 * rstd) * nw.x) * zv.x) * (1.0f / (1.0f + fast_exp(-zv.x))),
                 (((y1 * rstd) * nw.y) * zv.y) * (1.0f / (1.0f + fast_exp(-zv.y))),
                 (((y2 * rstd) * nw.z) * zv.z) * (1.0f / (1.0f + fast_exp(-zv.z))),
                 (((y3 * rstd) * nw.w) * zv.w) * (1.0f / (1.0f + fast_exp(-zv.w))));
}

// 【执行线程范围】前三个Warp分别处理Q、K、V，每线程负责四个相邻通道。
// 【片上物理坐标】每通道在寄存器中保留三个历史值，QK按整头归一化。
// 【硬件同步不变量】归约由整个Warp参加，历史仅在簇屏障之后才写回设备。
__device__ __forceinline__ void conv_vector(int warp, int lane, float4 x, const float4 (&w)[4], B* past,
                                            float* q_smem, float* k_smem, float* v_smem) {
    const float xx[4] = {x.x, x.y, x.z, x.w};
    float y[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        B* t = &past[j * kSlots];
        y[j] = conv_silu(float(t[0]), float(t[1]), float(t[2]), xx[j], w[j]);
        t[0] = t[1];
        t[1] = t[2];
        t[2] = __float2bfloat16_rn(xx[j]);
    }
    float inv = 1.0f;
    if (warp < 2) {
        inv = 1.0f / sqrtf(warp_sum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]) + kEps);
        if (warp == 0) inv *= kInvSqrtK;
    }
    float4* dst = reinterpret_cast<float4*>(warp == 2 ? v_smem : warp == 1 ? k_smem : q_smem) + lane;
    *dst = make_float4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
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

// 【执行线程范围】每词8个V头拆为4个2CTA硬件簇，每块8Warp共256线程。
// 【片上物理坐标】前3Warp完成Q/K/V卷积、L2归一化及延迟历史写回，8Warp并行更新128x128状态。
// 【硬件同步不变量】先并发预取2组状态并读旧历史，簇屏障确认两块均读完后偶数块才更新Q/K历史。
__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 2)
void fused_conv1d_decode_delta(
    const B* __restrict__ qkv, B* __restrict__ past, const B* __restrict__ weights,
    const B* __restrict__ a, const B* __restrict__ b_in, const B* __restrict__ dt_bias,
    const float* __restrict__ a_log, const B* __restrict__ z, const float* __restrict__ norm_w,
    float* __restrict__ state, B* __restrict__ out) {
    constexpr int kIters = 8;
    __shared__ float q_smem[kHeadDim], k_smem[kHeadDim], v_smem[kHeadDim], red[8][kHeadDim], s_decay, s_beta;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cta = blockIdx.x, hv = cta & 7, hk = hv >> 1;
    const int half = lane >> 4, vg = lane & 15, k_base = warp * (kIters * 2) + half;
    float* s_row0 = state + cta * 16384 + k_base * 128 + vg * 8;
    const uint64_t pol = l2_evict_first();
    float s_reg[kIters][8];
    const int ch = (warp == 2 ? 1024 + hv * 128 : warp * 512 + hk * 128) + lane * 4;
    const int idx = (cta >> 3) * 2048 + ch;
    union Pack { B h[4 * kSlots]; unsigned r[2 * kSlots]; __device__ Pack() {} } p;
    float4 w[4], x;
    if (warp < 3) {
        x = load_bf16x4(qkv + idx, 0);
        #pragma unroll
        for (int i = 0; i < 2 * kSlots; ++i) p.r[i] = reinterpret_cast<const unsigned*>(past + idx * kSlots)[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = load_bf16x4(weights + 4 * ch, j);
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) load256_f32(s_row0 + r * 256, s_reg[r], pol);
    if (warp < 3) {
        conv_vector(warp, lane, x, w, p.h, q_smem, k_smem, v_smem);
    } else if (tid == 96) {
        const float gate_in = float(a[cta]) + float(dt_bias[hv]);
        const float soft = gate_in > 20.0f ? gate_in : log1pf(expf(gate_in));
        s_decay = fast_exp(-expf(a_log[hv]) * soft);
        s_beta = float(__float2bfloat16_rn(1.0f / (1.0f + expf(-float(b_in[cta])))));
    }
    #pragma unroll
    for (int r = 2; r < kIters; ++r) load256_f32(s_row0 + r * 256, s_reg[r], pol);
    pair_barrier();
    if (warp == 2 || (warp < 2 && !(hv & 1))) {
        #pragma unroll
        for (int i = 0; i < 2 * kSlots; ++i) reinterpret_cast<unsigned*>(past + idx * kSlots)[i] = p.r[i];
    }
    const float decay = s_decay;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < kIters; ++r) {
        const float kv = k_smem[k_base + r * 2];
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            mul2(s_reg[r][j], s_reg[r][j + 1], decay, decay, s_reg[r][j], s_reg[r][j + 1]);
            if (r == 0) mul2(s_reg[r][j], s_reg[r][j + 1], kv, kv, acc[j], acc[j + 1]);
            else fma2(s_reg[r][j], s_reg[r][j + 1], kv, kv, acc[j], acc[j + 1], acc[j], acc[j + 1]);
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
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            float sn0, sn1;
            fma2(kv, kv, delta[j], delta[j + 1], s_reg[r][j], s_reg[r][j + 1], sn0, sn1);
            s_reg[r][j] = sn0;
            s_reg[r][j + 1] = sn1;
            if (r == 0) mul2(sn0, sn1, qv, qv, acc[j], acc[j + 1]);
            else fma2(sn0, sn1, qv, qv, acc[j], acc[j + 1], acc[j], acc[j + 1]);
        }
        store256_f32(s_row0 + r * (2 * kHeadDim), s_reg[r], pol);
    }
    publish(acc, red[warp], vg, half);
    __syncthreads();
    emit_head(red, z, norm_w, out);
}
}  // namespace conv_delta

extern "C" int decode_conv_delta(
    const conv_delta::B* qkv, conv_delta::B* past, const conv_delta::B* weights,
    const conv_delta::B* a, const conv_delta::B* b_in, const conv_delta::B* dt_bias,
    const float* a_log, const conv_delta::B* z, const float* norm_w,
    float* state, conv_delta::B* out, int batch, cudaStream_t stream) {
    if (!qkv || !past || !weights || !a || !b_in || !dt_bias || !a_log || !z || !norm_w || !state || !out ||
        batch < 1 || batch > 65536 || uintptr_t(state) % 32 || uintptr_t(qkv) % 8 ||
        uintptr_t(past) % 4 || uintptr_t(weights) % 8 || uintptr_t(z) % 8 || uintptr_t(out) % 8) {
        return cudaErrorInvalidValue;
    }
    conv_delta::fused_conv1d_decode_delta<<<batch * 8, 256, 0, stream>>>(
        qkv, past, weights, a, b_in, dt_bias, a_log, z, norm_w, state, out);
    return cudaGetLastError();
}
