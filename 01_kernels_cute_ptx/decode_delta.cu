// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
// 背景：35B解码每步30层DeltaNet仅推进1个Token，状态张量为64组8头128乘128FP32矩阵。
// 前因：拆分门控、递推、设备复制与门控归一化会产生多份缓冲，且32MiB状态往返两次HBM。
// 过程：单CTA对应1组单值头，256位单次读写原位更新状态，同核融合L2归一化、门控与RMSNorm。
// 后果：整层仅1次读与1次写状态且零溢出，消除设备复制与临时缓冲，直接输出BF16给输出投影。
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace delta_v2 {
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

// 背景：单个状态行宽128个FP32即512字节，正好由半Warp16线程各读32字节覆盖。
// 前因：普通指针逐项加载可能退化为窄访存，增加指令发射与地址寄存器占用。
// 过程：显式发射全局256位向量加载指令，单次取回连续8个FP32到寄存器组。
// 后果：整Warp单条指令连续读取1024字节，完全合并且零局部溢出。
// 【执行线程范围】全部线程在状态读取阶段并行执行，每线程负责8个连续V列。
// 【片上物理坐标】半Warp内lane模16对应8列一组，上下半Warp对应相邻两个K行。
// 【硬件同步不变量】源地址按32字节对齐，读取期间无其他线程写同一元素。
__device__ __forceinline__ void load256_f32(const float* src, float (&dst)[8]) {
    asm volatile("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=f"(dst[0]), // %0:第0列状态FP32
          "=f"(dst[1]), // %1:第1列状态FP32
          "=f"(dst[2]), // %2:第2列状态FP32
          "=f"(dst[3]), // %3:第3列状态FP32
          "=f"(dst[4]), // %4:第4列状态FP32
          "=f"(dst[5]), // %5:第5列状态FP32
          "=f"(dst[6]), // %6:第6列状态FP32
          "=f"(dst[7])  // %7:第7列状态FP32
        : "l"(src)      // %8:32字节对齐的全局状态首地址
        : "memory");
}

// 背景：更新后的状态必须直接覆盖原缓存地址，彻底省去32MiB设备复制。
// 前因：拆分四次标量或两次128位写回会加倍访存发射并拉高寄存器峰值。
// 过程：沿用与读取完全一致的256位地址布局，单条指令原位写回8个FP32。
// 后果：整层状态HBM流量严格等于1次读加1次写，无额外临时状态缓冲。
// 【执行线程范围】全部线程在状态更新阶段并行执行，与读取线程一一对应。
// 【片上物理坐标】每线程独占同一批K行与连续8列V，无跨线程写冲突。
// 【硬件同步不变量】目标地址按32字节对齐，仅在全CTA完成delta归约后写回。
__device__ __forceinline__ void store256_f32(float* dst, const float (&val)[8]) {
    asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "l"(dst),    // %0:32字节对齐的全局状态首地址
           "f"(val[0]), // %1:第0列更新后状态FP32
           "f"(val[1]), // %2:第1列更新后状态FP32
           "f"(val[2]), // %3:第2列更新后状态FP32
           "f"(val[3]), // %4:第3列更新后状态FP32
           "f"(val[4]), // %5:第4列更新后状态FP32
           "f"(val[5]), // %6:第5列更新后状态FP32
           "f"(val[6]), // %7:第6列更新后状态FP32
           "f"(val[7])  // %8:第7列更新后状态FP32
        : "memory");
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

// 【执行线程范围】每个CTA含WARPS个Warp对应单条样本单值头，共batch乘8个CTA。
// 【片上物理坐标】前四Warp准备QKV与门控；全员按半Warp覆盖128列V，每线程驻留K_ITERS乘8个状态元素。
// 【硬件同步不变量】四次块内屏障依次界定QKV发布、v_pred归约、delta广播与输出y归约，最后Warp0独立写出。
template<int WARPS>
__global__ __launch_bounds__(WARPS * 32, 2)
void decode_delta_kernel(
    const B* __restrict__ qkv, const B* __restrict__ a, const B* __restrict__ b_in,
    const B* __restrict__ dt_bias, const float* __restrict__ a_log,
    const B* __restrict__ z, const float* __restrict__ norm_w,
    float* __restrict__ state, B* __restrict__ out) {
    constexpr int kIters = kHeadDim / (WARPS * 2);
    __shared__ float q_smem[kHeadDim];
    __shared__ float k_smem[kHeadDim];
    __shared__ float v_smem[kHeadDim];
    __shared__ float red[WARPS][kHeadDim];
    __shared__ float s_decay;
    __shared__ float s_beta;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cta = blockIdx.x;
    prepare_head(qkv, a, b_in, dt_bias, a_log, q_smem, k_smem, v_smem, s_decay, s_beta);
    __syncthreads();

    const int half = lane >> 4;
    const int vg = lane & 15;
    const int k_base = warp * (kIters * 2) + half;
    float* s_row0 = state + static_cast<size_t>(cta) * (kHeadDim * kHeadDim) + k_base * kHeadDim + vg * 8;

    float s_reg[kIters][8];
    #pragma unroll
    for (int r = 0; r < kIters; ++r) {
        load256_f32(s_row0 + r * (2 * kHeadDim), s_reg[r]);
    }
    const float decay = s_decay;
    float acc[8];
    #pragma unroll
    for (int r = 0; r < kIters; ++r) {
        const float kv = k_smem[k_base + r * 2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_reg[r][j] *= decay;
            acc[j] = (r == 0) ? (s_reg[r][j] * kv) : fmaf(s_reg[r][j], kv, acc[j]);
        }
    }
    publish(acc, red[warp], vg, half);
    __syncthreads();

    if (tid < kHeadDim) {
        float pred = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) pred += red[w][tid];
        v_smem[tid] = s_beta * (v_smem[tid] - pred);
    }
    __syncthreads();

    const float4 d0 = reinterpret_cast<const float4*>(&v_smem[vg * 8])[0];
    const float4 d1 = reinterpret_cast<const float4*>(&v_smem[vg * 8])[1];
    const float delta[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
    #pragma unroll
    for (int r = 0; r < kIters; ++r) {
        const int k_row = k_base + r * 2;
        const float kv = k_smem[k_row];
        const float qv = q_smem[k_row];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float sn = fmaf(kv, delta[j], s_reg[r][j]);
            s_reg[r][j] = sn;
            acc[j] = (r == 0) ? (sn * qv) : fmaf(sn, qv, acc[j]);
        }
        store256_f32(s_row0 + r * (2 * kHeadDim), s_reg[r]);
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
    if (!qkv || !a || !b || !dt_bias || !a_log || !z || !norm_w || !state || !out) {
        return cudaErrorInvalidValue;
    }
    if (batch < 1 || batch > 65536) return cudaErrorInvalidValue;
    if ((uintptr_t(qkv) | uintptr_t(z) | uintptr_t(out)) % 8) return cudaErrorInvalidValue;
    if ((uintptr_t(a) | uintptr_t(b) | uintptr_t(dt_bias)) % 2) return cudaErrorInvalidValue;
    if (uintptr_t(a_log) % 4 || uintptr_t(norm_w) % 16 || uintptr_t(state) % 32) {
        return cudaErrorInvalidValue;
    }
    const int grid = batch * kValueHeads;
    if (mode == 0) {
        decode_delta_kernel<16><<<grid, 512, 0, stream>>>(
            static_cast<const B*>(qkv), static_cast<const B*>(a), static_cast<const B*>(b),
            static_cast<const B*>(dt_bias), static_cast<const float*>(a_log),
            static_cast<const B*>(z), static_cast<const float*>(norm_w),
            static_cast<float*>(state), static_cast<B*>(out));
    } else if (mode == 1) {
        decode_delta_kernel<8><<<grid, 256, 0, stream>>>(
            static_cast<const B*>(qkv), static_cast<const B*>(a), static_cast<const B*>(b),
            static_cast<const B*>(dt_bias), static_cast<const float*>(a_log),
            static_cast<const B*>(z), static_cast<const float*>(norm_w),
            static_cast<float*>(state), static_cast<B*>(out));
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
} // namespace delta_v2
