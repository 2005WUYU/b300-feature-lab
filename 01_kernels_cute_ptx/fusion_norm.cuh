// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
// 背景：35B每层两次普通RMSNorm，完整注意力还要对每个头归一化及部分旋转。
// 前因：将求和换成另一棵并行树时，即使误差很小也可能改变下一层的Top8。
// 过程：按本机原生核的四个累加器与降序洗牌复现舍入，另留跨Warp归约作反例。
// 后果：在相同权重上可单独切换访存宽度、归约顺序、头部旋转和DeltaNet布局。
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace fusion {
using B = __nv_bfloat16;
using B2 = __nv_bfloat162;
using Wide = ulonglong4_32a;
struct alignas(8) Four { B2 p[2]; };
constexpr unsigned full = 0xffffffffu;
constexpr int width = 2048;
constexpr int head = 256;

// 背景：ATen对连续FP32平方值的最后一维使用四个累加器。
// 前因：在此处将四个值横向相加会打乱16次迭代的加法顺序。
// 过程：将每个BF16扩展为FP32，四个固定位置各自累加。
// 后果：QK每线程两次读取，残差每线程16次读取，共用同一棵归约树。
__device__ __forceinline__ void accumulate(float (&s)[4], Four v) {
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        float2 f = __bfloat1622float2(v.p[i]);
        s[2*i] = __fadd_rn(s[2*i], __fmul_rn(f.x, f.x));
        s[2*i+1] = __fadd_rn(s[2*i+1], __fmul_rn(f.y, f.y));
    }
}

__device__ __forceinline__ float row_sum(float (&s)[4]) {
    float v = __fadd_rn(__fadd_rn(__fadd_rn(s[0], s[1]), s[2]), s[3]);
    #pragma unroll
    for (int offset = 16; offset; offset /= 2) v += __shfl_down_sync(full, v, offset);
    return __shfl_sync(full, v, 0);
}

__device__ __forceinline__ Four scale(Four x, Four weight, float inv) {
    Four out;
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const float2 a = __bfloat1622float2(x.p[i]);
        const float2 b = __bfloat1622float2(weight.p[i]);
        out.p[i] = __floats2bfloat162_rn((a.x * inv) * (1.0f + b.x), (a.y * inv) * (1.0f + b.y));
    }
    return out;
}

__device__ __forceinline__ Four add(Four x, Four y) {
    return Four{{__hadd2(x.p[0], y.p[0]), __hadd2(x.p[1], y.p[1])}};
}

// 【执行线程范围】每个CTA一个Warp处理一个词，64行时可分布到64个SM。
// 【片上物理坐标】线程t持有四列一组的16组，列号为4t加128的倍数。
// 【硬件同步不变量】输入先做BF16残差相加，再依次执行FP32平方与归约，全Warp参与洗牌。
__global__ void warp_norm(const Four* x, const Four* y, const Four* w, Four* residual, Four* out) {
    Four local[16];
    float sum[4] = {};
    const int base = blockIdx.x * 512 + threadIdx.x;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        const int index = base + j * 32;
        local[j] = x[index];
        if (y) {
            local[j] = add(local[j], y[index]);
            residual[index] = local[j];
        }
        accumulate(sum, local[j]);
    }
    float inv = rsqrtf(row_sum(sum) * (1.0f / width) + 1.0e-6f);
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        out[base + j * 32] = scale(local[j], w[threadIdx.x + j * 32], inv);
    }
}

// 【执行线程范围】每个线程读取16个BF16，128位对照分成两轮连续加载。
// 【片上物理坐标】i指向32字节向量，窄读将每行重排为两个独立的128向量平面。
// 【硬件同步不变量】输入在发射期间只读，所有地址已核验对齐。PTX版本只替换全局加载。
template<int Mode>
__device__ __forceinline__ Wide fetch(const Wide* base, int i) {
    if constexpr (Mode == 4) {
        alignas(32) unsigned r[8];
        asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            // %0为当前线程第0与1列组成的32位输出。
            // %1为当前线程第2与3列组成的32位输出。
            // %2为当前线程第4与5列组成的32位输出。
            // %3为当前线程第6与7列组成的32位输出。
            // %4为当前线程第8与9列组成的32位输出。
            // %5为当前线程第10与11列组成的32位输出。
            // %6为当前线程第12与13列组成的32位输出。
            // %7为当前线程第14与15列组成的32位输出。
            // %8为输入的全局起始地址，按32字节对齐。
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
              "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
            : "l"(base + i) : "memory");
        return *reinterpret_cast<Wide*>(r);
    } else if constexpr (Mode == 2) {
        Wide z;
        const uint4* p = reinterpret_cast<const uint4*>(base) + (i / 128) * 256 + i % 128;
        reinterpret_cast<uint4*>(&z)[0] = p[0];
        reinterpret_cast<uint4*>(&z)[1] = p[128];
        return z;
    } else return base[i];
}

template<int Mode>
__device__ __forceinline__ void put(Wide* base, int i, Wide v) {
    if constexpr (Mode == 2) {
        uint4* dst = reinterpret_cast<uint4*>(base) + (i / 128) * 256 + i % 128;
        dst[0] = reinterpret_cast<const uint4*>(&v)[0];
        dst[128] = reinterpret_cast<const uint4*>(&v)[1];
    } else base[i] = v;
}

// 【执行线程范围】四个Warp分别累加原生四个分量的16次读数。
// 【片上物理坐标】每个Warp的第t线程轮流读取相邻四元组中属于本Warp的同一列。
// 【硬件同步不变量】发布128个部分和后，各Warp独立执行同一棵归约树，避免额外广播。
__device__ __forceinline__ float striped(const Wide* inter, float* sums) {
    const int t = threadIdx.x, lane = t % 32, slot = t / 32;
    const B* source = reinterpret_cast<const B*>(inter);
    float subtotal = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v = float(source[j * 128 + 4 * lane + slot]);
        subtotal = __fadd_rn(subtotal, __fmul_rn(v, v));
    }
    sums[t] = subtotal;
    __syncthreads();
    float s[4] = {sums[lane], sums[32+lane], sums[64+lane], sums[96+lane]};
    return rsqrtf(row_sum(s) * (1.0f / width) + 1.0e-6f);
}

// 【执行线程范围】一行128线程合计2048列，对齐32字节，读写各16个BF16。
// 【片上物理坐标】共享内存中的整行供第一个Warp按原生列序读取，另一方案只交换四份部分和。
// 【硬件同步不变量】第一次屏障使四个Warp的写入可见，第二次屏障发布唯一的倒数平方根。
template<int Mode, bool Save = false>
__global__ void tile_norm(const Wide* x, const Wide* y, const Wide* w, Wide* residual,
                          Wide* output, float* saved = nullptr) {
    __shared__ Wide inter[Mode > 0 ? 128 : 1];
    __shared__ float sums[Mode == 3 ? 128 : 1];
    __shared__ float partial[4];
    __shared__ float inv;
    int lane = threadIdx.x, index = blockIdx.x * 128 + lane;
    Wide reg = fetch<Mode>(x, index), gain = fetch<Mode>(w, lane), out;
    auto* v = reinterpret_cast<Four*>(&reg);
    if (y) {
        const Wide other = fetch<Mode>(y, index);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = add(v[i], reinterpret_cast<const Four*>(&other)[i]);
        put<Mode>(residual, index, reg);
    }
    float s[4] = {};
    float own = 0.0f;
    if constexpr (Mode == 3) {
        inter[lane] = reg;
        __syncthreads();
        own = striped(inter, sums);
    } else if constexpr (Mode > 0) {
        put<Mode>(inter, lane, reg);
        __syncthreads();
        if (lane < 32) {
            const auto* row = reinterpret_cast<const Four*>(inter);
            #pragma unroll
            for (int j = 0; j < 16; ++j) accumulate(s, row[lane + j * 32]);
            float total = row_sum(s);
            if (lane == 0) inv = rsqrtf(total * (1.0f / width) + 1.0e-6f);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) accumulate(s, v[i]);
        float local = row_sum(s);
        if (lane % 32 == 0) partial[lane / 32] = local;
        __syncthreads();
        if (lane == 0) {
            float total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
            inv = rsqrtf(total * (1.0f / width) + 1.0e-6f);
        }
    }
    if constexpr (Mode != 3) {
        __syncthreads();
        own = inv;
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
        reinterpret_cast<Four*>(&out)[i] = scale(v[i], reinterpret_cast<const Four*>(&gain)[i], own);
    put<Mode>(output, index, out);
    if constexpr (Save) {
        if (!lane) saved[blockIdx.x] = own;
    }
}

} // namespace fusion
