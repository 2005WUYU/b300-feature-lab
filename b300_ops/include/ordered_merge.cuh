// 【建议Review阅读顺序第1/3步】确定性路由归并与反派发。
// 背景：专家计算后的行已补齐，槽序与行序不同。
// 前因：两条归约各有固定加法顺序，改变次序会影响BF16舍入。
// 过程：固定宽度2048用128线程特化，其余宽度沿16列向量跨步。
// 后果：设备模板可直接由独立的兼容入口实例化。
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace b300::routing {
using BF = __nv_bfloat16;
using Vec = ulonglong4_32a;
union Values { Vec bits; BF x[16]; __device__ Values() {} };
constexpr int lanes = 128;

// 背景：基线按专家行序把FP32乘积加回原词，同词本卡通常只有两行。
// 前因：直接按Top8概率序相加会在临界值改变BF16舍入，影响后续层的路由。
// 过程：前8线程求各行的次序，负行移到末尾。全块沿行号递增读取并累加。
// 后果：重现紧凑派发的加法顺序，只有有效行产生HBM读取，无需单独排序核。
// 【执行线程范围】每词128线程，前8线程各处理一个槽，全体各处理16列。
// 【片上物理坐标】共享区8个行号与8个FP32概率，寄存器中保留16个部分和。
// 【硬件同步不变量】先写共享区，再全块同步，所有合法行号互异，负行用槽号区分。
template<int H, int top>
__global__ void ordered_merge(const Vec* rows, const int* inverse, const BF* prob,
                              const Vec* extra, Vec* dest) {
    static_assert(H == lanes * 16 && top == 8, "use gather for other dimensions");
    constexpr size_t vectors = H / 16;
    __shared__ int order[top];
    __shared__ float scale[top];
    const int t = threadIdx.x;
    if (t < top) {
        const int slot = blockIdx.x * top + t;
        const int row = inverse[slot];
        const unsigned key = row < 0 ? 0xffffff00u + t : unsigned(row);
        int pos = 0;
        #pragma unroll
        for (int j = 0; j < top; ++j) pos += __shfl_sync(0xff, key, j) < key;
        order[pos] = row;
        scale[pos] = float(prob[slot]);
    }
    __syncthreads();
    float partial[16] = {};
    #pragma unroll 1
    for (int j = 0; j < top; ++j) {
        const int row = order[j];
        if (row < 0) break;
        Values x;
        x.bits = rows[row * vectors + t];
        #pragma unroll
        for (int k = 0; k < 16; ++k) partial[k] = fmaf(float(x.x[k]), scale[j], partial[k]);
    }
    const size_t v = blockIdx.x * vectors + t;
    if (extra) {
        Values shared;
        shared.bits = extra[v];
        #pragma unroll
        for (int k = 0; k < 16; ++k) partial[k] += float(shared.x[k]);
    }
    Values y;
    #pragma unroll
    for (int k = 0; k < 16; ++k) y.x[k] = __float2bfloat16_rn(partial[k]);
    dest[v] = y.bits;
}

// 背景：同一个词可在本卡命中0至8个专家。
// 前因：零命中时没有源行，目标仍要显式清零。
// 过程：每个CTA按槽序累加，每线程只舍入一次并写连续32字节。
// 后果：每词只有一个写入块，无原子加和额外清零。
// 【执行线程范围】每词128线程各处理16列。
// 【片上物理坐标】每线程16个FP32累加器，槽号固定由0至7。
// 【硬件同步不变量】逆表由当前层生成，负行跳过，线程间列区间不重叠。
template<int H, int top>
__global__ void dispatch_bwd(const Vec* rows, const int* inverse, Vec* dx) {
    static_assert(H == lanes * 16 && top == 8, "use gather for other dimensions");
    constexpr size_t vectors = H / 16;
    float sum[16] = {};
    #pragma unroll 1
    for (int j = 0; j < top; ++j) {
        const int row = inverse[blockIdx.x * top + j];
        if (row < 0) continue;
        Values source;
        source.bits = rows[row * vectors + threadIdx.x];
        #pragma unroll
        for (int i = 0; i < 16; ++i) sum[i] += float(source.x[i]);
    }
    Values dest;
    #pragma unroll
    for (int i = 0; i < 16; ++i) dest.x[i] = __float2bfloat16_rn(sum[i]);
    dx[blockIdx.x * vectors + threadIdx.x] = dest.bits;
}

// 【执行线程范围】一个CTA负责一个词，每线程独占一串16列向量。
// 【片上物理坐标】每线程保存16个FP32和及上一行号，槽数不受Warp宽度限制。
// 【硬件同步不变量】有效行互异，归并每次选严格大于上一行的最小行，反派发依次读槽。
template<bool Weighted>
__global__ void gather(const Vec* rows, const int32_t* inverse, const BF* prob,
                       const Vec* extra, Vec* dest, int vectors, int top_k) {
    const int base = blockIdx.x * top_k;
    for (int col = threadIdx.x; col < vectors; col += blockDim.x) {
        float sum[16] = {};
        int previous = -1;
        for (int j = 0; j < top_k; ++j) {
            int slot = base + j;
            int row;
            if constexpr (Weighted) {
                row = INT32_MAX;
                for (int i = 0; i < top_k; ++i) {
                    const int next = inverse[base + i];
                    if (next > previous && next < row) {
                        row = next;
                        slot = base + i;
                    }
                }
                if (row == INT32_MAX) break;
                previous = row;
            } else {
                row = inverse[slot];
                if (row < 0) continue;
            }
            Values value;
            value.bits = rows[size_t(row) * vectors + col];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (Weighted) sum[i] = fmaf(float(value.x[i]), float(prob[slot]), sum[i]);
                else sum[i] += float(value.x[i]);
            }
        }
        const size_t v = size_t(blockIdx.x) * vectors + col;
        if (Weighted && extra) {
            Values x;
            x.bits = extra[v];
            #pragma unroll
            for (int i = 0; i < 16; ++i) sum[i] += float(x.x[i]);
        }
        Values y;
        #pragma unroll
        for (int i = 0; i < 16; ++i) y.x[i] = __float2bfloat16_rn(sum[i]);
        dest[v] = y.bits;
    }
}
} // namespace b300::routing
