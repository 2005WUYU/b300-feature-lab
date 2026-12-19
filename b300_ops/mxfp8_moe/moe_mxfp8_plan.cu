// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/6步】
// 背景：每个专家独立补齐128行，路由表中只记录紧凑行号。
// 前因：单块遍历所有行会把规划时间绑定到全卡的词数。
// 过程：先对至多64个专家扫描，再由多块并行生成旧行表或直接散写逆表。
// 后果：两种接口共享面板前缀、稳定降序和空专家语义，全程无需主机回读。
#include "moe_mxfp8_quant.cuh"

namespace mx {
// 【执行线程范围】单块128线程，两束各扫描32项，另两束协助填表。
// 【片上物理坐标】共享区保存每专家的面板数、起点和第一束的总长。
// 【硬件同步不变量】两次屏障依次发布总长和起点，相同块数按专家编号排序。
__global__ void build_plan(const int* ends, int* counts, int* kb, int* starts, int* table, int* desc, int E,
                           int cap) {
    __shared__ int blocks[64], first[64], carry;
    const int t = threadIdx.x, e = t & 63;
    const int m = e < E ? ends[e] - (e ? ends[e - 1] : 0) : 0;
    const int n = (m + 127) >> 7;
    int sum = n;
    if (t < 64) {
        blocks[e] = n;
        if (e < E) counts[e] = m;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int prev = __shfl_up_sync(mask, sum, d);
            if ((e & 31) >= d) sum += prev;
        }
        if (t == 31) carry = sum;
    }
    __syncthreads();
    if (t < E) {
        if (e >= 32) sum += carry;
        first[e] = kb[e] = sum - n;
        starts[e] = (sum - n) * 128;
        if (e == E - 1) kb[E] = sum;
    }
    __syncthreads();
    if (e >= E) return;
    const int start = first[e];
    for (int b = start + t / 64; b < start + n && b < cap; b += 2) table[b] = e;
    if (t >= 64) return;
    int rank = 0;
#pragma unroll
    for (int i = 0; i < 64; ++i) rank += blocks[i] > n || (blocks[i] == n && i < e);
    desc[rank] = e;
}

template <bool Direct>
// 【执行线程范围】旧接口每块处理一个面板，直接逆表每块处理两个面板。
// 【片上物理坐标】每线程对应一个补齐行，面板表给出专家及紧凑行起点。
// 【硬件同步不变量】同流规划已发布，order有效前缀中的槽唯一，跳过全部填充行。
__global__ void pad_inverse_from_order(Plan plan, const int* order, int* output, int cap) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, b = r >> 7;
    if (b >= cap || b >= plan.kb[plan.E]) return;
    const int e = plan.table[b], p = plan.first(b, e) + (r & 127);
    if (p < plan.ends[e]) output[Direct ? order[p] : p] = r;
}

// 【执行线程范围】每线程转换一个原始槽号对应的逆表项。
// 【片上物理坐标】负数保留，非负数按紧凑行号索引row_to_pad。
// 【硬件同步不变量】同流规划已完成，每个槽只有一个写者，允许原位更新。
__global__ void remap_inverse(const int* inverse, const int* row_to_pad, int* padded, int slots) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= slots) return;
    const int r = inverse[slot];
    padded[slot] = r < 0 ? r : row_to_pad[r];
}
} // namespace mx

extern "C" int build_mxfp8_plan_v2(const int* ends, int* counts, int* kb, int* pad_starts, int* table,
                                   int* desc_order, int E, int max_blocks, cudaStream_t stream) {
    if (!ends || !counts || !kb || !pad_starts || !table || !desc_order || E <= 0 || E > 64 ||
        max_blocks <= 0 || max_blocks > INT32_MAX / 128)
        return cudaErrorInvalidValue;
    mx::build_plan<<<1, 128, 0, stream>>>(ends, counts, kb, pad_starts, table, desc_order, E, max_blocks);
    return cudaGetLastError();
}

extern "C" int build_mxfp8_plan(const int* ends, int* counts, int* kb, int* pad_starts, int* row_to_pad, int* table,
                                int* desc_order, int E, int max_blocks, cudaStream_t stream) {
    if (!row_to_pad) return cudaErrorInvalidValue;
    int rc = build_mxfp8_plan_v2(ends, counts, kb, pad_starts, table, desc_order, E, max_blocks, stream);
    if (rc) return rc;
    const mx::Plan plan{ends, kb, table, E};
    mx::pad_inverse_from_order<false><<<max_blocks, 128, 0, stream>>>(plan, nullptr, row_to_pad, max_blocks);
    return cudaGetLastError();
}

extern "C" int pad_inverse_direct_v3(const int* order, const int* ends, const int* kb, const int* table,
                                     int* pad_inverse_out, int T, int E, int max_blocks, int top_k,
                                     cudaStream_t stream) {
    const mx::Plan plan{ends, kb, table, E, top_k};
    if (!plan.valid(max_blocks) || !order || !table || !pad_inverse_out || T <= 0 || T > INT32_MAX / top_k)
        return cudaErrorInvalidValue;
    const auto rc = cudaMemsetAsync(pad_inverse_out, -1, size_t(T) * top_k * sizeof(int), stream);
    if (rc != cudaSuccess) return rc;
    mx::pad_inverse_from_order<true>
        <<<(max_blocks - 1) / 2 + 1, 256, 0, stream>>>(plan, order, pad_inverse_out, max_blocks);
    return cudaGetLastError();
}

extern "C" int pad_inverse_v3(const int* inverse, const int* row_to_pad, int* pad_inverse_out, int T, int top_k,
                              cudaStream_t stream) {
    if (!inverse || !row_to_pad || !pad_inverse_out || T <= 0 || top_k <= 0 || T > INT32_MAX / top_k)
        return cudaErrorInvalidValue;
    mx::remap_inverse<<<(T * top_k - 1) / 256 + 1, 256, 0, stream>>>(inverse, row_to_pad, pad_inverse_out, T * top_k);
    return cudaGetLastError();
}

extern "C" int pad_inverse_direct(const int* order, const int* ends, const int* kb, const int* table,
                                  int* pad_inverse_out, int T, int E, int max_blocks, cudaStream_t stream) {
    return pad_inverse_direct_v3(order, ends, kb, table, pad_inverse_out, T, E, max_blocks, 8, stream);
}

extern "C" int pad_inverse(const int* inverse, const int* row_to_pad, int* pad_inverse_out, int T,
                           cudaStream_t stream) {
    return pad_inverse_v3(inverse, row_to_pad, pad_inverse_out, T, 8, stream);
}
