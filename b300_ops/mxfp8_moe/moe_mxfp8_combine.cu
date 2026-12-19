// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第5/6步】
// 背景：合并反向同时产生路由概率梯度及两种方向的专家输出梯度。
// 前因：概率内积依赖未舍入的梯度，跨块原子加法又会改变求和顺序。
// 过程：按512列切分，每段独占一行工作区，末核按固定顺序相加后舍入。
// 后果：槽位未命中时梯度为零，旧接口由同一块顺序归并各段。
#include "moe_mxfp8_transpose.cuh"

namespace mx {
// 先在寄存器内交错累加四组，避免连续16次依赖同一个累加器。
__device__ __forceinline__ float gradient(Values& g, const Values& y, Pair scale) {
    float sum[4] = {};
#pragma unroll
    for (int j = 0; j < 16; ++j) sum[j & 3] = fmaf(g.at(j), y.at(j), sum[j & 3]);
#pragma unroll
    for (int j = 0; j < 8; ++j) g.pair[j] = __hmul2(g.pair[j], scale);
    return (sum[0] + sum[2]) + (sum[1] + sum[3]);
}

template <bool SR, bool Direct, int Fixed, bool Eight>
// 【执行线程范围】有工作区时每CTA处理32行×512列，无工作区时同块依次处理全部列，八线程合作处理一行的128列子块。
// 【片上物理坐标】共享区保存舍入后的dY，寄存器保存未乘概率的FP32内积。
// 【硬件同步不变量】无效行写零并参与转置，相邻两次发布屏障隔开同一缓冲区的读写，每段每槽仅一个写者。
__global__ __launch_bounds__(256, (!SR && Fixed ? 6 : 4)) void combine(const Vec* dy, const Vec* out,
                                                                       const int* order, Plan plan, const BF* prob,
                                                                       BF* dp, float* partial, Output row,
                                                                       Output panel, int width, int slots,
                                                                       uint32_t seed) {
    const int H = Fixed ? Fixed : width;
    __shared__ Tile sm[2];
    const int b = blockIdx.x >> 2, start = blockIdx.x * 32, r = start + threadIdx.x / 8;
    if (b >= plan.kb[plan.E]) return;
    const int e = plan.table[b], p = plan.first(b, e) + (r & 127);
    const int slot = p < plan.ends[e] ? order[p] : -1;
    const Pair scale = __bfloat162bfloat162(slot >= 0 ? prob[slot] : BF(0.f));
    const int lane = threadIdx.x & 7;
    // 仅在固定宽度的最近舍入路径使用局部地址，随机舍入计数器需要全局偏移。
    constexpr bool Local = Fixed && Direct && !SR;
    constexpr bool Prefetch = Fixed && !Direct && !SR;
    constexpr int Unroll = Local ? 2 : 1;
    if constexpr (Local) {
        panel.q += size_t(b) * 128 * H;
        panel.sf += size_t(b) * 4 * H;
        row.q += size_t(b) * 128 * H;
        row.sf += size_t(b) * 4 * H;
    }
    float total = 0.f;
    // H大于2048时仍只占四段工作区，按相同段号循环处理剩余列。
    const int limit = Fixed && !Direct ? blockIdx.y * 512 + 512 : H;
#pragma unroll 1
    for (int c = blockIdx.y * 512; c < limit; c += Direct ? 512 : 2048) {
        float dot = 0.f;
        const size_t ix = size_t(plan.token<Eight>(slot)) * (H >> 4) + (c >> 4) + lane;
        const size_t iy = size_t(r) * (H >> 4) + (c >> 4) + lane;
        Vec gx{}, yx{};
        if (Prefetch && slot >= 0) {
            gx = dy[ix];
            yx = out[iy];
        }
#pragma unroll Unroll
        for (int i = 0; i < 512 && (Fixed || c + i < H); i += 128) {
            const int col = c + i + lane * 16;
            Values g, y;
            g.bits = Vec{};
            if (slot >= 0) {
                if constexpr (Prefetch) {
                    g.bits = gx;
                    y.bits = yx;
                    if (i < 384) {
                        gx = dy[ix + (i >> 4) + 8];
                        yx = out[iy + (i >> 4) + 8];
                    }
                } else {
                    g.bits = dy[size_t(plan.token<Eight>(slot)) * (H >> 4) + (col >> 4)];
                    y.bits = out[size_t(r) * (H >> 4) + (col >> 4)];
                }
                dot += gradient(g, y, scale);
            }
            Tile& tile = sm[(i >> 7) & 1];
            const Pair peak = peak_pair(g);
            tile.put(g);
            write_row<SR>(g, peak, row, Local ? r & 127 : r, col, H, seed);
            __syncthreads();
            read_panel<SR, false, true>(tile, panel, Local ? start & 127 : start, c + i, H, seed);
        }
        total += dot;
    }
#pragma unroll
    for (int d = 4; d; d >>= 1) total += __shfl_down_sync(mask, total, d, 8);
    if (!lane && slot >= 0) {
        if constexpr (Direct)
            dp[slot] = __float2bfloat16_rn(total);
        else
            partial[size_t(blockIdx.y) * slots + slot] = total;
    }
}

// 【执行线程范围】每线程归并一个槽的四个部分和。
// 【片上物理坐标】工作区按段优先连续存放FP32，最后仅一次转换到BF16。
// 【硬件同步不变量】同流清零和分段计算已完成，未命中槽的四项均为零。
__global__ void finish_dp(const float* partial, BF* dp, size_t slots) {
    const size_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= slots) return;
    const float lo = partial[t] + partial[slots + t];
    const float hi = partial[2 * slots + t] + partial[3 * slots + t];
    dp[t] = __float2bfloat16_rn(lo + hi);
}

template <bool Direct, int Fixed, bool Eight>
int launch_combine(const Vec* dy, const Vec* out, const int* order, Plan plan, const BF* prob, BF* dp, float* tmp,
                   Output row, Output panel, int H, int slots, int cap, bool sr, uint32_t seed,
                   cudaStream_t stream) {
    const dim3 grid(4 * cap, Direct ? 1 : (H >= 2048 ? 4 : (H + 511) / 512));
    if (sr)
        combine<true, Direct, Fixed, Eight>
            <<<grid, 256, 0, stream>>>(dy, out, order, plan, prob, dp, tmp, row, panel, H, slots, seed);
    else
        combine<false, Direct, Fixed, Eight>
            <<<grid, 256, 0, stream>>>(dy, out, order, plan, prob, dp, tmp, row, panel, H, slots, 0);
    return cudaGetLastError();
}
} // namespace mx

extern "C" int fused_combine_bwd_mxfp8_v3(const void* dy_tok_bf16, const void* out_pad_bf16, const int* order,
                                          const int* ends, const int* kb, const int* table, const void* prob_bf16,
                                          void* dp_bf16, float* dp_partial_f32, void* dy_row_q, void* dy_row_sf,
                                          void* dy_panel_q, void* dy_panel_sf, int T, int H, int E, int max_blocks,
                                          int top_k, int use_sr, uint32_t sr_seed, cudaStream_t stream) {
    const mx::Plan plan{ends, kb, table, E, top_k};
    const mx::Output row(dy_row_q, dy_row_sf), panel(dy_panel_q, dy_panel_sf);
    if (!plan.valid(max_blocks) || !table || !order || !prob_bf16 || !dp_bf16 || T <= 0 ||
        !mx::aligned(dy_tok_bf16) || !mx::aligned(out_pad_bf16) || !row.valid() || !panel.valid() ||
        !mx::width(H) || H > 65535 * 512 || T > INT32_MAX / top_k || uintptr_t(dp_partial_f32) % 4)
        return cudaErrorInvalidValue;
    const auto dy = (const mx::Vec*)dy_tok_bf16, out = (const mx::Vec*)out_pad_bf16;
    const auto prob = (const mx::BF*)prob_bf16;
    const int slots = T * top_k;
    auto dp = (mx::BF*)dp_bf16;
    auto tmp = dp_partial_f32;
    const size_t bytes = size_t(slots) * (tmp ? 4 * sizeof(float) : sizeof(mx::BF));
    int rc = cudaMemsetAsync(tmp ? (void*)tmp : dp_bf16, 0, bytes, stream);
    if (rc != cudaSuccess) return rc;
    const auto direct = H == 2048 ? mx::launch_combine<true, 2048, true> : mx::launch_combine<true, 0, true>;
    const auto planes = H == 2048 ? mx::launch_combine<false, 2048, true> : mx::launch_combine<false, 0, true>;
    const auto run = top_k == 8 ? (tmp ? planes : direct)
                                : (tmp ? mx::launch_combine<false, 0, false> : mx::launch_combine<true, 0, false>);
    rc = run(dy, out, order, plan, prob, dp, tmp, row, panel, H, slots, max_blocks, use_sr, sr_seed, stream);
    if (!tmp || rc != cudaSuccess) return rc;
    mx::finish_dp<<<(slots - 1) / 256 + 1, 256, 0, stream>>>(tmp, dp, slots);
    return cudaGetLastError();
}

extern "C" int fused_combine_bwd_mxfp8_v2(const void* dy_tok_bf16, const void* out_pad_bf16, const int* order,
                                          const int* ends, const int* kb, const int* table, const void* prob_bf16,
                                          void* dp_bf16, float* dp_partial_f32, void* dy_row_q, void* dy_row_sf,
                                          void* dy_panel_q, void* dy_panel_sf, int T, int H, int E, int max_blocks,
                                          int use_sr, uint32_t sr_seed, cudaStream_t stream) {
    return fused_combine_bwd_mxfp8_v3(dy_tok_bf16, out_pad_bf16, order, ends, kb, table, prob_bf16, dp_bf16,
                                      dp_partial_f32, dy_row_q, dy_row_sf, dy_panel_q, dy_panel_sf, T, H, E,
                                      max_blocks, 8, use_sr, sr_seed, stream);
}

extern "C" int fused_combine_bwd_mxfp8(const void* dy_tok_bf16, const void* out_pad_bf16, const int* order,
                                       const int* ends, const int* kb, const int* table, const void* prob_bf16,
                                       void* dp_bf16, void* dy_row_q, void* dy_row_sf, void* dy_panel_q,
                                       void* dy_panel_sf, int T, int H, int E, int max_blocks, int use_sr,
                                       uint32_t sr_seed, cudaStream_t stream) {
    return fused_combine_bwd_mxfp8_v2(dy_tok_bf16, out_pad_bf16, order, ends, kb, table, prob_bf16, dp_bf16,
                                      nullptr, dy_row_q, dy_row_sf, dy_panel_q, dy_panel_sf, T, H, E, max_blocks,
                                      use_sr, sr_seed, stream);
}
