// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第6/6步】
// 背景：输入梯度需要按行量化，权重梯度需要按词量化并重建激活。
// 前因：改变SiLU、激活和两路导数的BF16舍入点会影响微小梯度。
// 过程：每行八线程计算，分别转置门、上投影与激活三个32×128子块。
// 后果：门和上投影保持标准前后半行顺序，随机舍入只用于梯度。
#include "moe_mxfp8_transpose.cuh"

namespace mx {
template <bool Fast> __device__ __forceinline__ float sigmoid(float x) {
    const float den = 1.f + __expf(-x);
    if constexpr (!Fast) return __frcp_rn(den);
    float sig;
    // 【执行线程范围】每线程独立计算当前门值对应的近似倒数。
    // 【片上物理坐标】分母及结果各占一个FP32寄存器。
    // 【硬件同步不变量】无跨线程依赖，严格模式在同一位置改用正确舍入倒数。
    asm volatile("rcp.approx.ftz.f32 %0, %1;"
                 : "=f"(sig) // %0为Sigmoid结果
                 : "f"(den)  // %1为一加负门值指数
    );
    return sig;
}

template <bool Fast>
__device__ __forceinline__ void swiglu(const Vec* both, const Vec* ds, int r, int col, int I, Values& dg,
                                       Values& du, Values& s) {
    const size_t off = size_t(r) * 2 * I + col;
    Values gate, up, h;
    gate.bits = both[off >> 4];
    up.bits = both[(off + I) >> 4];
    h.bits = ds[(size_t(r) * I + col) >> 4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 x = __bfloat1622float2(gate.pair[j]);
        const float a = sigmoid<Fast>(x.x), b = sigmoid<Fast>(x.y);
        const Pair silu = __floats2bfloat162_rn(x.x * a, x.y * b);
        s.pair[j] = __hmul2(silu, up.pair[j]);
        const float2 grad = __bfloat1622float2(__hmul2(h.pair[j], up.pair[j]));
        dg.pair[j] =
            __floats2bfloat162_rn(grad.x * a * (1.f + x.x * (1.f - a)), grad.y * b * (1.f + x.y * (1.f - b)));
        du.pair[j] = __hmul2(h.pair[j], silu);
    }
}

template <bool SR, bool Fast>
// 【执行线程范围】256线程负责32词×128列，每行八线程取三个256位向量。
// 【片上物理坐标】共享区三个8KiB子块分别保存dG、dU与S。
// 【硬件同步不变量】填充行不读输入，三块写完后一处屏障发布，读取后不再覆盖。
__global__ void dswiglu(const Vec* both, const Vec* ds, Plan plan, Output row, Output panel, Output active, int I,
                        uint32_t seed) {
    __shared__ Tile gate, up, act;
    const int b = blockIdx.x >> 2, start = blockIdx.x * 32, c = blockIdx.y * 128;
    if (b >= plan.kb[plan.E]) return;
    const int e = plan.table[b], r = start + threadIdx.x / 8, col = c + (threadIdx.x & 7) * 16;
    Values dg, du, s;
    if (plan.first(b, e) + (r & 127) < plan.ends[e])
        swiglu<Fast>(both, ds, r, col, I, dg, du, s);
    else
        dg.bits = du.bits = s.bits = Vec{};
    act.put(s);
    const Pair pg = peak_pair(dg), pu = peak_pair(du);
    gate.put(dg);
    up.put(du);
    write_row<SR>(dg, pg, row, r, col, 2 * I, seed);
    write_row<SR>(du, pu, row, r, col + I, 2 * I, seed);
    __syncthreads();
    read_panel<false>(act, active, start, c, I, 0);
    read_panel<SR, false, true>(gate, panel, start, c, 2 * I, seed);
    read_panel<SR, false, true>(up, panel, start, c + I, 2 * I, seed);
}
} // namespace mx

extern "C" int fused_dswiglu_mxfp8_v2(const void* both_pad_bf16, const void* ds_pad_bf16, const int* ends,
                                      const int* kb, const int* table, void* dz_row_q, void* dz_row_sf,
                                      void* dz_panel_q, void* dz_panel_sf, void* s_panel_q, void* s_panel_sf, int I,
                                      int E, int max_blocks, int use_sr, uint32_t sr_seed, int fast_rcp,
                                      cudaStream_t stream) {
    const mx::Plan plan{ends, kb, table, E};
    const mx::Output row(dz_row_q, dz_row_sf), panel(dz_panel_q, dz_panel_sf), active(s_panel_q, s_panel_sf);
    if (!plan.valid(max_blocks) || !table || !mx::aligned(both_pad_bf16) || !mx::aligned(ds_pad_bf16) ||
        !row.valid() || !panel.valid() || !active.valid() || !mx::width(I) || I / 128 > 65535)
        return cudaErrorInvalidValue;
    const auto both = (const mx::Vec*)both_pad_bf16, ds = (const mx::Vec*)ds_pad_bf16;
    const dim3 grid(4 * max_blocks, I / 128);
    if (use_sr && fast_rcp)
        mx::dswiglu<true, true><<<grid, 256, 0, stream>>>(both, ds, plan, row, panel, active, I, sr_seed);
    else if (use_sr)
        mx::dswiglu<true, false><<<grid, 256, 0, stream>>>(both, ds, plan, row, panel, active, I, sr_seed);
    else if (fast_rcp)
        mx::dswiglu<false, true><<<grid, 256, 0, stream>>>(both, ds, plan, row, panel, active, I, 0);
    else
        mx::dswiglu<false, false><<<grid, 256, 0, stream>>>(both, ds, plan, row, panel, active, I, 0);
    return cudaGetLastError();
}

extern "C" int fused_dswiglu_mxfp8(const void* both_pad_bf16, const void* ds_pad_bf16, const int* ends,
                                   const int* kb, const int* table, void* dz_row_q, void* dz_row_sf,
                                   void* dz_panel_q, void* dz_panel_sf, void* s_panel_q, void* s_panel_sf, int I,
                                   int E, int max_blocks, int use_sr, uint32_t sr_seed, cudaStream_t stream) {
    return fused_dswiglu_mxfp8_v2(both_pad_bf16, ds_pad_bf16, ends, kb, table, dz_row_q, dz_row_sf, dz_panel_q,
                                  dz_panel_sf, s_panel_q, s_panel_sf, I, E, max_blocks, use_sr, sr_seed, 1, stream);
}

// 两个独立入口均接收已补零的连续BF16矩阵[P,F]，P为行数，面板总数为P/128。
extern "C" int quantize_bf16_to_mxfp8_row(const void* x_bf16, void* q, void* sf, int P, int F, int use_sr,
                                          uint32_t sr_seed, cudaStream_t stream) {
    const mx::Output out(q, sf);
    if (!mx::aligned(x_bf16) || !out.valid() || !mx::width(P) || !mx::width(F) || F > 65535 * 512) return cudaErrorInvalidValue;
    const dim3 grid(P / 32, (F + 511) / 512);
    const auto x = (const mx::Vec*)x_bf16;
    if (use_sr)
        mx::rows<32, false, false, true><<<grid, 256, 0, stream>>>(x, nullptr, {}, out, F, sr_seed);
    else
        mx::rows<32, false, false, false><<<grid, 256, 0, stream>>>(x, nullptr, {}, out, F, 0);
    return cudaGetLastError();
}

extern "C" int quantize_bf16_to_mxfp8_panel(const void* x_bf16, void* q, void* sf, int P, int F, int use_sr,
                                            uint32_t sr_seed, cudaStream_t stream) {
    const mx::Output out(q, sf);
    if (!mx::aligned(x_bf16) || !mx::aligned(q) || !out.valid() || !mx::width(P) || !mx::width(F) || F > 65535 * 512)
        return cudaErrorInvalidValue;
    const dim3 grid(P / 32, (F + 511) / 512);
    const auto x = (const mx::Vec*)x_bf16;
    if (use_sr)
        mx::panels<false, false, true>
            <<<grid, 256, 0, stream>>>(x, nullptr, {}, {nullptr, nullptr}, out, F, sr_seed);
    else
        mx::panels<false, false, false><<<grid, 256, 0, stream>>>(x, nullptr, {}, {nullptr, nullptr}, out, F, 0);
    return cudaGetLastError();
}
