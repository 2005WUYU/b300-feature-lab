// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/6步】
// 背景：面板沿词轴每32个数共享一个刻度，输入沿特征轴连续。
// 前因：逐个交换16位元素会让多个线程同时请求同一共享存储体。
// 过程：以相邻特征对为单位异或映射到32个存储体，四线程归约两个峰值。
// 后果：每个32×128子块只占8KiB，梯度、激活和权重共用同一转置。
#pragma once
#include "moe_mxfp8_quant.cuh"

namespace mx {
// 写端每个128字节事务含八线程，每线程四个连续字，h决定四字组。
// 读端固定h和行内偏移时，j与r的第3、4位共同枚举32个存储体。
__device__ __forceinline__ int transpose_word(int r, int h, int j) {
    return r * 64 + (j / 4) * 32 + ((h << 2) ^ j ^ (r & 24));
}
struct Tile {
    alignas(16) uint32_t data[2048];
    __device__ __forceinline__ void put(const Values& v) {
        const int r = threadIdx.x >> 3, h = threadIdx.x & 7;
#pragma unroll
        for (int j = 0; j < 8; j += 4)
            *reinterpret_cast<uint4*>(data + transpose_word(r, h, j)) =
                make_uint4(v.word[j], v.word[j + 1], v.word[j + 2], v.word[j + 3]);
    }
    __device__ __forceinline__ void get(Values& v) const {
        const int h = threadIdx.x >> 5, j = (threadIdx.x >> 2) & 7;
        const int start = (threadIdx.x & 3) * 8;
        const int base = transpose_word(start, h, j);
#pragma unroll
        for (int i = 0; i < 8; ++i) v.word[i] = data[base + i * 64];
    }
};

template <bool Clean> __device__ __forceinline__ Pair panel_peak(Values& v) {
    Packed p, other;
    p.bf = peak_pair<Clean>(v);
#pragma unroll
    for (int d = 1; d <= 2; d *= 2) {
        other.u = __shfl_xor_sync(mask, p.u, d);
        p.bf = __hmax2(p.bf, other.bf);
    }
    return p.bf;
}

template <bool SR, int J>
__device__ __forceinline__ void write_eight(const Values& v, Output out, size_t off, uint32_t seed, Scale scale) {
    const unsigned a = encode4<SR, true>(v.at(J), v.at(J + 2), v.at(J + 4), v.at(J + 6), off, seed, scale);
    const unsigned b =
        encode4<SR, true>(v.at(J + 8), v.at(J + 10), v.at(J + 12), v.at(J + 14), off + 4, seed, scale);
    *reinterpret_cast<uint2*>(out.q + off) = make_uint2(a, b);
}

// 面板数据为[B,F,128]，权重转置为[E,K,N]，两者都按SWIZZLE_32_4_4写刻度。
// 调用者在写完共享区后全块同步，复用前须再次同步。
template <bool SR, bool Weight = false, bool Clean = false>
__device__ __forceinline__ void read_panel(const Tile& tile, Output out, int r, int c, int F, uint32_t seed,
                                           int N = 0) {
    Values v;
    tile.get(v);
    Packed p;
    p.bf = panel_peak<Clean>(v);
    const float x = __uint_as_float(p.u << 16), y = __uint_as_float(p.u & 0xffff0000);
    const unsigned sf2 = ptx_cvt_ue8m0_rp(x * (1.f / 448.f), y * (1.f / 448.f));
    const Scale lo(x, sf2), hi(y, sf2 >> 8);
    const int f = c + (threadIdx.x >> 2) * 2, t = (threadIdx.x & 3) * 8;
    const int b = r >> 7;
    const size_t off = Weight ? size_t(f) * N + r + t : panel_data_offset(b, f, (r & 127) + t, F);
    const Pair inv = __floats2bfloat162_rn(lo.inv, hi.inv);
#pragma unroll
    for (int i = 0; i < 8; ++i) v.pair[i] = __hmul2(v.pair[i], inv);
    write_eight<SR, 0>(v, out, off, seed, lo);
    write_eight<SR, 1>(v, out, off + (Weight ? N : 128), seed, hi);
    if (t < 16) {
        const size_t sf = Weight ? sf_row_offset(f, r >> 5, N >> 5) : panel_sf_offset(b, f, r >> 5, F);
        out.sf[sf + 2 * t] = t ? hi.sf : lo.sf;
    }
}

template <bool Routed, bool Dual, bool SR, int Fixed = 0, bool Eight = true>
// 【执行线程范围】每CTA覆盖32词×512列，复用一次槽查询，末段按128列处理。
// 【片上物理坐标】行内八线程沿特征递增，转置后四线程沿词轴递增。
// 【硬件同步不变量】双缓冲交替使用，下一块发布屏障也保证上一块所有读者已退出。
__global__ __launch_bounds__(256, (Fixed ? 8 : 4)) void panels(const Vec* x, const int* order, Plan plan,
                                                               Output row, Output panel, int width, uint32_t seed) {
    __shared__ Tile sm[2];
    const int F = Fixed ? Fixed : width;
    const int b = blockIdx.x >> 2, start = blockIdx.x * 32, r = start + threadIdx.x / 8;
    int src = r;
    if constexpr (Routed) {
        if (b >= plan.kb[plan.E]) return;
        const int e = plan.table[b], p = plan.first(b, e) + (r & 127);
        src = p < plan.ends[e] ? plan.token<Eight>(order[p]) : -1;
    }
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
        const int c = blockIdx.y * 512 + i * 128, col = c + (threadIdx.x & 7) * 16;
        if (!Fixed && c >= F) break;
        Values v;
        v.bits = src >= 0 ? x[size_t(src) * (F >> 4) + (col >> 4)] : Vec{};
        Tile& tile = sm[i & 1];
        if constexpr (Dual) {
            const Pair peak = peak_pair(v);
            tile.put(v);
            write_row<false>(v, peak, row, r, col, F, 0);
        } else
            tile.put(v);
        __syncthreads();
        read_panel<SR, false, Dual>(tile, panel, start, c, F, seed);
    }
}
} // namespace mx
