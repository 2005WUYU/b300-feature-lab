// 【建议Review阅读顺序第11/14步】
// 背景：EP4每层64个专家的BF16权重占384MiB，解码时每个专家只处理少量词。
// 前因：逐块缩放会在K循环内重复取刻度，同一专家的第9至16个词还会重复解包。
// 过程：只读原权重，按输出行量化并重排K128，每次解包供一个或两个8词片使用。
// 后果：设备端仅建片表、直接取词、门控上投影、下投影与合并，保留原BF16舍入点。
#include "decode_hmma.cuh"

namespace ep10 {
using B = __nv_bfloat16;
using Vec = ulonglong4_32a;
using Acc = decode_hmma::Acc;
constexpr int width = 2048, inner = 512, experts = 64, slots = 8, max_tokens = 512;
constexpr int threads = 128, bk = 128, row_mask = 4095, count_shift = 18;
constexpr unsigned full = 0xffffffffu;
static_assert(max_tokens * slots == row_mask + 1 && experts == 64, "FP8 row mask and local expert count must match the decode workspace");

// 背景：16列共用刻度。前因：直接乘倒数会在E4M3舍入中点改变低位。
// 过程：先取商q，再用两次融合乘加扣除q乘刻度与原数之差除以刻度。
// 后果：每线程仅求一次倒数，保留中点和负零。
__device__ __forceinline__ float normalize(float x, float s, float inv) {
    const float q = __fmul_rn(x, inv);
    return __fmaf_rn(-inv, __fmaf_rn(q, s, -x), q);
}

// 【执行线程范围】每线程独立编码或解码一对相邻K列，低列固定在低字节。
// 【片上物理坐标】输入BF16对先移至FP32高半字，解码输出占1个FP16x2寄存器。
// 【硬件同步不变量】两条转换均只操作寄存器，量化时行刻度必须已完成归约。
__device__ __forceinline__ uint16_t encode(unsigned pair, float scale, float inv) {
    const float a = normalize(__uint_as_float(pair << 16), scale, inv);
    const float b = normalize(__uint_as_float(pair & 0xffff0000u), scale, inv);
    uint16_t q;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
        : "=h"(q) // %0为低列在前的E4M3对
        : "f"(a), // %1为偶数列归一值
          "f"(b)  // %2为奇数列归一值
    );
    return q;
}
__device__ __forceinline__ unsigned unpack(uint16_t q) {
    unsigned h;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;"
        : "=r"(h) // %0为权重A片的FP16对
        : "h"(q)  // %1为相邻两列的E4M3字节
    );
    return h;
}

// 背景：每线程用ld.global.L2::256B读16个BF16，K2048占4个Warp，K512只占1个。
// 前因：HMMA中同一线程需要列0、1、8、9，再取16、17、24、25，依次推进8步。
// 过程：每8线程将8组K16转为4组32字节，地址按组号异或避免共享存储体冲突。
// 后果：每行布局为[K/128,4,8,2,2]，解码时4线程各读连续32字节，行刻度独立存放。
template<int K>
__global__ void quant_bf16_to_fp8_channel(const B* __restrict__ src, uint4* __restrict__ dst,
                                         float* __restrict__ scale) {
    __shared__ unsigned peaks[4];
    __shared__ __align__(16) unsigned words[threads / 8][4][8];
    const int t = threadIdx.x, v = blockIdx.x * threads + t, row = v / (K / 16);
    const auto raw = decode_hmma::ld256(src + v * 16);
    unsigned pair = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) pair = __vmaxu2(pair, raw.v[j] & 0x7fff7fffu);
    unsigned peak = __reduce_max_sync(full, max(pair >> 16, pair & 65535u));
    if constexpr (K == width) {
        if (t % 32 == 0) peaks[t / 32] = peak;
        __syncthreads();
        peak = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
    }
    const float s = fmaxf(__uint_as_float(peak << 16) / 448.0f, 1e-30f);
    const float inv = __frcp_rn(s);
    if (t % (K / 16) == 0) scale[row] = s;
    const int group = t / 8, swizzle = group & 3;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = encode(raw.v[j], s, inv), hi = encode(raw.v[j + 4], s, inv);
        words[group][j ^ swizzle][t % 8] = lo | (hi << 16);
    }
    __syncwarp();
    dst[v] = reinterpret_cast<const uint4*>(words)[t ^ (swizzle << 1)];
}

// 背景：512词可产生4096行，最后一行的起点4095恰用12位，计数16需5位。
// 前因：每个专家单独向上取整，空专家不占片，图重放后旧片必须失效。
// 过程：两Warp扫描片数，每专家写自己的连续区间，其余位置并行清零。
// 后果：低6位是专家，接着12位是起点，第18位起是计数，零描述字不触发访存。
__global__ void prepare_fp8_v10(const int* ends, int* work, int jobs, int bm) {
    __shared__ int totals[2];
    const int t = threadIdx.x, first = t ? ends[t - 1] : 0, end = ends[t];
    const int tiles = (end - first + bm - 1) >> (bm == 8 ? 3 : 4);
    int sum = tiles;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int left = __shfl_up_sync(full, sum, d);
        if (t % 32 >= d) sum += left;
    }
    if (t % 32 == 31) totals[t / 32] = sum;
    __syncthreads();
    b300_ptx::pdl_trigger();
    int job = sum - tiles + (t >= 32 ? totals[0] : 0);
    for (int row = first; row < end; row += bm)
        work[job++] = t | (row << 6) | (min(bm, end - row) << count_shift);
    for (int i = totals[0] + totals[1] + t; i < jobs; i += experts) work[i] = 0;
}

// 背景：K32有两步HMMA，每步4个FP16对来自两行权重的前后8列。
// 前因：第二个8词片只改变B和累加器。过程：在词片循环外解码一次A。
// 后果：BM16每4次解包发2次HMMA，BM8每4次解包发1次HMMA。
// 【执行线程范围】整个Warp经decode_fp8::mma_f16执行mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32。
// 【片上物理坐标】A片的4个寄存器对应低行、高行及这两行的后8列，两组B相距2048字节。
// 【硬件同步不变量】读前已经过块屏障，片数对整块一致，解包结果在两次乘加间不变。
template<int Tiles>
__device__ __forceinline__ void step32(Acc (&d)[Tiles], uint64_t low, uint64_t high, unsigned addr) {
    uint4 b[Tiles];
    #pragma unroll
    for (int m = 0; m < Tiles; ++m) b[m] = decode_hmma::frag_a(addr + m * 8 * bk * 2);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const unsigned l = low >> (32 * j), h = high >> (32 * j);
        const unsigned a0 = unpack(l), a1 = unpack(h), a2 = unpack(l >> 16), a3 = unpack(h >> 16);
        #pragma unroll
        for (int m = 0; m < Tiles; ++m) {
            auto& z = d[m];
            decode_fp8::mma_f16(z.a, z.b, z.c, z.d, a0, a1, a2, a3, j ? b[m].z : b[m].x, j ? b[m].w : b[m].y);
        }
    }
}

// 背景：Warp0和1计算门，Warp2和3计算对应的值，低行和高行相隔8个通道。
// 前因：两行与两个投影的刻度都可能不同。过程：各自在FP32乘刻度，再交换值。
// 后果：门和值先舍入BF16，SiLU及乘积各舍入一次，下投影直接舍入，不写无效行。
template<bool Gate, int Tiles>
__device__ __forceinline__ void finish(Acc (&d)[Tiles], float low, float high, float4* values,
                                       B* y, int row, int count, int col) {
    const int t = threadIdx.x;
    constexpr int n = Gate ? inner : width;
    #pragma unroll
    for (int m = 0; m < Tiles; ++m) {
        auto& z = d[m];
        z.a *= low; z.b *= low; z.c *= high; z.d *= high;
        if constexpr (Gate)
            if (t >= 64) values[64 * m + t - 64] = make_float4(z.a, z.b, z.c, z.d);
    }
    if constexpr (Gate) {
        __syncthreads();
        if (t >= 64) return;
    }
    #pragma unroll
    for (int m = 0; m < Tiles; ++m) {
        const int r = 8 * m + 2 * (t % 4);
        if (r >= count) continue;
        B* out = y + (row + r) * n + col;
        const auto z = d[m];
        float4 u{};
        if constexpr (Gate) u = values[64 * m + t];
        out[0] = Gate ? decode_fp8::fuse_silu_bf16(z.a, u.x) : B(z.a);
        out[8] = Gate ? decode_fp8::fuse_silu_bf16(z.c, u.z) : B(z.c);
        if (r + 1 < count) {
            out[n] = Gate ? decode_fp8::fuse_silu_bf16(z.b, u.y) : B(z.b);
            out[n + 8] = Gate ? decode_fp8::fuse_silu_bf16(z.d, u.w) : B(z.d);
        }
    }
}

// 背景：128线程每轮为8词各读16组BF16x8，BM16再取另8词。
// 前因：上投影输入按源词排列，下投影按专家行排列。无效槽的order不可读取。
// 过程：先算一次源地址，按K128双缓冲。行内16字节块号异或词号低3位。
// 后果：整Warp用4组8行地址读两步K16，下一轮覆盖另一页，块屏障保护前页。
template<bool Gate, int Tiles>
__device__ __forceinline__ void project(const uint4* x, const int* order, int desc, const Vec* w,
        const float* scale, B* y, uint4 (*page)[256], float4* values) {
    constexpr int k = Gate ? width : inner, n = Gate ? 2 * inner : width;
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const int row = (desc >> 6) & row_mask, count = desc >> count_shift;
    const int col = blockIdx.x * (Gate ? 32 : 64) + (Gate ? warp % 2 : warp) * 16 + lane / 4;
    const int channel = (desc & 63) * n + col + (Gate && warp >= 2 ? inner : 0);
    const int base = channel * (k / 32) + t % 4;
    const float low = scale[channel], high = scale[channel + 8];
    int off[Tiles];
    uint4 raw[Tiles];
    Acc d[Tiles]{};
    #pragma unroll
    for (int m = 0; m < Tiles; ++m) {
        const int r = m * 8 + t / 16;
        const int src = r >= count ? -1 : (Gate ? order[row + r] / slots : row + r);
        off[m] = src * (k / 8) + t % 16;
        raw[m] = src >= 0 ? x[off[m]] : uint4{};
    }
    const int stage = (t / 16) * 16 + ((t % 16) ^ (t / 16));
    const int frag = (lane % 8) * 16 + ((lane % 8) ^ (lane / 8));
    #pragma unroll 1
    for (int i = 0; i < k / bk; ++i) {
        const Vec a = w[base + 4 * i], c = w[base + 4 * i + 8 * (k / 32)];
        uint4* buf = page[i & 1];
        #pragma unroll
        for (int m = 0; m < Tiles; ++m) {
            using decode_fp8::bf16x2_to_f16x2;
            const uint4 v = raw[m];
            buf[128 * m + stage] = make_uint4(bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y),
                                              bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
            if (i + 1 < k / bk && off[m] >= 0) raw[m] = x[off[m] + (i + 1) * 16];
        }
        __syncthreads();
        if (i + 1 == k / bk) b300_ptx::pdl_trigger();
        const unsigned addr = unsigned(__cvta_generic_to_shared(buf + frag));
        step32(d, a.x, c.x, addr);
        step32(d, a.y, c.y, addr ^ 64);
        step32(d, a.z, c.z, addr ^ 128);
        step32(d, a.w, c.w, addr ^ 192);
    }
    finish<Gate>(d, low, high, values, y, row, count, col);
}

// 背景：片表和门控结果分别由前驱网格写入。前因：PDL触发不保证数据可见。
// 过程：所有线程等待前驱完成后才读片表，按本片行数统一选择BM8或BM16。
// 后果：尾片至多补7行，空块仍触发后继，调度无需主机读取专家计数。
template<bool Gate>
__device__ __forceinline__ void tile(const uint4* x, const int* order, const int* work,
                                     const Vec* w, const float* scale, B* y) {
    __shared__ __align__(256) uint4 page[2][256];
    __shared__ float4 values[Gate ? 128 : 1];
    b300_ptx::pdl_wait();
    const int desc = work[blockIdx.y];
    if (!desc) { b300_ptx::pdl_trigger(); return; }
    if ((desc >> count_shift) <= 8) project<Gate, 1>(x, order, desc, w, scale, y, page, values);
    else project<Gate, 2>(x, order, desc, w, scale, y, page, values);
}

__global__ void gate_up_fp8_v10(const uint4* x, const int* order, const int* work,
                                 const Vec* w, const float* scale, B* hidden) {
    tile<true>(x, order, work, w, scale, hidden);
}
__global__ void down_fp8_v10(const uint4* hidden, const int* work, const Vec* w, const float* scale, B* rows) {
    tile<false>(hidden, nullptr, work, w, scale, rows);
}

// 背景：每词2048列分8个Warp，每线程负责8列。前因：负逆索引表示其它卡的槽。
// 过程：仅从有效行取值，按8槽顺序做双路FP32乘加，最后可选加入共享专家。
// 后果：无本地行时结果是共享值或零，所有路径仅在写回时舍入BF16。
struct alignas(16) Pack { unsigned v[4]; };
__global__ void combine_fp8_v10(const Pack* rows, const int* inverse, const B* prob,
                                 const Pack* extra, Pack* out) {
    constexpr int stride = width / 8;
    const int i = blockIdx.x * 32 + threadIdx.x, first = i / stride * slots;
    float2 acc[4]{};
    if (!extra) b300_ptx::pdl_wait();
    #pragma unroll
    for (int j = 0; j < slots; ++j) {
        const int r = inverse[first + j];
        if (r < 0) continue;
        const Pack x = rows[r * stride + i % stride];
        const float p = float(prob[first + j]);
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float2& a = acc[h];
            b300_ptx::fma2(__uint_as_float(x.v[h] << 16), __uint_as_float(x.v[h] & 0xffff0000u),
                           p, p, a.x, a.y, a.x, a.y);
        }
    }
    Pack z = extra ? extra[i] : Pack{};
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float2 a = acc[h];
        if (extra) b300_ptx::add2(a.x, a.y, __uint_as_float(z.v[h] << 16),
                                  __uint_as_float(z.v[h] & 0xffff0000u), a.x, a.y);
        z.v[h] = b300_ptx::pack_bf2(a.x, a.y);
    }
    out[i] = z;
}
}  // namespace ep10

// 背景：EP8只需前32个专家。前因：两个K决定每行参与归约的Warp数。
// 过程：按矩阵形状选择编译期常量。后果：刷新无需临时全局缓冲区。
extern "C" int quant_bf16_to_fp8_channel(const ep10::B* src, uint4* dst, float* scale,
        int e, int n, int k, cudaStream_t stream) {
    using namespace ep10;
    if (!src || !dst || !scale || e < 1 || e > experts || (uintptr_t(src) | uintptr_t(dst)) % 32 ||
        uintptr_t(scale) % 4 || !((n == 2 * inner && k == width) || (n == width && k == inner)))
        return cudaErrorInvalidValue;
    // 即使调用方绕过Python直接刷新，两个写区也必须彼此独立且不覆盖任何源字节。
    const uintptr_t a = uintptr_t(src), b = uintptr_t(dst), c = uintptr_t(scale);
    const size_t bytes = e * n * k, scales = e * n * sizeof(float);
    if ((a < b + bytes && b < a + 2 * bytes) || (a < c + scales && c < a + 2 * bytes) ||
        (b < c + scales && c < b + bytes)) return cudaErrorInvalidValue;
    const int blocks = e * n * k / (threads * 16);
    if (k == width) ep10::quant_bf16_to_fp8_channel<width><<<blocks, threads, 0, stream>>>(src, dst, scale);
    else ep10::quant_bf16_to_fp8_channel<inner><<<blocks, threads, 0, stream>>>(src, dst, scale);
    return cudaGetLastError();
}

// 背景：每专家最多浪费bm减1行。前因：图捕获前需确定网格上界。
// 过程：按最坏填充发射三核，两个投影用PDL等待。后果：work至多568个整数。
extern "C" int project_ep_v10(const uint4* x, const int* order, const int* ends, int* work,
        const ep10::Vec* up, const float* us, const ep10::Vec* down, const float* ds,
        ep10::B* hidden, ep10::B* rows, int tokens, int bm, cudaStream_t stream) {
    using namespace ep10;
    if (!x || !order || !ends || !work || !up || !us || !down || !ds || !hidden || !rows ||
        tokens < 1 || tokens > max_tokens || (bm != 8 && bm != 16) ||
        (uintptr_t(up) | uintptr_t(down)) % 32 || (uintptr_t(x) | uintptr_t(hidden) | uintptr_t(rows)) % 16 ||
        (uintptr_t(order) | uintptr_t(ends) | uintptr_t(work) | uintptr_t(us) | uintptr_t(ds)) % 4)
        return cudaErrorInvalidValue;
    const int jobs = (tokens * slots + experts * (bm - 1)) / bm;
    prepare_fp8_v10<<<1, experts, 0, stream>>>(ends, work, jobs, bm);
    if (auto err = cudaGetLastError()) return err;
    auto err = b300_ptx::launch_pdl(dim3(inner / 32, jobs), threads, stream, gate_up_fp8_v10,
                                     x, order, work, up, us, hidden);
    if (err) return err;
    return b300_ptx::launch_pdl(dim3(width / 64, jobs), threads, stream, down_fp8_v10,
                                reinterpret_cast<const uint4*>(hidden), work, down, ds, rows);
}

// 背景：共享专家可能来自侧流。前因：额外依赖由调用者先等待。
// 过程：有共享值时用正常流序。后果：仅紧接下投影的合并允许PDL。
extern "C" int combine_ep_v10(const ep10::Pack* rows, const int* inverse, const ep10::B* prob,
        const ep10::Pack* extra, ep10::Pack* out, int tokens, cudaStream_t stream) {
    using namespace ep10;
    if (!rows || !inverse || !prob || !out || tokens < 1 || tokens > max_tokens ||
        (uintptr_t(rows) | uintptr_t(extra) | uintptr_t(out)) % 16 || uintptr_t(inverse) % 4 || uintptr_t(prob) % 2)
        return cudaErrorInvalidValue;
    if (!extra) return b300_ptx::launch_pdl(tokens * 8, 32, stream, combine_fp8_v10, rows, inverse, prob, extra, out);
    combine_fp8_v10<<<tokens * 8, 32, 0, stream>>>(rows, inverse, prob, extra, out);
    return cudaGetLastError();
}
