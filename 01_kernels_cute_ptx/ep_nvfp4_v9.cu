// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/4步】
// 背景：64词解码在每卡最多产生512行，两个投影共用8行专家片。
// 前因：原路径用一次派发和每个列块单独查找确定输入，再由64个块串行查8槽。
// 过程：读取设备片表，直接取源词，按原K序执行HMMA，每个词分4个块保序合并。
// 后果：仅更换解码图节点，不增加权重副本或改变上投影、激活和下投影舍入。
#include <cuda_fp8.h>
#include <cuda_pipeline.h>
#include "ep_nvfp4_math.cuh"
#include "ep_tiles_v9.cuh"
#include "decode_hmma.cuh"

namespace ep9 {
using Vec = ulonglong4_32a;
using B = __nv_bfloat16;
using Acc = decode_hmma::Acc;
using namespace ep_tiles;
constexpr int width = 2048, inner = 512, bk = 256, threads = 128;
constexpr int segments = bk / 16, vectors = width / 16;
constexpr unsigned mask = 0xffffffffu;

// 背景：未用DSMEM的布局仅有64个结束偏移。前因：上投影仍需要片表。
// 过程：两个Warp扫描总行数和片数，向后继网格发送PDL信号。
// 后果：保留旧路由入口，独立布局基准必须计入此核的耗时。
__global__ void prepare_v9(const int* ends, int* work) {
    __shared__ int totals[2];
    const int t = threadIdx.x, lane = t % 32;
    const int count = ends[t] - (t ? ends[t-1] : 0);
    int sum = term(count);
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int prior = __shfl_up_sync(mask, sum, d);
        if (lane >= d) sum += prior;
    }
    if (lane == 31) totals[t / 32] = sum;
    __syncthreads();
    b300_ptx::pdl_trigger();
    emit(work, t, count, sum + (t >= 32 ? totals[0] : 0), (totals[0] + totals[1]) >> 16);
}

// 背景：一条激活向量分成两次16字节拷贝。前因：常驻8个寄存器会压缩权重预取空间。
// 过程：每线程仅复制自身合法向量，提交后与当前页的HMMA交错。
// 后果：同线程等待后再做原BF16夹紧与转换，空行不访问全局地址。
__device__ __forceinline__ void fetch(Vec* raw, const Vec* x, int off, bool valid) {
    if (valid) {
        const auto* src = reinterpret_cast<const uint4*>(x + off);
        auto* dst = reinterpret_cast<uint4*>(raw + threadIdx.x);
        __pipeline_memcpy_async(dst, src, 16);
        __pipeline_memcpy_async(dst + 1, src + 1, 16);
    }
    __pipeline_commit();
}

// 背景：每线程16个BF16占32字节。前因：线程按连续段写，张量核按8词读。
// 过程：将两半各8个FP16放入相隔16个uint4的位置，段号低3位异或词号。
// 后果：同一组8线程写入8个不同的16字节地址，读相同K时也分散到8组存储体。
__device__ __forceinline__ void stage(uint4* dst, Vec v, bool valid) {
    const int t = threadIdx.x, r = t / segments;
    const int i = r * 2 * segments + ((t % segments) ^ r);
    uint4 lo{}, hi{};
    if (valid) {
        using ep4::bf16x2_to_f16x2;
        lo = make_uint4(bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.x >> 32),
                        bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.y >> 32));
        hi = make_uint4(bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.z >> 32),
                        bf16x2_to_f16x2(v.w), bf16x2_to_f16x2(v.w >> 32));
    }
    dst[i] = lo;
    dst[i + segments] = hi;
}

// 背景：一个uint32包含连续4个刻度。前因：HMMA每步使用其中1个。
// 过程：分别展开低或高两个E4M3为FP16，后续乘法复用低半或高半。
// 后果：每行每64个K仅需两次刻度解码。
__device__ __forceinline__ __half2 scales(unsigned sf, int pair) {
    return static_cast<__half2>(__nv_cvt_fp8x2_to_halfraw2(uint16_t(sf >> (16 * pair)), __NV_E4M3));
}

// 背景：每4个相邻线程共同计算同一对输出行，每行64个K有32字节。
// 前因：按线程独占32字节再逐字广播需要额外64次SHFL才能处理256个K。
// 过程：同组仅读同一地址，各自以PRMT选择字节，按原顺序解码每16个K。
// 后果：每个K64有4次HMMA，不改变K维求和顺序或权重排布。
__device__ __forceinline__ void step64(Acc& d, Vec lo, Vec hi, unsigned sl, unsigned sh, unsigned addr) {
    const unsigned long long l[4] = {lo.x, lo.y, lo.z, lo.w}, h[4] = {hi.x, hi.y, hi.z, hi.w};
    const int byte = threadIdx.x & 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        // 【执行线程范围】整Warp按8线程一组提供四个8乘8矩阵的行首。
        // 【片上物理坐标】连续两步K16的前后8列按次序进入四个32位寄存器。
        // 【硬件同步不变量】块内屏障之后方可读取，下一轮写入另一页。
        const uint4 b = decode_hmma::frag_a(addr ^ (p * 32));
        const __half2 ls = scales(sl, p), hs = scales(sh, p);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int k = 2 * p + j;
            const __half2 a = __half2half2(j ? ls.y : ls.x), c = __half2half2(j ? hs.y : hs.x);
            const auto a0 = ep4::cvt_e2m1_scaled(l[k], byte, a);
            const auto a1 = ep4::cvt_e2m1_scaled(h[k], byte, c);
            const auto a2 = ep4::cvt_e2m1_scaled(l[k] >> 32, byte, a);
            const auto a3 = ep4::cvt_e2m1_scaled(h[k] >> 32, byte, c);
            ep4::mma_f16(d.a, d.b, d.c, d.d, a0, a1, a2, a3, j ? b.z : b.x, j ? b.w : b.y);
        }
    }
}

// 背景：每线程有2个输出行与2个词。前因：门控需要另半块相同位置的值。
// 过程：上投影先写独立共享区，门控按原函数做两次BF16舍入。下投影直接写回。
// 后果：仅写真实词且共享区与激活不重叠，省去复用前的额外块屏障。
template<bool Up>
__device__ __forceinline__ void store(Acc d, float gain, float4* values, B* y, int m, int count, int col) {
    const int t = threadIdx.x, r = (t & 3) * 2;
    constexpr int n = Up ? inner : width;
    float4 u{};
    if constexpr (Up) {
        if (t >= 64) values[t-64] = make_float4(d.a * gain, d.b * gain, d.c * gain, d.d * gain);
        __syncthreads();
        if (t >= 64) return;
        u = values[t];
    }
    if (r < count) {
        B* row = y + (m + r) * n + col;
        row[0] = Up ? ep4::fuse_silu_bf16(d.a * gain, u.x) : __float2bfloat16_rn(d.a * gain);
        row[8] = Up ? ep4::fuse_silu_bf16(d.c * gain, u.z) : __float2bfloat16_rn(d.c * gain);
        if (r + 1 < count) {
            row[n] = Up ? ep4::fuse_silu_bf16(d.b * gain, u.y) : __float2bfloat16_rn(d.b * gain);
            row[n+8] = Up ? ep4::fuse_silu_bf16(d.d * gain, u.w) : __float2bfloat16_rn(d.d * gain);
        }
    }
}

// 背景：另一种方案让4线程各取不重叠的32字节，再按原K序广播。
// 前因：同址读减少SHFL但增加LDG指令。过程：仅切换权重分发。
// 后果：可在相同片表和激活流水上比较两种发射开销。
__device__ __forceinline__ Vec exchange(Vec v, int s) {
    return Vec{__shfl_sync(mask, v.x, s, 4), __shfl_sync(mask, v.y, s, 4),
               __shfl_sync(mask, v.z, s, 4), __shfl_sync(mask, v.w, s, 4)};
}

// 背景：64词解码每片最多8行，32列门控和值或64列下投影共用一次激活转换。
// 前因：每个片从order取源词，下一段的激活可在当前段乘加时预取。
// 过程：首对权重与刻度先行，后续读和16次有序HMMA交错。片表第19位表示续片。
// 后果：热专家最多处理8片，首轮空块不读权重，末段提前释放后继网格。
template<bool Up, bool Coop>
__global__ __launch_bounds__(threads, 8) void project_v9(
        const Vec* __restrict__ x, const int* __restrict__ order, const int* work,
        const Vec* __restrict__ w, const uint4* __restrict__ sf, const float* __restrict__ gains,
        B* __restrict__ y) {
    constexpr int k = Up ? width : inner, n = Up ? 2 * inner : width, steps = k / bk;
    __shared__ __align__(256) uint4 page[2][bm * 2 * segments];
    __shared__ Vec raw[threads];
    __shared__ float4 values[Up ? 64 : 1];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int col = blockIdx.x * (Up ? 32 : 64) + (Up ? warp % 2 : warp) * 16 + lane / 4;
    const int wcol = col + (Up && warp >= 2 ? inner : 0);
    const int row = t / segments, lrow = lane % 8;
    const int frag = lrow * 2 * segments + ((lane / 8) & 1) * segments + (lrow ^ (lane / 16));
    // 背景：上投影依赖路由表，下投影仅依赖新激活。前因：二者等待位置不同。
    // 过程：上投影所有块先等待路由，才可触发下投影。后果：下投影可先读路由表。
    if constexpr (Up) b300_ptx::pdl_wait();
    int job = blockIdx.y;
    #pragma unroll 1
    while (true) {
        const int desc = work[job];
        if constexpr (!Up) { if (job < groups) b300_ptx::pdl_wait(); }
        if (!desc) { b300_ptx::pdl_trigger(); return; }
        const int e = desc & 63, m = (desc >> 6) & 511, count = (desc >> 15) & 15;
        const int base = (e * n + wcol) * steps;
        const bool valid = row < count;
        const int src = Up ? (valid ? order[m + row] / slots : 0) : m + row;
        const int off = src * (k / 16) + t % segments;
        const float gain = gains[e];
        fetch(raw, x, off, valid);
        Acc d{};
        #pragma unroll 1
        for (int i = 0; i < steps; ++i) {
            const int low = base + i, high = low + 8 * steps;
            const int part = Coop ? (t & 3) : 0;
            const Vec first = w[4 * low + part], second = w[4 * high + part];
            const auto* scales32 = reinterpret_cast<const uint32_t*>(sf);
            const unsigned l = scales32[4 * low + (t & 3)], h = scales32[4 * high + (t & 3)];
            uint4* buf = page[i & 1];
            __pipeline_wait_prior(0);
            stage(buf, valid ? raw[t] : Vec{}, valid);
            __syncthreads();
            if (i + 1 < steps) {
                fetch(raw, x, off + (i + 1) * segments, valid);
            } else if (!(desc & more)) b300_ptx::pdl_trigger();
            const unsigned a = unsigned(__cvta_generic_to_shared(buf + frag));
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const Vec lo = Coop ? exchange(first, s) : (s == 0 ? first : w[4 * low + s]);
                const Vec hi = Coop ? exchange(second, s) : (s == 0 ? second : w[4 * high + s]);
                const unsigned sl = __shfl_sync(mask, l, s, 4), sh = __shfl_sync(mask, h, s, 4);
                step64(d, lo, hi, sl, sh, a ^ (s * 64));
            }
        }
        store<Up>(d, gain, values, y, m, count, col);
        if (!(desc & more)) return;
        __syncthreads();
        job += groups;
    }
}

// 背景：一条32字节向量含8对BF16。前因：直接强转改变高半字位置。
// 过程：先从64位字分出第i对，再把各半字移至FP32高位。
// 后果：与逐个BF16转FP32一致，后续成对运算不跨列累加。
__device__ __forceinline__ float2 pair(Vec v, int i) {
    const unsigned long long words[] = {v.x, v.y, v.z, v.w};
    const unsigned a = words[i / 2] >> (32 * (i % 2));
    return make_float2(__uint_as_float(a << 16), __uint_as_float(a & 0xffff0000u));
}

// 背景：每词128向量原来集中在1个CTA，8个槽位依次发出加载。
// 前因：逆表和概率来自路由，只有专家行依赖下投影。共享结果要等独立流。
// 过程：每Warp读一个词的32向量，先整行读逆表与概率，等PDL后并发取有效行。
// 后果：256个CTA分布在全卡，FFMA2严格按槽序，最后可选加共享结果并舍入一次。
template<bool Shared, bool Wait = false>
__global__ void combine_v9(const Vec* __restrict__ rows, const Vec* inverse,
        const uint4* prob, const Vec* __restrict__ extra, Vec* __restrict__ out) {
    const int i = blockIdx.x * 32 + threadIdx.x, token = blockIdx.x / 4;
    const Vec map = inverse[token];
    const unsigned long long ids[4] = {map.x, map.y, map.z, map.w};
    const uint4 p = prob[token];
    const unsigned ps[4] = {p.x, p.y, p.z, p.w};
    int idx[slots];
    #pragma unroll
    for (int j = 0; j < slots; ++j) idx[j] = int(ids[j / 2] >> (32 * (j & 1)));
    if constexpr (Wait) b300_ptx::pdl_wait();
    Vec data[slots], value{};
    if constexpr (Shared) value = extra[i];
    #pragma unroll
    for (int j = 0; j < slots; ++j) {
        if (idx[j] >= 0) data[j] = rows[idx[j] * vectors + (i & (vectors - 1))];
    }
    float2 acc[8] = {};
    #pragma unroll
    for (int j = 0; j < slots; ++j) {
        if (idx[j] < 0) continue;
        const float scale = __uint_as_float((j & 1) ? ps[j / 2] & 0xffff0000u : ps[j / 2] << 16);
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float2 v = pair(data[j], q);
            float2& a = acc[q];
            b300_ptx::fma2(v.x, v.y, scale, scale, a.x, a.y, a.x, a.y);
        }
    }
    unsigned long long result[4] = {};
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        float2 a = acc[q];
        if constexpr (Shared) {
            const float2 v = pair(value, q);
            b300_ptx::add2(a.x, a.y, v.x, v.y, a.x, a.y);
        }
        result[q / 2] |= uint64_t(b300_ptx::pack_bf2(a.x, a.y)) << (32 * (q & 1));
    }
    out[i] = Vec{result[0], result[1], result[2], result[3]};
}
}  // namespace ep9

// 背景：仅接受64词和固定线性布局。前因：向量读要求32字节对齐。
// 过程：传入ends时从已有布局建片表，空指针表示前一簇核已负责填表。
// 后果：两个PDL投影之间无主机同步，输出仍为专家行，调用者可核验中间结果。
extern "C" int project_ep_v9(const ep9::Vec* x, const int* order, const int* ends, int* work,
        const ep9::Vec* up, const uint4* us, const float* ug, const ep9::Vec* down, const uint4* ds,
        const float* dg, ep9::Vec* hidden, ep9::Vec* rows, int coop, cudaStream_t stream) {
    if (unsigned(coop) > 1 || !x || !order || !work || !up || !us || !ug || !down || !ds || !dg || !hidden || !rows ||
        ((uintptr_t(x) | uintptr_t(up) | uintptr_t(down) | uintptr_t(hidden) | uintptr_t(rows)) % 32) ||
        ((uintptr_t(us) | uintptr_t(ds)) % 16) ||
        ((uintptr_t(order) | uintptr_t(ends) | uintptr_t(work) | uintptr_t(ug) | uintptr_t(dg)) % 4))
        return cudaErrorInvalidValue;
    if (ends) {
        ep9::prepare_v9<<<1, ep_tiles::experts, 0, stream>>>(ends, work);
        if (auto err = cudaGetLastError()) return err;
    }
    using namespace ep9;
    auto err = b300_ptx::launch_pdl(dim3(inner / 32, groups), threads, stream,
        coop ? project_v9<true, true> : project_v9<true, false>,
        x, order, work, up, us, ug, reinterpret_cast<B*>(hidden));
    if (err) return err;
    return b300_ptx::launch_pdl(dim3(width / 64, groups), threads, stream,
        coop ? project_v9<false, true> : project_v9<false, false>,
        hidden, static_cast<const int*>(nullptr), work, down, ds, dg, reinterpret_cast<B*>(rows));
}

// 背景：共享专家只由4卡中的1卡计算。前因：该卡等待侧流或在主流单独计算。
// 过程：有共享值时用正常流序，另外3卡紧邻下投影并通过PDL等待。
// 后果：下投影完成前不读其输出，跨流结果在合并前必须已经就绪。
extern "C" int combine_ep_v9(const ep9::Vec* rows, const ep9::Vec* inverse, const uint4* prob,
        const ep9::Vec* extra, ep9::Vec* dest, int tokens, cudaStream_t stream) {
    if ((tokens != ep_tiles::tokens && tokens != 1160) || !rows || !inverse || !prob || !dest || uintptr_t(prob) % 16 ||
        ((uintptr_t(rows) | uintptr_t(inverse) | uintptr_t(extra) | uintptr_t(dest)) % 32))
        return cudaErrorInvalidValue;
    const int grid = tokens * 4;
    if (!extra && tokens == ep_tiles::tokens)
        return b300_ptx::launch_pdl(grid, 32, stream, ep9::combine_v9<false, true>, rows, inverse, prob, extra, dest);
    if (!extra) ep9::combine_v9<false><<<grid, 32, 0, stream>>>(rows, inverse, prob, extra, dest);
    else ep9::combine_v9<true><<<grid, 32, 0, stream>>>(rows, inverse, prob, extra, dest);
    return cudaGetLastError();
}
