// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
// 背景：35B单步解码每层做两次四卡归约后立即执行残差相加与RMSNorm，共2480次。
// 前因：分离发射parallel_sum与tile_norm多出一次中间全局写回与核发射开销。
// 过程：将V5逐字带代号发布与行轮换保序相加直接经共享内存汇入前128线程归一化。
// 后果：单核产出更新残差与归一化输出且与V5逐位一致，同时提供多播和纯单播两种模式。
#include "fusion_norm.cuh"
#include "nvlink_sync.cuh"

namespace v6 {
using Packet = unsigned long long;
constexpr int kPlane = 64 * 1024;

// 【执行线程范围】每块全部1024线程各自发布2个BF16与32位设备代号。
// 【片上物理坐标】多播模式写本卡来源分区，单播模式直接写其余三卡对应槽位。
// 【硬件同步不变量】接收端凭同一64位原子读取中的高32位代号确认低32位数据到达。
template<bool Multi>
__device__ __forceinline__ void packet_send(Packet* dst, Packet v) {
    if constexpr (Multi) {
        asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;"
                     :: "l"(dst),  // %0为本卡在多播接收页中的目标槽位
                        "l"(v)     // %1为高32位代号与低32位双BF16载荷
                     : "memory");
    } else {
        asm volatile("st.relaxed.sys.global.u64 [%0], %1;"
                     :: "l"(dst),  // %0为远端卡单播接收页中的目标槽位
                        "l"(v)     // %1为高32位代号与低32位双BF16载荷
                     : "memory");
    }
}

// 【执行线程范围】每线程轮询其余三张卡对应位置的64位带代号包。
// 【片上物理坐标】读取本卡单播对称页，按来源卡偏移分区访问。
// 【硬件同步不变量】系统域宽松读保留同一64位字内代号与数据的一致性。
__device__ __forceinline__ Packet read_pair(const Packet* uc) {
    Packet v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                 : "=l"(v)   // %0为读回的64位代号加数据字
                 : "l"(uc)   // %1为本卡单播接收页槽位地址
                 : "memory");
    return v;
}

// 【执行线程范围】每块前128线程消费共享内存中的2048列归约和并写出双输出。
// 【片上物理坐标】每线程连续处理16列即4个BF16四元组，平方和复用V5条带规约树。
// 【硬件同步不变量】使用独立128线程屏障1，与全块其余896线程完全解耦。
__device__ __forceinline__ void tagged_rms(
    W* tmp, float* sums, const W* residual, const W* gain, W* skip, W* out, int row, int t) {
    const int i = row * 128 + t;
    const W r = residual[i];
    const W w = gain[t];
    W x = tmp[t];
    auto* vals = reinterpret_cast<fusion::Four*>(&x);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        vals[j] = fusion::add(vals[j], reinterpret_cast<const fusion::Four*>(&r)[j]);
    }
    tmp[t] = x;
    skip[i] = x;
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int lane = t & 31;
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float v = float(reinterpret_cast<const fusion::B*>(tmp)[128 * j + 4 * lane + t / 32]);
        s = __fadd_rn(s, __fmul_rn(v, v));
    }
    sums[t] = s;
    // 【执行线程范围】每块前128线程等待平方和数组写完。
    // 【片上物理坐标】使用块内屏障编号1同步前4Warp。
    // 【硬件同步不变量】屏障后全前128线程可安全汇总4段部分和。
    asm volatile("bar.sync 1, 128;" ::: "memory");
    float parts[4] = {sums[lane], sums[lane + 32], sums[lane + 64], sums[lane + 96]};
    const float inv = rsqrtf(fusion::row_sum(parts) * (1.0f / 2048.0f) + 1e-6f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        vals[j] = fusion::scale(vals[j], reinterpret_cast<const fusion::Four*>(&w)[j], inv);
    }
    out[i] = x;
}

// 【执行线程范围】64个块各负责1行，1024线程每线程负责2列BF16包的发收与保序求和。
// 【片上物理坐标】对称双页按代号位2交替，每页四卡分区各占65536个64位槽。
// 【硬件同步不变量】双页交替保证上轮完成读取后下下轮才覆写，图重放无需主机代号。
template<int Threads, bool Multi>
__global__ void decode_ar_norm_tagged(
    const U* src, const W* residual, const W* w, W* skip, W* out,
    const __grid_constant__ Peers ptrs, Packet* mc, U* gen, int rank) {
    __shared__ U epoch;
    __shared__ W row_sum[128];
    __shared__ float sums[128];
    constexpr int kCount = 1024 / Threads;
    const int row = blockIdx.x, t = threadIdx.x;
    if (!t) {
        const U next = gen[row] + 4u;
        gen[row] = next;
        epoch = next;
    }
    U x[kCount];
    const int k = row * 1024 + t;
    #pragma unroll
    for (int j = 0; j < kCount; ++j) x[j] = src[k + j * Threads];
    __syncthreads();
    const int base = ((epoch >> 2) & 1) * 4 * kPlane + k;
    #pragma unroll
    for (int j = 0; j < kCount; ++j) {
        const Packet p = (Packet(epoch) << 32) | x[j];
        const int off = base + rank * kPlane + j * Threads;
        if constexpr (Multi) {
            packet_send<true>(mc + off, p);
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r != rank) packet_send<false>(reinterpret_cast<Packet*>(const_cast<W*>(ptrs.ptr[r])) + off, p);
            }
        }
    }
    const Packet* mine = reinterpret_cast<const Packet*>(ptrs.ptr[rank]);
    const unsigned long long begin_ts = clock64();
    #pragma unroll
    for (int j = 0; j < kCount; ++j) {
        const int off = base + j * Threads;
        Packet a, b, c;
        do {
            a = read_pair(mine + off + ((rank + 1) & 3) * kPlane);
            b = read_pair(mine + off + ((rank + 2) & 3) * kPlane);
            c = read_pair(mine + off + ((rank + 3) & 3) * kPlane);
            if (clock64() - begin_ts > 10000000000ULL) __trap();
        } while ((a >> 32) != epoch || (b >> 32) != epoch || (c >> 32) != epoch);
        B2 total;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int q = (row + r + 1 + 4 - rank) & 3;
            const U bits = q == 0 ? x[j] : q == 1 ? U(a) : q == 2 ? U(b) : U(c);
            const B2 v = *reinterpret_cast<const B2*>(&bits);
            total = r == 0 ? v : __hadd2_rn(total, v);
        }
        reinterpret_cast<B2*>(row_sum)[t + j * Threads] = total;
    }
    __syncthreads();
    if (t < 128) tagged_rms(row_sum, sums, residual, w, skip, out, row, t);
}
}  // namespace v6

extern "C" int tagged_decode(
    const unsigned* src, const v6::W* res, const v6::W* w, v6::W* skip, v6::W* out,
    const void* p0, const void* p1, const void* p2, const void* p3,
    v6::Packet* mc, unsigned* gen, int rank, int multi, cudaStream_t stream) {
    if (!src || !res || !w || !skip || !out || !p0 || !p1 || !p2 || !p3 || !gen ||
        (multi && !mc) || rank < 0 || rank > 3 || (multi != 0 && multi != 1)) {
        return cudaErrorInvalidValue;
    }
    v6::Peers peers{{static_cast<const v6::W*>(p0), static_cast<const v6::W*>(p1),
                     static_cast<const v6::W*>(p2), static_cast<const v6::W*>(p3)}};
    void* args[] = {&src, &res, &w, &skip, &out, &peers, &mc, &gen, &rank};
    const void* fn = multi ? (const void*)v6::decode_ar_norm_tagged<1024, true>
                           : (const void*)v6::decode_ar_norm_tagged<1024, false>;
    return cudaLaunchCooperativeKernel(fn, 64, 1024, args, 0, stream);
}
