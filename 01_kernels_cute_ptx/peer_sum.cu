// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
// 背景：四卡单步解码每次交换64行，每行2048个BF16。
// 前因：交换机直接求和改变相加顺序，独立的前后屏障又增加小消息时延。
// 过程：各卡只发布自己的输入。每个CTA等待同编号的四份数据，在本地按行轮换加法顺序。
// 后果：只处理固定尺寸的前向，双缓冲隔开连续重放，保留单播和多播对照。
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace peer {
constexpr int ranks = 4, rows = 64, threads = 256;
constexpr int vectors = rows * threads;
constexpr int control = 2 * ranks * vectors;
constexpr int signal_words = 2 * rows * ranks;
struct Set { uint4* mem[4]; };

// 【执行线程范围】所有写入或读取对称区的线程参与。
// 【片上物理坐标】不占数据寄存器，分别在地址别名之间和CTA交接处建立次序。
// 【硬件同步不变量】多播地址和普通地址指向相同物理页，跨别名访问要有代理栅栏。
__device__ __forceinline__ void aliases() {
    asm volatile("fence.proxy.alias;" ::: "memory");
}

// 【执行线程范围】CTA中每个线程发布连续8个BF16。
// 【片上物理坐标】每份128位数据分成4个32位寄存器，虚拟地址对应四块物理存储。
// 【硬件同步不变量】不同卡占用不同槽，写毕统一发布系统域信号，不在交换机内做加法。
__device__ __forceinline__ void fanout(uint4* mc, uint4 v) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
        :
        : "l"(mc), // %0为多播页内本卡的连续16字节
          "r"(v.x), // %1为第0与1个BF16
          "r"(v.y), // %2为第2与3个BF16
          "r"(v.z), // %3为第4与5个BF16
          "r"(v.w) // %4为第6与7个BF16
        : "memory");
}

// 【执行线程范围】首个Warp中三个线程各发布一次并等待一个不同对端。
// 【片上物理坐标】信号位于数据双页后，按页、CTA、来源卡编号排列。
// 【硬件同步不变量】先完成CTA内所有写，再用release发布。收到对应代号后才能本地读。
__device__ __forceinline__ void announce(unsigned* ptr, unsigned epoch) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::
        "l"(ptr), // %0为对端控制页内本卡的独占地址
        "r"(epoch) // %1为本轮代号
        : "memory");
}

// 【执行线程范围】三个线程只读本卡对应来源的信号，各自有等待上限。
// 【片上物理坐标】每个线程持有一个32位计数值。轮流使用两页信号，代号按无符号整数递增。
// 【硬件同步不变量】下一次使用本页前必须先完成另一页交接，生产者最多提前一轮。
__device__ __forceinline__ void await_epoch(const unsigned* ptr, unsigned epoch) {
    auto start = clock64();
    unsigned seen;
    do {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
            : "=r"(seen) // %0为接收端刚读到的代号
            : "l"(ptr) // %1为本卡按来源隔离的信号地址
            : "memory");
        if (clock64() - start > 12000000000ULL) __trap();
    } while (seen != epoch);
}

__device__ __forceinline__ uint4 plus(uint4 a, uint4 b) {
    auto* x = reinterpret_cast<__nv_bfloat162*>(&a);
    auto* y = reinterpret_cast<__nv_bfloat162*>(&b);
    #pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = __hadd2_rn(x[j], y[j]);
    return a;
}

// 【执行线程范围】协作网格每CTA负责1至8行，同一对象在整个生命周期保持相同的CTA划分。
// 【片上物理坐标】每个线程持有一个16字节向量，按行号模4确定第一个加数。
// 【硬件同步不变量】同一流串行重放，下一页信号发布意味着上一页本卡读取完毕。
template<int Lines, bool Multi>
__global__ void peer_sum(const uint4* x, uint4* out, const __grid_constant__ Set set, uint4* mc, int rank) {
    int block = blockIdx.x, t = threadIdx.x;
    auto* mine = set.mem[rank];
    auto* ctrl = reinterpret_cast<unsigned*>(mine + control);
    unsigned epoch = ctrl[signal_words + block] + 1u;
    int page = epoch & 1u;
    int slot = (page * ranks + rank) * vectors;
    int pos = block * Lines * threads + t;
    uint4 local[Lines];
    #pragma unroll
    for (int i = 0; i < Lines; ++i) {
        int k = pos + i * threads;
        local[i] = x[k];
        if constexpr (Multi) fanout(mc + slot + k, local[i]);
        else {
            #pragma unroll
            for (int r = 0; r < ranks; ++r)
                if (r != rank) set.mem[r][slot+k] = local[i];
        }
    }
    // 从本次写入到对端读取，以及上次读取到对端下次覆写，两条路径都经过本次发布栅栏。
    aliases();
    __syncthreads();
    if (!t) ctrl[signal_words + block] = epoch;
    if (t < ranks && t != rank) {
        int idx = (page * rows + block) * ranks;
        auto* dest = reinterpret_cast<unsigned*>(set.mem[t] + control);
        announce(dest + idx + rank, epoch);
        await_epoch(ctrl + idx + t, epoch);
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < Lines; ++i) {
        int k = pos + i * threads;
        int start = (block * Lines + i + 1) % ranks;
        uint4 sum;
        #pragma unroll
        for (int j = 0; j < ranks; j++) {
            int r = (start + j) % ranks;
            uint4 value = r == rank ? local[i] : mine[(page * ranks + r) * vectors + k];
            sum = j == 0 ? value : plus(sum, value);
        }
        out[k] = sum;
    }
}

template<int Lines>
int launch(const uint4* x, uint4* out, Set set, uint4* mc, int rank, cudaStream_t stream) {
    auto fn = mc ? peer_sum<Lines,true> : peer_sum<Lines,false>;
    void* params[] = {&x, &out, &set, &mc, &rank};
    return cudaLaunchCooperativeKernel((const void*)fn, rows / Lines, threads, params, 0, stream);
}

using Word = unsigned long long;
constexpr int pairs = 2048 / 2;
constexpr int plane = rows * pairs;
constexpr int tail = 2 * ranks * plane;

// 【执行线程范围】各线程将同一对BF16和本轮代号装成一个对齐的64位字。
// 【片上物理坐标】低32位是两个BF16，高32位为代号，不复用单独的信号地址。
// 【硬件同步不变量】实验依赖同一个字完整可见，接收端只使用同一次强读返回的值。
// 多播写经本卡别名读的跨代理原子性未经证明。逐字协议仅作本机实验，常规路径用NCCL。
template<bool Multi>
__device__ __forceinline__ void send(Word* dst, Word packet) {
    if constexpr (Multi) {
        asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;" ::
            "l"(dst), // %0为四张卡目标页的多播地址
            "l"(packet) // %1为代号与两个BF16
            : "memory");
    } else {
        asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::
            "l"(dst), // %0为单个对端目标页地址
            "l"(packet) // %1为代号与两个BF16
            : "memory");
    }
}

// 【执行线程范围】每个线程独立读取对应的64位字，不借另一个线程的信号判断数据到达。
// 【片上物理坐标】每次读取同时取得代号和载荷，未命中只重试该字。
// 【硬件同步不变量】本核不靠该字发布其他地址的数据，必须使用返回的低半字而不能再次加载。
__device__ __forceinline__ unsigned receive(const Word* ptr, unsigned epoch, Word start) {
    Word v;
    do {
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
            : "=l"(v) // %0为同一个64位寄存器对内的载荷与代号
            : "l"(ptr) // %1为该来源的本卡目标地址
            : "memory");
        if (clock64() - start > 12000000000ULL) __trap();
    } while ((v >> 32) != epoch);
    return unsigned(v);
}

// 【执行线程范围】每行一个协作CTA，256至1024线程，每线程处理1至4个BF16对。
// 【片上物理坐标】行号加1模4确定起点，按组序循环做三次BF16加法。
// 【硬件同步不变量】先发布所有字再等待。对端要覆写同页必须先收齐下一页，届时本卡上一轮已读完。
template<int Count, bool Multi>
__global__ void tagged_sum(const unsigned* x, unsigned* out, const __grid_constant__ Set set, Word* mc, int rank) {
    __shared__ unsigned epoch;
    int row = blockIdx.x;
    Word* mine = reinterpret_cast<Word*>(set.mem[rank]);
    if (!threadIdx.x) epoch = unsigned(++mine[tail + row]);
    __syncthreads();
    int page = (epoch & 1u) * ranks * plane;
    int k = row * pairs + threadIdx.x;
    int dst = page + rank * plane + k;
    unsigned values[Count];
    #pragma unroll
    for (int j = 0; j < Count; ++j) {
        int off = j * (pairs / Count);
        values[j] = x[k+off];
        Word pair = (Word(epoch) << 32) | values[j];
        if constexpr (Multi) send<true>(mc + dst + off, pair);
        else {
            #pragma unroll
            for (int r = 0; r < ranks; r++)
                if (rank != r) send<false>(reinterpret_cast<Word*>(set.mem[r]) + dst + off, pair);
        }
    }
    Word start = clock64();
    #pragma unroll
    for (int j = 0; j < Count; ++j) {
        int col = k + j * (pairs / Count);
        __nv_bfloat162 sum;
        #pragma unroll
        for (int i = 0; i < ranks; ++i) {
            int r = (row + i + 1) % ranks;
            unsigned input = r == rank ? values[j] : receive(mine + page + r * plane + col, epoch, start);
            auto v = *reinterpret_cast<__nv_bfloat162*>(&input);
            sum = i == 0 ? v : __hadd2_rn(sum, v);
        }
        out[col] = *reinterpret_cast<unsigned*>(&sum);
    }
}

template<int Count>
int tagged(const uint4* x, uint4* out, Set set, uint4* mc, int rank, cudaStream_t stream) {
    auto fn = mc ? tagged_sum<Count,true> : tagged_sum<Count,false>;
    void* params[] = {&x, &out, &set, &mc, &rank};
    return cudaLaunchCooperativeKernel((const void*)fn, rows, pairs / Count, params, 0, stream);
}

// 【执行线程范围】每个线程在同一轮先发出三个读，再一起核对上半字。
// 【片上物理坐标】三个相邻来源按卡号循环，实际相加次序由行号决定。
// 【硬件同步不变量】每个64位字都要单独通过代号检查，不能用一个字代表其它地址。
__device__ __forceinline__ Word peek(const Word* ptr) {
    Word v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
        : "=l"(v) // %0为单个来源的代号与数据
        : "l"(ptr) // %1为同一行同一对列的来源地址
        : "memory");
    return v;
}

// 【执行线程范围】每个CTA覆盖一整行或半行，协作网格不超过128个CTA。
// 【片上物理坐标】32位本地计数器专属本块，收取的三对BF16与本地值映射到四个逻辑槽。
// 【硬件同步不变量】所有对端同一代到达后才输出，跨核双页重用与逐字方案一致。
template<int Parts, bool Multi>
__global__ void parallel_sum(const unsigned* x, unsigned* out, const __grid_constant__ Set set, Word* mc, int rank) {
    __shared__ unsigned epoch;
    int block = blockIdx.x, k = block * (pairs / Parts) + threadIdx.x;
    Word* mine = reinterpret_cast<Word*>(set.mem[rank]);
    if (!threadIdx.x) epoch = unsigned(++mine[tail + block]);
    __syncthreads();
    int start = (epoch & 1u) * ranks * plane + k;
    int dst = start + rank * plane;
    unsigned local = x[k];
    Word packet = (Word(epoch) << 32) | local;
    if constexpr (Multi) send<true>(mc + dst, packet);
    else {
        #pragma unroll
        for (int r = 0; r < ranks; ++r) {
            if (r != rank) send<false>(reinterpret_cast<Word*>(set.mem[r]) + dst, packet);
        }
    }
    Word a, b, c;
    Word begin = clock64();
    do {
        a = peek(mine + start + ((rank+1) % ranks) * plane);
        b = peek(mine + start + ((rank+2) % ranks) * plane);
        c = peek(mine + start + ((rank+3) % ranks) * plane);
        if (clock64() - begin > 12000000000ULL) __trap();
    } while ((a >> 32) != epoch || (b >> 32) != epoch || (c >> 32) != epoch);
    __nv_bfloat162 sum;
    #pragma unroll
    for (int i = 0; i < ranks; ++i) {
        int slot = (block / Parts + i + 1 + ranks - rank) % ranks;
        unsigned bits = slot == 0 ? local : slot == 1 ? unsigned(a) : slot == 2 ? unsigned(b) : unsigned(c);
        auto v = *reinterpret_cast<__nv_bfloat162*>(&bits);
        sum = i == 0 ? v : __hadd2_rn(sum, v);
    }
    out[k] = *reinterpret_cast<unsigned*>(&sum);
}

template<int Parts>
int parallel(const uint4* x, uint4* out, Set set, uint4* mc, int rank, cudaStream_t stream) {
    auto fn = mc ? parallel_sum<Parts,true> : parallel_sum<Parts,false>;
    void* params[] = {&x, &out, &set, &mc, &rank};
    return cudaLaunchCooperativeKernel((const void*)fn, rows * Parts, pairs / Parts, params, 0, stream);
}

extern "C" int publish(const uint4* x, uint4* out, uint4* a, uint4* b, uint4* c, uint4* d,
                       uint4* mc, int rank, int lines, cudaStream_t stream) {
    if (!x || !out || x == out || !a || !b || !c || !d || rank < 0 || rank >= ranks ||
        (uintptr_t(x) | uintptr_t(out) | uintptr_t(a) | uintptr_t(b) | uintptr_t(c) |
         uintptr_t(d) | uintptr_t(mc)) % 16) return cudaErrorInvalidValue;
    Set set = {{a,b,c,d}};
    if (lines == -8) return parallel<1>(x, out, set, mc, rank, stream);
    if (lines == -16) return parallel<2>(x, out, set, mc, rank, stream);
    if (lines == -1) return tagged<1>(x, out, set, mc, rank, stream);
    if (lines == -2) return tagged<2>(x, out, set, mc, rank, stream);
    if (lines == -4) return tagged<4>(x, out, set, mc, rank, stream);
    if (lines == 1) return launch<1>(x, out, set, mc, rank, stream);
    if (lines == 2) return launch<2>(x, out, set, mc, rank, stream);
    if (lines == 4) return launch<4>(x, out, set, mc, rank, stream);
    if (lines == 8) return launch<8>(x, out, set, mc, rank, stream);
    return cudaErrorInvalidValue;
}
} // namespace peer
