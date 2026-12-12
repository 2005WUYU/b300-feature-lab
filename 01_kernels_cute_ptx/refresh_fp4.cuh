// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
// 背景：4B每卡有64个2304×2560和32个2560×2304矩阵，元素数相同。
// 前因：逐矩阵计算绝对值、峰值、增益、转换、复制会反复经过显存和主机发射路径。
// 过程：按矩阵索引二维网格，两级整数归约得到各自峰值，直接更新解码图的固定地址。
// 后果：同流4次发射，保留原始1D16布局、每个矩阵的独立增益和联合投影的切片顺序。
#pragma once

namespace refresh {
constexpr int width = 256;
constexpr int groups = 2304 * 2560 / 16;
constexpr int tiles = groups / (4 * width);
constexpr int count = 96;
static_assert(tiles == 360 && groups % (4 * width) == 0);

struct Job {
    const decode::Vec* input;
    uint64_t* output;
    uint8_t* scales;
    float* gain;
};
static_assert(sizeof(Job) == 4 * sizeof(int64_t));

// 背景：BF16清掉符号位后的整数编码顺序与非负浮点顺序相同。
// 前因：8个Warp各有一个峰值，线程0不能直接读取其他Warp的寄存器。
// 过程：整Warp的REDUX结果写入共享内存，屏障之后用首Warp归约。
// 后果：仅线程0使用最终峰值，每次调用只有一次块内同步。
template<int size>
__device__ __forceinline__ uint32_t maximum(uint32_t v) {
    __shared__ uint32_t tmp[size / 32];
    const uint32_t tid = threadIdx.x;
    const uint32_t part = __reduce_max_sync(0xffffffff, v);
    if (tid % 32 == 0) tmp[tid / 32] = part;
    __syncthreads();
    if (tid < 32) return __reduce_max_sync(0xffffffff, tid < size / 32 ? tmp[tid] : 0u);
    return 0;
}

// 背景：指针来自设备表时，编译器可能改用两次通用地址的128位读取。
// 前因：显式全局地址允许比较一次256位和两次128位的实际代价。
// 过程：同样的32字节对齐要求，两个变体返回相同的16个BF16编码。
// 后果：可单独改变加载指令，转换和归约保持一致。
template<bool wide>
__device__ __forceinline__ decode::Vec read(const decode::Vec* address) {
    if constexpr (!wide) return *address;
    decode::Vec data;
    // 【执行线程范围】全块各线程独立读取16个BF16。
    // 【片上物理坐标】4个64位目的寄存器，最低地址放到x。
    // 【硬件同步不变量】输入均已通过同流IPC刷新，指针位于全局地址空间且32字节对齐。
    asm("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
        : "=l"(data.x),      // %0为第0..3个值
          "=l"(data.y),      // %1为第4..7个值
          "=l"(data.z),      // %2为第8..11个值
          "=l"(data.w)       // %3为第12..15个值
        : "l"(__cvta_generic_to_global(address)) // %4为全局字节地址
        : "memory");
    return data;
}

// 背景：每个矩阵含368640个32字节向量。
// 前因：单独物化绝对值矩阵需要额外读写超过2GB的数据。
// 过程：线程读4个256位向量，按两路无符号半字并行求绝对值最大值。
// 后果：每个CTA仅写4字节，96个矩阵合计135KiB临时存储。
template<bool wide>
__global__ void partial(const Job* jobs, uint32_t* peaks) {
    const decode::Vec* input = jobs[blockIdx.y].input;
    uint32_t pair = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto v = read<wide>(input + (blockIdx.x * 4 + i) * width + threadIdx.x);
        const uint64_t words[] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t bits = words[j / 2] >> (32 * (j % 2));
            pair = __vmaxu2(pair, bits & 0x7fff7fffu);
        }
    }
    const uint32_t peak = maximum<width>(max(pair & 0xffffu, pair >> 16));
    if (threadIdx.x == 0) peaks[blockIdx.y * tiles + blockIdx.x] = peak;
}

// 背景：一个矩阵的360个峰值只占1440字节。
// 前因：不可把不同矩阵的峰值归成同一增益。
// 过程：每个CTA只读一行，恢复峰值到FP32并执行与原路径一致的倒数乘。
// 后果：每个矩阵有且仅有一次增益写入，下一次发射再消费。
__global__ void gains(const Job* jobs, const uint32_t* peaks) {
    uint32_t value = 0;
    for (int j = threadIdx.x; j < tiles; j += 128) value = max(value, peaks[blockIdx.x * tiles + j]);
    const uint32_t peak = maximum<128>(value);
    if (threadIdx.x == 0) {
        const float gain = __uint_as_float(peak << 16) * (1.0f / 2688.0f);
        *jobs[blockIdx.x].gain = isnan(gain) ? gain : fmaxf(gain, 0x1p-126f);
    }
}

// 背景：交错表的行距由矩阵方向决定。
// 前因：把两种列数混在同一个运行时除法会增加所有线程的索引代价。
// 过程：编译为两个固定列数的网格，按表直接写最终目的地址。
// 后果：不再对每个权重分别发起3次复制。
template<int columns, bool wide>
__global__ void update(const Job* jobs) {
    const Job job = jobs[blockIdx.y];
    const int i = blockIdx.x * width + threadIdx.x;
    convert_1d16<columns>(read<wide>(job.input + i), job.gain, job.output, job.scales, i);
}
}

// 背景：训练侧通过IPC写回所有BF16分片后，采样图要读同一版本的FP4权重。
// 前因：增益依赖所有CTA的峰值，不能用块内屏障替代跨块同步。
// 过程：在调用者的流中先归约，再依次覆盖两种形状，逐次检查发射结果。
// 后果：流内后续采样无需主机读回峰值。
template<bool wide>
int refresh_impl(const refresh::Job* jobs, uint32_t* peaks, cudaStream_t stream) {
    using namespace refresh;
    if (!jobs || !peaks || reinterpret_cast<uintptr_t>(jobs) % 8 || reinterpret_cast<uintptr_t>(peaks) % 4)
        return cudaErrorInvalidValue;
    partial<wide><<<dim3(tiles, count), width, 0, stream>>>(jobs, peaks);
    if (auto err = cudaGetLastError()) return err;
    gains<<<count, 128, 0, stream>>>(jobs, peaks);
    if (auto err = cudaGetLastError()) return err;
    update<160, wide><<<dim3(groups / width, 64), width, 0, stream>>>(jobs);
    if (auto err = cudaGetLastError()) return err;
    update<144, wide><<<dim3(groups / width, 32), width, 0, stream>>>(jobs + 64);
    return cudaGetLastError();
}

// 背景：两个变体使用相同的任务表和流。
// 前因：单独编译库会影响两者交错测量。
// 过程：主机只在发射前选择一次特化。
// 后果：内核内部没有宽度选择分支。
extern "C" int launch_refresh(const refresh::Job* jobs, uint32_t* peaks, int wide, cudaStream_t stream) {
    if (wide) return refresh_impl<true>(jobs, peaks, stream);
    return refresh_impl<false>(jobs, peaks, stream);
}
