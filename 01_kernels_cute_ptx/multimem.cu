// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
// 背景：64个Token各含2048个BF16值，共262144字节。
// 前因：四卡若同时对同一段原地求和，后一次读取可能看到已归约的新值。
// 过程：每个TP组将16384个16字节向量平分，每卡只归约并多播其中4096个。
// 后果：每个位置只有一个写入线程，所有4张卡都收到同一部分和。
#include <cuda_runtime.h>
#include <cstdint>

constexpr int ranks = 4;
constexpr int threads = 128;
constexpr int bytes_per_vector = 16;

// 背景：每个线程需处理8个BF16或16个E4M3元素。
// 前因：多播地址不能用普通全局加载指令访问，FP8和BF16的合法累加格式也不同。
// 过程：地址只用于multimem指令，BF16使用FP32累加，E4M3使用FP16累加。
// 后果：两种格式均产生4个32位寄存器，按原始比特多播回相同的地址。
template<bool fp8>
__global__ void reduce_tp4(uint4* multicast, int vectors, int rank) {
    const int local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= vectors) return;
    uint4* address = multicast + rank * vectors + local;
    uint4 sum;
    // 【执行线程范围】128线程各自处理连续16字节，互不覆盖。
    // 【片上物理坐标】4个寄存器各含2个BF16或4个E4M3，不占用SMEM和TMEM。
    // 【硬件同步不变量】组内写入完成后先经对称内存屏障，再读取唯一归属段。
    if constexpr (fp8) {
        asm volatile(
            "multimem.ld_reduce.acquire.sys.global.add.acc::f16.v4.e4m3x4 {%0,%1,%2,%3}, [%4];"
            : "=r"(sum.x),  // %0为归约后的第0..3个FP8
              "=r"(sum.y),  // %1为归约后的第4..7个FP8
              "=r"(sum.z),  // %2为归约后的第8..11个FP8
              "=r"(sum.w)   // %3为归约后的第12..15个FP8
            : "l"(address)  // %4为四卡同一16字节向量的多播地址
            : "memory");
    } else {
        // 【执行线程范围】本分支同样每个线程发射一次128位归约。
        // 【片上物理坐标】每个寄存器只装2个BF16结果。
        // 【硬件同步不变量】输入4卡各自的写入都先于本次系统域读取。
        asm volatile(
            "multimem.ld_reduce.acquire.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
            : "=r"(sum.x),  // %0为第0..1个BF16
              "=r"(sum.y),  // %1为第2..3个BF16
              "=r"(sum.z),  // %2为第4..5个BF16
              "=r"(sum.w)   // %3为第6..7个BF16
            : "l"(address)  // %4为组内多播地址
            : "memory");
    }
    // 【执行线程范围】完成上述归约的同一线程写回，禁止跨线程交换。
    // 【片上物理坐标】向量4个寄存器按原始位模式存储，未做浮点转换。
    // 【硬件同步不变量】写入之后在同一流执行四卡屏障，完成前禁止读取或覆盖。
    asm volatile(
        "multimem.st.release.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
        :
        : "l"(address),  // %0为刚读取的16字节多播地址
          "r"(sum.x),    // %1存入字节0..3
          "r"(sum.y),    // %2存入字节4..7
          "r"(sum.z),    // %3存入字节8..11
          "r"(sum.w)     // %4存入字节12..15
        : "memory");
}

// 背景：最小合法输入为4卡各1个向量，共64字节。
// 前因：尾部不足64字节会被整数除法丢弃。
// 过程：检查基址、长度、组内编号及网格上限，再在PyTorch当前流发射。
// 后果：调用者能在后置屏障前发现非法配置，避免部分写入。
extern "C" int launch_tp4(uint4* multicast, size_t bytes, int rank, int fp8, cudaStream_t stream) {
    if (!multicast || reinterpret_cast<uintptr_t>(multicast) % bytes_per_vector ||
        !bytes || bytes % (bytes_per_vector * ranks) || rank < 0 || rank >= ranks ||
        bytes / bytes_per_vector > INT32_MAX) return cudaErrorInvalidValue;
    const int vectors = bytes / (bytes_per_vector * ranks);
    const int blocks = (vectors + threads - 1) / threads;
    if (fp8) reduce_tp4<true><<<blocks, threads, 0, stream>>>(multicast, vectors, rank);
    else reduce_tp4<false><<<blocks, threads, 0, stream>>>(multicast, vectors, rank);
    return cudaGetLastError();
}
