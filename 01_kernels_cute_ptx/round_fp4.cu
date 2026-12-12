// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
// 背景：NVFP4沿K每16个数共享一个缩放字节，缩放后的4个数占2个字节。
// 前因：0.15在最近舍入下变为0，反向梯度累计可能因此丢失小量。
// 过程：同一线程读取4个FP32和1个32位随机数，只在梯度路径使用随机舍入。
// 后果：两种路径共享字节顺序，第0个逻辑元素位于低4位。
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int threads = 128;

// 背景：每行2048个元素需要512个线程打包。
// 前因：PTX把第一个浮点源操作数放到结果的高4位。
// 过程：按w、z、y、x顺序传入四个值，一个线程独占1个16位目的位置。
// 后果：打包方向与CUDA的最近舍入双元素转换一致。
template<bool random_round>
__global__ void pack_e2m1(const float4* input, const uint32_t* entropy, uint16_t* output, int count) {
    const int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= count) return;
    const float4 x = input[index];
    uint16_t bits;
    // 【执行线程范围】每个有效线程独立处理4个缩放后的梯度值。
    // 【片上物理坐标】4个FP32源寄存器、1个32位随机寄存器与1个16位目的寄存器。
    // 【硬件同步不变量】随机缓冲区由同一流先行写入，输出无跨线程别名。
    if constexpr (random_round) {
        asm volatile(
            "cvt.rs.satfinite.e2m1x4.f32 %0, {%1,%2,%3,%4}, %5;"
            : "=h"(bits)           // %0为4个打包的E2M1值
            : "f"(x.w),            // %1写入第12..15位
              "f"(x.z),            // %2写入第8..11位
              "f"(x.y),            // %3写入第4..7位
              "f"(x.x),            // %4写入第0..3位
              "r"(entropy[index])  // %5为本线程独占的32位随机比特
        );
    } else {
        const auto lo = __nv_cvt_float2_to_fp4x2(make_float2(x.x, x.y), __NV_E2M1, cudaRoundNearest);
        const auto hi = __nv_cvt_float2_to_fp4x2(make_float2(x.z, x.w), __NV_E2M1, cudaRoundNearest);
        bits = lo | (uint16_t(hi) << 8);
    }
    output[index] = bits;
}

// 背景：标准16元素块正好对应4个float4读取。
// 前因：错位读取或向上取整会访问下一行甚至越界。
// 过程：先检查指针、对齐和完整块数，再按是否提供随机熵选择特化内核。
// 后果：前向无随机数访存，调用方可立即检查发射错误。
extern "C" int launch_pack(const float4* input, const uint32_t* entropy, uint16_t* output,
                           int count, cudaStream_t stream) {
    if (!input || !output || count <= 0 || count % 4 || reinterpret_cast<uintptr_t>(input) % 16 ||
        reinterpret_cast<uintptr_t>(output) % 2 || reinterpret_cast<uintptr_t>(entropy) % 4)
        return cudaErrorInvalidValue;
    const int blocks = (count - 1) / threads + 1;
    if (entropy) pack_e2m1<true><<<blocks, threads, 0, stream>>>(input, entropy, output, count);
    else pack_e2m1<false><<<blocks, threads, 0, stream>>>(input, entropy, output, count);
    return cudaGetLastError();
}

// 背景：4B采样侧的每16个BF16连续占32字节，最终只写8字节E2M1和1字节UE4M3。
// 前因：逐项生成FP32矩阵再转换、交错缩放表，会反复读写大矩阵并发射多个小内核。
// 过程：每个线程一次读取256位，寄存器内求峰值、舍入缩放、反量化和打包，直接写交错地址。
// 后果：沿用同一张量增益和逐块舍入顺序，前向1D16无需全尺寸FP32临时矩阵。
template<int columns>
__global__ void forward_1d16(const ulonglong4_32a* input, const float* gain, uint64_t* output, uint8_t* scales) {
    const int index = blockDim.x * blockIdx.x + threadIdx.x;
    const int row = index / columns;
    const int col = index % columns;
    const ulonglong4_32a block = input[index];
    const uint64_t chunks[] = {block.x, block.y, block.z, block.w};
    float x[16];
    float peak = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t bits = (chunks[i / 4] >> ((i % 4) * 16)) & 0xffff;
        x[i] = __uint_as_float(bits << 16);
        peak = fmaxf(peak, fabsf(x[i]));
    }
    const __nv_fp8_e4m3 scale(fminf(448.0f, peak / (6.0f * *gain)));
    const float decoded = float(scale) * *gain;
    const float inv = decoded > 0.0f ? 1.0f / decoded : 0.0f;
    uint64_t packed = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 pair = make_float2(x[2 * j] * inv, x[2 * j + 1] * inv);
        const auto byte = __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
        packed |= uint64_t(byte) << (8 * j);
    }
    output[index] = packed;
    // 128×4原子内先取低5位行号，再取高2位行号，最后取低2位缩放列号。
    const int base = (row / 128) * (128 * columns) + (col / 4) * 512;
    scales[base + (row % 32) * 16 + (row / 32 % 4) * 4 + col % 4] = scale.__x;
}

// 背景：2560和2304两种K对应160或144个缩放列，每128行都有整数个线程块。
// 前因：其他形状或未对齐指针会破坏向量读取和末尾缩放地址。
// 过程：启动前验证入口，编译期固定列数以化简每线程的除法。
// 后果：图重放只读当前增益和输入，动态长度留在图外。
extern "C" int launch_forward_1d16(const ulonglong4_32a* input, const float* gain, uint64_t* output,
                                   uint8_t* scales, int rows, int k, cudaStream_t stream) {
    if (!input || !gain || !output || !scales || rows <= 0 || rows % 128 || rows > INT32_MAX / 160 ||
        reinterpret_cast<uintptr_t>(input) % 32 || reinterpret_cast<uintptr_t>(gain) % 4 ||
        reinterpret_cast<uintptr_t>(output) % 8)
        return cudaErrorInvalidValue;
    if (k == 2560)
        forward_1d16<160><<<rows / threads * 160, threads, 0, stream>>>(input, gain, output, scales);
    else if (k == 2304)
        forward_1d16<144><<<rows / threads * 144, threads, 0, stream>>>(input, gain, output, scales);
    else
        return cudaErrorInvalidValue;
    return cudaGetLastError();
}
