// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
// 背景：NVFP4沿K每16个数共享一个缩放字节，缩放后的4个数占2个字节。
// 前因：0.15在最近舍入下变为0，反向梯度累计可能因此丢失小量。
// 过程：同一线程读取4个FP32和1个32位随机数，只在梯度路径使用随机舍入。
// 后果：两种路径共享字节顺序，第0个逻辑元素位于低4位。
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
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

// 背景：每16个数共用一个UE4M3刻度。
// 前因：预填充和单词解码需要相同的确定性舍入。
// 过程：先还原实际缩放，再把相邻2个数打成一个字节。
// 后果：三种调度共用同一段E2M1转换和写回。
__device__ __forceinline__ void emit_1d16(const float* x, float peak, float gain, uint64_t* output, uint8_t* scale_byte) {
    const __nv_fp8_e4m3 scale(fminf(448.0f, peak / (6.0f * gain)));
    const float decoded = float(scale) * gain;
    const float inv = decoded > 0.0f ? 1.0f / decoded : 0.0f;
    uint64_t packed = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 pair = make_float2(x[2 * j] * inv, x[2 * j + 1] * inv);
        const auto byte = __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
        packed |= uint64_t(byte) << (8 * j);
    }
    *output = packed;
    *scale_byte = scale.__x;
}

// 背景：4B采样侧的每16个BF16连续占32字节，最终只写8字节E2M1和1字节UE4M3。
// 前因：逐项生成FP32矩阵再转换、交错缩放表，会反复读写大矩阵并发射多个小内核。
// 过程：每个线程一次读取256位，寄存器内求峰值、舍入缩放、反量化和打包，直接写交错地址。
// 后果：沿用同一张量增益和逐块舍入顺序，前向1D16无需全尺寸FP32临时矩阵。
template<int columns>
__device__ __forceinline__ void convert_1d16(ulonglong4_32a block, const float* gain, uint64_t* output,
                                             uint8_t* scales, int index) {
    const int row = index / columns;
    const int col = index % columns;
    const uint64_t chunks[] = {block.x, block.y, block.z, block.w};
    float x[16];
    float peak = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t bits = (chunks[i / 4] >> ((i % 4) * 16)) & 0xffff;
        x[i] = __uint_as_float(bits << 16);
        peak = fmaxf(peak, fabsf(x[i]));
    }
    // 128×4原子内先取低5位行号，再取高2位行号，最后取低2位缩放列号。
    const int base = (row / 128) * (128 * columns) + (col / 4) * 512;
    const int idx = base + (row % 32) * 16 + (row / 32 % 4) * 4 + col % 4;
    emit_1d16(x, peak, *gain, output + index, scales + idx);
}

// 背景：激活和逐矩阵参考使用单个连续输入。
// 前因：批量权重版也要复用同一转换。
// 过程：线程取得线性块号，调用共用的16元素实现。
// 后果：两套调度只差指针来源和并行范围。
template<int columns>
__global__ void forward_1d16(const ulonglong4_32a* input, const float* gain, uint64_t* output, uint8_t* scales) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    convert_1d16<columns>(input[i], gain, output, scales, i);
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

// 背景：解码每行2560或2304个BF16，半行正好有80或72个16元素块。
// 前因：物理输出须补成128行，但补的64行全为0，对张量峰值没有贡献。
// 过程：128个CTA各取半行，3个Warp用无符号整数归约非负FP32的位模式。
// 后果：仅128个局部峰值需要跨CTA共享，所有线程包括补位线程都参加屏障。
namespace decode {
constexpr int grid = 128;
constexpr int lanes = 96;
using Vec = ulonglong4_32a;

__device__ __forceinline__ float element(Vec v, int i) {
    const uint64_t words[] = {v.x, v.y, v.z, v.w};
    const uint32_t bits = (words[i / 4] >> (16 * (i % 4))) & 0xffff;
    return __uint_as_float(bits << 16);
}

// 背景：原算式先将SiLU结果舍入为BF16，乘up后再舍入一次。
// 前因：在FP32中连续计算再舍入会改变块峰值及下游E2M1编码。
// 过程：按原顺序在寄存器内计算，输入和输出均为16个连续BF16。
// 后果：缩放与乘法使用完全相同的门控结果。
__device__ __forceinline__ Vec activate(Vec gate, Vec up) {
    Vec result;
    uint64_t words[4] = {};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float x = element(gate, i);
        const float silu = float(__float2bfloat16_rn(x / (1.0f + expf(-x))));
        const auto y = __float2bfloat16_rn(silu * element(up, i));
        words[i / 4] |= uint64_t(__bfloat16_as_ushort(y)) << (16 * (i % 4));
    }
    result = {words[0], words[1], words[2], words[3]};
    return result;
}

// 背景：每个Warp的32个线程都有1个非负峰值。
// 前因：独立取局部缩放会改变原始的全张量增益。
// 过程：Warp内先做REDUX，首线程汇总3个Warp并写入本CTA的独立位置。
// 后果：所有CTA经网格屏障或同流的内核边界后才可合并128项。
__device__ __forceinline__ void partial_peak(uint32_t* peaks, float peak) {
    __shared__ uint32_t shared[lanes / 32];
    const int tid = threadIdx.x;
    const uint32_t value = __reduce_max_sync(0xffffffff, __float_as_uint(peak));
    if (tid % 32 == 0) shared[tid / 32] = value;
    __syncthreads();
    if (tid == 0) peaks[blockIdx.x] = max(shared[0], max(shared[1], shared[2]));
}

// 背景：128个峰值占512字节，每个Warp的每个线程读取4个。
// 前因：每个CTA都要拿到相同的张量刻度，不能依赖第0个CTA先执行。
// 过程：以128位向量读入，再做一次Warp内REDUX，保留原始FP32增益下界。
// 后果：后续舍入无需读取另一个CTA新写入的增益。
__device__ __forceinline__ float tensor_gain(const uint32_t* peaks) {
    const uint4 v = reinterpret_cast<const uint4*>(peaks)[threadIdx.x % 32];
    const unsigned int local = max(max(v.x, v.y), max(v.z, v.w));
    const float peak = __uint_as_float(__reduce_max_sync(0xffffffff, local));
    return fmaxf(peak * (1.0f / 2688.0f), 0x1p-126f);
}

// 背景：每CTA的72或80个有效线程各处理16个输入值。
// 前因：两次发射须将门控结果写回显存。单次协作发射可以把它保留在寄存器。
// 过程：阶段0只写峰值，阶段1读取峰值并打包，阶段2在网格屏障两侧连续完成两步。
// 后果：真实行和补零行分别写入，两个路径具有相同的字节布局和舍入次序。
template<int columns, int phase>
__global__ void encode(const Vec* x, const Vec* up, Vec* tmp, uint32_t* peaks,
                       uint64_t* bytes, uint8_t* scales, float* gain) {
    const int tid = threadIdx.x;
    const int i = blockIdx.x * (columns / 2) + tid;
    const bool live = tid < columns / 2;
    Vec vec = {};
    if (live) {
        if constexpr (phase == 1 && columns == 144) vec = tmp[i];
        else {
            vec = x[i];
            if constexpr (columns == 144) vec = activate(vec, up[i]);
        }
        if constexpr (columns == 144 && phase == 0) tmp[i] = vec;
    }
    float values[16];
    float peak = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        values[j] = element(vec, j);
        peak = fmaxf(peak, fabsf(values[j]));
    }
    if constexpr (phase != 1) partial_peak(peaks, peak);
    if constexpr (phase == 0) return;
    if constexpr (phase == 2) cooperative_groups::this_grid().sync();
    const float scale = tensor_gain(peaks);
    if (i == 0) gain[0] = scale;
    if (!live) return;
    const int row = blockIdx.x / 2;
    const int col = i % columns;
    const int idx = (col / 4) * 512 + (row % 32) * 16 + (row / 32) * 4 + col % 4;
    emit_1d16(values, peak, scale, bytes + i, scales + idx);
    bytes[i + 64 * columns] = 0;
    scales[idx + 8] = 0;
}

// 背景：网格同步需要cudaLaunchCooperativeKernel，普通发射不能提供跨CTA屏障。
// 前因：第二次归约不能抢先读到上一批的峰值。
// 过程：协作版显式请求128个CTA一起驻留，分步版用同一条流的两次发射保证顺序。
// 后果：驱动拒绝协作发射时返回原始错误，不切换实验路径。
template<int columns>
int launch(const Vec* x, const Vec* up, Vec* tmp, uint32_t* peaks, uint64_t* bytes, uint8_t* scales,
           float* gain, bool cooperative, cudaStream_t stream) {
    if (cooperative) {
        void* args[] = {&x, &up, &tmp, &peaks, &bytes, &scales, &gain};
        return cudaLaunchCooperativeKernel((void*)encode<columns, 2>, grid, lanes, args, 0, stream);
    }
    encode<columns, 0><<<grid, lanes, 0, stream>>>(x, up, tmp, peaks, bytes, scales, gain);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    encode<columns, 1><<<grid, lanes, 0, stream>>>(x, up, tmp, peaks, bytes, scales, gain);
    return cudaGetLastError();
}
}  // namespace decode

extern "C" int launch_decode64(const decode::Vec* x, const decode::Vec* up, decode::Vec* tmp,
                               uint32_t* peaks, uint64_t* bytes, uint8_t* scales, float* gain,
                               int cooperative, cudaStream_t stream) {
    if (!x || !peaks || !bytes || !scales || !gain || (!cooperative && up && !tmp) ||
        reinterpret_cast<uintptr_t>(x) % 32 || reinterpret_cast<uintptr_t>(up) % 32 ||
        reinterpret_cast<uintptr_t>(tmp) % 32 || reinterpret_cast<uintptr_t>(peaks) % 16 ||
        reinterpret_cast<uintptr_t>(bytes) % 8 || reinterpret_cast<uintptr_t>(gain) % 4)
        return cudaErrorInvalidValue;
    if (up) return decode::launch<144>(x, up, tmp, peaks, bytes, scales, gain, cooperative, stream);
    return decode::launch<160>(x, up, tmp, peaks, bytes, scales, gain, cooperative, stream);
}

#include "refresh_fp4.cuh"
