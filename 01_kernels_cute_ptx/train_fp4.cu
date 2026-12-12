// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/4步】
// 背景：训练既需要沿原始K打包，也需要沿转置后的K打包。
// 前因：独立两次量化会重复读取输入，还要为完整转置和缩放矩阵付费。
// 过程：先对每张量归约增益，再在一个CTA内输出两种数据与两张交错缩放表。
// 后果：原矩阵不落地转置，2D权重共用块刻度，梯度两种方向独立取熵。
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>

using Vec = ulonglong4_32a;
constexpr int lanes = 128;

// 背景：有限BF16清除符号位后的无符号次序与绝对值相同。
// 前因：先算出整张FP32绝对值矩阵会多次往返显存。
// 过程：每次加载256位，Warp内REDUX后合并4个局部峰值，每个CTA只更新1次非负增益。
// 后果：同流下一内核看到全张量共享的FP32增益，全零时沿用最小正规数。
__global__ void train_gain(const Vec* src, int n, float* gain, int pow2) {
    __shared__ uint32_t part[4];
    const int t = threadIdx.x;
    uint32_t peak = 0;
    for (int i = blockIdx.x * lanes + t; i < n; i += lanes * gridDim.x) {
        Vec v = src[i];
        const uint64_t pieces[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t mag = (pieces[j / 4] >> (16 * (j % 4))) & 0x7fff;
            peak = max(peak, mag);
        }
    }
    peak = __reduce_max_sync(0xffffffff, peak);
    if (t % 32 == 0) part[t / 32] = peak;
    __syncthreads();
    if (t == 0) {
        const uint32_t bits = max(max(part[0], part[1]), max(part[2], part[3]));
        const float value = __uint_as_float(bits << 16) * (1.0f / 2688.0f);
        // 非负正规FP32增益向上取整到2的幂。不同批量改变全局峰值时，
        // 正规范围内块刻度可通过指数平移补偿。零块和次正规刻度另行核对。
        const uint32_t u = __float_as_uint(fmaxf(value, 0x1p-126f));
        const uint32_t up = (u + 0x007fffffu) & 0xff800000u;
        atomicMax(reinterpret_cast<uint32_t*>(gain), pow2 ? up : u);
    }
}

// 背景：每16个值需要1个实际舍入至UE4M3的块刻度。
// 前因：使用理想刻度或错误的4位顺序会导致硬件矩阵乘的输入不一致。
// 过程：从存储刻度重建倒数，低位在先写入连续8字节，按128×4原子落缩放表。
// 后果：仅梯度特化需要每4个值1个随机字，确定性分支不读取随机缓冲。
template<bool stochastic>
__device__ __forceinline__ void emit_train(const float* v, float peak, float gain, int row, int group, int columns,
                                           uint4 noise, uint64_t* out, uint8_t* scales) {
    const int id = row * columns + group;
    const __nv_fp8_e4m3 local(fminf(448.0f, peak / (6.0f * gain)));
    const float decoded = float(local) * gain;
    const float factor = decoded > 0.0f ? 1.0f / decoded : 0.0f;
    uint64_t packed = 0;
    if constexpr (stochastic) {
        const uint32_t bits[] = {noise.x, noise.y, noise.z, noise.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint16_t codes;
            // 【执行线程范围】每个线程独立打包1个16元素块的第i组4个值。
            // 【片上物理坐标】4个FP32寄存器、1个32位熵字与1个16位输出。
            // 【硬件同步不变量】同流随机数已就绪，每个线程独占1个输出块。
            asm volatile(
                "cvt.rs.satfinite.e2m1x4.f32 %0, {%1,%2,%3,%4}, %5;"
                : "=h"(codes)              // %0为4个打包后的E2M1值
                : "f"(v[i*4+3] * factor), // %1写第12..15位
                  "f"(v[i*4+2] * factor), // %2写第8..11位
                  "f"(v[i*4+1] * factor), // %3写第4..7位
                  "f"(v[i*4] * factor),   // %4写第0..3位
                  "r"(bits[i])            // %5提供每个值8位熵
            );
            packed |= uint64_t(codes) << (i * 16);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto pair = make_float2(v[i*2] * factor, v[i*2+1] * factor);
            packed |= uint64_t(__nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest)) << (i * 8);
        }
    }
    out[id] = packed;
    const int base = (row / 128) * (128 * columns) + (group / 4) * 512;
    scales[base + (row % 32) * 16 + (row / 32 % 4) * 4 + group % 4] = local.__x;
}

// 背景：原布局写入时同一行的第0与第2块落入相同共享存储体。
// 前因：65列步长能分散转置读取，但连续两个16元素块组仍相差32列。
// 过程：以列号第5位异或第3位，调换后32列中每组16元素的两半。
// 后果：读写沿用同一置换，32个线程的单次写入可分散到32个存储体。
__device__ __forceinline__ int shared_column(int col) {
#ifdef TRAIN_XOR
    return col ^ ((col >> 5) << 3);
#else
    return col;
#endif
}

// 背景：每个CTA覆盖32×64个BF16值，即8个16×16块。
// 前因：转置后1D16沿另一条轴取峰值，只有2D块可以在两个方向共用峰值。
// 过程：共享内存以65列存储原值，屏障后分别读出每行16值和每列16值。
// 后果：两个方向各有128个独占写入，转置方向无需全局临时矩阵。
template<bool square, bool stochastic, bool philox = false>
__global__ void train_pair(const Vec* x, const float* gain, const uint4* noise, const uint4* noise_t,
                           uint64_t* out, uint8_t* sf, uint64_t* out_t, uint8_t* sf_t) {
    __shared__ float tile[32][65];
    __shared__ float maxima[8][16];
    const int t = threadIdx.x;
    const int r = t / 4, c = t % 4, row = blockIdx.y * 32 + r, group = blockIdx.x * 4 + c;
    const int cols = gridDim.x * 4;
    const Vec raw = x[row * cols + group];
    const uint64_t pieces[] = {raw.x, raw.y, raw.z, raw.w};
    float a[16], b[16], pa = 0.0f, pb = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t bits = (pieces[j / 4] >> ((j % 4) * 16)) & 0xffff;
        a[j] = __uint_as_float(bits << 16);
        pa = fmaxf(pa, fabsf(a[j]));
        tile[r][shared_column(16*c+j)] = a[j];
    }
    if constexpr (square) maxima[(r/16)*4+c][r%16] = pa;
    __syncthreads();
    const int rt = t / 2, ct = t % 2;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        b[j] = tile[16*ct+j][shared_column(rt)];
        if constexpr (square) {
            pa = fmaxf(pa, maxima[(r/16)*4+c][j]);
            pb = fmaxf(pb, maxima[ct*4+rt/16][j]);
        } else {
            pb = fmaxf(pb, fabsf(b[j]));
        }
    }
    const int id = row * cols + group;
    const int id_t = (blockIdx.x * 64 + rt) * (gridDim.y * 2) + blockIdx.y * 2 + ct;
    uint4 seed_a = {}, seed_b = {};
    if constexpr (philox) {
        // 每次重放由PyTorch生成新密钥，独立子序列由输入16元素块的线性编号指定。
        // 同线程第0次和第1次生成分别服务原向、转置方向，不落地两张随机字表。
        curandStatePhilox4_32_10_t state;
        curand_init(*reinterpret_cast<const unsigned long long*>(noise), id, 0, &state);
        seed_a = curand4(&state);
        seed_b = curand4(&state);
    } else if constexpr (stochastic) {
        seed_a = noise[id];
        seed_b = noise_t[id_t];
    }
    emit_train<stochastic>(a, pa, *gain, row, group, cols, seed_a, out, sf);
    emit_train<stochastic>(b, pb, *gain, blockIdx.x * 64 + rt, blockIdx.y * 2 + ct,
                           gridDim.y * 2, seed_b, out_t, sf_t);
}

// 背景：两张缩放表都要求128行对齐，随机数按128位读取。
// 前因：缺少任一方向随机数或错位向量都会破坏两种布局的一致性。
// 过程：在宿主端校验约束，依次执行清零、全局归约及特化打包。
// 后果：支持同流CUDA图重放，调用方持有缓冲区直到发射完成。
extern "C" int launch_train(const Vec* x, float* gain, const uint4* noise, const uint4* noise_t, uint64_t* out,
                            uint8_t* sf, uint64_t* out_t, uint8_t* sf_t, int m, int k, int square, int philox,
                            int pow2, cudaStream_t stream) {
    if ((pow2 && (noise || square)) || !x || !gain || !out || !sf || !out_t || !sf_t || m <= 0 || m % 128 || k <= 0 || k % 128 ||
        m > 32 * 65535 || m > INT32_MAX / k || (philox ? (!noise || noise_t) : bool(noise) != bool(noise_t)) || (square && noise) ||
        uintptr_t(x) % 32 || uintptr_t(gain) % 4 || uintptr_t(noise) % 16 || uintptr_t(noise_t) % 16 ||
        uintptr_t(out) % 8 || uintptr_t(out_t) % 8)
        return cudaErrorInvalidValue;
    const auto status = cudaMemsetAsync(gain, 0, sizeof(float), stream);
    if (status != cudaSuccess) return status;
    train_gain<<<1024, lanes, 0, stream>>>(x, m*k/16, gain, pow2);
    auto code = cudaGetLastError();
    if (code != cudaSuccess) return code;
    const dim3 blocks(k/64, m/32);
    if (philox)
        train_pair<false, true, true><<<blocks, lanes, 0, stream>>>(x, gain, noise, noise_t, out, sf, out_t, sf_t);
    else if (noise)
        train_pair<false, true><<<blocks, lanes, 0, stream>>>(x, gain, noise, noise_t, out, sf, out_t, sf_t);
    else if (square)
        train_pair<true, false><<<blocks, lanes, 0, stream>>>(x, gain, noise, noise_t, out, sf, out_t, sf_t);
    else
        train_pair<false, false><<<blocks, lanes, 0, stream>>>(x, gain, noise, noise_t, out, sf, out_t, sf_t);
    return cudaGetLastError();
}
