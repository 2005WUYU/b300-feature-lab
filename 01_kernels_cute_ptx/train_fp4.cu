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

// 背景：11008个词对应688组16行，每组内所有特征和两次打包必须共用16个符号。
// 前因：若沿特征列或线程号取随机数，dY与X会乘不同的对角阵，精确乘积也会变化。
// 过程：将本投影密钥与行组序号按无符号32位混合，低16位依次指定各词的符号。
// 后果：符号与列宽无关，前向保留密钥供反向使用，不占用随机舍入的Philox计数。
__device__ __forceinline__ unsigned signs(unsigned key, unsigned group) {
    unsigned u = key + 0x9e3779b9u * (group + 1);
    u = (u ^ (u >> 16)) * 0x7feb352du;
    u = (u ^ (u >> 15)) * 0x846ca68bu;
    return u ^ (u >> 16);
}

// 【执行线程范围】每16个相邻线程各取同一列的1个词，完整Warp参与四次异或交换。
// 【片上物理坐标】组内0..15号线程的配对间隔依次为1、2、4、8，末级除以4完成归一化。
// 【硬件同步不变量】32个线程均执行交换。先统一符号，再计算左加右与左减右，不能反转减法。
__device__ __forceinline__ float shuffle16(float value, unsigned mask, int row) {
    float x = (mask >> (row & 15)) & 1u ? -value : value;
    #pragma unroll
    for (int step = 1; step < 16; step *= 2) {
        float peer = __shfl_xor_sync(0xffffffffu, x, step, 16);
        x = (row & step) ? peer - x : x + peer;
    }
    return x * 0.25f;
}

#ifdef TRAIN_F32X2
// 【执行线程范围】每个线程在第二至四级各执行4对双路加减，首级仍按相邻标量配对。
// 【片上物理坐标】两个相邻词占一个64位寄存器对，低位是偶数词，高位是奇数词。
// 【硬件同步不变量】先把两组输入移入局部寄存器，再拆出和与差，不跨线程且不改变归约顺序。
__device__ __forceinline__ void butterfly2(float* left, float* right) {
    asm volatile(
        "{ .reg .b64 a, b, p, q;\n\t"
        "mov.b64 a, {%4,%5};\n\t"
        "mov.b64 b, {%6,%7};\n\t"
        "add.rn.f32x2 p, a, b;\n\t"
        "sub.rn.f32x2 q, a, b;\n\t"
        "mov.b64 {%0,%1}, p;\n\t"
        "mov.b64 {%2,%3}, q; }"
        : "=f"(left[0]),  // %0为偶数词之和
          "=f"(left[1]),  // %1为奇数词之和
          "=f"(right[0]), // %2为偶数词之差
          "=f"(right[1])  // %3为奇数词之差
        : "f"(left[0]),   // %4为左半段偶数词
          "f"(left[1]),   // %5为左半段奇数词
          "f"(right[0]),  // %6为右半段偶数词
          "f"(right[1])   // %7为右半段奇数词
    );
}
#endif

// 【执行线程范围】共享内存转置后，每个线程独占同一列的16个相邻词。
// 【片上物理坐标】16个FP32寄存器原位执行4级共32对加减，使用与洗牌方案相同的符号。
// 【硬件同步不变量】转置屏障已经完成，无跨线程读写。两个旧值都要先读出再覆盖。
__device__ __forceinline__ void butterfly16(float* v, unsigned mask) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = mask & (1u << i) ? -v[i] : v[i];
    }
    #pragma unroll
    for (int step = 1; step < 16; step *= 2) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (!(i & step)) {
#ifdef TRAIN_F32X2
                if (step >= 2) {
                    if (!(i & 1)) butterfly2(v + i, v + i + step);
                    continue;
                }
#endif
                float x = v[i], y = v[i + step];
                v[i] = x + y;
                v[i + step] = x - y;
            }
        }
    }
#ifndef TRAIN_FOLD
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= 0.25f;
#endif
}

// 背景：每个CTA覆盖32×64个BF16值，即8个16×16块。
// 前因：转置后1D16沿另一条轴取峰值，只有2D块可以在两个方向共用峰值。
// 过程：共享内存以65列存储原值，屏障后分别读出每行16值和每列16值。
// 后果：两个方向各有128个独占写入，转置方向无需全局临时矩阵。
template<bool square, bool stochastic, bool philox = false, int rotate = 0>
__global__ void train_pair(const Vec* x, const float* gain, const uint4* noise, const uint4* noise_t,
                           uint64_t* out, uint8_t* sf, uint64_t* out_t, uint8_t* sf_t,
                           float* gain_t = nullptr, unsigned key = 0) {
    __shared__ float tile[32][65];
    __shared__ float maxima[8][16];
    const int t = threadIdx.x;
    const int r = rotate == 1 ? t % 32 : t / 4, c = rotate == 1 ? t / 32 : t % 4;
    const int row = blockIdx.y * 32 + r, group = blockIdx.x * 4 + c;
    const int cols = gridDim.x * 4;
    const Vec raw = x[row * cols + group];
    const uint64_t pieces[] = {raw.x, raw.y, raw.z, raw.w};
    float a[16], b[16], pa = 0.0f, pb = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t bits = (pieces[j / 4] >> ((j % 4) * 16)) & 0xffff;
        a[j] = __uint_as_float(bits << 16);
        pa = fmaxf(pa, fabsf(a[j]));
        float value = a[j];
        if constexpr (rotate == 1) value = shuffle16(value, signs(key, row / 16), r);
        tile[r][shared_column(16*c+j)] = value;
    }
    if constexpr (square) maxima[(r/16)*4+c][r%16] = pa;
    __syncthreads();
    // 洗牌布局改变线程与输入行的绑定。用原行列还原转置的线程编号，保证Philox子序列仍对应同一位置。
    const int logical = rotate == 1 ? r * 4 + c : t;
    const int rt = logical / 2, ct = logical % 2;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        b[j] = tile[16*ct+j][shared_column(rt)];
        if constexpr (square) {
            pa = fmaxf(pa, maxima[(r/16)*4+c][j]);
            pb = fmaxf(pb, maxima[ct*4+rt/16][j]);
        }
    }
    if constexpr (rotate == 2) butterfly16(b, signs(key, blockIdx.y * 2 + ct));
    if constexpr (!square) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) pb = fmaxf(pb, fabsf(b[j]));
    }
    // 每个变换结果是16个带符号值之和除以4，故上界为原峰值的4倍。
    // 只对转置方向采用这个上界，避免改变前向和dX，也不用额外归约。次正规刻度需另测。
    float gt = *gain;
    if constexpr (rotate) {
        gt *= 4.0f;
        if (!t && !blockIdx.x && !blockIdx.y) *gain_t = gt;
    }
#ifdef TRAIN_FOLD
    // 寄存器版本省去16次除以4。把同一因子补入量化分母，外部增益仍为原来的4倍。
    if constexpr (rotate == 2) gt *= 4.0f;
#endif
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
    emit_train<stochastic>(b, pb, gt, blockIdx.x * 64 + rt, blockIdx.y * 2 + ct,
                           gridDim.y * 2, seed_b, out_t, sf_t);
}

// 背景：两张缩放表都要求128行对齐，随机数按128位读取。
// 前因：缺少任一方向随机数或错位向量都会破坏两种布局的一致性。
// 过程：在宿主端校验约束，依次执行清零、全局归约及特化打包。
// 后果：支持同流CUDA图重放，调用方持有缓冲区直到发射完成。
extern "C" int launch_train(const Vec* x, float* gain, const uint4* noise, const uint4* noise_t, uint64_t* out,
                            uint8_t* sf, uint64_t* out_t, uint8_t* sf_t, int m, int k, int square, int philox,
                            int pow2, int rotate, unsigned key, float* gain_t, cudaStream_t stream) {
    if (rotate < 0 || rotate > 2 || bool(rotate) != bool(gain_t) || uintptr_t(gain_t) % 4 ||
        (rotate && (square || (noise && !philox) || gain == gain_t))) return cudaErrorInvalidValue;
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
    if (rotate == 1 && philox)
        train_pair<false, true, true, 1><<<blocks, lanes, 0, stream>>>(x, gain, noise, noise_t, out, sf, out_t, sf_t, gain_t, key);
    else if (rotate == 1)
        train_pair<false, false, false, 1><<<blocks, lanes, 0, stream>>>(x, gain, noise, noise_t, out, sf, out_t, sf_t, gain_t, key);
    else if (rotate == 2 && philox)
        train_pair<false, true, true, 2><<<blocks, lanes, 0, stream>>>(x, gain, noise, noise_t, out, sf, out_t, sf_t, gain_t, key);
    else if (rotate == 2)
        train_pair<false, false, false, 2><<<blocks, lanes, 0, stream>>>(x, gain, noise, noise_t, out, sf, out_t, sf_t, gain_t, key);
    else if (philox)
        train_pair<false, true, true><<<blocks, lanes, 0, stream>>>(x, gain, noise, noise_t, out, sf, out_t, sf_t);
    else if (noise)
        train_pair<false, true><<<blocks, lanes, 0, stream>>>(x, gain, noise, noise_t, out, sf, out_t, sf_t);
    else if (square)
        train_pair<true, false><<<blocks, lanes, 0, stream>>>(x, gain, noise, noise_t, out, sf, out_t, sf_t);
    else
        train_pair<false, false><<<blocks, lanes, 0, stream>>>(x, gain, noise, noise_t, out, sf, out_t, sf_t);
    return cudaGetLastError();
}
