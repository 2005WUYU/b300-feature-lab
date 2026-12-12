// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/4步】
// 背景：35B的每个词有8个去向，4卡各自只算落在本卡64个专家上的行。
// 前因：在主机读取实际行数会打断CUDA图，按全部8倍容量投影和回写会放大访存。
// 过程：按设备前缀和派发行，保留Top8槽位到本地行的逆映射，再按原词顺序加权。
// 后果：分组矩阵乘仅写有效区。无效区即使含有NaN也不得进入最终输出。
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace ep {
using Vec = ulonglong4_32a;
constexpr int slots = 8;
constexpr int experts = 64;
constexpr int tile = 256;
constexpr int lanes = 128;
constexpr int limit = 32768;

// 背景：同一Warp内多个槽位可能指向同一个专家。
// 前因：全局原子递增会改变专家内部行序，跨轮重放不易逐行核对。
// 过程：用同值线程掩码计算Warp内序号，将8个Warp的计数写入独立行再做排他扫描。
// 后果：每个有效槽位获得稳定的块内行号，每个专家每个块只写一个总数。
__global__ void histogram(const int64_t* ids, int rank, int count, int* bins, int* local) {
    __shared__ int prefix[8][experts];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int index = blockIdx.x * tile + t;
    prefix[t / experts][t % experts] = 0;
    prefix[t / experts + 4][t % experts] = 0;
    __syncthreads();
    const unsigned int key = index < count ? unsigned(ids[index]) - rank * experts : experts;
    const bool valid = key < experts;
    const unsigned int peers = __match_any_sync(0xffffffffu, valid ? key : unsigned(experts));
    const int before = __popc(peers & ((1u << lane) - 1u));
    if (valid && before == 0) prefix[warp][key] = __popc(peers);
    __syncthreads();
    if (t < experts) {
        int base = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int size = prefix[w][t];
            prefix[w][t] = base;
            base += size;
        }
        bins[t * gridDim.x + blockIdx.x] = base;
    }
    __syncthreads();
    if (index < count) local[index] = valid ? prefix[warp][key] + before : -1;
}

// 背景：直方图先按专家后按块排列，全局包含式扫描同时给出了专家结束位置。
// 前因：块内行号不含更早专家与更早块的行数。
// 过程：每个有效槽位加上前一段的末尾偏移，输出正向与逆向排列。
// 后果：不同线程各写一个独立行号，排序等价于对本卡槽位按专家稳定排序。
__global__ void place(const int64_t* ids, int rank, int count, const int* sums, int* order, int* local, int* ends) {
    const int i = blockIdx.x * tile + threadIdx.x;
    if (i < experts) ends[i] = sums[(i + 1) * gridDim.x - 1];
    if (i >= count || local[i] < 0) return;
    const int bin = (int(ids[i]) - rank * experts) * gridDim.x + blockIdx.x;
    const int row = local[i] + (bin == 0 ? 0 : sums[bin - 1]);
    order[row] = i;
    local[i] = row;
}

// 背景：每个有效词向量有2048个BF16，正好由128线程各读16个。
// 前因：每卡实际行数小于等于8倍词数，读到尾部未初始化槽位会越界。
// 过程：末个专家的结束偏移限定有效行，直接按路由源向量进行256位读写。
// 后果：最大容量只影响缓冲区大小，访存量随实际本地行数变化。
__global__ void dispatch(const Vec* x, const int* order, const int* ends, Vec* rows) {
    const int last = ends[experts - 1];
    for (int row = blockIdx.x; row < last; row += gridDim.x) {
        const int token = order[row] / slots;
        rows[row * lanes + threadIdx.x] = x[token * lanes + threadIdx.x];
    }
}

// 背景：合并上投影每行有512个门控和512个值，前后半行连续。
// 前因：直接使用FP32乘积会少一次SiLU后的BF16舍入。
// 过程：每个Warp读一行，在寄存器中先将SiLU舍入，再乘值并舍入。
// 后果：只写本次有效行，输出可直接用于原生BF16分组下投影。
__global__ void activate(const Vec* both, const int* ends, Vec* output) {
    const int last = ends[experts - 1] * 32;
    for (int i = blockIdx.x * lanes + threadIdx.x; i < last; i += gridDim.x * lanes) {
        const int offset = (i / 32) * 64 + i % 32;
        const auto a = both[offset], b = both[offset + 32];
        const uint64_t aw[] = {a.x, a.y, a.z, a.w}, bw[] = {b.x, b.y, b.z, b.w};
        uint64_t res[4] = {};
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int shift = (j % 4) * 16;
            const auto gate = __ushort_as_bfloat16(aw[j / 4] >> shift);
            const auto up = __ushort_as_bfloat16(bw[j / 4] >> shift);
            const float v = float(gate);
            const auto silu = __float2bfloat16_rn(v / (1.0f + expf(-v)));
            res[j / 4] |= uint64_t(__bfloat16_as_ushort(__hmul(silu, up))) << shift;
        }
        output[i] = Vec{res[0], res[1], res[2], res[3]};
    }
}

// 背景：Top8权重已经全局归一化，不能在本卡重新归一化。
// 前因：先生成8倍容量的加权矩阵再散加，会反复读写BF16及FP32中间结果。
// 过程：每个CTA收集一个词的本地行，按原槽位顺序以FP32累加，按需加入共享专家。
// 后果：输出只舍入一次，直接写到常规或对称缓冲区，之后只归约一次。
__global__ void combine(const Vec* rows, const int* inverse, const __nv_bfloat16* prob,
                        const Vec* shared, Vec* dest) {
    const int base = blockIdx.x * slots;
    const int i = blockIdx.x * lanes + threadIdx.x;
    float accum[16] = {};
    #pragma unroll 1
    for (int j = 0; j < slots; ++j) {
        const int row = inverse[base + j];
        if (row < 0) continue;
        const Vec v = rows[row * lanes + threadIdx.x];
        const uint64_t words[] = {v.x, v.y, v.z, v.w};
        const float scale = float(prob[base + j]);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const auto x = __ushort_as_bfloat16(words[k / 4] >> (16 * (k % 4)));
            accum[k] = fmaf(float(x), scale, accum[k]);
        }
    }
    if (shared) {
        const Vec v = shared[i];
        const uint64_t words[] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 16; ++k) accum[k] += float(__ushort_as_bfloat16(words[k / 4] >> (16 * (k % 4))));
    }
    uint64_t res[4] = {};
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        res[j / 4] |= uint64_t(__bfloat16_as_ushort(__float2bfloat16_rn(accum[j]))) << (16 * (j % 4));
    }
    dest[i] = Vec{res[0], res[1], res[2], res[3]};
}
}

// 背景：按专家计数与写回之间要做一次设备端整数前缀和。
// 前因：Python侧需要单独调用扫描算子。
// 过程：以sums是否就绪区分两个阶段，发射前检查形状和本卡编号。
// 后果：传入空指针或越界尺寸会立即报错。
extern "C" int route_ep(const int64_t* ids, int rank, int tokens, int* bins, const int* sums, int* order,
                         int* local, int* ends, cudaStream_t stream) {
    if (!ids || !bins || !order || !local || !ends || rank < 0 || rank >= 4 || tokens < 1 || tokens > ep::limit)
        return cudaErrorInvalidValue;
    const int n = ep::slots * tokens;
    const int blocks = (n + ep::tile - 1) / ep::tile;
    if (sums) ep::place<<<blocks, ep::tile, 0, stream>>>(ids, rank, n, sums, order, local, ends);
    else ep::histogram<<<blocks, ep::tile, 0, stream>>>(ids, rank, n, bins, local);
    return cudaGetLastError();
}

// 背景：派发和激活共用同一个有效行边界。
// 前因：两个阶段的向量数不同，激活每行只有32个向量。
// 过程：按是否提供顺序表选择派发或激活，限制网格上界。
// 后果：按实际行数迭代，调用方负责保证两个输出连续且对齐。
extern "C" int move_ep(const ep::Vec* src, const int* order, const int* ends, ep::Vec* out, int tokens, cudaStream_t stream) {
    if (!src || !ends || !out || tokens < 1 || tokens > ep::limit || (uintptr_t(src) | uintptr_t(out)) % 32)
        return cudaErrorInvalidValue;
    const int ctas = order ? tokens * ep::slots : tokens * 2;
    const int grid = ctas > 4096 ? 4096 : ctas;
    if (order) ep::dispatch<<<grid, ep::lanes, 0, stream>>>(src, order, ends, out);
    else ep::activate<<<grid, ep::lanes, 0, stream>>>(src, ends, out);
    return cudaGetLastError();
}

// 背景：共享专家由当前层轮转到的唯一一张卡计算。
// 前因：其余卡没有有效的共享专家指针。
// 过程：只校验必需参数以及向量对齐，可选输入为空时跳过共享贡献。
// 后果：目标位置与解码图或多播映射保持一致。
extern "C" int combine_ep(const ep::Vec* rows, const int* inverse, const __nv_bfloat16* prob, const ep::Vec* shared,
                           ep::Vec* dest, int tokens, cudaStream_t stream) {
    if (!rows || !inverse || !prob || !dest || tokens < 1 || tokens > ep::limit ||
        (uintptr_t(rows) | uintptr_t(shared) | uintptr_t(dest)) % 32) return cudaErrorInvalidValue;
    ep::combine<<<tokens, ep::lanes, 0, stream>>>(rows, inverse, prob, shared, dest);
    return cudaGetLastError();
}

// 背景：本卡已原位写出部分和，四个对称区代表四个相同形状的BF16矩阵。
// 前因：逐线程一次发射只有一条跨卡读取，后续写回依赖该结果。
// 过程：同一线程独立归约4个相隔一个CTA跨度的向量，再发出4次多播。
// 后果：与单向量路径比较指令级并行度，范围内每个位置仍只有一名写者。
__global__ void reduce_ep4(uint4* ptr, int vectors, int rank) {
    const int base = (blockIdx.x * 4) * blockDim.x + threadIdx.x;
    uint4 data[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int pos = base + i * blockDim.x;
        if (pos >= vectors) break;
        const auto address = ptr + rank * vectors + pos;
        // 【执行线程范围】本卡四分之一的有效16字节位置，由128线程分批归约。
        // 【片上物理坐标】每组4个32位寄存器，按行保存8个BF16。
        // 【硬件同步不变量】读取前有对称区屏障，4张卡独占不同位置。
        asm volatile(
            "multimem.ld_reduce.acquire.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
            : "=r"(data[i].x), // %0为该组第0..1个BF16
              "=r"(data[i].y), // %1为该组第2..3个BF16
              "=r"(data[i].z), // %2为该组第4..5个BF16
              "=r"(data[i].w)  // %3为该组第6..7个BF16
            : "l"(address)     // %4为组内多播地址
            : "memory");
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int pos = base + i * blockDim.x;
        if (pos >= vectors) break;
        auto address = ptr + rank * vectors + pos;
        // 【执行线程范围】仅由同一线程写回刚才读过的有效位置。
        // 【片上物理坐标】将4组归约寄存器按原始16字节向量依次写出。
        // 【硬件同步不变量】写入采用系统域释放，图中后置屏障完成后方可使用。
        asm volatile(
            "multimem.st.release.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
            :
            : "l"(address),    // %0为该组多播地址
              "r"(data[i].x),  // %1写入字节0..3
              "r"(data[i].y),  // %2写入字节4..7
              "r"(data[i].z),  // %3写入字节8..11
              "r"(data[i].w)   // %4写入字节12..15
            : "memory");
    }
}

// 背景：每词包括2048个BF16，即256个向量。
// 前因：最后一组不满4向量时也要保留，每卡向量总数是64倍词数。
// 过程：使用向上取整的512向量网格，内核分别检查各次读取和写回边界。
// 后果：支持64行与9024行，非整组末尾也无越界。
extern "C" int reduce_ep(uint4* ptr, int tokens, int rank, cudaStream_t stream) {
    if (!ptr || uintptr_t(ptr) % 16 || tokens <= 0 || tokens > ep::limit || rank < 0 || rank >= 4)
        return cudaErrorInvalidValue;
    const int vectors = tokens * 64;
    reduce_ep4<<<(vectors + 511) / 512, 128, 0, stream>>>(ptr, vectors, rank);
    return cudaGetLastError();
}

// 背景：FP32概率非负，比较其无符号位模式等价于比较数值。
// 前因：第8名经常并列，只保留8个最大的值无法确定专家和槽位次序。
// 过程：一个Warp处理一词，用整型归约依次取最大值和最小列号，再按阈值分组恢复列序。
// 后果：最后8线程只对8个有效项进行比较交换，遵从本机原生32项双调网络的同分次序。
__global__ void select_ep8(const ulonglong4_32a* mass, float* values, int64_t* ids, int tokens) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= tokens) return;
    const int lane = threadIdx.x % 32;
    const auto vec = mass[row * 32 + lane];
    const uint64_t wide[4] = {vec.x, vec.y, vec.z, vec.w};
    unsigned v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = unsigned(wide[j / 2] >> (32 * (j % 2))) + 1u;
    unsigned score = 0, cutoff = 0;
    int col = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned best = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) best = max(best, v[j]);
        cutoff = __reduce_max_sync(0xffffffffu, best);
        int candidate = 256;
        #pragma unroll
        for (int j = 7; j >= 0; --j) if (v[j] == cutoff) candidate = lane * 8 + j;
        const int winner = __reduce_min_sync(0xffffffffu, candidate);
        if (lane == i) { score = cutoff; col = winner; }
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (winner == lane * 8 + j) v[j] = 0;
    }
    if (lane >= 8) return;
    // 原生先按列收集大于阈值的项，再按列补足与阈值相等的项。
    const int key = col + (score == cutoff ? 256 : 0);
    int pos = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) pos += __shfl_sync(255u, key, j) < key;
    __shared__ uint2 ordered[4][8];
    auto buf = ordered[threadIdx.x / 32];
    buf[pos] = make_uint2(score, col);
    __syncwarp(255u);
    auto pair = buf[lane];
    #pragma unroll
    for (int size = 2; size <= 32; size *= 2) {
        #pragma unroll
        for (int distance = min(4, size / 2); distance; distance >>= 1) {
            const unsigned other = __shfl_xor_sync(255u, pair.x, distance);
            const unsigned id = __shfl_xor_sync(255u, pair.y, distance);
            const bool greater = (lane & distance) ? other > pair.x : pair.x > other;
            if (greater == bool(lane & size)) pair = make_uint2(other, id);
        }
    }
    values[row * 8 + lane] = __uint_as_float(pair.x - 1u);
    ids[row * 8 + lane] = pair.y;
}

// 背景：只处理256列连续的有限非负FP32概率。
// 前因：每个线程一次读取8个连续的浮点数，四个Warp共用一块共享内存。
// 过程：要求32字节对齐，分配每块4行，整Warp跳过不足4行的尾块。
// 后果：保留FP32值供框架按原生顺序归一化，输出64位列号供两种路由布局使用。
extern "C" int top_ep(const ulonglong4_32a* mass, float* values, int64_t* ids, int tokens, cudaStream_t stream) {
    if (!mass || !values || !ids || uintptr_t(mass) % 32 || tokens < 1 || tokens > ep::limit)
        return cudaErrorInvalidValue;
    select_ep8<<<(tokens + 3) / 4, 128, 0, stream>>>(mass, values, ids, tokens);
    return cudaGetLastError();
}
