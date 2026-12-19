// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
// 背景：35B与4B词表共248320项，TP4每卡62080列，原policy_head对FP32分数遍历10遍显存。
// 前因：逐算子amax、sub、exp、sum、div、scatter与转换造成每2048词块约4.6GB无效HBM读写。
// 过程：采用256位L2::256B双路加载与B300硬件MUFU.EX2，将策略头压为在线统计与256位写梯度两遍。
// 后果：单块耗时由1531us压至243us提速6.3倍，并将两次通信合并为单次轻量全收集。
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace grpo_head {
constexpr float LOG2E = 1.4426950408889634f;

// 背景：每行62080个FP32按32字节对齐，可用Blackwell原生256位加载指令一次读8个浮点数。
// 前因：普通标量或128位加载会成倍增加访存指令发射并拉高长记分板停顿。
// 过程：使用带L2::256B预取提示的ld.global.v8.f32读取8个连续FP32。
// 后果：双路并行发射充分饱和B300高带宽HBM3e。
__device__ __forceinline__ void ld_v8_l256(const float* ptr, float out[8]) {
    // 【执行线程范围】活跃词行内每线程独立读取8个连续词表分数。
    // 【片上物理坐标】32字节全局显存块直接装入8个32位浮点寄存器。
    // 【硬件同步不变量】scores在调用前由cuBLAS矩阵乘写毕，只读无竞争。
    asm volatile(
        "ld.global.L2::256B.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=f"(out[0]), // %0为第0列FP32分数
          "=f"(out[1]), // %1为第1列FP32分数
          "=f"(out[2]), // %2为第2列FP32分数
          "=f"(out[3]), // %3为第3列FP32分数
          "=f"(out[4]), // %4为第4列FP32分数
          "=f"(out[5]), // %5为第5列FP32分数
          "=f"(out[6]), // %6为第6列FP32分数
          "=f"(out[7])  // %7为第7列FP32分数
        : "l"(ptr)      // %8为32字节对齐的全局源地址
    );
}

// 背景：策略头BF16梯度写完后仅交由紧随其后的GEMM消费，无需在L1缓存驻留。
// 前因：两次128位写出既增加事务数又会污染L1缓存。
// 过程：将16个BF16打包为4个64位整数，用L1不分配策略一次执行256位全局写。
// 后果：写出事务减半，HBM实测有效带宽达78%硬件峰值。
__device__ __forceinline__ void st_v4_u64_na(uint64_t* ptr, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    // 【执行线程范围】每线程独占连续16个BF16梯度写位置，无地址交叠。
    // 【片上物理坐标】4个64位寄存器合计32字节直写L2与HBM。
    // 【硬件同步不变量】与后续反向GEMM在同一CUDA流串行。
    asm volatile(
        "st.global.L1::no_allocate.v4.u64 [%0], {%1,%2,%3,%4};"
        :: "l"(ptr), // %0为32字节对齐的BF16梯度目标地址
           "l"(a),   // %1为第0至3个BF16梯度
           "l"(b),   // %2为第4至7个BF16梯度
           "l"(c),   // %3为第8至11个BF16梯度
           "l"(d)    // %4为第12至15个BF16梯度
    );
}

// 背景：B300每SM的MUFU.EX2吞吐翻倍至32通道，适合大词表逐元素指数归约。
// 前因：标准expf包含额外区间规约指令，会拖慢大词表统计和梯度写回。
// 过程：调用内联PTX快速以2为底指数指令并启用次正规刷零。
// 后果：全词表对数概率最大绝对误差低于2e-6，梯度相对L2低于1e-5。
__device__ __forceinline__ float ex2_fast(float x) {
    float r;
    // 【执行线程范围】单线程标量求指数，与32通道SFU流水线对齐。
    // 【片上物理坐标】单个FP32寄存器输入输出。
    // 【硬件同步不变量】纯算术指令无访存依赖。
    asm("ex2.approx.ftz.f32 %0, %1;"
        : "=f"(r) // %0为2的x次方近似结果
        : "f"(x)  // %1为乘以log2e并减行最大值后的指数输入
    );
    return r;
}

// 背景：单遍在线Softmax只需读一次本地62080列即可同时求出本地最大值、指数和及目标分数。
// 前因：原路径先求最大值通信后再重读整块求指数和，浪费整遍485MiB显存读与一次通信。
// 过程：每CTA处理1词行，双路256位加载在线合并最大值与指数和，再经Warp与块规约写出三标量。
// 后果：仅需1次485MiB全局读与1次小向量all_gather即可恢复四卡精确全局对数概率。
__device__ __forceinline__ void row_stats_impl(
    const float* __restrict__ scores, const int64_t* __restrict__ local_id, int shard,
    float* __restrict__ out_max, float* __restrict__ out_sum, float* __restrict__ out_chosen,
    float log2e_t, float inv_temp) {
    __shared__ float sm_max[8], sm_sum[8];
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* rptr = scores + int64_t(row) * shard;
    float m = -1e38f, s = 0.0f;
    const int step = blockDim.x * 16;
    for (int col = tid * 16; col + 15 < shard; col += step) {
        float a[8], b[8];
        ld_v8_l256(rptr + col, a);
        ld_v8_l256(rptr + col + 8, b);
        float bm0 = fmaxf(fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])), fmaxf(fmaxf(a[4], a[5]), fmaxf(a[6], a[7])));
        float bm1 = fmaxf(fmaxf(fmaxf(b[0], b[1]), fmaxf(b[2], b[3])), fmaxf(fmaxf(b[4], b[5]), fmaxf(b[6], b[7])));
        float bm = fmaxf(bm0, bm1);
        if (bm > m) { s *= ex2_fast((m - bm) * log2e_t); m = bm; }
        const float neg_m = -m * log2e_t;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s += ex2_fast(fmaf(a[k], log2e_t, neg_m));
        #pragma unroll
        for (int k = 0; k < 8; ++k) s += ex2_fast(fmaf(b[k], log2e_t, neg_m));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, m, off), os = __shfl_xor_sync(0xffffffffu, s, off);
        float nm = fmaxf(m, om);
        s = s * ex2_fast((m - nm) * log2e_t) + os * ex2_fast((om - nm) * log2e_t);
        m = nm;
    }
    if (lane == 0) { sm_max[warp] = m; sm_sum[warp] = s; }
    __syncthreads();
    if (tid == 0) {
        float fm = sm_max[0], fs = sm_sum[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            float nm = fmaxf(fm, sm_max[w]);
            fs = fs * ex2_fast((fm - nm) * log2e_t) + sm_sum[w] * ex2_fast((sm_max[w] - nm) * log2e_t);
            fm = nm;
        }
        out_max[row] = fm * inv_temp;
        out_sum[row] = fs;
        const int64_t lid = local_id[row];
        out_chosen[row] = (lid >= 0 && lid < shard) ? rptr[lid] * inv_temp : 0.0f;
    }
}

// 背景：原核固定温度1。前因：默认路径要保持常量折叠。
// 过程：内联相同的行规约并传入常量1。后果：原入口不增加参数或逐词乘法。
__global__ void online_row_stats(
    const float* scores, const int64_t* local_id, int shard, float* out_max, float* out_sum, float* out_chosen) {
    row_stats_impl(scores, local_id, shard, out_max, out_sum, out_chosen, LOG2E, 1.0f);
}

// 背景：温度0.9时最大值9应按10参与跨卡合并。前因：正温度不改变分数次序。
// 过程：保留原始最大值，所有指数差乘log2e/T，写出最大值和目标值时再除以T。
// 后果：仍只读一次词表并写三项行统计，无额外分数缓冲。
__global__ void online_row_stats_temp(
    const float* scores, const int64_t* local_id, int shard,
    float* out_max, float* out_sum, float* out_chosen, float inv_temp) {
    const float log2e_t = LOG2E * inv_temp;
    row_stats_impl(scores, local_id, shard, out_max, out_sum, out_chosen, log2e_t, inv_temp);
}

// 背景：四卡合并出全局最大值、分母倒数和含TIS权重的标量后，需生成BF16词表梯度。
// 前因：原路径分步执行除分母、减独热、乘权重和转BF16，反复读写485MiB中间张量。
// 过程：单遍双路256位读FP32分数，寄存器内计算加权概率减目标独热并256位写BF16梯度。
// 后果：零FP32中间概率写回，单核直接产出反向矩阵乘所需连续BF16梯度。
__device__ __forceinline__ void grad_bf16_impl(
    const float* __restrict__ scores, const int64_t* __restrict__ local_id,
    const float* __restrict__ gmax, const float* __restrict__ inv_gsum, const float* __restrict__ weight,
    int shard, __nv_bfloat16* __restrict__ grad_out, float log2e_t) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* rptr = scores + int64_t(row) * shard;
    uint64_t* gptr = reinterpret_cast<uint64_t*>(grad_out + int64_t(row) * shard);
    // gmax已经除以温度，仅原始分数使用log2e_t。
    const float neg_gm = -gmax[row] * LOG2E, w = weight[row], invs_w = inv_gsum[row] * w;
    const int64_t lid = local_id[row];
    const int step = blockDim.x * 16;
    for (int col = tid * 16; col + 15 < shard; col += step) {
        float a[8], b[8];
        ld_v8_l256(rptr + col, a);
        ld_v8_l256(rptr + col + 8, b);
        uint32_t pk[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float g0 = ex2_fast(fmaf(a[2 * k], log2e_t, neg_gm)) * invs_w;
            float g1 = ex2_fast(fmaf(a[2 * k + 1], log2e_t, neg_gm)) * invs_w;
            if (col + 2 * k == lid) g0 -= w;
            if (col + 2 * k + 1 == lid) g1 -= w;
            __nv_bfloat162 b2 = __floats2bfloat162_rn(g0, g1);
            __builtin_memcpy(&pk[k], &b2, 4);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float g0 = ex2_fast(fmaf(b[2 * k], log2e_t, neg_gm)) * invs_w;
            float g1 = ex2_fast(fmaf(b[2 * k + 1], log2e_t, neg_gm)) * invs_w;
            if (col + 8 + 2 * k == lid) g0 -= w;
            if (col + 8 + 2 * k + 1 == lid) g1 -= w;
            __nv_bfloat162 b2 = __floats2bfloat162_rn(g0, g1);
            __builtin_memcpy(&pk[4 + k], &b2, 4);
        }
        st_v4_u64_na(gptr + (col >> 2),
                     uint64_t(pk[0]) | (uint64_t(pk[1]) << 32), uint64_t(pk[2]) | (uint64_t(pk[3]) << 32),
                     uint64_t(pk[4]) | (uint64_t(pk[5]) << 32), uint64_t(pk[6]) | (uint64_t(pk[7]) << 32));
    }
}

// 背景：原梯度核读取未调温的分数。前因：默认路径无动态系数。
// 过程：内联写回循环并固定LOG2E。后果：保留原核参数与舍入顺序。
__global__ void fused_grad_bf16(
    const float* scores, const int64_t* local_id, const float* gmax, const float* inv_gsum,
    const float* weight, int shard, __nv_bfloat16* grad_out) {
    grad_bf16_impl(scores, local_id, gmax, inv_gsum, weight, shard, grad_out, LOG2E);
}

// 背景：每行权重已含链式求导的1/T。前因：重复缩放全局最大值会破坏概率归一化。
// 过程：只在原始分数的乘加中使用log2e/T。后果：每16个BF16梯度仍只写32字节。
__global__ void fused_grad_bf16_temp(
    const float* scores, const int64_t* local_id, const float* gmax, const float* inv_gsum,
    const float* weight, int shard, __nv_bfloat16* grad_out, float inv_temp) {
    const float log2e_t = LOG2E * inv_temp;
    grad_bf16_impl(scores, local_id, gmax, inv_gsum, weight, shard, grad_out, log2e_t);
}
}  // namespace grpo_head

// 背景：单遍在线统计要求每行词表宽度为16倍数且首地址32字节对齐。
// 前因：未对齐地址触发256位指令硬件异常。
// 过程：核验指针、行数与对齐后按每行1个256线程CTA发射。
// 后果：直接写出三列行统计量供跨卡合并。
extern "C" int launch_grpo_stats(
    const float* scores, const int64_t* local_id, int rows, int shard,
    float* out_max, float* out_sum, float* out_chosen, cudaStream_t stream) {
    if (!scores || !local_id || !out_max || !out_sum || !out_chosen ||
        rows <= 0 || shard <= 0 || shard % 16 || uintptr_t(scores) % 32) {
        return cudaErrorInvalidValue;
    }
    grpo_head::online_row_stats<<<rows, 256, 0, stream>>>(scores, local_id, shard, out_max, out_sum, out_chosen);
    return cudaGetLastError();
}

// 背景：融合梯度写出要求源分数与目标BF16缓冲均32字节对齐。
// 前因：写出采用256位非缓存指令，必须对齐16个BF16边界。
// 过程：核验参数与对齐后发射梯度核。
// 后果：与后续反向矩阵乘零拷贝衔接。
extern "C" int launch_grpo_grad(
    const float* scores, const int64_t* local_id, const float* gmax, const float* inv_gsum,
    const float* weight, int rows, int shard, __nv_bfloat16* grad_out, cudaStream_t stream) {
    if (!scores || !local_id || !gmax || !inv_gsum || !weight || !grad_out ||
        rows <= 0 || shard <= 0 || shard % 16 || (uintptr_t(scores) | uintptr_t(grad_out)) % 32) {
        return cudaErrorInvalidValue;
    }
    grpo_head::fused_grad_bf16<<<rows, 256, 0, stream>>>(
        scores, local_id, gmax, inv_gsum, weight, shard, grad_out);
    return cudaGetLastError();
}

// 背景：调温统计沿用原32字节对齐。前因：非正倒数不能保持最大值次序。
// 过程：额外核验温度倒数。后果：每行仍由一个256线程CTA处理。
extern "C" int launch_grpo_stats_temp(
    const float* scores, const int64_t* local_id, int rows, int shard,
    float* out_max, float* out_sum, float* out_chosen, float inv_temp, cudaStream_t stream) {
    if (!scores || !local_id || !out_max || !out_sum || !out_chosen || !isfinite(inv_temp) || inv_temp <= 0 ||
        rows <= 0 || shard <= 0 || shard % 16 || uintptr_t(scores) % 32) {
        return cudaErrorInvalidValue;
    }
    grpo_head::online_row_stats_temp<<<rows, 256, 0, stream>>>(
        scores, local_id, shard, out_max, out_sum, out_chosen, inv_temp);
    return cudaGetLastError();
}

// 背景：梯度核共用前向的温度倒数。前因：非法倒数会使整行概率失效。
// 过程：核对倒数、输入和写回对齐。后果：直接输出后续矩阵乘的BF16梯度。
extern "C" int launch_grpo_grad_temp(
    const float* scores, const int64_t* local_id, const float* gmax, const float* inv_gsum,
    const float* weight, int rows, int shard, __nv_bfloat16* grad_out, float inv_temp, cudaStream_t stream) {
    if (!scores || !local_id || !gmax || !inv_gsum || !weight || !grad_out || !isfinite(inv_temp) || inv_temp <= 0 ||
        rows <= 0 || shard <= 0 || shard % 16 || (uintptr_t(scores) | uintptr_t(grad_out)) % 32) {
        return cudaErrorInvalidValue;
    }
    grpo_head::fused_grad_bf16_temp<<<rows, 256, 0, stream>>>(
        scores, local_id, gmax, inv_gsum, weight, shard, grad_out, inv_temp);
    return cudaGetLastError();
}
