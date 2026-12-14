// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
// 背景：11008个词共有88064个槽，每个槽至多对应本卡一行。
// 前因：按专家行原子散加会使同一词的累加顺序随调度变化。
// 过程：沿逆表读取有效行，每线程读16个BF16，按槽顺序做FP32累加。
// 后果：前向排列可直接用于反向，尾部未初始化行不参与任何归约。
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace grad {
using BF = __nv_bfloat16;
using Vec = ulonglong4_32a;
union Values { Vec bits; BF x[16]; __device__ Values() {} };
constexpr int top = 8, lanes = 128, warp = 32, vectors = 128, experts = 64;
constexpr int limit = 32768;

// 背景：基线按专家行序把FP32乘积加回原词，同词本卡通常只有两行。
// 前因：直接按Top8概率序相加会在临界值改变BF16舍入，影响后续层的路由。
// 过程：前8线程求各行的次序，负行移到末尾。全块沿行号递增读取并累加。
// 后果：重现紧凑派发的加法顺序，只有有效行产生HBM读取，无需单独排序核。
// 【执行线程范围】每词128线程，前8线程各处理一个槽，全体各处理16列。
// 【片上物理坐标】共享区8个行号与8个FP32概率，寄存器中保留16个部分和。
// 【硬件同步不变量】先写共享区，再全块同步，所有合法行号互异，负行用槽号区分。
__global__ void ordered_merge(const Vec* rows, const int* inverse, const BF* prob,
                              const Vec* extra, Vec* dest) {
    __shared__ int order[top];
    __shared__ float scale[top];
    const int t = threadIdx.x;
    if (t < top) {
        const int slot = blockIdx.x * top + t;
        const int row = inverse[slot];
        const unsigned key = row < 0 ? 0xffffff00u + t : unsigned(row);
        int pos = 0;
        #pragma unroll
        for (int j = 0; j < top; ++j) pos += __shfl_sync(0xff, key, j) < key;
        order[pos] = row;
        scale[pos] = float(prob[slot]);
    }
    __syncthreads();
    float partial[16] = {};
    #pragma unroll 1
    for (int j = 0; j < top; ++j) {
        const int row = order[j];
        if (row < 0) break;
        Values x;
        x.bits = rows[row * vectors + t];
        #pragma unroll
        for (int k = 0; k < 16; ++k) partial[k] = fmaf(float(x.x[k]), scale[j], partial[k]);
    }
    const int v = blockIdx.x * vectors + t;
    if (extra) {
        Values shared;
        shared.bits = extra[v];
        #pragma unroll
        for (int k = 0; k < 16; ++k) partial[k] += float(shared.x[k]);
    }
    Values y;
    #pragma unroll
    for (int k = 0; k < 16; ++k) y.x[k] = __float2bfloat16_rn(partial[k]);
    dest[v] = y.bits;
}

// 背景：输出是8个专家值按BF16概率加权后在FP32累加。
// 前因：每个概率的偏导依赖整行2048列，非本卡槽的偏导必须为0。
// 过程：一束线程遍历4段512列，写出唯一专家行梯度并按固定顺序求内积。
// 后果：一个线程写一个概率梯度，负索引不读专家数据。
// 【执行线程范围】每CTA负责4个连续槽，整束线程持有相同槽号。
// 【片上物理坐标】每线程16个BF16值，FP32部分和经5次洗牌归约。
// 【硬件同步不变量】同一束同进同退，合法槽的目标行一一对应。
__global__ void combine_bwd(const Vec* dy, const Vec* out, const int* inverse,
                            const BF* prob, Vec* dout, BF* dprob) {
    const int slot = (blockIdx.x * lanes + threadIdx.x) / warp;
    const int lane = threadIdx.x % warp;
    const int row = inverse[slot];
    float sum = 0.f;
    if (row >= 0) {
        const float scale = float(prob[slot]);
        #pragma unroll
        for (int v = lane; v < vectors; v += warp) {
            Values upstream, value, dx;
            upstream.bits = dy[(slot / top) * vectors + v];
            value.bits = out[row * vectors + v];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float g = float(upstream.x[j]);
                sum = fmaf(g, float(value.x[j]), sum);
                dx.x[j] = __float2bfloat16_rn(g * scale);
            }
            dout[row * vectors + v] = dx.bits;
        }
        for (int k = 16; k; k >>= 1) sum += __shfl_down_sync(0xffffffff, sum, k);
    }
    if (lane == 0) dprob[slot] = __float2bfloat16_rn(sum);
}

// 背景：每行1024列，前512列为门，后512列为值。
// 前因：前向SiLU已经舍入到BF16，反向乘法也在进入SiLU导数前舍入。
// 过程：只处理设备端累计行数之内的两半，寄存器中算出两路梯度。
// 后果：不构造全容量的临时Sigmoid、乘积或掩码。
// 【执行线程范围】每Warp覆盖一行，按网格步长继续处理其它有效行。
// 【片上物理坐标】线程持有同列的16个门、值与上游梯度。
// 【硬件同步不变量】同一流上的分组乘法已完成，每线程独占两个输出向量。
__global__ void activate_bwd(const Vec* both, const Vec* dh, const int* ends, Vec* dboth) {
    const int last = ends[experts-1] * warp;
    for (int v = blockIdx.x * lanes + threadIdx.x; v < last; v += gridDim.x * lanes) {
        const int col = (v / warp) * 2 * warp + v % warp;
        Values a, b, h, da, db;
        a.bits = both[col];
        b.bits = both[col + warp];
        h.bits = dh[v];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float x = float(a.x[j]);
            const float den = 1.f + expf(-x);
            const float sig = 1.f / den;
            const float grad = float(__hmul(h.x[j], b.x[j]));
            da.x[j] = __float2bfloat16_rn(grad * sig * (1.f + x * (1.f - sig)));
            db.x[j] = __hmul(h.x[j], __float2bfloat16_rn(x / den));
        }
        dboth[col] = da.bits;
        dboth[col + warp] = db.bits;
    }
}

// 背景：同一个词可在本卡命中0至8个专家。
// 前因：零命中时没有源行，目标仍要显式清零。
// 过程：每个CTA按槽序累加，每线程只舍入一次并写连续32字节。
// 后果：每词只有一个写入块，无原子加和额外清零。
// 【执行线程范围】每词128线程各处理16列。
// 【片上物理坐标】每线程16个FP32累加器，槽号固定由0至7。
// 【硬件同步不变量】逆表由当前层生成，负行跳过，线程间列区间不重叠。
__global__ void dispatch_bwd(const Vec* rows, const int* inverse, Vec* dx) {
    float sum[16] = {};
    #pragma unroll 1
    for (int j = 0; j < top; ++j) {
        const int row = inverse[blockIdx.x * top + j];
        if (row < 0) continue;
        Values source;
        source.bits = rows[row * vectors + threadIdx.x];
        #pragma unroll
        for (int i = 0; i < 16; ++i) sum[i] += float(source.x[i]);
    }
    Values dest;
    #pragma unroll
    for (int i = 0; i < 16; ++i) dest.x[i] = __float2bfloat16_rn(sum[i]);
    dx[blockIdx.x * vectors + threadIdx.x] = dest.bits;
}
}  // namespace grad

// 背景：每词8槽。前因：每块只处理4槽。过程：每词启动两块。后果：完全覆盖。
extern "C" int unmerge(const grad::Vec* dy, const grad::Vec* out, const int* inverse, const grad::BF* prob,
                       grad::Vec* dout, grad::BF* dprob, int tokens, cudaStream_t stream) {
    if (tokens <= 0 || tokens > grad::limit) return cudaErrorInvalidValue;
    grad::combine_bwd<<<tokens*2,grad::lanes,0,stream>>>(dy, out, inverse, prob, dout, dprob);
    return cudaGetLastError();
}

// 背景：有效行数动态变化。前因：不能回读。过程：设备读取偏移。后果：不阻塞CPU。
extern "C" int unactivate(const grad::Vec* both, const grad::Vec* dh, const int* ends,
                          grad::Vec* dboth, cudaStream_t stream) {
    grad::activate_bwd<<<148*8,grad::lanes,0,stream>>>(both, dh, ends, dboth);
    return cudaGetLastError();
}

// 背景：派发有重复行。前因：输入梯度须求和。过程：按词收集。后果：输入布局不变。
extern "C" int undispatch(const grad::Vec* rows, const int* inverse, grad::Vec* dx, int tokens, cudaStream_t stream) {
    if (tokens <= 0 || tokens > grad::limit) return cudaErrorInvalidValue;
    grad::dispatch_bwd<<<tokens,grad::lanes,0,stream>>>(rows, inverse, dx);
    return cudaGetLastError();
}

// 背景：前向按词合并。前因：输入仍按专家排列。过程：在块内恢复行序。后果：一词一块。
extern "C" int merge_by_row(const grad::Vec* rows, const int* inverse, const grad::BF* prob, const grad::Vec* extra,
                            grad::Vec* dest, int tokens, cudaStream_t stream) {
    if (tokens <= 0 || tokens > grad::limit) return cudaErrorInvalidValue;
    grad::ordered_merge<<<tokens,grad::lanes,0,stream>>>(rows, inverse, prob, extra, dest);
    return cudaGetLastError();
}
