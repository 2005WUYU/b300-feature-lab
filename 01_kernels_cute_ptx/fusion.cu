// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
// 背景：35B每层两次普通RMSNorm，完整注意力还要对每个头归一化及部分旋转。
// 前因：将求和换成另一棵并行树时，即使误差很小也可能改变下一层的Top8。
// 过程：按本机原生核的四个累加器与降序洗牌复现舍入，另留跨Warp归约作反例。
// 后果：在相同权重上可单独切换访存宽度、归约顺序、头部旋转和DeltaNet布局。
#include "fusion_norm.cuh"

namespace fusion {
extern "C" int rms_skip(const void* x, const void* y, const void* w, void* skip, void* out,
                        int rows, int mode, cudaStream_t stream) {
    auto addr = uintptr_t(x) | uintptr_t(y) | uintptr_t(w) | uintptr_t(skip) | uintptr_t(out);
    if (!x || !w || !out || (y && !skip) || rows < 16 || rows > 32768 || addr % 32) return cudaErrorInvalidValue;
    if (mode == 0)
        warp_norm<<<rows,32,0,stream>>>((const Four*)x, (const Four*)y, (const Four*)w, (Four*)skip, (Four*)out);
    else if (mode == 1)
        tile_norm<1><<<rows,128,0,stream>>>((const Wide*)x, (const Wide*)y, (const Wide*)w, (Wide*)skip, (Wide*)out);
    else if (mode == 2)
        tile_norm<0><<<rows,128,0,stream>>>((const Wide*)x, (const Wide*)y, (const Wide*)w, (Wide*)skip, (Wide*)out);
    else if (mode == 3)
        tile_norm<2><<<rows,128,0,stream>>>((const Wide*)x, (const Wide*)y, (const Wide*)w, (Wide*)skip, (Wide*)out);
    else if (mode == 4)
        tile_norm<3><<<rows,128,0,stream>>>((const Wide*)x, (const Wide*)y, (const Wide*)w, (Wide*)skip, (Wide*)out);
    else if (mode == 5)
        tile_norm<4><<<rows,128,0,stream>>>((const Wide*)x, (const Wide*)y, (const Wide*)w, (Wide*)skip, (Wide*)out);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

// 【执行线程范围】每个Warp处理一条查询头或键头，4个Q和1个K共享一次发射。
// 【片上物理坐标】线程t拥有列4t至4t+3和偏移128的对应列，前16线程以异或8交换两半。
// 【硬件同步不变量】两个乘法分别写回BF16后才相加，所有线程先获取伙伴值再决定是否旋转。
__global__ void head_phase(const Four* q, const Four* k, const Four* qw, const Four* kw,
                           const Four* cos, const Four* sin, Four* qo, Four* ko, int n, int t) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= n * 5) return;
    const int lane = threadIdx.x % 32, token = row / 5, h = row % 5;
    const int pos = token % t;
    const bool key = h == 4;
    const Four* input = key ? k + token * 64 : q + (token * 4 + h) * 128;
    const Four* gain = key ? kw : qw;
    Four* dest = key ? ko + token * 64 : qo + ((token / t * 4 + h) * t + pos) * 64;
    Four low = input[lane], high = input[lane + 32];
    float sum[4] = {};
    accumulate(sum, low);
    accumulate(sum, high);
    float inv = rsqrtf(row_sum(sum) * (1.0f / head) + 1.0e-6f);
    low = scale(low, gain[lane], inv);
    high = scale(high, gain[lane + 32], inv);
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        unsigned bits = reinterpret_cast<unsigned*>(&low)[j];
        unsigned peer = __shfl_xor_sync(full, bits, 8);
        if (lane < 16) {
            if (lane < 8) peer ^= 0x80008000u;
            const B2 half = *reinterpret_cast<B2*>(&peer);
            B2 a = __hmul2_rn(low.p[j], cos[pos * 16 + lane].p[j]);
            B2 b = __hmul2_rn(half, sin[pos * 16 + lane].p[j]);
            low.p[j] = __hadd2_rn(a, b);
        }
    }
    dest[lane] = low;
    dest[lane + 32] = high;
}

extern "C" int phase(const void* q, const void* k, const void* qw, const void* kw,
                     const void* cos, const void* sin, void* qo, void* ko, int n, int t, cudaStream_t stream) {
    if (!q || !k || !qw || !kw || !cos || !sin || !qo || !ko || n < 16 || n > 32768 || t < 1 || n % t)
        return cudaErrorInvalidValue;
    head_phase<<<(5 * n + 3) / 4,128,0,stream>>>((const Four*)q, (const Four*)k, (const Four*)qw,
            (const Four*)kw, (const Four*)cos, (const Four*)sin, (Four*)qo, (Four*)ko, n, t);
    return cudaGetLastError();
}

// 【执行线程范围】每个词64线程，前32线程读取Q的4个头，后32线程读取K的4个头。
// 【片上物理坐标】每线程读取16个BF16并写到两个相邻头，前8线程另算8个值头的衰减及更新门。
// 【硬件同步不变量】每个输出元素只有一个写入者，V继续引用原卷积结果，所有读写位于当前流。
__global__ void delta_gates(const Wide* qkv, const B* a, const B* b, const B* dt, const float* decay,
                            Wide* q, Wide* k, float* g, B* beta, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / 64, col = i % 64;
    if (row >= rows) return;
    const Wide chunk = qkv[row * 128 + col];
    Wide* dst = (col < 32 ? q : k) + row * 64 + (col % 32 / 8) * 16 + col % 8;
    dst[0] = chunk;
    dst[8] = chunk;
    if (col < 8) {
        int h = row * 8 + col;
        float z = float(a[h]) + float(dt[col]);
        float soft = z > 20.0f ? z : log1pf(expf(z));
        g[h] = -expf(decay[col]) * soft;
        beta[h] = B(1.0f / (1.0f + expf(-float(b[h]))));
    }
}

extern "C" int gates(const void* qkv, const void* a, const void* b, const void* dt, const void* decay,
                     void* q, void* k, void* g, void* beta, int n, cudaStream_t stream) {
    if (!qkv || !a || !b || !dt || !decay || !q || !k || !g || !beta || n < 1 || n > 32768 ||
        (uintptr_t(qkv) | uintptr_t(q) | uintptr_t(k)) % 32) return cudaErrorInvalidValue;
    delta_gates<<<(n + 1) / 2,128,0,stream>>>((const Wide*)qkv, (const B*)a, (const B*)b, (const B*)dt,
        (const float*)decay, (Wide*)q, (Wide*)k, (float*)g, (B*)beta, n);
    return cudaGetLastError();
}
} // namespace fusion
