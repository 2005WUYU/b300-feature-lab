// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
// 背景：训练也会经过81处普通归一化，但要保留残差、增益和均方倒数用于反传。
// 前因：改变倒数立方或列内求和的结合顺序会使部分梯度舍入到另一个BF16值。
// 过程：前向复用有序读取，反向以四个Warp读写一行，第一Warp用相同的槽位求点积。
// 后果：每行只额外保存一个FP32倒数，权重梯度仍由原生列归约收尾。
#include "fusion_norm.cuh"

namespace fusion {
extern "C" int rms_learn(const void* x, const void* y, const void* w, void* skip, void* out,
                         float* saved, int rows, cudaStream_t stream) {
    auto addr = uintptr_t(x) | uintptr_t(y) | uintptr_t(w) | uintptr_t(skip) | uintptr_t(out) | uintptr_t(saved);
    if (!x || !w || !out || !saved || (y && !skip) || rows < 16 || rows > 32768 || addr % 32)
        return cudaErrorInvalidValue;
    tile_norm<1,true><<<rows,128,0,stream>>>((const Wide*)x, (const Wide*)y, (const Wide*)w,
                                             (Wide*)skip, (Wide*)out, saved);
    return cudaGetLastError();
}

// 【执行线程范围】第一个Warp访问本CTA共享的2048列上游梯度乘残差。
// 【片上物理坐标】线程t读连续四列，再跨128列继续，四个槽位独立累加。
// 【硬件同步不变量】调用方已完成全行发布，32个线程都执行相同的五级洗牌。
__device__ __forceinline__ float derivative(const float4* products, float inv) {
    float s[4] = {};
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float4 p = products[threadIdx.x + 32*j];
        s[0] = __fadd_rn(s[0], p.x);
        s[1] = __fadd_rn(s[1], p.y);
        s[2] = __fadd_rn(s[2], p.z);
        s[3] = __fadd_rn(s[3], p.w);
    }
    float cube = __fmul_rn(__fmul_rn(inv, inv), inv);
    float dm = __fmul_rn(__fmul_rn(-0.5f, row_sum(s)), cube);
    return __fmul_rn(dm, 1.0f / width);
}

// 【执行线程范围】128线程各持有16个BF16，输入梯度分为直接分支和均方分支。
// 【片上物理坐标】线程t把16个FP32点积项放到行内16t至16t+15，再读取广播的均方导数。
// 【硬件同步不变量】两道CTA屏障分别保护点积和导数，先舍入归一化梯度再叠加残差梯度。
__global__ void rms_grad(const Wide* x, const Wide* w, const Wide* dy, const Wide* ds, const float* saved,
                         Wide* dx, float4* dw) {
    __shared__ float4 products[512];
    __shared__ float delta;
    const int t = threadIdx.x, i = blockIdx.x * 128 + t;
    const float inv = saved[blockIdx.x];
    const Wide v = x[i], gain = w[t], g = dy[i];
    Wide out;
    float a[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float4 p, z;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c = 4*j + k;
            float u = float(reinterpret_cast<const B*>(&v)[c]);
            float upstream = float(reinterpret_cast<const B*>(&g)[c]);
            float scale = 1.0f + float(reinterpret_cast<const B*>(&gain)[c]);
            a[c] = __fmul_rn(upstream, scale);
            reinterpret_cast<float*>(&p)[k] = __fmul_rn(a[c], u);
            reinterpret_cast<float*>(&z)[k] = __fmul_rn(upstream, __fmul_rn(u, inv));
        }
        products[t*4+j] = p;
        dw[i*4+j] = z;
    }
    __syncthreads();
    if (t < 32) {
        float value = derivative(products, inv);
        if (!t) delta = value;
    }
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        float u = float(reinterpret_cast<const B*>(&v)[c]);
        float direct = __fmul_rn(a[c], inv);
        float mean = __fmul_rn(__fadd_rn(u, u), delta);
        reinterpret_cast<B*>(&out)[c] = B(__fadd_rn(direct, mean));
    }
    if (ds) {
        const Wide residual = ds[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto& value = reinterpret_cast<Four*>(&out)[j];
            value = add(value, reinterpret_cast<const Four*>(&residual)[j]);
        }
    }
    dx[i] = out;
}

extern "C" int rms_back(const void* x, const void* w, const void* dy, const void* ds, const float* saved,
                        void* dx, void* dw, int rows, cudaStream_t stream) {
    auto addr = uintptr_t(x) | uintptr_t(w) | uintptr_t(dy) | uintptr_t(ds) | uintptr_t(saved)
                | uintptr_t(dx) | uintptr_t(dw);
    if (!x || !w || !dy || !saved || !dx || !dw || rows < 16 || rows > 32768 || addr % 32)
        return cudaErrorInvalidValue;
    rms_grad<<<rows,128,0,stream>>>((const Wide*)x, (const Wide*)w, (const Wide*)dy,
        (const Wide*)ds, saved, (Wide*)dx, (float4*)dw);
    return cudaGetLastError();
}
} // namespace fusion
