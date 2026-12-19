// 【建议Review阅读顺序第1/14步】
// 背景：35B单步解码共享专家与路由器均为64行薄矩阵乘，原生cuBLASLt会触发SplitK并拆成多核。
// 前因：跨Warp切K会改变FP32累加顺序从而偏离cuBLASLt舍入点，且多核放大图节点开销。
// 过程：采用cp.async分块驻留共享内存与双链有序HMMA，使单Warp独吞整条K维并保持精确顺序。
// 后果：零SplitK中间缓冲、零寄存器溢出，并与原生BF16线性层逐位一致。
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "b300_ptx.cuh"

namespace decode_hmma {
using B = __nv_bfloat16;
using P = __nv_bfloat162;

struct Acc {
    float a, b, c, d;
};

struct Words {
    unsigned v[8];
};

// 【执行线程范围】参与共享内存加载的全部线程按256位连续加载BF16行。
// 【片上物理坐标】每线程单指令读回16个BF16并附带L2大块预取提示。
// 【硬件同步不变量】源地址32字节对齐，只读输入矩阵无并发写者。
__device__ __forceinline__ Words ld256(const B* p) {
    Words x;
    asm volatile("ld.global.L2::256B.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(x.v[0]), "=r"(x.v[1]), "=r"(x.v[2]), "=r"(x.v[3]),  // %0为第0字 // %1为第1字 // %2为第2字 // %3为第3字
                   "=r"(x.v[4]), "=r"(x.v[5]), "=r"(x.v[6]), "=r"(x.v[7])   // %4为第4字 // %5为第5字 // %6为第6字 // %7为第7字
                 : "l"(p)                                                   // %8为32字节对齐全局地址
    );
    return x;
}

// 【执行线程范围】单个Warp全部32线程协同读取16x16的BF16左矩阵片段。
// 【片上物理坐标】从异或无冲突共享内存布局加载4个32位矩阵片段寄存器。
// 【硬件同步不变量】调用前已通过块内屏障确认共享内存暂存全部落地。
__device__ __forceinline__ uint4 frag_a(unsigned addr) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)  // %0为A片0 // %1为A片1 // %2为A片2 // %3为A片3
                 : "r"(addr)                                   // %4为共享内存偏移地址
    );
    return a;
}

// 【执行线程范围】单个Warp全部32线程协同读取8x16的BF16右矩阵片段。
// 【片上物理坐标】从异或无冲突共享内存布局加载2个32位矩阵片段寄存器。
// 【硬件同步不变量】调用前已通过块内屏障确认共享内存暂存全部落地。
__device__ __forceinline__ uint2 frag_b(unsigned addr) {
    uint2 b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b.x), "=r"(b.y)  // %0为B片0 // %1为B片1
                 : "r"(addr)             // %2为共享内存偏移地址
    );
    return b;
}

// 【执行线程范围】单个Warp全部32线程执行一次m16n8k16的BF16张量核乘加。
// 【片上物理坐标】原地累加到4个FP32寄存器，保持严格单链确定性累加序。
// 【硬件同步不变量】纯寄存器张量核指令，输入片段须由同Warp齐步加载。
__device__ __forceinline__ void mma(Acc& z, uint4 a, uint2 w) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(z.a), "+f"(z.b), "+f"(z.c), "+f"(z.d)  // %0为C0 // %1为C1 // %2为C2 // %3为C3
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),     // %4为A0 // %5为A1 // %6为A2 // %7为A3
                   "r"(w.x), "r"(w.y)                          // %8为B0 // %9为B1
    );
}

__device__ __forceinline__ void write_bf2(B* p, float a, float b) {
    *reinterpret_cast<P*>(p) = __floats2bfloat162_rn(a, b);
}

__device__ __forceinline__ float round_bf(float x) {
    return float(__float2bfloat16_rn(x));
}

template<int K, bool Pair>
__device__ __forceinline__ Acc ordered(B* sx, B* sw) {
    const int l = threadIdx.x & 31;
    const unsigned x = unsigned(__cvta_generic_to_shared(sx + K * (l % 16) + 8 * ((l / 16) ^ (l % 8))));
    const unsigned w = unsigned(__cvta_generic_to_shared(sw + K * (l % 8) + 8 * (((l / 8) % 2) ^ (l % 8))));
    Acc a{}, b{};
    #pragma unroll 16
    for (int i = 0; i < K / (Pair ? 32 : 16); ++i) {
        const unsigned ax = (x + (i / 4) * 128) ^ ((i % 4) * 32);
        const unsigned bw = (w + (i / 4) * 128) ^ ((i % 4) * 32);
        mma(a, frag_a(ax), frag_b(bw));
        if constexpr (Pair) mma(b, frag_a(ax + K), frag_b(bw + K));
    }
    if constexpr (Pair) {
        a.a += b.a;
        a.b += b.b;
        a.c += b.c;
        a.d += b.d;
    }
    return a;
}

// 【执行线程范围】块内全部NT个线程按16字节异步拷贝将完整行载入共享内存。
// 【片上物理坐标】每16次拷贝提交一组，按行号低3位异或消除共享内存体冲突。
// 【硬件同步不变量】等待全部异步拷贝完成并块内同步后才允许计算Warp读取。
template<int NT, int Rows>
__device__ __forceinline__ void prefetch(B* sh, const B* x, const B* w, const B* u) {
    static_assert(NT % 256 == 0 && (Rows * 256) % NT == 0, "prefetch must cover complete 256-vector rows");
    const int lane = threadIdx.x;
    #pragma unroll
    for (int j = 0; j < Rows * 256 / NT; ++j) {
        const int p = j * NT + lane, r = p / 256, k = p % 256;
        const B* base = r < 16 ? x : (r < 32 ? w : u);
        const unsigned addr = unsigned(__cvta_generic_to_shared(sh + 8 * (p ^ (r & 7))));
        const B* src = base + (r % 16) * 2048 + k * 8;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(addr),  // %0为共享内存无冲突目标偏移
                        "l"(src)    // %1为16字节对齐全局矩阵源地址
                     : "memory");
        if ((j % 16) == 15) asm volatile("cp.async.commit_group;" ::: "memory");
    }
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

template<int Chains>
__device__ __forceinline__ float2 scalar_mma(B* sh, const B* sw) {
    const int l = threadIdx.x & 31;
    const unsigned x = unsigned(__cvta_generic_to_shared(sh + 2048 * (l % 16) + 8 * ((l / 16) ^ (l % 8))));
    const unsigned* ww = reinterpret_cast<const unsigned*>(sw) + (l % 4);
    Acc v[Chains]{};
    #pragma unroll 8
    for (int k = 0; k < 128 / Chains; ++k) {
        #pragma unroll
        for (int j = 0; j < Chains; ++j) {
            const int i = k + j * (128 / Chains);
            const unsigned ax = (x + (i / 4) * 128) ^ ((i % 4) * 32);
            mma(v[j], frag_a(ax), make_uint2(ww[i * 8], ww[i * 8 + 4]));
        }
    }
    float2 r = make_float2(v[0].a, v[0].c);
    #pragma unroll
    for (int j = 1; j < Chains; ++j) {
        r.x += v[j].a;
        r.y += v[j].c;
    }
    return r;
}

template<int Bytes, class T>
int optin_smem(T kernel) {
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes);
}
}  // namespace decode_hmma

namespace decode_fp8 {
// 背景：激活以BF16存放于全局显存，共享内存暂存区为HMMA提供FP16x2片段。
// 前因：按128线程共享一次转换可把激活转换成本平摊到64至128个输出通道。
// 过程：将32位BF16x2无损位扩展为两个FP32，再转为FP16x2打包字写入共享内存。
// 后果：整块权重循环内无需再次转换激活，且避免共享内存读取冲突。
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t bf2) {
    const float a = fminf(fmaxf(__uint_as_float(bf2 << 16), -65504.0f), 65504.0f);
    const float b = fminf(fmaxf(__uint_as_float(bf2 & 0xffff0000u), -65504.0f), 65504.0f);
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}
// 背景：逐通道FP8权重解包成FP16后按K=16分片送入张量核。
// 前因：逐元素CUDA核乘加在多词及单步解码下均易受标量指令发射瓶颈限制。
// 过程：以行主序16×16解包权重为A、列主序16×8激活为B，执行FP32累加张量核乘加。
// 后果：单条HMMA完成2048次乘加，同一权重片段可在BM个词分块间直接复用。
__device__ __forceinline__ void mma_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    // 【执行线程范围】整Warp32线程协作完成16个输出通道与8个词的16步内积。
    // 【片上物理坐标】4个A寄存器存放16×16权重，2个B寄存器存放8×16激活，4个FP32寄存器就地累加。
    // 【硬件同步不变量】调用前已通过块屏障确保共享内存B片段可见，同Warp全员同步执行。
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0),  // %0为行group、词2t的FP32累加器
          "+f"(d1),  // %1为行group、词2t+1的FP32累加器
          "+f"(d2),  // %2为行group+8、词2t的FP32累加器
          "+f"(d3)   // %3为行group+8、词2t+1的FP32累加器
        : "r"(a0),   // %4为行group前8列FP16x2权重
          "r"(a1),   // %5为行group+8前8列FP16x2权重
          "r"(a2),   // %6为行group后8列FP16x2权重
          "r"(a3),   // %7为行group+8后8列FP16x2权重
          "r"(b0),   // %8为词group前8列FP16x2激活
          "r"(b1)    // %9为词group后8列FP16x2激活
    );
}
// 背景：融合门控需先将门控与上投影各自舍入为BF16，再计算SiLU并相乘。
// 前因：在FP32直接算SiLU再舍入会与原生BF16激活核产生末尾位偏差。
// 过程：按BF16舍入顺序在寄存器内完成门控激活与乘法。
// 后果：与分步上投影加BF16激活核逐位一致。
__device__ __forceinline__ __nv_bfloat16 fuse_silu_bf16(float g, float u) {
    const auto g_bf = __float2bfloat16_rn(g);
    const auto u_bf = __float2bfloat16_rn(u);
    const float gv = float(g_bf);
    return __hmul(__float2bfloat16_rn(gv / (1.0f + expf(-gv))), u_bf);
}
}  // namespace decode_fp8
