// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
// 背景：35B单步解码共享专家与路由器均为64行薄矩阵乘，原生cuBLASLt会触发SplitK并拆成多核。
// 前因：跨Warp切K会改变FP32累加顺序从而偏离cuBLASLt舍入点，且多核放大图节点开销。
// 过程：采用cp.async分块驻留共享内存与双链有序HMMA，使单Warp独吞整条K维并保持精确顺序。
// 后果：零SplitK中间缓冲、零寄存器溢出，并与原生BF16线性层逐位一致。
#pragma once
#include <cuda_bf16.h>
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
    static_assert(NT % 256 == 0 && (Rows * 256) % NT == 0);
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
