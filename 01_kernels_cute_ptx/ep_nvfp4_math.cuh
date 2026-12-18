// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/4步】
// 背景：每16个E2M1共享1字节E4M3，激活从BF16转FP16。
// 前因：两套代码分别修改夹紧、舍入或乘加顺序可能导致采样结果分叉。
// 过程：原封保留ep_nvfp4的四个寄存器算术函数供两条路径共用。
// 后果：调度和读写可分别测量，量化格式与SiLU的舍入位置保持统一。
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ep4 {
// 背景：单个32位字含4字节即8个E2M1权重，m16n8k16每线程仅需其中第byte_idx字节。
// 前因：先升FP32再乘加会触发大量标量转换指令并浪费张量核吞吐。
// 过程：用PRMT取出目标字节，由硬件E2M1转换指令解包成FP16x2后直接乘以E4M3块刻度。
// 后果：E2M1与UE4M3乘积在FP16内无舍入无溢出，2条指令即可产出张量核A片段。
// 【执行线程范围】活跃专家内每个计算线程独立解包自身负责的2个权重。
// 【片上物理坐标】1个16位源寄存器低字节解码为1个32位FP16x2寄存器。
// 【硬件同步不变量】纯寄存器算术解码，不访问共享或全局显存。
__device__ __forceinline__ uint32_t cvt_e2m1_scaled(uint32_t word, int byte_idx, __half2 sf2) {
    const uint32_t b = __byte_perm(word, 0u, byte_idx);
    uint32_t h2;
    asm volatile("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
        : "=r"(h2)          // %0:FP16x2权重
        : "h"(uint16_t(b))  // %1:低字节E2M1x2
    );
    const __half2 res = __hmul2(*reinterpret_cast<const __half2*>(&h2), sf2);
    return *reinterpret_cast<const uint32_t*>(&res);
}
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
// 背景：NVFP4每16个权重共享一个刻度，恰好对齐m16n8k16张量核指令的K=16维度。
// 前因：逐元素CUDA核乘加在多词及单步解码下均易受标量指令发射瓶颈限制。
// 过程：以行主序16×16已缩放权重为A、列主序16×8激活为B，执行FP32累加张量核乘加。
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
}  // namespace ep4
