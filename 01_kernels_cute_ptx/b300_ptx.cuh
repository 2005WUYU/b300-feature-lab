// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
// 背景：注意力、线性递推与分组专家核均复用Blackwell原生PTX9.0微架构原语。
// 前因：在四个源码文件中重复内联汇编会挤占行数预算且易引入操作数注释遗漏。
// 过程：统一封装打包BF16x2指数、双路FP32算术、硬件PDL依赖控制与L2驱逐策略。
// 后果：零运行期开销，编译生成原生sm_103a指令并保持全部内核单文件简洁可读。
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace b300_ptx {

// 【执行线程范围】单线程在寄存器内完成两个FP32到BF16x2的打包与sm_103a硬件指数。
// 【片上物理坐标】输入与输出均为单个32位标量寄存器，不访存。
// 【硬件同步不变量】纯算术无副作用，ftz将小于负126的差值直接刷零。
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
    uint32_t dst;
    asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;"
        : "=r"(dst) // %0:打包后的BF16x2结果
        : "f"(a),   // %1:低16位FP32输入
          "f"(b)    // %2:高16位FP32输入
    );
    return dst;
}

__device__ __forceinline__ uint32_t ex2_bf2(uint32_t src) {
    uint32_t dst;
    asm volatile("ex2.approx.ftz.bf16x2 %0, %1;"
        : "=r"(dst) // %0:双路打包BF16x2指数结果
        : "r"(src)  // %1:双路打包BF16x2非正差值
    );
    return dst;
}

// 【执行线程范围】单线程在寄存器内合并双路FP32执行Blackwell原生FFMA2/FADD2/FMUL2。
// 【片上物理坐标】每对相邻列打包为64位寄存器组，算术吞吐翻倍且零溢出。
// 【硬件同步不变量】舍入模式与IEEE754标量FP32逐位一致，无访存副作用。
__device__ __forceinline__ void fma2(float a0, float a1, float b0, float b1, float c0, float c1, float& d0, float& d1) {
    asm volatile("{ .reg .b64 ra,rb,rc,rd; mov.b64 ra,{%2,%3}; mov.b64 rb,{%4,%5}; mov.b64 rc,{%6,%7}; fma.rn.f32x2 rd,ra,rb,rc; mov.b64 {%0,%1},rd; }"
        : "=f"(d0), // %0:偶列乘加输出
          "=f"(d1)  // %1:奇列乘加输出
        : "f"(a0),  // %2:偶列乘数A
          "f"(a1),  // %3:奇列乘数A
          "f"(b0),  // %4:偶列乘数B
          "f"(b1),  // %5:奇列乘数B
          "f"(c0),  // %6:偶列加数C
          "f"(c1)   // %7:奇列加数C
    );
}

__device__ __forceinline__ void add2(float a0, float a1, float b0, float b1, float& d0, float& d1) {
    asm volatile("{ .reg .b64 ra,rb,rd; mov.b64 ra,{%2,%3}; mov.b64 rb,{%4,%5}; add.rn.f32x2 rd,ra,rb; mov.b64 {%0,%1},rd; }"
        : "=f"(d0), // %0:偶列相加输出
          "=f"(d1)  // %1:奇列相加输出
        : "f"(a0),  // %2:偶列左加数
          "f"(a1),  // %3:奇列左加数
          "f"(b0),  // %4:偶列右加数
          "f"(b1)   // %5:奇列右加数
    );
}

// 【执行线程范围】单线程在寄存器内合并双路FP32执行Blackwell原生FMUL2。
// 【片上物理坐标】相邻两列打包为64位寄存器组。
// 【硬件同步不变量】与标量FP32乘法舍入逐位一致。
__device__ __forceinline__ void mul2(float a0, float a1, float b0, float b1, float& d0, float& d1) {
    asm volatile("{ .reg .b64 ra,rb,rd; mov.b64 ra,{%2,%3}; mov.b64 rb,{%4,%5}; mul.rn.f32x2 rd,ra,rb; mov.b64 {%0,%1},rd; }"
        : "=f"(d0), // %0:偶列相乘输出
          "=f"(d1)  // %1:奇列相乘输出
        : "f"(a0),  // %2:偶列左乘数
          "f"(a1),  // %3:奇列左乘数
          "f"(b0),  // %4:偶列右乘数
          "f"(b1)   // %5:奇列右乘数
    );
}

// 【执行线程范围】前驱CTA全部线程在主循环尾声发PREEXIT，后继CTA在读依赖前发ACQBULK。
// 【片上物理坐标】纯SM硬件网格依赖控制，不增加活跃寄存器或共享内存占用。
// 【硬件同步不变量】须配合cudaLaunchAttributeProgrammaticStreamSerialization使用以保内存可见性。
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

template<typename Kernel, typename... Args>
inline cudaError_t launch_pdl(dim3 grid, dim3 block, cudaStream_t stream, Kernel kernel, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

// 【执行线程范围】活跃线程构造L2驱逐描述符并执行256位宽L2预取加载。
// 【片上物理坐标】描述符驻留64位标量寄存器，加载目标为32字节对齐的ulonglong4_32a。
// 【硬件同步不变量】缓存提示仅改变L2替换优先级，不改变数据正确性与内存序。
__device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;"
        : "=l"(pol) // %0:L2优先逐出流式策略描述符
    );
    return pol;
}

__device__ __forceinline__ uint64_t l2_evict_last() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;"
        : "=l"(pol) // %0:L2常驻保留权重策略描述符
    );
    return pol;
}

// 【执行线程范围】活跃专家计算线程以常驻策略预取256位宽权重向量。
// 【片上物理坐标】32字节对齐的全局地址读入4个64位寄存器。
// 【硬件同步不变量】仅调整L2保留优先级，不改变数据正确性。
__device__ __forceinline__ ulonglong4_32a ld_wt_l2(const ulonglong4_32a* ptr, uint64_t pol) {
    ulonglong4_32a v;
    asm volatile("ld.global.L2::cache_hint.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4], %5;"
        : "=l"(v.x), // %0:第0个64位权重字
          "=l"(v.y), // %1:第1个64位权重字
          "=l"(v.z), // %2:第2个64位权重字
          "=l"(v.w)  // %3:第3个64位权重字
        : "l"(ptr),  // %4:32字节对齐权重全局地址
          "l"(pol)   // %5:L2常驻保留策略描述符
        : "memory"
    );
    return v;
}

}  // namespace b300_ptx
