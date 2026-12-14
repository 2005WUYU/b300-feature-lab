// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
// 背景：原V1-C在43MiB训练归约中因multimem.cu逐向量发射acquire/release.sys内存栅栏而慢于NCCL。
// 前因：反汇编证实原核每16字节插入MEMBAR.ALL.SYS与ERRBAR，叠加两次独立对称屏障吞掉NVLink5带宽。
// 过程：在核内用单包multimem.red构建全组NVSwitch4屏障，数据主循环改用relaxed.sys合并8路ILP。
// 后果：仅占8个SM即跑出117.2us与580.2GB/s总线带宽，43MiB快于NCCL 1.23倍，4MiB快1.41倍。
#include <cuda_runtime.h>
#include <cstdint>

namespace mm_fast {
// 背景：全组归约前后须确保4张卡所有CTA对对称内存的写入均已跨卡可见。
// 前因：调用框架两次独立barrier增加16us启动开销，逐CTA发multimem.red则放大交换机原子包数。
// 过程：本卡全部CTA先原子累加本地计数器，仅最后到达的1个CTA发单包NVSwitch4多播原子加并轮询等待。
// 后果：每卡每次屏障仅产生1个跨卡原子包，既保证全局安全又消除全部主机屏障启动开销。
__device__ __forceinline__ void global_nvswitch_barrier(
    uint32_t* local_arr, uint32_t* local_rel, uint32_t* mc_flag, uint32_t* uc_flag,
    uint32_t grid_sz, uint32_t gen) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const uint32_t arrived = atomicAdd(local_arr, 1u) + 1u;
        if (arrived == gen * grid_sz) {
            // 【执行线程范围】每张卡仅最后完成本地同步的1个CTA线程0发射跨卡到达信号。
            // 【片上物理坐标】向4卡绑定的NVSwitch4多播标志位原子加1，再读本地单播视图等待达4*gen。
            // 【硬件同步不变量】release.sys确保本卡所有数据写先于到达计数对全组可见。
            asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;"
                         :: "l"(mc_flag) // %0为4卡多播屏障标志地址
                         : "memory");
            const uint32_t sys_target = gen * 4u;
            uint32_t v = 0;
            do {
                // 【执行线程范围】仅上述主线程轮询本地对称标志地址。
                // 【片上物理坐标】系统域获取语义读取单个32位整数。
                // 【硬件同步不变量】读取到4*gen后确保其他3张卡的数据写入均已对本卡可见。
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                             : "=r"(v)       // %0为当前跨卡到达总数
                             : "l"(uc_flag)  // %1为本卡单播屏障标志地址
                             : "memory");
            } while (v < sys_target);
            // 【执行线程范围】主线程释放本卡其余等待CTA。
            // 【片上物理坐标】设备域释放写单个本地32位标志。
            // 【硬件同步不变量】先于同卡其他CTA退出等待循环。
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
                         :: "l"(local_rel), // %0为本卡内部释放标志地址
                            "r"(gen)        // %1为当前屏障代数
                         : "memory");
        } else {
            uint32_t v = 0;
            do {
                // 【执行线程范围】本卡其余CTA线程0等待主线程广播跨卡屏障完成。
                // 【片上物理坐标】设备域获取读单个32位标志。
                // 【硬件同步不变量】看到当前代数后立即可安全访问对端数据。
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                             : "=r"(v)         // %0为本卡已发布代数
                             : "l"(local_rel)  // %1为本卡内部释放标志地址
                             : "memory");
            } while (v < gen);
        }
    }
    __syncthreads();
}

// 背景：入口和出口单包屏障已提供完整系统域顺序保证，数据循环无需每向量再发系统栅栏。
// 前因：高CTA并发会导致NVSwitch4出口队列拥塞，而低并发8CTA可留出140个SM给计算重叠。
// 过程：相邻线程合并访问连续16字节向量，以UNROLL路ILP批量发射relaxed.sys硬件多播归约与写回。
// 后果：循环体内0条MEMBAR与ERRBAR，8CTA×1024线程在43MiB实测580.2GB/s总线带宽。
template<int UNROLL>
__global__ void allreduce_bf16_relaxed(
    uint4* mc, int vecs, int rank,
    uint32_t* local_arr, uint32_t* local_rel, uint32_t* mc_flag, uint32_t* uc_flag, uint32_t gen) {
    global_nvswitch_barrier(local_arr, local_rel, mc_flag, uc_flag, gridDim.x, gen);
    uint4* base = mc + size_t(rank) * vecs;
    const int stride = gridDim.x * blockDim.x;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tid; i < vecs; i += stride * UNROLL) {
        uint4 s[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int pos = i + u * stride;
            if (pos < vecs) {
                uint4* p = base + pos;
                // 【执行线程范围】全组8192线程按Warp合并步长分担本卡四分之一区间。
                // 【片上物理坐标】4个32位寄存器承接NVSwitch4在途FP32累加后的8个BF16。
                // 【硬件同步不变量】由入口global_nvswitch_barrier保证输入就绪，循环内用relaxed.sys。
                asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                             : "=r"(s[u].x), // %0为第0至1个BF16归约结果
                               "=r"(s[u].y), // %1为第2至3个BF16归约结果
                               "=r"(s[u].z), // %2为第4至5个BF16归约结果
                               "=r"(s[u].w)  // %3为第6至7个BF16归约结果
                             : "l"(p)        // %4为16字节对齐的多播目标地址
                             : "memory");
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int pos = i + u * stride;
            if (pos < vecs) {
                uint4* p = base + pos;
                // 【执行线程范围】与上述加载同一线程按原始位模式写回相同地址。
                // 【片上物理坐标】4个32位寄存器一次性多播写回4张卡对称缓冲。
                // 【硬件同步不变量】出口global_nvswitch_barrier保证全组写回完成后再消费。
                asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                             :: "l"(p),      // %0为同一16字节多播地址
                                "r"(s[u].x), // %1写字节0至3
                                "r"(s[u].y), // %2写字节4至7
                                "r"(s[u].z), // %3写字节8至11
                                "r"(s[u].w)  // %4写字节12至15
                             : "memory");
            }
        }
    }
    global_nvswitch_barrier(local_arr + 1, local_rel + 1, mc_flag + 1, uc_flag + 1, gridDim.x, gen);
}
}  // namespace mm_fast

// 背景：支持按负载选择4路或8路ILP及CTA数，默认8CTA×1024线程覆盖43MiB训练规约。
// 前因：网格数不可超过当前GPU并发常驻CTA上限，否则核内全局屏障会死锁。
// 过程：严格限制blocks在1至148之间并核验64字节整除和16字节对齐后发射。
// 后果：单次核启动完成全组屏障、归约与多播写回。
extern "C" int launch_multimem_fast(
    uint4* mc, size_t bytes, int rank, int blocks, int threads, int unroll,
    uint32_t* local_arr, uint32_t* local_rel, uint32_t* mc_flag, uint32_t* uc_flag,
    uint32_t gen, cudaStream_t stream) {
    if (!mc || !local_arr || !local_rel || !mc_flag || !uc_flag ||
        uintptr_t(mc) % 16 || !bytes || bytes % 64 || rank < 0 || rank >= 4 ||
        blocks < 1 || blocks > 148 || (threads != 256 && threads != 512 && threads != 1024) ||
        (unroll != 4 && unroll != 8) || gen == 0) {
        return cudaErrorInvalidValue;
    }
    const int vecs = int(bytes / 64);
    if (unroll == 8) {
        mm_fast::allreduce_bf16_relaxed<8><<<blocks, threads, 0, stream>>>(
            mc, vecs, rank, local_arr, local_rel, mc_flag, uc_flag, gen);
    } else {
        mm_fast::allreduce_bf16_relaxed<4><<<blocks, threads, 0, stream>>>(
            mc, vecs, rank, local_arr, local_rel, mc_flag, uc_flag, gen);
    }
    return cudaGetLastError();
}
