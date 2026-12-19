// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
// 背景：四卡训练和解码分别在固定流上重放归约，单卡进程不能依赖主机递交代号。
// 前因：主机侧代号会被CUDA图固化，硬件多播归约的舍入顺序也与NCCL环形不同。
// 过程：统一封装系统域单播与多播同步原语、设备端块级代号推进及256位保序读取。
// 后果：训练与解码归约核复用同一份同步不变量，支持图重放并确保零数据竞争。
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace v6 {
using U = unsigned;
using W = ulonglong4_32a;
using B2 = __nv_bfloat162;

struct Flags {
    U* mc;
    U* uc;
    U* gen;
};

struct Peers {
    const W* ptr[4];
};

struct Link {
    U* uc[4];
    int rank;
};

// 【执行线程范围】切换单播和多播虚拟别名的线程。
// 【片上物理坐标】按同一物理页的不同虚拟地址映射完成代理排序。
// 【硬件同步不变量】代理栅栏配合系统域到达信号使用，不能替代跨卡等待。
__device__ __forceinline__ void alias_fence() {
    asm volatile("fence.proxy.alias;" ::: "memory");
}

// 【执行线程范围】入口第0块或出口最后完成块的第0线程。
// 【片上物理坐标】单次多播原子包在四张卡本地32位计数地址上各加1。
// 【硬件同步不变量】对端观察到新到达值后才允许消费本轮数据或覆写上轮页。
__device__ __forceinline__ void arrive(U* ptr) {
    asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;"
                 :: "l"(ptr)  // %0为当前屏障的多播地址
                 : "memory");
    alias_fence();
}

// 【执行线程范围】需要消费跨卡数据的块内第0线程或前三线程。
// 【片上物理坐标】轮询本卡单播映射中的32位系统域到达字。
// 【硬件同步不变量】每轮步进4且采用有符号差值防回绕，超时触发硬件陷阱。
__device__ __forceinline__ void await(const U* ptr, U target) {
    U value;
    const unsigned long long start = clock64();
    do {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                     : "=r"(value)  // %0为已到达计数
                     : "l"(ptr)     // %1为本卡单播控制字地址
                     : "memory");
        if (clock64() - start > 10000000000ULL) __trap();
    } while (int(value - target) < 0);
}

// 【执行线程范围】第0块前三线程分别通知三张对端卡。
// 【片上物理坐标】每张来源卡在目标卡单播控制页占据独立32位槽位。
// 【硬件同步不变量】以系统域释放写发布此前全部同流写操作。
__device__ __forceinline__ void announce(U* remote, U tag) {
    asm volatile("st.release.sys.global.u32 [%0], %1;"
                 :: "l"(remote),  // %0为远端单播控制字地址
                    "r"(tag)      // %1为本轮设备端代号
                 : "memory");
}

// 【执行线程范围】所有协作块的第0线程独立推进设备代号，第0块发布多播到达。
// 【片上物理坐标】代号表0至网格数减1归每块独占，控制字0为多播入口屏障。
// 【硬件同步不变量】前置生产核在同流完成后进入，屏障后全块共享可见数据。
__device__ __forceinline__ U begin(Flags f) {
    U goal = 0;
    if (threadIdx.x == 0) {
        goal = f.gen[blockIdx.x] + 4u;
        f.gen[blockIdx.x] = goal;
        alias_fence();
        if (blockIdx.x == 0) arrive(f.mc);
        await(f.uc, goal);
    }
    __syncthreads();
    alias_fence();
    return goal;
}

// 【执行线程范围】每块完成全部读写后由第0线程原子登记，末块执行多播出口。
// 【片上物理坐标】设备代号第128槽为本卡汇合计数，控制字1为多播出口屏障。
// 【硬件同步不变量】acq_rel原子保证所有本卡块的远端写均已落地再通知对端。
__device__ __forceinline__ void finish(Flags f, U goal) {
    alias_fence();
    __syncthreads();
    if (threadIdx.x == 0) {
        U old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old)          // %0为本次加1前的本卡完成块数
                     : "l"(f.gen + 128)   // %1为本卡完成计数地址
                     : "memory");
        if ((old + 1) % gridDim.x == 0) {
            arrive(f.mc + 1);
            await(f.uc + 1, goal);
        }
    }
}

// 【执行线程范围】各块前3线程并发等待三路远端单播到达，第0块同步发出三路发布。
// 【片上物理坐标】单播控制字4至7按来源卡号隔离，每块独立保存推进代号。
// 【硬件同步不变量】全单播路径不切换虚拟别名，确保四卡全部生产就绪后才开始读。
__device__ __forceinline__ U unicast_begin(Flags f, const Link& link) {
    U goal = 0;
    const int t = threadIdx.x;
    if (t < 32) {
        if (!t) {
            goal = f.gen[blockIdx.x] + 4u;
            f.gen[blockIdx.x] = goal;
        }
        goal = __shfl_sync(0xffffffffu, goal, 0);
        if (t < 3) {
            const int peer = (link.rank + t + 1) & 3;
            if (!blockIdx.x) announce(link.uc[peer] + 4 + link.rank, goal);
            await(f.uc + 4 + peer, goal);
        }
    }
    __syncthreads();
    return goal;
}

// 【执行线程范围】各块第0线程登记本地完成，最后完成块的前3线程完成全单播交接。
// 【片上物理坐标】单播控制字8至11为出口专用槽，与入口控制字完全隔离。
// 【硬件同步不变量】末块退出前已确认四卡全部写完对端缓冲，同页立即可安全复用。
__device__ __forceinline__ void unicast_finish(Flags f, const Link& link, U goal) {
    __shared__ U last;
    __syncthreads();
    if (!threadIdx.x) {
        U old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old)          // %0为本次加1前的本卡到达块数
                     : "l"(f.gen + 128)   // %1为本卡汇合计数地址
                     : "memory");
        last = (old + 1) % gridDim.x == 0;
    }
    __syncthreads();
    if (last && threadIdx.x < 3) {
        const int peer = (link.rank + threadIdx.x + 1) & 3;
        announce(link.uc[peer] + 8 + link.rank, goal);
        await(f.uc + 8 + peer, goal);
    }
}

// 【执行线程范围】每线程处理8个连续BF16元素，多播地址16字节对齐。
// 【片上物理坐标】4个32位寄存器承接NVSwitch交换机直接归约结果。
// 【硬件同步不变量】入口屏障后读取，出口屏障前禁止覆写同一对称页。
template<bool Acc>
__device__ __forceinline__ uint4 reduce8(const uint4* ptr) {
    uint4 v;
    if constexpr (Acc) {
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x),  // %0为第0对BF16归约值
                       "=r"(v.y),  // %1为第1对BF16归约值
                       "=r"(v.z),  // %2为第2对BF16归约值
                       "=r"(v.w)   // %3为第3对BF16归约值
                     : "l"(ptr)    // %4为16字节对齐多播地址
                     : "memory");
    } else {
        asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x),  // %0为第0对BF16归约值
                       "=r"(v.y),  // %1为第1对BF16归约值
                       "=r"(v.z),  // %2为第2对BF16归约值
                       "=r"(v.w)   // %3为第3对BF16归约值
                     : "l"(ptr)    // %4为16字节对齐多播地址
                     : "memory");
    }
    return v;
}

// 【执行线程范围】独占目标16字节位置的唯一写入线程。
// 【片上物理坐标】按原始位模式经NVSwitch一次广播到四卡对称页。
// 【硬件同步不变量】写后经代理栅栏和出口屏障交接给下一消费者核。
__device__ __forceinline__ void store8(uint4* dst, uint4 v) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst),  // %0为目标多播地址
                    "r"(v.x),  // %1为第0对写入数据
                    "r"(v.y),  // %2为第1对写入数据
                    "r"(v.z),  // %3为第2对写入数据
                    "r"(v.w)   // %4为第3对写入数据
                 : "memory");
}
}  // namespace v6
