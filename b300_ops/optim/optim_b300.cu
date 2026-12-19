// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
// 背景：一片有8686255328个参数，主权重和两份动量均为FP32。
// 前因：先将每个梯度升精度再独立写回模型会多次穿过HBM。
// 过程：只合并复制参数，用同一张分块表直接读梯度做范数检查与原位更新。
// 后果：每个大参数只写一次导出区，BF16舍入结果不反馈给主权重。
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cstdint>

namespace optim {
using BF = __nv_bfloat16;
using Vec = ulonglong4_32a;
constexpr int threads = 256, span = 16384, width = 16, blocks = 2368;
struct Param {
    void* wire;
    float *master, *first, *second;
    const void* grad;
    float* bucket;
    int size, begin;
    int fp32, average;  // 0为BF16，1为全FP32，2为仅输出头梯度使用FP32。
};
static_assert(sizeof(Param) == 64);
union Wide { Vec bits; float f[8]; };
union Half { Vec bits; BF b[16]; __device__ Half() {} };

// 背景：表内地址来自全局显存。前因：通用指针被拆成两次128位读取。
// 过程：显式选用全局地址空间。后果：每线程读取32字节。
// 【执行线程范围】处理完整16列梯度或8列主权重的线程。
// 【片上物理坐标】4个64位寄存器分别存连续8字节。
// 【硬件同步不变量】只读当前线程独占的32字节对齐区间。
__device__ __forceinline__ Vec load256(const void* src) {
    Vec v;
    asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
        : "=l"(v.x), // %0:字节0至7
          "=l"(v.y), // %1:字节8至15
          "=l"(v.z), // %2:字节16至23
          "=l"(v.w)  // %3:字节24至31
        : "l"(src)   // %4:源区首地址
        : "memory");
    return v;
}

// 背景：每线程有一组更新。前因：目标指针来自设备表。
// 过程：整组写至全局地址。后果：导出区保持原排列。
// 【执行线程范围】写满32字节的线程，短尾除外。
// 【片上物理坐标】每组4个64位寄存器。
// 【硬件同步不变量】每个目标字节只有一个写线程，IPC在流同步后读取。
__device__ __forceinline__ void store256(void* dst, Vec v) {
    asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
        :: "l"(dst), // %0:目标区首地址
           "l"(v.x), // %1:字节0至7
           "l"(v.y), // %2:字节8至15
           "l"(v.z), // %3:字节16至23
           "l"(v.w)  // %4:字节24至31
        : "memory");
}

// 背景：171个四卡副本中81个已有完整梯度，另外90个只包含局部贡献。
// 前因：残差归一化与末层归一化重复求和会放大4倍。
// 过程：每个CTA按参数序号写入指定区间，完整副本先除以4，其余原值写入。
// 后果：同一FP32桶内可以同时包含求平均与求和的参数。
__global__ void pack_grad(const Param* table) {
    const Param p = table[blockIdx.y];
    if (!p.bucket) return;
    for (int i = blockIdx.x * threads + threadIdx.x; i < p.size; i += gridDim.x * threads) {
        const float g = p.fp32 ? static_cast<const float*>(p.grad)[i] : float(static_cast<const BF*>(p.grad)[i]);
        p.bucket[i] = p.average ? g * 0.25f : g;
    }
}

// 背景：每个线程获取16个梯度，输出头与已归约参数使用FP32。
// 前因：末尾30条偏置每条仅8个BF16且地址可能只对齐16字节。
// 过程：按表中精度分派完整向量，短尾逐项掩码，越界元素置零。
// 后果：同一个读函数供检查和更新使用，不申请全片FP32梯度。
__device__ __forceinline__ void read_grad(const Param& p, int i, float* g) {
    const float* full = p.bucket ? p.bucket : (p.fp32 ? static_cast<const float*>(p.grad) : nullptr);
    const BF* low = static_cast<const BF*>(p.grad);
    if (i + width > p.size) {
        #pragma unroll
        for (int j = 0; j < width; ++j) g[j] = i+j >= p.size ? 0.f : (full ? full[i+j] : float(low[i+j]));
    } else if (full) {
        #pragma unroll
        for (int j = 0; j < width; j += 8) {
            Wide a{load256(full+i+j)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) g[j+k] = a.f[k];
        }
    } else {
        Half h;
        h.bits = load256(low+i);
        #pragma unroll
        for (int j = 0; j < width; ++j) g[j] = float(h.b[j]);
    }
}

// 背景：256线程各有一个FP32部分和。
// 前因：跨Warp不能直接交换寄存器。
// 过程：8个Warp分别归约，由第一个Warp取回8个部分和。
// 后果：只有线程0的返回值用于输出。
__device__ __forceinline__ float sum_block(float x) {
    __shared__ float part[8];
    const int t = threadIdx.x;
    for (int k = 16; k; k >>= 1) x += __shfl_down_sync(0xffffffff, x, k);
    if (!(t % 32)) part[t/32] = x;
    __syncthreads();
    x = t < 8 ? part[t] : 0.f;
    for (int k = 16; k; k >>= 1) x += __shfl_down_sync(0xffffffff, x, k);
    return x;
}

// 背景：一个分片超过32位地址计数范围，各张量均小于2亿元素。
// 前因：原子浮点累加的顺序随调度改变。
// 过程：每块按固定步长读分块表，按块号存部分和，最后完成的块再定序相加。
// 后果：一次发射给出分片平方和，全组通信完成前不改优化器状态。
// 【执行线程范围】2368个CTA各256线程，线程0发布本块结果。
// 【片上物理坐标】每线程16个FP32，跨Warp在共享区交换8个部分和。
// 【硬件同步不变量】设备级获取释放计数串联全部写入，最后到达者才读取全表。
__global__ void norm_sq(const Param* table, const int* ids, int count, float* scratch, unsigned* ready, float* result) {
    float acc = 0.f;
    for (int tile = blockIdx.x; tile < count; tile += gridDim.x) {
        const Param p = table[ids[tile]];
        const int start = (tile - p.begin) * span;
        #pragma unroll 1
        for (int i = start + threadIdx.x * width; i < min(start + span, p.size); i += threads * width) {
            float g[width];
            read_grad(p, i, g);
            #pragma unroll
            for (int j = 0; j < width; ++j) acc = fmaf(g[j], g[j], acc);
        }
    }
    const float local = sum_block(acc);
    __shared__ bool last;
    if (!threadIdx.x) {
        scratch[blockIdx.x] = local;
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> flag(*ready);
        last = flag.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x-1;
    }
    __syncthreads();
    if (!last) return;
    float total = 0.f;
    for (int i = threadIdx.x; i < blocks; i += threads) total += scratch[i];
    const float square = sum_block(total);
    if (!threadIdx.x) {
        result[0] = square;
        result[1] = sqrtf(square);
        *ready = 0;
    }
}

// 背景：AdamW固定衰减为0，动量按本机融合实现的两次FMA求值。
// 前因：提前将主权重或分母舍入到BF16会改变小梯度的更新。
// 过程：先更新两份FP32动量，偏差修正后加1e-8，按步长写主权重。
// 后果：输出为尚未舍入的主权重，后续步骤仍读取此值。
__device__ __forceinline__ void adam(float& w, float& a, float& b, float g, float step, float corr) {
    a = fmaf(0.9f, a, fmaf(-0.9f, g, g));
    b = fmaf(0.999f, b, fmaf(-0.999f, g*g, g*g));
    const float denom = sqrtf(b) / corr + 1.e-8f;
    w -= (step*a) / denom;
}

// 背景：一块处理16384个标量，普通BF16梯度与导出各32字节每线程。
// 前因：3份FP32状态各需两次256位访问，逐元素加载会增加地址指令。
// 过程：连续读取8个FP32，一次更新后原位写回，拼满16个BF16后导出。
// 后果：大张量每元素读写28字节，只有末尾8元素偏置采用标量访问。
// 【执行线程范围】每CTA独占一个参数内分块，每线程独占连续16列。
// 【片上物理坐标】每组8个FP32对应一个256位向量，两个组共享一次BF16写入。
// 【硬件同步不变量】归约与范数检查已结束，各分块无地址交叠。
__global__ void adam_wire(const Param* table, const int* ids, float lr, float number) {
    const float step = lr / (1.f - powf(0.9f, number));
    const float corr = sqrtf(1.f - powf(0.999f, number));
    const Param p = table[ids[blockIdx.x]];
    const int start = (int(blockIdx.x) - p.begin) * span;
    #pragma unroll 1
    for (int i = start + threadIdx.x * width; i < min(start + span, p.size); i += threads * width) {
        float g[width];
        read_grad(p, i, g);
        if (i + width > p.size) {
            const float* full = p.bucket ? p.bucket : (p.fp32 ? static_cast<const float*>(p.grad) : nullptr);
            const BF* low = static_cast<const BF*>(p.grad);
            for (int col = i; col < p.size; ++col) {
                const float gv = full ? full[col] : float(low[col]);
                adam(p.master[col], p.first[col], p.second[col], gv, step, corr);
                if (p.fp32 == 1) static_cast<float*>(p.wire)[col] = p.master[col];
                else static_cast<BF*>(p.wire)[col] = __float2bfloat16_rn(p.master[col]);
            }
            continue;
        }
        Half packed;
        #pragma unroll
        for (int j = 0; j < width; j += 8) {
            auto wm = reinterpret_cast<Vec*>(p.master+i+j);
            auto am = reinterpret_cast<Vec*>(p.first+i+j);
            auto bm = reinterpret_cast<Vec*>(p.second+i+j);
            Wide w{load256(wm)}, a{load256(am)}, b{load256(bm)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                adam(w.f[k], a.f[k], b.f[k], g[j+k], step, corr);
                packed.b[j+k] = __float2bfloat16_rn(w.f[k]);
            }
            store256(wm, w.bits);
            store256(am, a.bits);
            store256(bm, b.bits);
            if (p.fp32 == 1) store256(static_cast<float*>(p.wire)+i+j, w.bits);
        }
        if (p.fp32 != 1) store256(static_cast<BF*>(p.wire)+i, packed.bits);
    }
}

// 背景：P4按压缩分片的传输顺序更新，P3仍按原参数表归约。
// 前因：分段发射的块号从零重新计数，不能再减去全局起点。
// 过程：每块读取参数号和局部分块号，步长、更新及短尾与原核逐行一致。
// 后果：不同分段独占各自的状态，完成事件只放行本段读者。
// 【执行线程范围】每CTA独占16384个标量以内的一个局部分块。
// 【片上物理坐标】两个32位整数依次为参数号与局部分块号。
// 【硬件同步不变量】全局检查在同一流先完成，量化和直推等待本段结束。
__global__ void adam_wire_range(const Param* table, const int2* worklist, float lr, float number) {
    const float step = lr / (1.f - powf(0.9f, number));
    const float corr = sqrtf(1.f - powf(0.999f, number));
    const int2 tile = worklist[blockIdx.x];
    const Param p = table[tile.x];
    const int start = tile.y * span;
    #pragma unroll 1
    for (int i = start + threadIdx.x * width; i < min(start + span, p.size); i += threads * width) {
        float g[width];
        read_grad(p, i, g);
        if (i + width > p.size) {
            const float* full = p.bucket ? p.bucket : (p.fp32 ? static_cast<const float*>(p.grad) : nullptr);
            const BF* low = static_cast<const BF*>(p.grad);
            for (int col = i; col < p.size; ++col) {
                const float gv = full ? full[col] : float(low[col]);
                adam(p.master[col], p.first[col], p.second[col], gv, step, corr);
                if (p.fp32 == 1) static_cast<float*>(p.wire)[col] = p.master[col];
                else static_cast<BF*>(p.wire)[col] = __float2bfloat16_rn(p.master[col]);
            }
            continue;
        }
        Half packed;
        #pragma unroll
        for (int j = 0; j < width; j += 8) {
            auto wm = reinterpret_cast<Vec*>(p.master+i+j);
            auto am = reinterpret_cast<Vec*>(p.first+i+j);
            auto bm = reinterpret_cast<Vec*>(p.second+i+j);
            Wide w{load256(wm)}, a{load256(am)}, b{load256(bm)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                adam(w.f[k], a.f[k], b.f[k], g[j+k], step, corr);
                packed.b[j+k] = __float2bfloat16_rn(w.f[k]);
            }
            store256(wm, w.bits);
            store256(am, a.bits);
            store256(bm, b.bits);
            if (p.fp32 == 1) store256(static_cast<float*>(p.wire)+i+j, w.bits);
        }
        if (p.fp32 != 1) store256(static_cast<BF*>(p.wire)+i, packed.bits);
    }
}
}  // namespace optim

// 背景：两个桶共享参数表。前因：组大小不同。过程：按实际参数个数并行打包。后果：Python分别归约。
extern "C" int pack(const optim::Param* table, int count, cudaStream_t stream) {
    if (!table || count <= 0) return cudaErrorInvalidValue;
    optim::pack_grad<<<dim3(128,count),optim::threads,0,stream>>>(table);
    return cudaGetLastError();
}

// 背景：每步重用临时区。前因：必须先检查。过程：单核写平方和。后果：保留原统计口径。
extern "C" int check_grad(const optim::Param* table, const int* ids, int n, float* scratch,
                          unsigned* flag, float* sums, cudaStream_t stream) {
    optim::norm_sq<<<optim::blocks,optim::threads,0,stream>>>(table, ids, n, scratch, flag, sums);
    return cudaGetLastError();
}

// 背景：状态原位常驻。前因：偏差修正随步数变化。过程：逐块写回。后果：导出地址不变。
extern "C" int update_wire(const optim::Param* table, const int* ids, int n, float lr, float number, cudaStream_t stream) {
    optim::adam_wire<<<n,optim::threads,0,stream>>>(table, ids, lr, number);
    return cudaGetLastError();
}

// 背景：工作表常驻设备。前因：每次只发布一段。过程：按二元组偏移只读基址。后果：原参数表及归约顺序不变。
extern "C" int update_wire_range(const optim::Param* table, const int2* worklist, int start_tile, int count,
                                 float lr, float number, cudaStream_t stream) {
    if (!table || !worklist || start_tile < 0 || count <= 0) return cudaErrorInvalidValue;
    optim::adam_wire_range<<<count,optim::threads,0,stream>>>(table, worklist + start_tile, lr, number);
    return cudaGetLastError();
}

// 逐项锁定主机描述符的字节偏移，旧入口与分段更新核共用同一张表。
#include <cstddef>
namespace optim {
static_assert(offsetof(Param, wire) == 0);
static_assert(offsetof(Param, master) == 8);
static_assert(offsetof(Param, first) == 16);
static_assert(offsetof(Param, second) == 24);
static_assert(offsetof(Param, grad) == 32);
static_assert(offsetof(Param, bucket) == 40);
static_assert(offsetof(Param, size) == 48);
static_assert(offsetof(Param, begin) == 52);
static_assert(offsetof(Param, fp32) == 56);
static_assert(offsetof(Param, average) == 60);
}  // namespace optim

#ifdef B300_ENABLE_PACK_SCALED
namespace optim {
// 【执行线程范围】网格第二维选择描述符，第一维按步长分摊连续元素。
// 【片上物理坐标】将BF16或FP32源梯度转成FP32，乘一次对应系数。
// 【硬件同步不变量】不入桶的参数直接跳过，桶内区间互斥且后续归约与打包同流。
__global__ void pack_grad_scaled(const Param* table, const float* scales) {
    const int index = blockIdx.y;
    const Param p = table[index];
    if (!p.bucket) return;
    const float scale = scales[index];
    for (int i = blockIdx.x * threads + threadIdx.x; i < p.size; i += gridDim.x * threads) {
        const float g = p.fp32 ? static_cast<const float*>(p.grad)[i] : float(static_cast<const BF*>(p.grad)[i]);
        p.bucket[i] = g * scale;
    }
}
}  // namespace optim

extern "C" int pack_scaled(const optim::Param* table, const float* scales, int count, cudaStream_t stream) {
    if (!table || !scales || count <= 0 || count > 65535) return cudaErrorInvalidValue;
    optim::pack_grad_scaled<<<dim3(128,count),optim::threads,0,stream>>>(table, scales);
    return cudaGetLastError();
}
#endif
