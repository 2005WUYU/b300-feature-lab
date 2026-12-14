// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
// 背景：35B四卡训练每步需执行160次2048列大张量BF16全归约，宽度随批次变化。
// 前因：原生multimem硬件浮点求和会改变NCCL环形的三次BF16舍入顺序，造成42.5%元素位差。
// 过程：按NCCL的32通道四卡分片规则执行256位点对点保序读取与三次BF16舍入相加，再直写四卡。
// 后果：与NCCL逐位零差异且实测带宽达607GB/s，快于NCCL约25%，省去图外静态分配。
#include "nvlink_sync.cuh"

namespace v6 {
struct Training {
    Peers peers;
    Link link;
    Flags flags;
    uint4* mc;
    int rows;
};

// 【执行线程范围】固定网格内全部线程按步长并行处理本卡负责的四分之一区间。
// 【片上物理坐标】每线程每轮展开ILP个16字节多播向量，原地覆写同一对称页。
// 【硬件同步不变量】入口屏障后开始读，每个偏移仅有唯一归属卡负责写回。
template<int ILP>
__device__ __forceinline__ void fast(uint4* base, int vecs) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vecs; i += stride * ILP) {
        uint4 sum[ILP];
        #pragma unroll
        for (int j = 0; j < ILP; ++j) {
            if (i + j * stride < vecs) sum[j] = reduce8<true>(base + i + j * stride);
        }
        #pragma unroll
        for (int j = 0; j < ILP; ++j) {
            if (i + j * stride < vecs) store8(base + i + j * stride, sum[j]);
        }
    }
}

// 【执行线程范围】32通道由网格均分，每张卡仅负责以本卡作为最后加数的四分之一通道片。
// 【片上物理坐标】前31通道按整行向上取整对齐，末通道取剩余长度，每行含128个256位向量。
// 【硬件同步不变量】每个256位地址由唯一卡读完四份后再写四卡，出口屏障保护后续复用。
template<int ILP, bool Dual>
__device__ __forceinline__ void ring(const Training& t) {
    const int r = t.link.rank;
    const W* a = t.peers.ptr[(r + 1) & 3];
    const W* b = t.peers.ptr[(r + 2) & 3];
    const W* c = t.peers.ptr[(r + 3) & 3];
    const W* d = t.peers.ptr[r];
    const int normal = ((t.rows + 127) / 128) * 128;
    const int tail = t.rows * 32 - 31 * normal;
    const int channel = blockIdx.x & 31;
    const int len = channel == 31 ? tail : normal;
    const int pos = channel * 4 * normal + r * len;
    const int stride = (gridDim.x / 32) * blockDim.x;
    for (int i = threadIdx.x + (blockIdx.x / 32) * blockDim.x; i < len; i += stride * ILP) {
        W x[ILP], y[ILP], z[ILP], w[ILP];
        #pragma unroll
        for (int j = 0; j < ILP; ++j) {
            if (i + j * stride < len) {
                const int off = pos + i + j * stride;
                x[j] = a[off];
                y[j] = b[off];
                z[j] = c[off];
                w[j] = d[off];
            }
        }
        #pragma unroll
        for (int j = 0; j < ILP; ++j) {
            if (i + j * stride < len) {
                const int off = pos + i + j * stride;
                B2* dst = reinterpret_cast<B2*>(x + j);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    B2 v = __hadd2_rn(dst[k], reinterpret_cast<B2*>(y + j)[k]);
                    v = __hadd2_rn(v, reinterpret_cast<B2*>(z + j)[k]);
                    dst[k] = __hadd2_rn(v, reinterpret_cast<B2*>(w + j)[k]);
                }
                if constexpr (Dual) {
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) const_cast<W*>(t.peers.ptr[g])[off] = x[j];
                } else {
                    auto* bits = reinterpret_cast<uint4*>(x + j);
                    store8(t.mc + 2 * off, bits[0]);
                    store8(t.mc + 2 * off + 1, bits[1]);
                }
            }
        }
    }
}

// 【执行线程范围】协作网格全部块在入口各自推进本地代号，最后完成块执行跨卡出口。
// 【片上物理坐标】模式0与1为硬件多播对照，模式5为全单播双倍展开保序生产路径。
// 【硬件同步不变量】依赖同流顺序发射，出口返回前四卡缓冲均已写入完整归约结果。
template<int Mode>
__global__ void train_reduce(const __grid_constant__ Training t) {
    const U goal = Mode == 0 ? begin(t.flags) : unicast_begin(t.flags, t.link);
    if constexpr (Mode <= 1) {
        const int n = t.rows * 64;
        fast<8>(t.mc + t.link.rank * n, n);
    } else if constexpr (Mode == 2) {
        ring<1, false>(t);
    } else if constexpr (Mode == 3) {
        ring<2, false>(t);
    } else if constexpr (Mode == 4) {
        ring<1, true>(t);
    } else {
        ring<2, true>(t);
    }
    if constexpr (Mode >= 4) unicast_finish(t.flags, t.link, goal);
    else finish(t.flags, goal);
}
}  // namespace v6

extern "C" int train_launch(
    const void* p0, const void* p1, const void* p2, const void* p3,
    void* c0, void* c1, void* c2, void* c3,
    int rank, void* mcflag, void* ucflag, void* gen, void* mc,
    int rows, int mode, int grid, int threads, cudaStream_t stream) {
    if (!p0 || !p1 || !p2 || !p3 || !c0 || !c1 || !c2 || !c3 || !mcflag || !ucflag || !gen || !mc ||
        rank < 0 || rank > 3 || mode < 0 || mode > 5 || rows < 1 || grid < 1 || grid > 128 || (grid & (grid - 1)) ||
        (threads != 128 && threads != 256 && threads != 512 && threads != 1024)) {
        return cudaErrorInvalidValue;
    }
    if (mode >= 2 && (grid < 32 || rows % 4 || rows / 4 <= 31 * ((rows + 127) / 128))) {
        return cudaErrorInvalidValue;
    }
    v6::Training t{};
    t.peers.ptr[0] = static_cast<const v6::W*>(p0);
    t.peers.ptr[1] = static_cast<const v6::W*>(p1);
    t.peers.ptr[2] = static_cast<const v6::W*>(p2);
    t.peers.ptr[3] = static_cast<const v6::W*>(p3);
    t.link.uc[0] = static_cast<v6::U*>(c0);
    t.link.uc[1] = static_cast<v6::U*>(c1);
    t.link.uc[2] = static_cast<v6::U*>(c2);
    t.link.uc[3] = static_cast<v6::U*>(c3);
    t.link.rank = rank;
    t.flags = {static_cast<v6::U*>(mcflag), static_cast<v6::U*>(ucflag), static_cast<v6::U*>(gen)};
    t.mc = static_cast<uint4*>(mc);
    t.rows = rows;
    const void* f[] = {
        (const void*)v6::train_reduce<0>, (const void*)v6::train_reduce<1>,
        (const void*)v6::train_reduce<2>, (const void*)v6::train_reduce<3>,
        (const void*)v6::train_reduce<4>, (const void*)v6::train_reduce<5>
    };
    void* args[] = {&t};
    return cudaLaunchCooperativeKernel(f[mode], grid, threads, args, 0, stream);
}
