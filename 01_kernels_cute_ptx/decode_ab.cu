// 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
// 背景：每卡两次小投影各为64行乘8个输出，内积长度均为2048。
// 前因：独立矩阵乘各自切分K，再另起核归约，合并权重副本还需跟随IPC刷新。
// 过程：发射1024个CTA，按输出列直接选择两份原位权重，256位读取并在块内求和。
// 后果：输出仍是两个连续的64行8列BF16张量，无跨步缓存或权重重排。
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ab {
using BF = __nv_bfloat16;
using Vec = ulonglong4_32a;
union Values { Vec bits; BF x[16]; __device__ Values() {} };

// 背景：一个点积由4个Warp分担。前因：不同Warp之间不能直接交换寄存器。
// 过程：各束先合并32个部分和，再用首束读回共享区。后果：第0线程写唯一输出。
// 【执行线程范围】每CTA处理一对词与列，128线程各读取16个BF16。
// 【片上物理坐标】线程t处理第16t至16t加15列，共享区保存4个FP32部分和。
// 【硬件同步不变量】全部线程参与一次块同步，每列独占一个输出位置。
__global__ void decode_ab_kernel(const Vec* x, const Vec* wa, const Vec* wb, BF* a, BF* b) {
    const int t = threadIdx.x, row = blockIdx.x / 16, col = blockIdx.x % 16;
    const int head = col % 8;
    Values input, weight;
    input.bits = x[row * 128 + t];
    weight.bits = (col < 8 ? wa : wb)[head * 128 + t];
    float lo = 0.f, hi = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        lo = fmaf(float(input.x[j]), float(weight.x[j]), lo);
        hi = fmaf(float(input.x[j+1]), float(weight.x[j+1]), hi);
    }
    float value = lo + hi;
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) value += __shfl_down_sync(0xffffffff, value, i);
    __shared__ float part[4];
    if (!(t % 32)) part[t/32] = value;
    __syncthreads();
    if (!t) (col < 8 ? a : b)[row*8 + head] = __float2bfloat16_rn((part[0]+part[1]) + (part[2]+part[3]));
}
}  // namespace ab

// 背景：输入权重按32字节加载。前因：错位读取不合法。过程：先核对地址。后果：返回发射状态。
extern "C" int decode_ab(const ab::Vec* x, const ab::Vec* wa, const ab::Vec* wb,
                         ab::BF* a, ab::BF* b, int batch, cudaStream_t stream) {
    if (!x || !wa || !wb || !a || !b || batch <= 0 || batch > 65536 ||
        (uintptr_t(x) | uintptr_t(wa) | uintptr_t(wb)) % 32) return cudaErrorInvalidValue;
    ab::decode_ab_kernel<<<batch*16,128,0,stream>>>(x, wa, wb, a, b);
    return cudaGetLastError();
}
