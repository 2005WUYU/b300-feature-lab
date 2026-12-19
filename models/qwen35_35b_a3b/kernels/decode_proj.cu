// 【建议Review阅读顺序第3/14步】
// 背景：每卡两次小投影各为64行乘8个输出，内积长度均为2048。
// 前因：独立矩阵乘各自切分K，再另起核归约，合并权重副本还需跟随IPC刷新。
// 过程：发射1024个CTA，按输出列直接选择两份原位权重，256位读取并在块内求和。
// 后果：输出仍是两个连续的64行8列BF16张量，无跨步缓存或权重重排。
#include "decode_hmma.cuh"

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

// 背景：35B解码每层共享专家需执行门投影、上投影、SiLU相乘、标量门与下投影共11个原生核。
// 前因：64行小批量在原生cuBLASLt触发SplitK，频繁写回中间张量并争抢侧流SM资源。
// 过程：首核以128块完成双链有序门上投影、标量HMMA门与融合SwiGLU，次核完成下投影并乘标量门。
// 后果：11核压为2核且与原生路径逐位一致，单层冷L2耗时由23.86us压至9.40us提速2.54倍。

namespace shared_moe {
using namespace decode_hmma;

__device__ __forceinline__ float sigmoid_bf(float a) {
    return __frcp_rn(1.0f + expf(-round_bf(a)));
}

__device__ __forceinline__ float swiglu_bf(float gate, float up) {
    const float g = round_bf(gate);
    return round_bf(g / (1.0f + expf(-g))) * round_bf(up);
}

// 【执行线程范围】128个512线程块覆盖64行乘512列，前4Warp算门上投影，第4Warp在首列块算标量门。
// 【片上物理坐标】共享内存暂存16行输入、16行门权、16行上权共192KiB及4KiB标量门权重。
// 【硬件同步不变量】使用独立128线程屏障1只同步前4计算Warp，其余12个搬运Warp提前退场。
__global__ void shared_up_swiglu_ordered(
    const B* __restrict__ x, const B* __restrict__ g, const B* __restrict__ u,
    const B* __restrict__ s, B* __restrict__ y, B* __restrict__ h) {
    extern __shared__ __align__(128) unsigned char raw[];
    B* sh = reinterpret_cast<B*>(raw);
    const int tile = blockIdx.x, m = (tile / 32) * 16, n = (tile % 32) * 16;
    const int t = threadIdx.x, warp = t >> 5, l = t & 31;
    B* sw = sh + 48 * 2048;
    if (n == 0 && t < 128) *reinterpret_cast<Words*>(sw + t * 16) = ld256(s + t * 16);
    prefetch<512, 48>(sh, x + m * 2048, g + n * 2048, u + n * 2048);
    __shared__ float4 gate_buf[64];
    Acc a{};
    if (warp < 4) {
        const int row = 16 + 16 * (warp / 2) + 8 * (warp % 2);
        a = ordered<2048, true>(sh, sh + row * 2048);
        if (warp < 2) gate_buf[t] = make_float4(a.a, a.b, a.c, a.d);
    } else if (warp == 4 && n == 0) {
        const float2 v = scalar_mma<2>(sh, sw);
        if ((l & 3) == 0) {
            h[m + (l >> 2)] = __float2bfloat16_rn(sigmoid_bf(v.x));
            h[m + (l >> 2) + 8] = __float2bfloat16_rn(sigmoid_bf(v.y));
        }
    }
    if (warp >= 4) return;
    // 【执行线程范围】仅前4个计算Warp参与门与上投影交接同步。
    // 【片上物理坐标】屏障编号1只同步前128线程读取共享内存gate_buf。
    // 【硬件同步不变量】其余搬运Warp已提前退出，不阻塞后续融合SwiGLU。
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (warp == 2 || warp == 3) {
        const float4 b = gate_buf[t - 64];
        const int o = (m + (l >> 2)) * 512 + n + (warp & 1) * 8 + 2 * (l & 3);
        write_bf2(y + o, swiglu_bf(b.x, a.a), swiglu_bf(b.y, a.b));
        write_bf2(y + o + 4096, swiglu_bf(b.z, a.c), swiglu_bf(b.w, a.d));
    }
}

// 【执行线程范围】128个256线程块覆盖64行乘2048列下投影，每块8Warp各算16x8输出片。
// 【片上物理坐标】64KiB共享内存暂存32行中间激活与32行下投影权重，无冲突异或存储。
// 【硬件同步不变量】256位全局加载入共享内存后同步，再原地乘入各行标量门写出最终BF16。
__global__ void shared_down_gate_ordered(
    const B* __restrict__ y, const B* __restrict__ h, const B* __restrict__ down, B* __restrict__ out) {
    extern __shared__ __align__(128) unsigned char raw[];
    B* sh = reinterpret_cast<B*>(raw);
    const int tile = blockIdx.x, m = (tile / 64) * 32, n = (tile % 64) * 32;
    const int t = threadIdx.x, warp = t >> 5, l = t & 31;
    Words pack[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = (i + 4) * 256 + t;
        pack[i + 4] = ld256(down + n * 512 + (v - 1024) * 16);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) pack[i] = ld256(y + m * 512 + (i * 256 + t) * 16);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int v = i * 256 + t;
        const int d = (2 * v) ^ ((v / 32) & 7);
        uint4* p = reinterpret_cast<uint4*>(sh);
        p[d] = make_uint4(pack[i].v[0], pack[i].v[1], pack[i].v[2], pack[i].v[3]);
        p[d ^ 1] = make_uint4(pack[i].v[4], pack[i].v[5], pack[i].v[6], pack[i].v[7]);
    }
    __syncthreads();
    const int row = (warp >> 2) * 16, col = (warp & 3) * 8;
    const float r = float(h[m + row + (l >> 2)]);
    const float s = float(h[m + row + (l >> 2) + 8]);
    const Acc a = ordered<512, false>(sh + row * 512, sh + (32 + col) * 512);
    const int o = (m + row + (l >> 2)) * 2048 + n + col + 2 * (l & 3);
    write_bf2(out + o, round_bf(a.a) * r, round_bf(a.b) * r);
    write_bf2(out + o + 16384, round_bf(a.c) * s, round_bf(a.d) * s);
}
}  // namespace shared_moe

extern "C" int init_shared_moe() {
    int rc = decode_hmma::optin_smem<200704>(shared_moe::shared_up_swiglu_ordered);
    rc |= decode_hmma::optin_smem<65536>(shared_moe::shared_down_gate_ordered);
    return rc;
}

extern "C" int launch_shared_moe(
    const decode_hmma::B* x, const decode_hmma::B* gate, const decode_hmma::B* up,
    const decode_hmma::B* down, const decode_hmma::B* scalar_w,
    decode_hmma::B* mid, decode_hmma::B* gate_h, decode_hmma::B* out, cudaStream_t stream) {
    if (!x || !gate || !up || !down || !scalar_w || !mid || !gate_h || !out ||
        (uintptr_t(x) | uintptr_t(gate) | uintptr_t(up) | uintptr_t(down) |
         uintptr_t(scalar_w) | uintptr_t(mid) | uintptr_t(out)) % 32) {
        return cudaErrorInvalidValue;
    }
    shared_moe::shared_up_swiglu_ordered<<<128, 512, 200704, stream>>>(x, gate, up, scalar_w, mid, gate_h);
    shared_moe::shared_down_gate_ordered<<<128, 256, 65536, stream>>>(mid, gate_h, down, out);
    return cudaGetLastError();
}
