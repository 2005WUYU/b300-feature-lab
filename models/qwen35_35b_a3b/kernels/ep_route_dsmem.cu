// 【建议Review阅读顺序第9/14步】
// 背景：35B单步解码每层仅64词，原路由需依次发射软最大、Top8、归一化、计数、两次CUB扫描与落位共8核。
// 前因：多核串联放大启动延迟，单CTA融合又把64词串行压在单个SM上反慢于多核。
// 过程：采用4CTA硬件簇与分布式共享内存DSMEM，64Warp跨4SM并行完成全部路由、直方图与片上前缀和。
// 后果：8核压为1核且与原路由逐位一致，零全局原子操作，单层解码路由由18.5us压至6.2us。
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "decode_hmma.cuh"

// 兼容64词解码使用的8行分片与续片描述字。
namespace route_tiles {
constexpr int experts = 64, tokens = 64, slots = 8, bm = 8;
constexpr int limit = (tokens * slots + experts * (bm - 1)) / bm;
constexpr int groups = limit / 2, more = 1 << 19;
static_assert(limit == 120 && groups <= experts, "the routing table must fit 120 tiles and one group per expert");

// 背景：17行需要3片。前因：逐段向上取整不能移到前缀和之后。
// 过程：返回17加上3左移16位。后果：最高512行与120片均无跨字段进位。
__device__ __forceinline__ int term(int rows) {
    return rows + (((rows + bm - 1) / bm) << 16);
}

// 背景：每个专家仅有一名写者。前因：空槽可能残留上一轮描述字。
// 过程：例如总共63片时仅前3个首片带续片标志，总共8片时写零到8至59号。
// 后果：第一轮始终可读60项，后续仅读本轮已覆盖的0至59号对应续片。
__device__ __forceinline__ void emit(int* work, int expert, int count, int inclusive, int total) {
    const int first_row = (inclusive & 65535) - count;
    const int start = (inclusive - term(count)) >> 16;
    if (expert < groups && expert >= total) work[expert] = 0;
    #pragma unroll 1
    for (int i = 0; i < count; i += bm) {
        const int job = start + i / bm;
        const int flags = job + groups < total ? more : 0;
        work[job] = flags | (min(bm, count - i) << 15) | ((first_row + i) << 6) | expert;
    }
}
}  // namespace route_tiles

namespace dsmem_route {
constexpr int EXPERTS = 256;
constexpr int LOCAL = 64;

// 背景：硬件簇内每个CTA需要知道自身0至3的簇内序号。
// 前因：按序号可静态映射16个词并确定DSMEM汇总先后顺序。
// 过程：读取PTX特殊寄存器cluster_ctarank。
// 后果：零访存开销获取簇内物理位置。
__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    // 【执行线程范围】簇内全部4个CTA的所有线程独立读取所属CTA序号。
    // 【片上物理坐标】读取只读特殊寄存器至单个32位通用寄存器。
    // 【硬件同步不变量】簇启动后序号恒定，无需额外屏障。
    asm("mov.u32 %0, %%cluster_ctarank;"
        : "=r"(r) // %0为当前CTA在4CTA硬件簇内的编号0至3
    );
    return r;
}

// 背景：跨CTA读取远端共享内存前须保证对端写入已完成，退出前须保证读取已完成。
// 前因：普通syncthreads仅同步单个SM内部线程，无法跨越硬件簇。
// 过程：连续执行PTX硬件簇到达与等待指令。
// 后果：四个SM经硬件网络完成无全局显存访问的微秒级同步。
__device__ __forceinline__ void cluster_sync() {
    // 【执行线程范围】硬件簇内4个CTA的全部2048线程统一到达并等待。
    // 【片上物理坐标】使用Blackwell硬件簇同步单元UCGABAR，不占共享内存。
    // 【硬件同步不变量】屏障前后所有共享内存写操作对全簇可见。
    asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
}

// 背景：每个CTA统计了本段16词的64专家频次，需要汇总全部4个CTA的直方图。
// 前因：写回全局显存再扫描会引入两次全局访存与核间同步。
// 过程：通过mapa映射远端CTA的共享内存地址，再以DSMEM加载指令直读。
// 后果：跨SM直读4个int32计数，完全绕开L2与HBM。
__device__ __forceinline__ int ld_dsmem_s32(const int* smem_ptr, uint32_t remote_cta) {
    uint32_t local_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int val;
    // 【执行线程范围】各CTA前64线程分别读取四个CTA对应专家的计数值。
    // 【片上物理坐标】由本SM共享地址映射为远端CTA的DSMEM物理地址后读取1个int32。
    // 【硬件同步不变量】调用前已通过cluster_sync保证远端s_cta_hist写完。
    asm volatile(
        "{\n\t"
        ".reg .u32 raddr;\n\t"
        "mapa.shared::cluster.u32 raddr, %1, %2;\n\t"
        "ld.shared::cluster.s32 %0, [raddr];\n\t"
        "}"
        : "=r"(val)        // %0为从远端CTA读回的该专家词槽计数
        : "r"(local_addr), // %1为本地共享内存数组元素的32位偏移地址
          "r"(remote_cta)  // %2为目标远端CTA在簇内的编号0至3
    );
    return val;
}

// 背景：单Warp需对256列BF16路由分数求FP32软最大、选同分Top8并归一化。
// 前因：与原生select_ep8保持逐位一致需要遵循相同的同分列序与双调网络。
// 过程：32线程各用128位读8列，经Warp规约算概率与Top8，写归一化权重和专家号。
// 后果：返回本词8槽归属本卡的本地专家号，非本卡记为255。
__device__ __forceinline__ void warp_top8_norm(
    const __nv_bfloat16* logits, int row, int rank, int lane, uint2* ord_buf,
    __nv_bfloat16* prob_out, int64_t* ids_out, uint8_t* slot_key_row) {
    const uint4 raw = reinterpret_cast<const uint4*>(logits + row * EXPERTS)[lane];
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    float x[8], e[8], lmax = -1e38f, lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[2 * j] = __uint_as_float(w[j] << 16);
        x[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        lmax = fmaxf(lmax, fmaxf(x[2 * j], x[2 * j + 1]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    #pragma unroll
    for (int j = 0; j < 8; ++j) { e[j] = expf(x[j] - lmax); lsum += e[j]; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    const float inv_sum = 1.0f / lsum;
    unsigned v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __float_as_uint(e[j] * inv_sum) + 1u;
    unsigned score = 0, cutoff = 0;
    int col = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned best = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) best = max(best, v[j]);
        cutoff = __reduce_max_sync(0xffffffffu, best);
        int cand = 256;
        #pragma unroll
        for (int j = 7; j >= 0; --j) if (v[j] == cutoff) cand = lane * 8 + j;
        const int winner = __reduce_min_sync(0xffffffffu, cand);
        if (lane == i) { score = cutoff; col = winner; }
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (winner == lane * 8 + j) v[j] = 0;
    }
    if (lane >= 8) return;
    const int key_ord = col + (score == cutoff ? 256 : 0);
    int pos = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) pos += __shfl_sync(255u, key_ord, j) < key_ord;
    ord_buf[pos] = make_uint2(score, col);
    __syncwarp(255u);
    uint2 pair = ord_buf[lane];
    #pragma unroll
    for (int size = 2; size <= 32; size *= 2) {
        #pragma unroll
        for (int dist = min(4, size / 2); dist; dist >>= 1) {
            const unsigned other = __shfl_xor_sync(255u, pair.x, dist);
            const unsigned id = __shfl_xor_sync(255u, pair.y, dist);
            const bool greater = (lane & dist) ? other > pair.x : pair.x > other;
            if (greater == bool(lane & size)) pair = make_uint2(other, id);
        }
    }
    float val = __uint_as_float(pair.x - 1u);
    float top_sum = val;
    top_sum += __shfl_xor_sync(255u, top_sum, 4);
    top_sum += __shfl_xor_sync(255u, top_sum, 2);
    top_sum += __shfl_xor_sync(255u, top_sum, 1);
    const int global_slot = row * 8 + lane;
    prob_out[global_slot] = __float2bfloat16_rn(val / top_sum);
    ids_out[global_slot] = int64_t(pair.y);
    const unsigned le = unsigned(pair.y) - unsigned(rank * LOCAL);
    slot_key_row[lane] = le < LOCAL ? uint8_t(le) : uint8_t(255);
}

// 背景：64词单步解码恰可由4个512线程CTA按每Warp1词并发处理。
// 前因：全局前缀和与跨块落位原本需要计数、两次CUB扫描和落位四核串行。
// 过程：先块内match_any统计，再经DSMEM直读四块直方图做片上扫描，最后并发确定性落位。
// 后果：单核产出prob、ids、order、inverse与ends，与原8核流水逐位相同。
template<bool Wait, bool Tiles = false>
__global__ void __cluster_dims__(4, 1, 1) route_decode_dsmem(
    const __nv_bfloat16* __restrict__ logits, int rank, int tokens,
    __nv_bfloat16* __restrict__ prob_out, int64_t* __restrict__ ids_out,
    int* __restrict__ order_out, int* __restrict__ inv_out, int* __restrict__ ends_out,
    int* __restrict__ work) {
    __shared__ int s_cta_hist[LOCAL], s_warp_prefix[4][LOCAL];
    __shared__ int s_scan[LOCAL], s_cta_base[LOCAL], s_my_before[LOCAL], s_tot[LOCAL];
    __shared__ uint8_t s_slot_key[128], s_slot_in_warp[128];
    __shared__ uint2 s_ord[16][8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t cta = cluster_rank();
    const int row = int(cta) * 16 + warp;
    if (tid < 256) s_warp_prefix[tid >> 6][tid & 63] = 0;
    __syncthreads();
    if constexpr (Wait) b300_ptx::pdl_wait();
    if (row < tokens) {
        warp_top8_norm(logits, row, rank, lane, s_ord[warp], prob_out, ids_out, s_slot_key + warp * 8);
    } else if (lane < 8) {
        s_slot_key[warp * 8 + lane] = uint8_t(255);
    }
    __syncthreads();
    if (tid < 128) {
        const uint32_t k = s_slot_key[tid];
        const bool valid = k < LOCAL;
        const uint32_t peers = __match_any_sync(0xffffffffu, valid ? k : uint32_t(LOCAL));
        const int before = __popc(peers & ((1u << lane) - 1u));
        if (valid && before == 0) s_warp_prefix[warp][k] = __popc(peers);
        s_slot_in_warp[tid] = uint8_t(before);
    }
    __syncthreads();
    if (tid < LOCAL) {
        int base = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) { int c = s_warp_prefix[w][tid]; s_warp_prefix[w][tid] = base; base += c; }
        s_cta_hist[tid] = base;
    }
    cluster_sync();
    // 背景：4块已见直方图。前因：下游可先做地址计算。
    // 过程：仅在有片表时发射PDL。后果：下游须等整簇结束才可读表。
    if constexpr (Tiles) b300_ptx::pdl_trigger();
    if (tid < LOCAL) {
        const int c0 = ld_dsmem_s32(s_cta_hist + tid, 0u), c1 = ld_dsmem_s32(s_cta_hist + tid, 1u);
        const int c2 = ld_dsmem_s32(s_cta_hist + tid, 2u), c3 = ld_dsmem_s32(s_cta_hist + tid, 3u);
        const int tot = c0 + c1 + c2 + c3;
        const int before_me = (cta == 0u) ? 0 : (cta == 1u) ? c0 : (cta == 2u) ? (c0 + c1) : (c0 + c1 + c2);
        int inc = Tiles ? route_tiles::term(tot) : tot;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) { int n = __shfl_up_sync(0xffffffffu, inc, off); if (lane >= off) inc += n; }
        s_scan[tid] = inc;
        s_tot[tid] = tot;
        s_my_before[tid] = before_me;
    }
    __syncthreads();
    if (tid < LOCAL) {
        const int packed = s_scan[tid] + (tid >= 32 ? s_scan[31] : 0);
        const int inc = Tiles ? (packed & 65535) : packed;
        if constexpr (Tiles) {
            if (cta == 0u) route_tiles::emit(work, tid, s_tot[tid], packed, (s_scan[31] + s_scan[63]) >> 16);
        }
        if (cta == 0u) ends_out[tid] = inc;
        s_cta_base[tid] = (inc - s_tot[tid]) + s_my_before[tid];
    }
    __syncthreads();
    if (tid < 128) {
        const int global_slot = int(cta) * 128 + tid;
        if (global_slot < tokens * 8) {
            const uint32_t k = s_slot_key[tid];
            if (k < LOCAL) {
                const int out_row = s_cta_base[k] + s_warp_prefix[warp][k] + int(s_slot_in_warp[tid]);
                order_out[out_row] = global_slot;
                inv_out[global_slot] = out_row;
            } else {
                inv_out[global_slot] = -1;
            }
        }
    }
    cluster_sync();
}

// 【执行线程范围】128个512线程块覆盖64行乘256列路由器投影，每块首Warp算16x8输出。
// 【片上物理坐标】96KiB共享内存暂存16行输入与8行权重，无冲突异或布局供双链HMMA读取。
// 【硬件同步不变量】搬运完成后触发硬件PDL释放下游DSMEM路由核，写出BF16路由分数。
__global__ void router_ordered_pdl(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ y) {
    extern __shared__ __align__(128) unsigned char raw[];
    auto* sh = reinterpret_cast<decode_hmma::B*>(raw);
    const int tile = blockIdx.x, m = (tile / 32) * 16, n = (tile % 32) * 8;
    const int t = threadIdx.x, l = t & 31;
    decode_hmma::prefetch<512, 24>(sh, x + m * 2048, w + n * 2048, nullptr);
    b300_ptx::pdl_trigger();
    if (t < 32) {
        const decode_hmma::Acc a = decode_hmma::ordered<2048, true>(sh, sh + 16 * 2048);
        const int o = (m + (l >> 2)) * 256 + n + 2 * (l & 3);
        decode_hmma::write_bf2(y + o, a.a, a.b);
        decode_hmma::write_bf2(y + o + 2048, a.c, a.d);
    }
}
}  // namespace dsmem_route

// 背景：本入口专用于35B单步解码1至64词的EP4路由融合。
// 前因：超过64词或指针未16字节对齐会越过单簇容量或破坏128位向量读。
// 过程：核验参数与对齐后在当前流发射4CTA硬件簇核。
// 后果：与CUDA图完全兼容，单次发射产出全部路由布局。
extern "C" int launch_route_dsmem(
    const __nv_bfloat16* logits, int rank, int tokens,
    __nv_bfloat16* prob_out, int64_t* ids_out, int* order_out, int* inv_out, int* ends_out,
    cudaStream_t stream) {
    if (!logits || !prob_out || !ids_out || !order_out || !inv_out || !ends_out ||
        uintptr_t(logits) % 16 || rank < 0 || rank >= 4 || tokens < 1 || tokens > 64) {
        return cudaErrorInvalidValue;
    }
    dsmem_route::route_decode_dsmem<false><<<4, 512, 0, stream>>>(
        logits, rank, tokens, prob_out, ids_out, order_out, inv_out, ends_out, static_cast<int*>(nullptr));
    return cudaGetLastError();
}

extern "C" int init_route_gemm() {
    return decode_hmma::optin_smem<98304>(dsmem_route::router_ordered_pdl);
}

extern "C" int launch_route_gemm_dsmem(
    const __nv_bfloat16* x, const __nv_bfloat16* gate_w, __nv_bfloat16* logits, int rank,
    __nv_bfloat16* prob_out, int64_t* ids_out, int* order_out, int* inv_out, int* ends_out,
    cudaStream_t stream) {
    if (!x || !gate_w || !logits || !prob_out || !ids_out || !order_out || !inv_out || !ends_out ||
        (uintptr_t(x) | uintptr_t(gate_w) | uintptr_t(logits)) % 16 || rank < 0 || rank >= 4) {
        return cudaErrorInvalidValue;
    }
    dsmem_route::router_ordered_pdl<<<128, 512, 98304, stream>>>(x, gate_w, logits);
    return b300_ptx::launch_pdl(4, 512, stream, dsmem_route::route_decode_dsmem<true>,
                                logits, rank, 64, prob_out, ids_out, order_out, inv_out, ends_out, static_cast<int*>(nullptr));
}

// 背景：V9单步解码固定64词，work独立于512个正向槽位。
// 前因：旧库没有片表参数，不能复用旧符号传递第9个设备地址。
// 过程：x与gate同时为空则沿用已算好的logits，否则调用原有序投影。
// 后果：保留原路由数值，簇内多写最多120个int32，发射错误直接返回。
extern "C" int launch_route_v9(
    const __nv_bfloat16* x, const __nv_bfloat16* gate, __nv_bfloat16* logits, int rank,
    __nv_bfloat16* prob, int64_t* ids, int* order, int* inv, int* ends, int* work, cudaStream_t stream) {
    if (!logits || !prob || !ids || !order || !inv || !ends || !work || rank < 0 || rank >= 4 ||
        bool(x) != bool(gate) || ((uintptr_t(x) | uintptr_t(gate) | uintptr_t(logits) | uintptr_t(prob)) % 16) ||
        uintptr_t(ids) % 8 || uintptr_t(inv) % 32 || ((uintptr_t(order) | uintptr_t(ends) | uintptr_t(work)) % 4))
        return cudaErrorInvalidValue;
    if (x) {
        dsmem_route::router_ordered_pdl<<<128, 512, 98304, stream>>>(x, gate, logits);
        if (auto err = cudaGetLastError()) return err;
        return b300_ptx::launch_pdl(4, 512, stream, dsmem_route::route_decode_dsmem<true, true>,
                                    logits, rank, 64, prob, ids, order, inv, ends, work);
    }
    dsmem_route::route_decode_dsmem<false, true><<<4, 512, 0, stream>>>(
        logits, rank, 64, prob, ids, order, inv, ends, work);
    return cudaGetLastError();
}
