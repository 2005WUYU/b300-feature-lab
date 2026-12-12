#include "03_movement/movement_bench.cuh"

#if !CALIB_BACKEND_METAX_MACA && __has_include(<cuda.h>)
#include <cuda.h>
#define CALIB_HAS_CUDA_DRIVER_HEADER 1
#else
#define CALIB_HAS_CUDA_DRIVER_HEADER 0
struct alignas(64) CUtensorMap {
    uint64_t opaque[16];
};
enum CUtensorMapDataType { CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0, CU_TENSOR_MAP_DATA_TYPE_FLOAT16 = 6 };
enum CUtensorMapInterleave { CU_TENSOR_MAP_INTERLEAVE_NONE = 0 };
enum CUtensorMapSwizzle {
    CU_TENSOR_MAP_SWIZZLE_NONE = 0,
    CU_TENSOR_MAP_SWIZZLE_32B = 1,
    CU_TENSOR_MAP_SWIZZLE_64B = 2,
    CU_TENSOR_MAP_SWIZZLE_128B = 3
};
enum CUtensorMapL2promotion { CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2 };
enum CUtensorMapFloatOOBfill { CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0 };
using CUresult = int;
using cuuint64_t = unsigned long long;
using cuuint32_t = unsigned int;
#endif

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstdio>
#include <type_traits>
#include <vector>

namespace gpucalib {
namespace movement {

namespace {

class CudaTensorMapEncoder {
public:
    using EncodeTiledFn = CUresult (*)(
        CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
        const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
        CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

    using EncodeIm2colFn = CUresult (*)(
        CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
        const cuuint64_t*, const cuuint64_t*, const int*, const int*,
        cuuint32_t, cuuint32_t, const cuuint32_t*,
        CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

#if CALIB_HAS_CUDA_DRIVER_HEADER && defined(CUDA_VERSION) && CUDA_VERSION >= 12000
    static_assert(std::is_same_v<EncodeTiledFn, decltype(&cuTensorMapEncodeTiled)>,
                  "EncodeTiledFn signature mismatch with <cuda.h>");
    static_assert(std::is_same_v<EncodeIm2colFn, decltype(&cuTensorMapEncodeIm2col)>,
                  "EncodeIm2colFn signature mismatch with <cuda.h>");
#endif

    CudaTensorMapEncoder() {
#if defined(__linux__) && !CALIB_BACKEND_METAX_MACA
        handle_ = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!handle_) handle_ = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (handle_) {
            encode_tiled_ = reinterpret_cast<EncodeTiledFn>(dlsym(handle_, "cuTensorMapEncodeTiled"));
            encode_im2col_ = reinterpret_cast<EncodeIm2colFn>(dlsym(handle_, "cuTensorMapEncodeIm2col"));
        }
#endif
    }
    ~CudaTensorMapEncoder() {
#if defined(__linux__) && !CALIB_BACKEND_METAX_MACA
        if (handle_) dlclose(handle_);
#endif
    }

    bool available() const { return encode_tiled_ != nullptr; }
    bool im2col_available() const { return encode_im2col_ != nullptr; }

    EncodeTiledFn tiled() const { return encode_tiled_; }
    EncodeIm2colFn im2col() const { return encode_im2col_; }

private:
#if defined(__linux__) && !CALIB_BACKEND_METAX_MACA
    void* handle_ = nullptr;
#endif
    EncodeTiledFn encode_tiled_ = nullptr;
    EncodeIm2colFn encode_im2col_ = nullptr;
};

// ============================================================================
// 1. Hopper TMA 1D Raw Bulk G2S Latency & Multi-Stage Software-Pipelined Bandwidth
//    (Fixes Defect 1: True MLP = NumStages prefetch overlap + 128B..64KB tiles)
// ============================================================================

__global__ void probe_tma_bulk_1d_latency_kernel(
    const uint8_t* __restrict__ g_src, uint32_t tile_bytes, int iters,
    uint64_t* out_cycles, uint32_t* sink) {
    extern __shared__ __align__(128) uint8_t dyn_smem[];
    const uint32_t stage_stride = (tile_bytes + 127u) & ~127u;
    uint8_t* smem_tile = dyn_smem;
    uint64_t* mbar = reinterpret_cast<uint64_t*>(dyn_smem + stage_stride);

    const uint32_t s_tile = hal::cvta_smem_u32(smem_tile);
    const uint32_t s_mbar = hal::cvta_smem_u32(mbar);

    if (threadIdx.x == 0u) {
        hal::mbarrier_init(s_mbar, 1u);
    }
    hal::cta_barrier();

    uint32_t acc = 0u;
    const uint64_t c0 = hal::read_clock64();

    if (threadIdx.x == 0u) {
        uint32_t phase = 0u;
        const size_t step_span = std::max<size_t>(65536ull, static_cast<size_t>(tile_bytes));
        constexpr int kTileSlotCount = 32;
        for (int i = 0; i < iters; ++i) {
            const uint8_t* src_ptr = g_src + static_cast<size_t>(i % kTileSlotCount) * step_span;
            hal::mbarrier_arrive_expect_tx(s_mbar, tile_bytes);
            hal::tma_g2s_bulk_1d(s_tile, src_ptr, tile_bytes, s_mbar);
            hal::mbarrier_wait_parity(s_mbar, phase);
            phase ^= 1u;
            acc ^= *reinterpret_cast<const uint32_t*>(&smem_tile[(static_cast<uint32_t>(i) * 16u) & 63u]);
        }
    }

    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(acc, sink);
    }
}

// Parameterized Multi-Stage TMA 1D G2S Streaming Bandwidth Kernel:
// - NumStages == 1: Immediate-wait control (`MLP = 1`)
// - NumStages == 2: True double-buffered software pipeline (`MLP = 2` concurrent tiles in flight)
// - NumStages == 3: True triple-buffered software pipeline (`MLP = 3` concurrent tiles in flight)
template <int NumStages>
__global__ void probe_tma_bulk_1d_bw_kernel(
    const uint8_t* __restrict__ g_src, size_t total_bytes, uint32_t tile_bytes, uint32_t* sink) {
    static_assert(NumStages >= 1 && NumStages <= 4, "NumStages must be in [1, 4]");
    extern __shared__ __align__(128) uint8_t dyn_smem[];

    const uint32_t stage_stride = (tile_bytes + 127u) & ~127u;
    uint64_t* mbar = reinterpret_cast<uint64_t*>(dyn_smem + static_cast<size_t>(NumStages) * stage_stride);

    uint32_t s_buf[NumStages];
    uint32_t s_mbar[NumStages];
    uint32_t phase[NumStages];
    #pragma unroll
    for (int s = 0; s < NumStages; ++s) {
        s_buf[s] = hal::cvta_smem_u32(dyn_smem + static_cast<size_t>(s) * stage_stride);
        s_mbar[s] = hal::cvta_smem_u32(&mbar[s]);
        phase[s] = 0u;
    }

    if (threadIdx.x == 0u) {
        #pragma unroll
        for (int s = 0; s < NumStages; ++s) {
            hal::mbarrier_init(s_mbar[s], 1u);
        }
    }
    hal::cta_barrier();

    const size_t total_tiles = total_bytes / tile_bytes;
    const size_t cta_tiles =
        (total_tiles > blockIdx.x) ? ((total_tiles - 1ull - blockIdx.x) / gridDim.x + 1ull) : 0ull;
    if (cta_tiles == 0ull) return;

    const size_t preload =
        (NumStages > 1) ? std::min<size_t>(static_cast<size_t>(NumStages - 1), cta_tiles) : 0ull;

    // Prologue: prime `NumStages - 1` TMA transfers into flight BEFORE any mbarrier wait
    if (threadIdx.x == 0u) {
        for (size_t p = 0; p < preload; ++p) {
            const size_t g_tile = static_cast<size_t>(blockIdx.x) + p * gridDim.x;
            const uint32_t slot = static_cast<uint32_t>(p % NumStages);
            hal::mbarrier_arrive_expect_tx(s_mbar[slot], tile_bytes);
            hal::tma_g2s_bulk_1d(s_buf[slot], g_src + g_tile * tile_bytes, tile_bytes, s_mbar[slot]);
        }
    }

    uint32_t acc = 0u;

    // Pipelined main loop: issue stage `k + preload` first so `NumStages` tiles stay in flight,
    // then wait on the oldest stage `k % NumStages`.
    for (size_t k = 0; k < cta_tiles; ++k) {
        const size_t issue_k = k + preload;
        if (issue_k < cta_tiles && threadIdx.x == 0u) {
            const size_t g_tile = static_cast<size_t>(blockIdx.x) + issue_k * gridDim.x;
            const uint32_t w_slot = static_cast<uint32_t>(issue_k % NumStages);
            hal::mbarrier_arrive_expect_tx(s_mbar[w_slot], tile_bytes);
            hal::tma_g2s_bulk_1d(s_buf[w_slot], g_src + g_tile * tile_bytes, tile_bytes, s_mbar[w_slot]);
        }

        const uint32_t r_slot = static_cast<uint32_t>(k % NumStages);
        hal::mbarrier_wait_parity(s_mbar[r_slot], phase[r_slot]);
        phase[r_slot] ^= 1u;

        if (threadIdx.x == 0u) {
            acc ^= *reinterpret_cast<const uint32_t*>(
                dyn_smem + static_cast<size_t>(r_slot) * stage_stride);
        }
        hal::cta_barrier();
    }

    if (threadIdx.x == 0u) {
        hal::prevent_dce_u32(acc, sink);
    }
}

// ============================================================================
// 2. TMA Shared -> Global Bulk Writeback & Hardware Async Reduction (`cp.reduce.async.bulk`)
// ============================================================================

template <bool UseReduceAddF32, bool ContendedSingleTarget>
__global__ void probe_tma_s2g_write_and_reduce_kernel(
    float* __restrict__ g_dst, size_t total_tiles, uint32_t tile_bytes) {
    alignas(128) __shared__ float smem_src[2][4096];  // 2 x 16 KB double buffer
    for (uint32_t i = threadIdx.x; i < 4096u; i += blockDim.x) {
        smem_src[0][i] = 1.0f;
        smem_src[1][i] = 1.0f;
    }
    hal::cta_barrier();
    hal::fence_proxy_async_shared();

    const uint32_t s_src[2] = {
        hal::cvta_smem_u32(smem_src[0]),
        hal::cvta_smem_u32(smem_src[1])
    };
    const size_t tile_floats = tile_bytes / sizeof(float);

    if (threadIdx.x == 0u) {
        size_t step = 0;
        for (size_t t = blockIdx.x; t < total_tiles; t += gridDim.x, ++step) {
            float* dst_ptr = ContendedSingleTarget ? g_dst : (g_dst + t * tile_floats);
            const uint32_t stage = static_cast<uint32_t>(step & 1u);
            if constexpr (!UseReduceAddF32) {
                hal::tma_s2g_bulk_1d(dst_ptr, s_src[stage], tile_bytes);
            } else {
                hal::tma_s2g_reduce_add_f32(dst_ptr, s_src[stage], tile_bytes);
            }
            hal::tma_bulk_commit_group();
            hal::tma_bulk_wait_group_read<1>();
        }
        hal::tma_bulk_wait_group<0>();
    }
}

// ============================================================================
// 3. Double-Buffered TMA 2D TensorMap Swizzle & Out-of-Bounds Zero-Fill Kernel
// ============================================================================

__global__ void probe_tma_2d_tensormap_kernel(
    const __grid_constant__ CUtensorMap tensor_map,
    int width_elems, int height_rows, int box_w, int box_h,
    int coord_shift_oob, uint32_t tile_bytes, uint32_t* sink) {
    alignas(128) __shared__ uint8_t smem_tile[2][16384];
    alignas(8) __shared__ uint64_t mbar[2];

    const uint32_t s_tile[2] = {
        hal::cvta_smem_u32(smem_tile[0]),
        hal::cvta_smem_u32(smem_tile[1])
    };
    const uint32_t s_mbar[2] = {
        hal::cvta_smem_u32(&mbar[0]),
        hal::cvta_smem_u32(&mbar[1])
    };

    if (threadIdx.x == 0u) {
        hal::mbarrier_init(s_mbar[0], 1u);
        hal::mbarrier_init(s_mbar[1], 1u);
    }
    hal::cta_barrier();

    const int tiles_x = width_elems / box_w;
    const int tiles_y = height_rows / box_h;
    const int total_tiles = tiles_x * tiles_y;
    const int cta_tiles =
        (total_tiles > static_cast<int>(blockIdx.x))
            ? ((total_tiles - 1 - static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x) + 1)
            : 0;
    if (cta_tiles <= 0) return;

    const uint64_t map_addr = reinterpret_cast<uint64_t>(&tensor_map);
    uint32_t phase[2] = {0u, 0u};
    uint32_t acc = 0u;

    auto issue_tile = [&](int local_k) {
        const int t = static_cast<int>(blockIdx.x) + local_k * static_cast<int>(gridDim.x);
        const int tx = (t % tiles_x) * box_w + coord_shift_oob;
        const int ty = (t / tiles_x) * box_h + coord_shift_oob;
        const uint32_t slot = static_cast<uint32_t>(local_k & 1);
        hal::mbarrier_arrive_expect_tx(s_mbar[slot], tile_bytes);
        hal::tma_g2s_tensor_2d(s_tile[slot], map_addr, tx, ty, s_mbar[slot]);
    };

    if (threadIdx.x == 0u) {
        issue_tile(0);
    }

    for (int k = 0; k < cta_tiles; ++k) {
        if (k + 1 < cta_tiles && threadIdx.x == 0u) {
            issue_tile(k + 1);
        }
        const uint32_t r_slot = static_cast<uint32_t>(k & 1);
        hal::mbarrier_wait_parity(s_mbar[r_slot], phase[r_slot]);
        phase[r_slot] ^= 1u;
        if (threadIdx.x == 0u) {
            acc ^= *reinterpret_cast<const uint32_t*>(&smem_tile[r_slot][0]);
        }
        hal::cta_barrier();
    }

    if (threadIdx.x == 0u) hal::prevent_dce_u32(acc, sink);
}

// ============================================================================
// 4. Double-Buffered TMA 4D Hardware `im2col` TensorMap Kernel
// ============================================================================

__global__ void probe_tma_4d_im2col_kernel(
    const __grid_constant__ CUtensorMap im2col_map,
    int N, int H, int W, int C, int Kh, int Kw, uint32_t tile_bytes, uint32_t* sink) {
    alignas(128) __shared__ uint8_t smem_tile[2][8192];
    alignas(8) __shared__ uint64_t mbar[2];

    const uint32_t s_tile[2] = {
        hal::cvta_smem_u32(smem_tile[0]),
        hal::cvta_smem_u32(smem_tile[1])
    };
    const uint32_t s_mbar[2] = {
        hal::cvta_smem_u32(&mbar[0]),
        hal::cvta_smem_u32(&mbar[1])
    };
    if (threadIdx.x == 0u) {
        hal::mbarrier_init(s_mbar[0], 1u);
        hal::mbarrier_init(s_mbar[1], 1u);
    }
    hal::cta_barrier();

    const uint64_t map_addr = reinterpret_cast<uint64_t>(&im2col_map);
    const int spatial_patches = (N * H * W) / 64;
    const int c_blocks = C / 64;
    const int k_area = Kh * Kw;
    const int total_ops = spatial_patches * c_blocks * k_area;
    const int cta_ops =
        (total_ops > static_cast<int>(blockIdx.x))
            ? ((total_ops - 1 - static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x) + 1)
            : 0;
    if (cta_ops <= 0) return;

    uint32_t phase[2] = {0u, 0u};
    uint32_t acc = 0u;

    auto issue_im2col = [&](int local_k) {
        const int linear = static_cast<int>(blockIdx.x) + local_k * static_cast<int>(gridDim.x);
        const int k_idx = linear % k_area;
        const int work = linear / k_area;
        const int kw = k_idx % Kw;
        const int kh = k_idx / Kw;
        const int cb = (work % c_blocks) * 64;
        const int sp = (work / c_blocks) * 64;
        const int w_coord = sp % W;
        const int tmp = sp / W;
        const int h_coord = tmp % H;
        const int n_coord = tmp / H;

        const uint32_t slot = static_cast<uint32_t>(local_k & 1);
        hal::mbarrier_arrive_expect_tx(s_mbar[slot], tile_bytes);
        hal::tma_g2s_im2col_4d(
            s_tile[slot], map_addr, cb, w_coord, h_coord, n_coord,
            static_cast<uint16_t>(kw), static_cast<uint16_t>(kh), s_mbar[slot]);
    };

    if (threadIdx.x == 0u) {
        issue_im2col(0);
    }

    for (int k = 0; k < cta_ops; ++k) {
        if (k + 1 < cta_ops && threadIdx.x == 0u) {
            issue_im2col(k + 1);
        }
        const uint32_t r_slot = static_cast<uint32_t>(k & 1);
        hal::mbarrier_wait_parity(s_mbar[r_slot], phase[r_slot]);
        phase[r_slot] ^= 1u;
        if (threadIdx.x == 0u) {
            acc ^= *reinterpret_cast<const uint32_t*>(&smem_tile[r_slot][0]);
        }
        hal::cta_barrier();
    }

    if (threadIdx.x == 0u) hal::prevent_dce_u32(acc, sink);
}

// ============================================================================
// 5. TMA Cluster Multicast Kernel (`cp.async.bulk...multicast::cluster`)
// ============================================================================

[[maybe_unused]] __global__ void probe_tma_cluster_multicast_kernel(
    const uint8_t* __restrict__ g_src, size_t total_tiles, uint32_t full_tile_bytes, uint32_t* sink) {
    extern __shared__ __align__(128) uint8_t smem_tile[][32768];
    alignas(8) __shared__ uint64_t mbar[2];

    const uint32_t cta_rank = hal::cluster_ctaid_x();
    const uint32_t cluster_dim = hal::cluster_nctaid_x();

    const uint32_t s_tile_base[2] = {
        hal::cvta_smem_u32(smem_tile[0]),
        hal::cvta_smem_u32(smem_tile[1])
    };
    const uint32_t s_mbar[2] = {
        hal::cvta_smem_u32(&mbar[0]),
        hal::cvta_smem_u32(&mbar[1])
    };
    if (threadIdx.x == 0u) {
        hal::mbarrier_init(s_mbar[0], 1u);
        hal::mbarrier_init(s_mbar[1], 1u);
    }
    hal::cluster_barrier();

    const uint32_t slice_bytes = full_tile_bytes;
    const uint16_t cta_mask = static_cast<uint16_t>((1u << cluster_dim) - 1u);
    const uint32_t num_clusters = gridDim.x / cluster_dim;
    const uint32_t cluster_id = blockIdx.x / cluster_dim;

    const size_t cluster_tiles =
        (total_tiles > cluster_id) ? ((total_tiles - 1ull - cluster_id) / num_clusters + 1ull) : 0ull;
    if (cluster_tiles == 0ull) return;

    uint32_t phase[2] = {0u, 0u};
    uint32_t acc = 0u;

    auto issue_mcast = [&](size_t local_k) {
        const size_t t = static_cast<size_t>(cluster_id) + local_k * num_clusters;
        const uint32_t slot = static_cast<uint32_t>(local_k & 1ull);
        if (threadIdx.x == 0u) {
            hal::mbarrier_arrive_expect_tx(s_mbar[slot], full_tile_bytes);
        }
        hal::cluster_barrier();
        // One rotating issuer sends the entire 32 KiB tile to all ranks.
        // The barrier also guards slot reuse after the prior consumer.
        if (threadIdx.x == 0u && cta_rank == local_k % cluster_dim) {
            const uint32_t dst_slice = s_tile_base[slot];
            const uint8_t* src_slice = g_src + t * full_tile_bytes;
            if (cluster_dim == 1u) {
                hal::tma_g2s_bulk_1d(dst_slice, src_slice, slice_bytes, s_mbar[slot]);
            } else {
                hal::tma_g2s_multicast_1d(dst_slice, src_slice, slice_bytes, s_mbar[slot], cta_mask);
            }
        }
    };

    issue_mcast(0);

    for (size_t k = 0; k < cluster_tiles; ++k) {
        if (k + 1ull < cluster_tiles) {
            issue_mcast(k + 1ull);
        }
        const uint32_t r_slot = static_cast<uint32_t>(k & 1ull);
        hal::mbarrier_wait_parity(s_mbar[r_slot], phase[r_slot]);
        phase[r_slot] ^= 1u;

        if (threadIdx.x == 0u) {
            acc ^= *reinterpret_cast<const uint32_t*>(&smem_tile[r_slot][0]);
        }
    }
    hal::cluster_barrier();

    if (threadIdx.x == 0u) hal::prevent_dce_u32(acc, sink);
}

// ============================================================================
// 6. Dynamic Global TensorMap Modification Proxy Fence Overhead Probe
// ============================================================================

__global__ void probe_tma_tensormap_fence_latency_kernel(
    CUtensorMap* __restrict__ d_map_slot, int iters, uint64_t* out_cycles) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const uint64_t c0 = hal::read_clock64();
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            CALIB_REP_16({
                hal::fence_proxy_tensormap_release_gpu();
                hal::fence_proxy_tensormap_acquire_gpu(d_map_slot);
            })
        }
        const uint64_t c1 = hal::read_clock64();
        out_cycles[0] = c1 - c0;
    }
}

}  // namespace

JsonValue run_tma_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher) {
    JsonValue out = JsonValue::object();
    if (!ctx.supports_tma()) {
        out["supported"] = false;
        out["reason"] = "Target device does not support TMA (requires Hopper sm_90a or Blackwell sm_100a/sm_103a)";
        return out;
    }

    if (cfg.verbose) {
        std::printf("\n=== [Movement 2/3] Hopper/Blackwell TMA Engine (Pipelined MLP>=2 Bulk, Swizzle, Reduce, im2col & Multicast) ===\n");
    }
    out["supported"] = true;

    const size_t arena_bytes = std::max<size_t>(
        cfg.quick_mode ? (128ull << 20) : (256ull << 20),
        static_cast<size_t>(4) * ctx.reported_l2_bytes());
    DeviceBuffer<uint8_t> d_buf(arena_bytes);
    DeviceBuffer<uint64_t> d_clk(4);
    DeviceBuffer<uint32_t> d_sink(4);
    d_buf.zero();
    d_clk.zero();
    d_sink.zero();

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const size_t max_optin_smem = ctx.max_smem_per_block_optin();

    // ------------------------------------------------------------------------
    // 1. TMA 1D Bulk Tile-Size Sweep (128B -> 64KB, MLP=1 vs MLP=2 vs MLP=3)
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [TMA] Sweeping 1D Bulk TMA tile granularity (128B -> 64KB, MLP=1 vs MLP=2/3) ...\n");
    }
    JsonValue bulk_sweep = JsonValue::array();
    JsonValue spec_1d_lut = JsonValue::object();

    for (uint32_t tb : {128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 65536u}) {
        const uint32_t aligned_tb = (tb + 127u) & ~127u;
        const size_t lat_smem = static_cast<size_t>(aligned_tb) + 128ull;
        if (lat_smem > max_optin_smem) continue;

#if !CALIB_BACKEND_METAX_MACA
        if (lat_smem > 48ull * 1024ull) {
            CUDA_CHECK(cudaFuncSetAttribute(
                probe_tma_bulk_1d_latency_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(lat_smem)));
        }
#endif
        probe_tma_bulk_1d_latency_kernel<<<1, hal::kWaveSize, lat_smem>>>(
            d_buf.data(), tb, 8, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaDeviceSynchronize());

        constexpr int kLo = 8, kHi = 40;
        auto lat_st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_tma_bulk_1d_latency_kernel<<<1, hal::kWaveSize, lat_smem>>>(
                d_buf.data(), tb, kLo, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_tma_bulk_1d_latency_kernel<<<1, hal::kWaveSize, lat_smem>>>(
                d_buf.data(), tb, kHi, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) / (kHi - kLo) : 0.0;
        });

        const size_t test_bytes =
            (tb < 512u) ? std::min<size_t>(arena_bytes, 16ull << 20)
                        : ((tb < 2048u) ? std::min<size_t>(arena_bytes, 64ull << 20) : arena_bytes);

        auto measure_staged_bw = [&](auto stages_tag) -> double {
            constexpr int S = decltype(stages_tag)::value;
            const size_t dyn_bytes = static_cast<size_t>(S) * aligned_tb + 128ull;
            if (dyn_bytes > max_optin_smem) return 0.0;
#if !CALIB_BACKEND_METAX_MACA
            if (dyn_bytes > 48ull * 1024ull) {
                CUDA_CHECK(cudaFuncSetAttribute(
                    probe_tma_bulk_1d_bw_kernel<S>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(dyn_bytes)));
            }
#endif
            const size_t ctas_per_sm = std::clamp<size_t>(
                ctx.max_smem_per_sm() / std::max<size_t>(1, dyn_bytes), 1ull, 3ull);
            const int launch_blocks = ctx.sm_count() * static_cast<int>(ctas_per_sm);

            auto st = run_calibrated_metric(cfg, [&]() -> double {
                l2_flusher.flush();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0));
                probe_tma_bulk_1d_bw_kernel<S><<<launch_blocks, 128, dyn_bytes>>>(
                    d_buf.data(), test_bytes, tb, d_sink.data());
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (ms > 0.0f) ? (static_cast<double>(test_bytes) / (ms * 1e-3)) * 1e-9 : 0.0;
            });
            return st.median;
        };

        const double bw_mlp1 = measure_staged_bw(std::integral_constant<int, 1>{});
        const double bw_mlp2 = measure_staged_bw(std::integral_constant<int, 2>{});
        const double bw_mlp3 = measure_staged_bw(std::integral_constant<int, 3>{});
        const double best_pipelined_bw = std::max(bw_mlp2, bw_mlp3);

        JsonValue row = JsonValue::object();
        row["tile_bytes"] = tb;
        row["single_tile_l2_hit_cycles"] = lat_st.median;
        row["mlp1_immediate_wait_gbps"] = bw_mlp1;
        row["double_buffered_mlp2_gbps"] = bw_mlp2;
        row["triple_buffered_mlp3_gbps"] = bw_mlp3;
        row["full_chip_hbm_g2s_gbps"] = best_pipelined_bw;
        row["prefetch_speedup_over_mlp1"] = (bw_mlp1 > 1e-6) ? (best_pipelined_bw / bw_mlp1) : 1.0;

        spec_1d_lut[std::to_string(tb) + "B"] = best_pipelined_bw;
        bulk_sweep.push_back(std::move(row));
    }
    out["g2s_1d_tile_lut"] = std::move(spec_1d_lut);
    out["tma_1d_tile_size_sweep"] = std::move(bulk_sweep);

    // ------------------------------------------------------------------------
    // 2. TMA S2G Bulk Writeback vs Async Hardware Reduction (`cp.reduce.async.bulk`)
    // ------------------------------------------------------------------------
    const int blocks = ctx.sm_count() * 2;
    if (cfg.verbose) {
        std::printf("  [TMA] Comparing Double-Buffered S2G Bulk Write vs cp.reduce.async.bulk.add.f32 ...\n");
    }
    {
        constexpr uint32_t kTileB = 16384;
        const size_t n_tiles = arena_bytes / kTileB;
        auto run_s2g = [&](auto red_tag, auto contend_tag, size_t tiles_override) -> double {
            constexpr bool Red = decltype(red_tag)::value;
            constexpr bool Cont = decltype(contend_tag)::value;
            const double moved = static_cast<double>(tiles_override) * kTileB;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                l2_flusher.flush();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0));
                probe_tma_s2g_write_and_reduce_kernel<Red, Cont><<<blocks, 128>>>(
                    reinterpret_cast<float*>(d_buf.data()), tiles_override, kTileB);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (ms > 0.0f) ? (moved / (ms * 1e-3)) * 1e-9 : 0.0;
            });
            return st.median;
        };

        JsonValue s2g = JsonValue::object();
        const double s2g_red_uncont = run_s2g(std::true_type{}, std::false_type{}, n_tiles);
        s2g["s2g_bulk_overwrite_16kb_gbps"] =
            run_s2g(std::false_type{}, std::false_type{}, n_tiles);
        s2g["s2g_async_reduce_add_f32_uncontended_gbps"] = s2g_red_uncont;
        s2g["s2g_async_reduce_add_f32_contended_splitk_gbps"] =
            run_s2g(std::true_type{}, std::true_type{}, std::min<size_t>(n_tiles, 4096));
        out["s2g_reduce_add_f32_gbps"] = s2g_red_uncont;
        out["tma_s2g_and_async_reduction"] = std::move(s2g);
    }

    // ------------------------------------------------------------------------
    // 3 & 4. Double-Buffered TMA 2D TensorMap Swizzle/OOB & 4D Hardware `im2col`
    // ------------------------------------------------------------------------
    CudaTensorMapEncoder tma_enc;
    if (tma_enc.available()) {
        if (cfg.verbose) {
            std::printf("  [TMA] Probing Double-Buffered 2D TensorMap Swizzle modes & OOB zero-fill ...\n");
        }
        const int W_elems = 8192;
        const int H_rows = static_cast<int>(arena_bytes / W_elems);

        auto measure_2d_swizzle = [&](CUtensorMapSwizzle swz, int box_w, int box_h, int oob_shift) -> double {
            CUtensorMap tmap{};
            cuuint64_t g_dim[2] = {static_cast<cuuint64_t>(W_elems), static_cast<cuuint64_t>(H_rows)};
            cuuint64_t g_stride[1] = {static_cast<cuuint64_t>(W_elems)};
            cuuint32_t b_dim[2] = {static_cast<cuuint32_t>(box_w), static_cast<cuuint32_t>(box_h)};
            cuuint32_t e_stride[2] = {1u, 1u};

            CUresult res = tma_enc.tiled()(
                &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, d_buf.data(),
                g_dim, g_stride, b_dim, e_stride,
                CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (res != 0) return 0.0;

            const uint32_t tile_b = static_cast<uint32_t>(box_w * box_h);
            const double total_b =
                static_cast<double>(W_elems / box_w) * (H_rows / box_h) * tile_b;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                l2_flusher.flush();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0));
                probe_tma_2d_tensormap_kernel<<<blocks, 128>>>(
                    tmap, W_elems, H_rows, box_w, box_h, oob_shift, tile_b, d_sink.data());
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (ms > 0.0f) ? (total_b / (ms * 1e-3)) * 1e-9 : 0.0;
            });
            return st.median;
        };

        JsonValue swz_obj = JsonValue::object();
        swz_obj["swizzle_none_128x64_gbps"] = measure_2d_swizzle(CU_TENSOR_MAP_SWIZZLE_NONE, 128, 64, 0);
        swz_obj["swizzle_32b_32x256_gbps"] = measure_2d_swizzle(CU_TENSOR_MAP_SWIZZLE_32B, 32, 256, 0);
        swz_obj["swizzle_64b_64x128_gbps"] = measure_2d_swizzle(CU_TENSOR_MAP_SWIZZLE_64B, 64, 128, 0);
        swz_obj["swizzle_128b_128x64_gbps"] = measure_2d_swizzle(CU_TENSOR_MAP_SWIZZLE_128B, 128, 64, 0);
        swz_obj["swizzle_128b_half_oob_zerofill_gbps"] =
            measure_2d_swizzle(CU_TENSOR_MAP_SWIZZLE_128B, 128, 64, 4096);
        out["tma_2d_tensormap_swizzle_and_oob"] = std::move(swz_obj);

        if (tma_enc.im2col_available()) {
            if (cfg.verbose) {
                std::printf("  [TMA] Probing Double-Buffered 4D Hardware TMA im2col mode ...\n");
            }
            const int N = 8, H = 128, W = 128, C = 64, K = 3;
            CUtensorMap imap{};
            cuuint64_t g_dim[4] = {
                static_cast<cuuint64_t>(C), static_cast<cuuint64_t>(W),
                static_cast<cuuint64_t>(H), static_cast<cuuint64_t>(N)
            };
            cuuint64_t g_stride[3] = {
                static_cast<cuuint64_t>(C * sizeof(uint16_t)),
                static_cast<cuuint64_t>(W * C * sizeof(uint16_t)),
                static_cast<cuuint64_t>(H * W * C * sizeof(uint16_t))
            };
            int lower_corner[2] = {-1, -1};
            // 3x3 filter: upper corner MUST be {+1,+1}. The previous {-1,-1}
            // declared a 1x1 filter window, so issuing kernel offsets kw/kh > 0
            // made the TMA unit raise Illegal Instruction (Xid 13) and poison
            // the whole CUDA context (observed on B300 sm_103a, sanitizer-verified).
            int upper_corner[2] = {1, 1};
            cuuint32_t channels_per_pixel = 64;
            cuuint32_t pixels_per_col = 64;
            cuuint32_t e_stride[4] = {1u, 1u, 1u, 1u};

            CUresult rc = tma_enc.im2col()(
                &imap, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, d_buf.data(),
                g_dim, g_stride, lower_corner, upper_corner,
                channels_per_pixel, pixels_per_col, e_stride,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (rc == 0) {
                const uint32_t tile_b = 64u * 64u * sizeof(uint16_t);
                const double logical_b =
                    static_cast<double>(N) * H * W * K * K * C * sizeof(uint16_t);
                auto st = run_calibrated_metric(cfg, [&]() -> double {
                    l2_flusher.flush();
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaEventRecord(ev0));
                    probe_tma_4d_im2col_kernel<<<blocks, 128>>>(
                        imap, N, H, W, C, K, K, tile_b, d_sink.data());
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    return (ms > 0.0f) ? (logical_b / (ms * 1e-3)) * 1e-9 : 0.0;
                });
                out["tma_4d_hardware_im2col_3x3_c64_logical_gbps"] = st.median;
            }
        }
    }

    // ------------------------------------------------------------------------
    // 5. Dynamic TensorMap Update Proxy Fence Latency (`fence.proxy.tensormap`)
    // ------------------------------------------------------------------------
    {
        DeviceBuffer<CUtensorMap> d_tmap_slot(2);
        d_tmap_slot.zero();
        constexpr int kLo = 16, kHi = 64;
        auto fence_st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_tma_tensormap_fence_latency_kernel<<<1, hal::kWaveSize>>>(d_tmap_slot.data(), kLo, d_clk.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_tma_tensormap_fence_latency_kernel<<<1, hal::kWaveSize>>>(d_tmap_slot.data(), kHi, d_clk.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) / ((kHi - kLo) * 16.0) : 0.0;
        });
        out["tensormap_proxy_fence_pair_cycles"] = fence_st.median;
    }

    // ------------------------------------------------------------------------
    // 6. Double-Buffered TMA Cluster Multicast Sweep (Cluster = 1, 2, 4, 8, 16)
    // ------------------------------------------------------------------------
#if !CALIB_BACKEND_METAX_MACA && defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
    if (cfg.verbose) {
        std::printf("  [TMA] Sweeping Double-Buffered TMA Cluster Multicast (Cluster = 1..16) ...\n");
    }
    JsonValue mcast_lut = JsonValue::array();
    JsonValue spec_mcast_lut = JsonValue::object();
    constexpr uint32_t kMcastTile = 32768;
    CUDA_CHECK(cudaFuncSetAttribute(probe_tma_cluster_multicast_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * kMcastTile));
    const size_t mcast_tiles = std::min<size_t>(arena_bytes / kMcastTile, 16384);

    if (ctx.supports_tcgen05()) {
#if defined(__CUDACC__)
        CUDA_CHECK(cudaFuncSetAttribute(
            probe_tma_cluster_multicast_kernel,
            cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
#else
        CUDA_CHECK(cudaFuncSetAttribute(
            probe_tma_cluster_multicast_kernel,
            static_cast<cudaFuncAttribute>(9), 1));
#endif
    }

    for (unsigned int c_sz : {1u, 2u, 4u, 8u, 16u}) {
        if (c_sz > 8u && !ctx.supports_tcgen05()) continue;
        const unsigned int grid_ctas = (static_cast<unsigned int>(ctx.sm_count()) / c_sz) * c_sz;
        if (grid_ctas == 0u) continue;

        cudaLaunchConfig_t lcfg{};
        lcfg.gridDim = dim3(grid_ctas, 1, 1);
        lcfg.dynamicSmemBytes = 2 * kMcastTile;
        lcfg.blockDim = dim3(128, 1, 1);
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {c_sz, 1u, 1u};
        lcfg.attrs = &attr;
        lcfg.numAttrs = 1;

        const double unique_gmem_bytes = static_cast<double>(mcast_tiles) * kMcastTile;
        const double aggregate_smem_delivered_bytes = unique_gmem_bytes * c_sz;

        if (c_sz > 8u) {
            cudaError_t probe_err = cudaLaunchKernelEx(
                &lcfg, probe_tma_cluster_multicast_kernel,
                d_buf.data(), mcast_tiles, kMcastTile, d_sink.data());
            if (probe_err != cudaSuccess) {
                if (cfg.verbose) {
                    std::printf("  [TMA] Skipping Cluster=%u multicast (%s)\n",
                                c_sz, cudaGetErrorString(probe_err));
                }
                cudaGetLastError();
                continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        auto st = run_calibrated_metric(cfg, [&]() -> double {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            CUDA_CHECK(cudaLaunchKernelEx(
                &lcfg, probe_tma_cluster_multicast_kernel,
                d_buf.data(), mcast_tiles, kMcastTile, d_sink.data()));
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms > 0.0f) ? (aggregate_smem_delivered_bytes / (ms * 1e-3)) * 1e-9 : 0.0;
        });

        JsonValue row = JsonValue::object();
        row["cluster_size"] = c_sz;
        row["bytes_per_multicast"] = kMcastTile;
        row["producer_policy"] = "one rotating CTA per tile, double buffered";
        row["aggregate_smem_delivery_gbps"] = st.median;
        row["source_hbm_read_equivalent_gbps"] = st.median / c_sz;
        spec_mcast_lut["cluster_" + std::to_string(c_sz)] = st.median;
        mcast_lut.push_back(std::move(row));
    }
    out["multicast_cluster_lut"] = std::move(spec_mcast_lut);
    out["tma_cluster_multicast_sweep"] = std::move(mcast_lut);
#endif

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return out;
}

}  // namespace movement
}  // namespace gpucalib
