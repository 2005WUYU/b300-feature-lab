#include "03_movement/movement_bench.cuh"
#include "core/background_stress.cuh"

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace gpucalib {
namespace movement {

namespace {

// ============================================================================
// 1. Optional Dynamic `libnuma.so.1` Loader for Host CPU NUMA Affinity Probing
// ============================================================================

class HostNumaLoader {
public:
    using AvailableFn = int (*)();
    using MaxNodeFn = int (*)();
    using AllocOnNodeFn = void* (*)(size_t, int);
    using FreeFn = void (*)(void*, size_t);

    HostNumaLoader() {
#if defined(__linux__)
        handle_ = dlopen("libnuma.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!handle_) handle_ = dlopen("libnuma.so", RTLD_LAZY | RTLD_LOCAL);
        if (!handle_) return;
        available_fn_ = reinterpret_cast<AvailableFn>(dlsym(handle_, "numa_available"));
        max_node_fn_ = reinterpret_cast<MaxNodeFn>(dlsym(handle_, "numa_max_node"));
        alloc_fn_ = reinterpret_cast<AllocOnNodeFn>(dlsym(handle_, "numa_alloc_onnode"));
        free_fn_ = reinterpret_cast<FreeFn>(dlsym(handle_, "numa_free"));
        if (available_fn_ && max_node_fn_ && alloc_fn_ && free_fn_ && available_fn_() >= 0) {
            ok_ = true;
        }
#endif
    }
    ~HostNumaLoader() {
#if defined(__linux__)
        if (handle_) dlclose(handle_);
#endif
    }

    bool available() const { return ok_; }
    int max_node() const { return ok_ ? max_node_fn_() : 0; }
    void* alloc_on_node(size_t bytes, int node) const { return ok_ ? alloc_fn_(bytes, node) : nullptr; }
    void free_mem(void* ptr, size_t bytes) const {
        if (ok_ && ptr) free_fn_(ptr, bytes);
    }

private:
#if defined(__linux__)
    void* handle_ = nullptr;
    AvailableFn available_fn_ = nullptr;
#endif
    bool ok_ = false;
    MaxNodeFn max_node_fn_ = nullptr;
    AllocOnNodeFn alloc_fn_ = nullptr;
    FreeFn free_fn_ = nullptr;
};

// ============================================================================
// 2. SM-Based D2D Copy, On-Chip TC Control & HBM-Streaming Tile-GEMM Kernels
//    (Fixes Defect 4a: Real HBM/L2 Tile Traffic under Compute-Movement Overlap)
// ============================================================================

__global__ void probe_sm_d2d_copy_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec4, int repeat_loops) {
    const size_t tid = hal::global_thread_id();
    const size_t step = hal::total_grid_threads();
    for (int r = 0; r < repeat_loops; ++r) {
        for (size_t i = tid; i < n_vec4; i += step) {
            const uint4 v = hal::ld_global_cg_v4(src + i);
            hal::st_global_cs_v4(dst + i, v);
        }
    }
}

// Control Workload: Pure On-Chip Register/SMEM Sustained Tensor Core Compute (0 bytes HBM traffic)
__global__ void probe_sustained_tc_compute_kernel(int iters, uint32_t* sink) {
    alignas(1024) __shared__ uint32_t smem_a[1024];
    alignas(1024) __shared__ uint32_t smem_b[2048];
    __shared__ uint32_t s_tmem_addr;
    alignas(8) __shared__ uint64_t s_mbar;
    for (uint32_t i = threadIdx.x; i < 1024u; i += blockDim.x) smem_a[i] = 0x3c003c00u;
    for (uint32_t i = threadIdx.x; i < 2048u; i += blockDim.x) smem_b[i] = 0x3c003c00u;
    if (threadIdx.x == 0u) {
        s_tmem_addr = 0u;
        hal::mbarrier_init(hal::cvta_smem_u32(&s_mbar), 1u);
    }
    hal::cta_barrier();

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    if (hal::wave_id_in_cta() == 0u) hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(&s_tmem_addr), 128u);
    hal::cta_barrier();
    const uint32_t tmem_base = s_tmem_addr;
    const uint32_t s_mbar_u32 = hal::cvta_smem_u32(&s_mbar);
    const uint64_t da = hal::make_tcgen05_smem_desc(smem_a, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint64_t db = hal::make_tcgen05_smem_desc(smem_b, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint32_t idesc = hal::make_tcgen05_instr_desc(1u, 1u, 1u, 128u, 128u);
    if (threadIdx.x == 0u) {
        hal::tcgen05_fence_after_thread_sync();
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            CALIB_REP_16(hal::tcgen05_mma_f16_1sm(tmem_base, da, db, idesc, 1);)
        }
        hal::tcgen05_commit_mbar_1sm(s_mbar_u32);
        hal::mbarrier_wait_parity(s_mbar_u32, 0u);
        hal::tcgen05_fence_before_thread_sync();
    }
    hal::cta_barrier();
    uint32_t d_out = 0u;
    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_fence_after_thread_sync();
        d_out = hal::tcgen05_ld_32x32b_x1(tmem_base);
        hal::tcgen05_wait_ld();
    }
    hal::cta_barrier();
    if (hal::wave_id_in_cta() == 0u) hal::tcgen05_dealloc_1sm(tmem_base, 128u);
    hal::prevent_dce_u32(d_out, sink);
#elif defined(__CUDA_ARCH_FEAT_SM90_ALL)
    (void)s_tmem_addr; (void)s_mbar;
    const uint64_t da = hal::make_wgmma_smem_desc(smem_a, 16, 128, hal::WgmmaSwizzle::k128B);
    const uint64_t db = hal::make_wgmma_smem_desc(smem_b, 16, 128, hal::WgmmaSwizzle::k128B);
    float d[64];
    #pragma unroll
    for (int k = 0; k < 64; ++k) d[k] = 0.0f;

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        CALIB_REP_4({
            hal::wgmma_fence();
            CALIB_REP_4(hal::wgmma_bf16_m64n128k16(d, da, db, 1);)
            hal::wgmma_commit();
            hal::wgmma_wait<1>();
        })
    }
    hal::wgmma_wait<0>();
    hal::prevent_dce_f32(d[0] + d[63], sink);
#else
    (void)s_tmem_addr; (void)s_mbar;
    uint32_t a[4] = {0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u};
    uint32_t b[2] = {0x3f803f80u, 0x3f803f80u};
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int i = 0; i < iters * 4; ++i) {
        CALIB_REP_16(hal::mma_m16n8k16_f32_bf16(d, a, b);)
    }
    hal::prevent_dce_f32(d[0] + d[3], sink);
#endif
}

// Primary Realistic GEMM Workload: HBM-Streaming Tile-GEMM Kernel
// Every outer iteration streams 12 KB (768 x 16B) of A+B tiles per CTA from Cold HBM into Shared Memory
// via `ld.global.cg.v4` (plus periodic 16B C-epilogue writeback), then executes Tensor Core tile MMA!
__global__ void probe_streaming_tc_gemm_kernel(
    const uint4* __restrict__ gmem_tiles,
    uint4* __restrict__ gmem_epilogue,
    size_t mask_vec4,
    int tile_iters,
    uint32_t* sink) {
    alignas(1024) __shared__ uint4 smem_a[256];  // 4 KB
    alignas(1024) __shared__ uint4 smem_b[512];  // 8 KB
    __shared__ uint32_t s_tmem_addr;
    alignas(8) __shared__ uint64_t s_mbar;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_tmem_addr = 0u;
        hal::mbarrier_init(hal::cvta_smem_u32(&s_mbar), 1u);
    }
    hal::cta_barrier();

    float d[64];
    #pragma unroll
    for (int k = 0; k < 64; ++k) d[k] = 0.0f;
    const uint32_t mma_b[2] = {0x3f803f80u, 0x3f803f80u};
    const uint64_t da = hal::make_wgmma_smem_desc(smem_a, 16, 128, hal::WgmmaSwizzle::k128B);
    const uint64_t db = hal::make_wgmma_smem_desc(smem_b, 16, 128, hal::WgmmaSwizzle::k128B);
    const uint64_t tc_da = hal::make_tcgen05_smem_desc(smem_a, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint64_t tc_db = hal::make_tcgen05_smem_desc(smem_b, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint32_t tc_idesc = hal::make_tcgen05_instr_desc(1u, 1u, 1u, 128u, 128u);
    const uint32_t s_mbar_u32 = hal::cvta_smem_u32(&s_mbar);
    (void)mma_b; (void)da; (void)db; (void)tc_da; (void)tc_db; (void)tc_idesc; (void)s_mbar_u32; (void)s_tmem_addr;

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    if (hal::wave_id_in_cta() == 0u) hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(&s_tmem_addr), 128u);
    hal::cta_barrier();
    const uint32_t tmem_base = s_tmem_addr;
    uint32_t tc_phase = 0u;
#endif

    #pragma unroll 1
    for (int t = 0; t < tile_iters; ++t) {
        const size_t base =
            (static_cast<size_t>(blockIdx.x) * 1024ull + static_cast<size_t>(t) * 768ull) & mask_vec4;
        for (uint32_t idx = tid; idx < 256u; idx += blockDim.x) {
            smem_a[idx] = hal::ld_global_cg_v4(gmem_tiles + ((base + idx) & mask_vec4));
        }
        for (uint32_t idx = tid; idx < 512u; idx += blockDim.x) {
            smem_b[idx] = hal::ld_global_cg_v4(gmem_tiles + ((base + 256u + idx) & mask_vec4));
        }
        hal::cta_barrier();

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
        if (tid == 0u) {
            hal::tcgen05_fence_after_thread_sync();
            CALIB_REP_8(hal::tcgen05_mma_f16_1sm(tmem_base, tc_da, tc_db, tc_idesc, 1);)
            hal::tcgen05_commit_mbar_1sm(s_mbar_u32);
        }
        hal::mbarrier_wait_parity(s_mbar_u32, tc_phase);
        tc_phase ^= 1u;
#elif defined(__CUDA_ARCH_FEAT_SM90_ALL)
        hal::wgmma_fence();
        CALIB_REP_8(hal::wgmma_bf16_m64n128k16(d, da, db, 1);)
        hal::wgmma_commit();
        hal::wgmma_wait<0>();
#else
        const uint4 va = smem_a[tid & 255u];
        const uint32_t frag_a[4] = {va.x, va.y, va.z, va.w};
        CALIB_REP_16(hal::mma_m16n8k16_f32_bf16(d, frag_a, mma_b);)
#endif
        hal::cta_barrier();

        // Periodic GEMM C-tile epilogue writeback (every 8 K-tiles) to exercise HBM write path too
        if ((t & 7) == 7) {
            const size_t out_idx = (base + tid) & mask_vec4;
            hal::st_global_cs_v4(
                gmem_epilogue + out_idx,
                make_uint4(hal::bitcast_f32_to_u32(d[0]), hal::bitcast_f32_to_u32(d[1]), tid, 1u));
        }
    }
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    if (tid == 0u) hal::tcgen05_fence_before_thread_sync();
    hal::cta_barrier();
    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_fence_after_thread_sync();
        d[0] += hal::bitcast_u32_to_f32(hal::tcgen05_ld_32x32b_x1(tmem_base));
        hal::tcgen05_wait_ld();
    }
    hal::cta_barrier();
    if (hal::wave_id_in_cta() == 0u) hal::tcgen05_dealloc_1sm(tmem_base, 128u);
#endif
    hal::prevent_dce_f32(d[0] + d[63], sink);
}

double onchip_tc_flops_per_cta_per_iter(const DeviceContext& ctx) {
    if (ctx.supports_tcgen05()) {
        return 16.0 * (2.0 * 128.0 * 128.0 * 16.0);
    }
    if (ctx.is_hopper_sm90()) {
        return 2.0 * 16.0 * (2.0 * 64.0 * 128.0 * 16.0);
    }
    const double waves = 256.0 / static_cast<double>(hal::kWaveSize);
#if CALIB_BACKEND_METAX_MACA
    return waves * 64.0 * (2.0 * 16.0 * 16.0 * 16.0);
#else
    return waves * 64.0 * (2.0 * 16.0 * 8.0 * 16.0);
#endif
}

double streaming_gemm_flops_per_cta_per_tile(const DeviceContext& ctx) {
    if (ctx.supports_tcgen05()) {
        return 8.0 * (2.0 * 128.0 * 128.0 * 16.0);
    }
    if (ctx.is_hopper_sm90()) {
        // 2 WarpGroups (256 threads) * 8 WGMMAs * (2 * 64 * 128 * 16) = 4,194,304 FLOPs/tile
        return 2.0 * 8.0 * (2.0 * 64.0 * 128.0 * 16.0);
    }
    const double waves = 256.0 / static_cast<double>(hal::kWaveSize);
#if CALIB_BACKEND_METAX_MACA
    return waves * 16.0 * (2.0 * 16.0 * 16.0 * 16.0);
#else
    return waves * 16.0 * (2.0 * 16.0 * 8.0 * 16.0);
#endif
}

}  // namespace

JsonValue run_dma_and_overlap_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher) {
    if (cfg.verbose) {
        std::printf("\n=== [Movement 3/3] DMA Copy Engines, Host NUMA & Duration-Aligned Compute-Movement Overlap ===\n");
    }

    const size_t max_copy_bytes = cfg.quick_mode ? (128ull << 20) : (256ull << 20);
    DeviceBuffer<uint8_t> d_buf_a(max_copy_bytes);
    DeviceBuffer<uint8_t> d_buf_b(max_copy_bytes);
    // Dedicated HBM buffers for Streaming-Tile GEMM so foreground GEMM and background CE/SM copy
    // hit independent memory regions while sharing the physical HBM/L2 memory subsystem!
    const size_t gemm_arena_bytes = std::max<size_t>(
        cfg.quick_mode ? (128ull << 20) : (256ull << 20),
        3ull * ctx.reported_l2_bytes());
    size_t gemm_p2_vec4 = 1;
    while ((gemm_p2_vec4 << 1) <= (gemm_arena_bytes / sizeof(uint4))) gemm_p2_vec4 <<= 1;
    const size_t gemm_mask_vec4 = gemm_p2_vec4 - 1;
    DeviceBuffer<uint4> d_gemm_tiles(gemm_p2_vec4);
    DeviceBuffer<uint4> d_gemm_epilogue(gemm_p2_vec4);
    DeviceBuffer<uint32_t> d_sink(4);

    d_buf_a.zero();
    d_buf_b.zero();
    d_gemm_tiles.zero();
    d_gemm_epilogue.zero();
    d_sink.zero();

    uint8_t* h_pinned_a = nullptr;
    uint8_t* h_pinned_b = nullptr;
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_pinned_a), max_copy_bytes));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_pinned_b), max_copy_bytes));
    std::memset(h_pinned_a, 1, max_copy_bytes);
    std::memset(h_pinned_b, 2, max_copy_bytes);

    cudaStream_t s0, s1;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    JsonValue out = JsonValue::object();

    // ------------------------------------------------------------------------
    // 1. DMA Copy Engine Packet-Size Sweep (H2D, D2H, Bidirectional, D2D CE vs SM)
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [DMA] Sweeping packet sizes (4B -> %zuMB) for H2D, D2H, Duplex & D2D ...\n",
                    max_copy_bytes >> 20);
    }

    const std::vector<size_t> pkt_sizes = {
        4ull, 64ull, 1024ull, 16384ull, 262144ull, 4194304ull, 67108864ull, max_copy_bytes
    };

    double launch_lat_h2d_us = 0.0;
    double launch_lat_d2d_ce_us = 0.0;
    double peak_h2d_gbps = 0.0, peak_d2h_gbps = 0.0, peak_duplex_gbps = 0.0, peak_d2d_ce_gbps = 0.0;
    double solo_max_h2d_ms = 5.0, solo_max_d2d_ms = 1.0;

    JsonValue pkt_lut = JsonValue::array();
    for (size_t sz : pkt_sizes) {
        if (sz > max_copy_bytes) continue;
        const int batch = (sz <= 16384ull) ? 32 : ((sz <= (4ull << 20)) ? 8 : 1);

        auto measure_us = [&](auto submit_fn) -> double {
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0, 0));
                for (int b = 0; b < batch; ++b) {
                    submit_fn();
                }
                CUDA_CHECK(cudaEventRecord(ev1, 0));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (static_cast<double>(ms) * 1000.0) / batch;
            });
            return st.median;
        };

        const double h2d_us = measure_us([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_buf_a.data(), h_pinned_a, sz, cudaMemcpyHostToDevice, 0));
        });
        const double d2h_us = measure_us([&]() {
            CUDA_CHECK(cudaMemcpyAsync(h_pinned_b, d_buf_a.data(), sz, cudaMemcpyDeviceToHost, 0));
        });

        auto dup_st = run_calibrated_metric(cfg, [&]() -> double {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0, 0));
            for (int b = 0; b < batch; ++b) {
                CUDA_CHECK(cudaMemcpyAsync(d_buf_a.data(), h_pinned_a, sz, cudaMemcpyHostToDevice, s0));
                CUDA_CHECK(cudaMemcpyAsync(h_pinned_b, d_buf_b.data(), sz, cudaMemcpyDeviceToHost, s1));
            }
            CUDA_CHECK(cudaStreamSynchronize(s0));
            CUDA_CHECK(cudaStreamSynchronize(s1));
            CUDA_CHECK(cudaEventRecord(ev1, 0));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (static_cast<double>(ms) * 1000.0) / batch;
        });
        const double duplex_us = dup_st.median;

        const double d2d_ce_us = measure_us([&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_buf_b.data(), d_buf_a.data(), sz, cudaMemcpyDeviceToDevice, 0));
        });

        if (sz == 4ull) {
            launch_lat_h2d_us = h2d_us;
            launch_lat_d2d_ce_us = d2d_ce_us;
        }
        if (sz == max_copy_bytes) {
            solo_max_h2d_ms = std::max(0.05, h2d_us * 1e-3);
            solo_max_d2d_ms = std::max(0.05, d2d_ce_us * 1e-3);
        }

        const double h2d_gbps = (h2d_us > 1e-6) ? (static_cast<double>(sz) / (h2d_us * 1e-6)) * 1e-9 : 0.0;
        const double d2h_gbps = (d2h_us > 1e-6) ? (static_cast<double>(sz) / (d2h_us * 1e-6)) * 1e-9 : 0.0;
        const double dup_gbps = (duplex_us > 1e-6) ? (2.0 * static_cast<double>(sz) / (duplex_us * 1e-6)) * 1e-9 : 0.0;
        const double d2d_ce_payload_gbps =
            (d2d_ce_us > 1e-6) ? (static_cast<double>(sz) / (d2d_ce_us * 1e-6)) * 1e-9 : 0.0;

        peak_h2d_gbps = std::max(peak_h2d_gbps, h2d_gbps);
        peak_d2h_gbps = std::max(peak_d2h_gbps, d2h_gbps);
        peak_duplex_gbps = std::max(peak_duplex_gbps, dup_gbps);
        peak_d2d_ce_gbps = std::max(peak_d2d_ce_gbps, d2d_ce_payload_gbps * 2.0);

        JsonValue row = JsonValue::object();
        row["packet_bytes"] = static_cast<uint64_t>(sz);
        row["h2d_latency_us"] = h2d_us;
        row["h2d_gbps"] = h2d_gbps;
        row["d2h_gbps"] = d2h_gbps;
        row["bidirectional_h2d_d2h_total_gbps"] = dup_gbps;
        row["d2d_ce_latency_us"] = d2d_ce_us;
        row["d2d_ce_payload_gbps"] = d2d_ce_payload_gbps;
        row["d2d_ce_hbm_rw_gbps"] = d2d_ce_payload_gbps * 2.0;

        if (sz >= 4096ull) {
            const size_t n_v4 = sz / sizeof(uint4);
            const int sm_blocks = std::min<int>(ctx.sm_count() * 4, static_cast<int>((n_v4 + 255) / 256));
            const double sm_us = measure_us([&]() {
                probe_sm_d2d_copy_kernel<<<sm_blocks, 256>>>(
                    reinterpret_cast<const uint4*>(d_buf_a.data()),
                    reinterpret_cast<uint4*>(d_buf_b.data()), n_v4, 1);
            });
            row["d2d_sm_kernel_latency_us"] = sm_us;
            row["d2d_sm_kernel_payload_gbps"] =
                (sm_us > 1e-6) ? (static_cast<double>(sz) / (sm_us * 1e-6)) * 1e-9 : 0.0;
        }
        pkt_lut.push_back(std::move(row));
    }

    const size_t cmp_sz = std::min<size_t>(64ull << 20, max_copy_bytes);
    std::vector<uint8_t> h_pageable(cmp_sz, 3u);
    auto pageable_st = run_calibrated_metric(cfg, [&]() -> double {
        CUDA_CHECK(cudaEventRecord(ev0, 0));
        CUDA_CHECK(cudaMemcpy(d_buf_a.data(), h_pageable.data(), cmp_sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(ev1, 0));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return (ms > 0.0f) ? (static_cast<double>(cmp_sz) / (ms * 1e-3)) * 1e-9 : 0.0;
    });

    JsonValue ce_summary = JsonValue::object();
    ce_summary["h2d_launch_overhead_us"] = launch_lat_h2d_us;
    ce_summary["d2d_ce_launch_overhead_us"] = launch_lat_d2d_ce_us;
    ce_summary["pcie_h2d_pinned_peak_gbps"] = peak_h2d_gbps;
    ce_summary["pcie_d2h_pinned_peak_gbps"] = peak_d2h_gbps;
    ce_summary["pcie_bidirectional_total_gbps"] = peak_duplex_gbps;
    ce_summary["peak_pinned_h2d_gbps"] = peak_h2d_gbps;
    ce_summary["peak_pinned_d2h_gbps"] = peak_d2h_gbps;
    ce_summary["peak_bidirectional_pcie_gbps"] = peak_duplex_gbps;
    ce_summary["peak_d2d_ce_hbm_rw_gbps"] = peak_d2d_ce_gbps;
    ce_summary["independent_duplex_ce_detected"] =
        (peak_duplex_gbps > 1.45 * std::max(peak_h2d_gbps, peak_d2h_gbps));
    ce_summary["pageable_h2d_64mb_gbps"] = pageable_st.median;
    ce_summary["packet_size_sweep"] = std::move(pkt_lut);
    out["dma_copy_engines"] = std::move(ce_summary);

    // ------------------------------------------------------------------------
    // 2. Host CPU NUMA Affinity Probe (Near vs Far Socket PCIe Root Complex)
    // ------------------------------------------------------------------------
#if !CALIB_BACKEND_METAX_MACA
    HostNumaLoader numa;
    if (numa.available() && numa.max_node() >= 1) {
        if (cfg.verbose) {
            std::printf("  [DMA] Probing Host CPU NUMA node PCIe affinity (0..%d) ...\n", numa.max_node());
        }
        const size_t numa_bytes = std::min<size_t>(64ull << 20, max_copy_bytes);
        JsonValue numa_nodes = JsonValue::array();
        double best_h2d = 0.0, worst_h2d = 1e18;
        int best_node = 0;

        for (int node = 0; node <= numa.max_node(); ++node) {
            void* mem = numa.alloc_on_node(numa_bytes, node);
            if (!mem) continue;
            std::memset(mem, 1, numa_bytes);
            if (cudaHostRegister(mem, numa_bytes, cudaHostRegisterPortable) != cudaSuccess) {
                numa.free_mem(mem, numa_bytes);
                continue;
            }

            auto measure_dir = [&](cudaMemcpyKind kind) -> double {
                auto st = run_calibrated_metric(cfg, [&]() -> double {
                    CUDA_CHECK(cudaEventRecord(ev0, 0));
                    if (kind == cudaMemcpyHostToDevice) {
                        CUDA_CHECK(cudaMemcpyAsync(d_buf_a.data(), mem, numa_bytes, kind, 0));
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(mem, d_buf_a.data(), numa_bytes, kind, 0));
                    }
                    CUDA_CHECK(cudaEventRecord(ev1, 0));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    return (ms > 0.0f) ? (static_cast<double>(numa_bytes) / (ms * 1e-3)) * 1e-9 : 0.0;
                });
                return st.median;
            };

            const double n_h2d = measure_dir(cudaMemcpyHostToDevice);
            const double n_d2h = measure_dir(cudaMemcpyDeviceToHost);
            CUDA_CHECK(cudaHostUnregister(mem));
            numa.free_mem(mem, numa_bytes);

            if (n_h2d > best_h2d) {
                best_h2d = n_h2d;
                best_node = node;
            }
            worst_h2d = std::min(worst_h2d, n_h2d);

            JsonValue row = JsonValue::object();
            row["numa_node"] = node;
            row["pinned_h2d_gbps"] = n_h2d;
            row["pinned_d2h_gbps"] = n_d2h;
            numa_nodes.push_back(std::move(row));
        }

        JsonValue numa_summary = JsonValue::object();
        numa_summary["optimal_near_numa_node"] = best_node;
        numa_summary["near_socket_h2d_gbps"] = best_h2d;
        numa_summary["far_socket_h2d_gbps"] = (worst_h2d < 1e17) ? worst_h2d : best_h2d;
        numa_summary["cross_socket_penalty_pct"] =
            (best_h2d > 1e-6 && worst_h2d < 1e17) ? (100.0 * (best_h2d - worst_h2d) / best_h2d) : 0.0;
        numa_summary["per_node_results"] = std::move(numa_nodes);
        out["host_numa_pcie_affinity"] = std::move(numa_summary);
    }
#endif

    // ------------------------------------------------------------------------
    // 3. Duration-Aligned Compute x Data Movement Overlap Interference Calibration
    //    (Fixes Defect 4a + 4b + 4c: HBM-Streaming GEMM + 100% Overlap + MultiMetric Medians)
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [Overlap] Calibrating HBM-Streaming GEMM & On-Chip TC vs CE / Dedicated Copy SMs ...\n");
    }
    {
        const int full_sms = ctx.sm_count();
        const int gemm_tile_iters = cfg.quick_mode ? 256 : 768;
        const int onchip_iters = cfg.quick_mode ? 512 : 1536;
        const double gemm_flops_per_cta = streaming_gemm_flops_per_cta_per_tile(ctx) * gemm_tile_iters;
        const double gemm_hbm_bytes_per_cta = static_cast<double>(gemm_tile_iters) * 12288.0;
        const double onchip_flops_per_cta = onchip_tc_flops_per_cta_per_iter(ctx) * onchip_iters;

        // 3A. Solo Full-Chip HBM-Streaming Tile-GEMM Baseline (`metrics = {tflops, duration_ms}`)
        auto solo_gemm_st = run_calibrated_multi_metric<2>(cfg, [&]() -> std::array<double, 2> {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0, s0));
            probe_streaming_tc_gemm_kernel<<<full_sms, 256, 0, s0>>>(
                d_gemm_tiles.data(), d_gemm_epilogue.data(), gemm_mask_vec4, gemm_tile_iters, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1, s0));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double tflops =
                (ms > 0.0f) ? ((gemm_flops_per_cta * full_sms) / (ms * 1e-3)) * 1e-12 : 0.0;
            return {tflops, static_cast<double>(ms)};
        });
        const double solo_gemm_tflops = solo_gemm_st.metrics[0].median;
        const double solo_gemm_ms = std::max(0.2, solo_gemm_st.metrics[1].median);
        const double solo_gemm_hbm_gbps =
            ((gemm_hbm_bytes_per_cta * full_sms) / (solo_gemm_ms * 1e-3)) * 1e-9;

        // 3B. Solo Full-Chip On-Chip Register/SMEM TC Control Baseline
        auto solo_onchip_st = run_calibrated_multi_metric<2>(cfg, [&]() -> std::array<double, 2> {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0, s0));
            probe_sustained_tc_compute_kernel<<<full_sms, 256, 0, s0>>>(onchip_iters, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1, s0));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double tflops =
                (ms > 0.0f) ? ((onchip_flops_per_cta * full_sms) / (ms * 1e-3)) * 1e-12 : 0.0;
            return {tflops, static_cast<double>(ms)};
        });
        const double solo_onchip_tflops = solo_onchip_st.metrics[0].median;
        const double solo_onchip_ms = std::max(0.2, solo_onchip_st.metrics[1].median);

        cudaEvent_t ev_cp0, ev_cp1;
        CUDA_CHECK(cudaEventCreate(&ev_cp0));
        CUDA_CHECK(cudaEventCreate(&ev_cp1));

        // Duration-calibrated CE loop counts guarantee CE stream spans >= 1.6x the compute stream duration!
        const int ce_d2d_reps_for_gemm = std::clamp(
            static_cast<int>(std::ceil((solo_gemm_ms * 1.8) / solo_max_d2d_ms)), 2, 64);
        const int ce_h2d_reps_for_gemm = std::clamp(
            static_cast<int>(std::ceil((solo_gemm_ms * 1.6) / solo_max_h2d_ms)), 1, 32);
        const int ce_d2d_reps_for_onchip = std::clamp(
            static_cast<int>(std::ceil((solo_onchip_ms * 1.8) / solo_max_d2d_ms)), 2, 64);

        // 3C. Streaming-Tile GEMM + Duration-Aligned D2D Hardware Copy Engine (`{gemm_tflops, ce_hbm_gbps}`)
        auto gemm_with_d2d_ce = run_calibrated_multi_metric<2>(cfg, [&]() -> std::array<double, 2> {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());

            // Start CE stream first so HBM copy bus is already saturated before GEMM starts
            CUDA_CHECK(cudaEventRecord(ev_cp0, s1));
            for (int r = 0; r < ce_d2d_reps_for_gemm; ++r) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_buf_b.data(), d_buf_a.data(), max_copy_bytes, cudaMemcpyDeviceToDevice, s1));
            }
            CUDA_CHECK(cudaEventRecord(ev_cp1, s1));

            CUDA_CHECK(cudaEventRecord(ev0, s0));
            probe_streaming_tc_gemm_kernel<<<full_sms, 256, 0, s0>>>(
                d_gemm_tiles.data(), d_gemm_epilogue.data(), gemm_mask_vec4, gemm_tile_iters, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1, s0));

            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev_cp1));
            float tc_ms = 0.0f, cp_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&tc_ms, ev0, ev1));
            CUDA_CHECK(cudaEventElapsedTime(&cp_ms, ev_cp0, ev_cp1));
            const double tflops =
                (tc_ms > 0.0f) ? ((gemm_flops_per_cta * full_sms) / (tc_ms * 1e-3)) * 1e-12 : 0.0;
            const double ce_bw =
                (cp_ms > 0.0f) ? (2.0 * max_copy_bytes * ce_d2d_reps_for_gemm / (cp_ms * 1e-3)) * 1e-9 : 0.0;
            return {tflops, ce_bw};
        });

        // 3D. Streaming-Tile GEMM + Duration-Aligned PCIe H2D Copy Engine (`{gemm_tflops, pcie_h2d_gbps}`)
        auto gemm_with_h2d_ce = run_calibrated_multi_metric<2>(cfg, [&]() -> std::array<double, 2> {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaEventRecord(ev_cp0, s1));
            for (int r = 0; r < ce_h2d_reps_for_gemm; ++r) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_buf_a.data(), h_pinned_a, max_copy_bytes, cudaMemcpyHostToDevice, s1));
            }
            CUDA_CHECK(cudaEventRecord(ev_cp1, s1));

            CUDA_CHECK(cudaEventRecord(ev0, s0));
            probe_streaming_tc_gemm_kernel<<<full_sms, 256, 0, s0>>>(
                d_gemm_tiles.data(), d_gemm_epilogue.data(), gemm_mask_vec4, gemm_tile_iters, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1, s0));

            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev_cp1));
            float tc_ms = 0.0f, cp_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&tc_ms, ev0, ev1));
            CUDA_CHECK(cudaEventElapsedTime(&cp_ms, ev_cp0, ev_cp1));
            const double tflops =
                (tc_ms > 0.0f) ? ((gemm_flops_per_cta * full_sms) / (tc_ms * 1e-3)) * 1e-12 : 0.0;
            const double ce_bw =
                (cp_ms > 0.0f) ? (static_cast<double>(max_copy_bytes) * ce_h2d_reps_for_gemm / (cp_ms * 1e-3)) * 1e-9 : 0.0;
            return {tflops, ce_bw};
        });

        // 3E. On-Chip Control TC + Duration-Aligned D2D Hardware Copy Engine (`{onchip_tflops, ce_hbm_gbps}`)
        auto onchip_with_d2d_ce = run_calibrated_multi_metric<2>(cfg, [&]() -> std::array<double, 2> {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev_cp0, s1));
            for (int r = 0; r < ce_d2d_reps_for_onchip; ++r) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_buf_b.data(), d_buf_a.data(), max_copy_bytes, cudaMemcpyDeviceToDevice, s1));
            }
            CUDA_CHECK(cudaEventRecord(ev_cp1, s1));

            CUDA_CHECK(cudaEventRecord(ev0, s0));
            probe_sustained_tc_compute_kernel<<<full_sms, 256, 0, s0>>>(onchip_iters, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1, s0));

            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev_cp1));
            float tc_ms = 0.0f, cp_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&tc_ms, ev0, ev1));
            CUDA_CHECK(cudaEventElapsedTime(&cp_ms, ev_cp0, ev_cp1));
            const double tflops =
                (tc_ms > 0.0f) ? ((onchip_flops_per_cta * full_sms) / (tc_ms * 1e-3)) * 1e-12 : 0.0;
            const double ce_bw =
                (cp_ms > 0.0f) ? (2.0 * max_copy_bytes * ce_d2d_reps_for_onchip / (cp_ms * 1e-3)) * 1e-9 : 0.0;
            return {tflops, ce_bw};
        });

        // 3F. Reverse Measurement: Copy Engine Bandwidth Degradation under Persistent Background Streaming GEMM
        BackgroundStressController bg_stress;
        auto ce_under_bg_gemm = run_calibrated_multi_metric<2>(cfg, [&]() -> std::array<double, 2> {
            bg_stress.start_streaming_tc_gemm(d_gemm_tiles.data(), gemm_mask_vec4, full_sms, 256);

            CUDA_CHECK(cudaEventRecord(ev_cp0, s1));
            CUDA_CHECK(cudaMemcpyAsync(d_buf_b.data(), d_buf_a.data(), max_copy_bytes, cudaMemcpyDeviceToDevice, s1));
            CUDA_CHECK(cudaEventRecord(ev_cp1, s1));
            CUDA_CHECK(cudaEventSynchronize(ev_cp1));
            float d2d_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&d2d_ms, ev_cp0, ev_cp1));

            CUDA_CHECK(cudaEventRecord(ev0, s1));
            CUDA_CHECK(cudaMemcpyAsync(d_buf_a.data(), h_pinned_a, max_copy_bytes, cudaMemcpyHostToDevice, s1));
            CUDA_CHECK(cudaEventRecord(ev1, s1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float h2d_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, ev0, ev1));

            (void)bg_stress.stop();
            const double d2d_hbm_bw = (d2d_ms > 0.0f) ? (2.0 * max_copy_bytes / (d2d_ms * 1e-3)) * 1e-9 : 0.0;
            const double h2d_bw = (h2d_ms > 0.0f) ? (static_cast<double>(max_copy_bytes) / (h2d_ms * 1e-3)) * 1e-9 : 0.0;
            return {d2d_hbm_bw, h2d_bw};
        });

        // 3G. Carved-Out Dedicated Copy SMs (`K` persistent HBM 1R1W SMs + `N_SM - K` Streaming GEMM SMs)
        // Guarantees 100% temporal overlap via BackgroundStressController atomic stop flag!
        JsonValue sm_carve_lut = JsonValue::array();
        const size_t n_copy_vec4 = max_copy_bytes / sizeof(uint4);

        for (int k_comm_sms : {2, 4, 8, 16, 24, 32}) {
            if (k_comm_sms >= full_sms / 2) continue;
            const int compute_sms = full_sms - k_comm_sms;

            auto ovlp_st = run_calibrated_multi_metric<2>(cfg, [&]() -> std::array<double, 2> {
                l2_flusher.flush();
                CUDA_CHECK(cudaDeviceSynchronize());

                bg_stress.start_hbm_rw_stream(
                    reinterpret_cast<const uint4*>(d_buf_a.data()),
                    reinterpret_cast<uint4*>(d_buf_b.data()),
                    n_copy_vec4, k_comm_sms, 256);

                CUDA_CHECK(cudaEventRecord(ev0, s0));
                probe_streaming_tc_gemm_kernel<<<compute_sms, 256, 0, s0>>>(
                    d_gemm_tiles.data(), d_gemm_epilogue.data(), gemm_mask_vec4, gemm_tile_iters, d_sink.data());
                CUDA_CHECK(cudaEventRecord(ev1, s0));
                CUDA_CHECK(cudaEventSynchronize(ev1));

                const BackgroundStressMetrics bgm = bg_stress.stop();
                float tc_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&tc_ms, ev0, ev1));
                const double tflops =
                    (tc_ms > 0.0f) ? ((gemm_flops_per_cta * compute_sms) / (tc_ms * 1e-3)) * 1e-12 : 0.0;
                return {tflops, bgm.achieved_hbm_bw_gbps};
            });

            const double ovlp_tflops = ovlp_st.metrics[0].median;
            const double copy_hbm_gbps = ovlp_st.metrics[1].median;
            const double ideal_sm_fraction = static_cast<double>(compute_sms) / full_sms;
            const double actual_retention =
                (solo_gemm_tflops > 1e-9) ? (ovlp_tflops / solo_gemm_tflops) : 0.0;

            JsonValue row = JsonValue::object();
            row["dedicated_copy_sms"] = k_comm_sms;
            row["remaining_compute_sms"] = compute_sms;
            row["ideal_sm_proportional_ratio"] = ideal_sm_fraction;
            row["overlapped_streaming_gemm_tflops"] = ovlp_tflops;
            row["overlapped_compute_tflops"] = ovlp_tflops;
            row["compute_retention_ratio_vs_full_chip"] = actual_retention;
            row["extra_shared_hbm_l2_slowdown_pct"] =
                std::max(0.0, 100.0 * (ideal_sm_fraction - actual_retention));
            row["concurrent_sm_copy_hbm_traffic_gbps"] = copy_hbm_gbps;
            sm_carve_lut.push_back(std::move(row));
        }

        CUDA_CHECK(cudaEventDestroy(ev_cp0));
        CUDA_CHECK(cudaEventDestroy(ev_cp1));

        const double gemm_d2d_slowdown_pct =
            (solo_gemm_tflops > 1e-9)
                ? (100.0 * (solo_gemm_tflops - gemm_with_d2d_ce.metrics[0].median) / solo_gemm_tflops)
                : 0.0;
        const double gemm_h2d_slowdown_pct =
            (solo_gemm_tflops > 1e-9)
                ? (100.0 * (solo_gemm_tflops - gemm_with_h2d_ce.metrics[0].median) / solo_gemm_tflops)
                : 0.0;
        const double ce_d2d_bw_drop_pct =
            (peak_d2d_ce_gbps > 1e-9)
                ? (100.0 * (peak_d2d_ce_gbps - ce_under_bg_gemm.metrics[0].median) / peak_d2d_ce_gbps)
                : 0.0;
        const double ce_h2d_bw_drop_pct =
            (peak_h2d_gbps > 1e-9)
                ? (100.0 * (peak_h2d_gbps - ce_under_bg_gemm.metrics[1].median) / peak_h2d_gbps)
                : 0.0;

        JsonValue ovlp = JsonValue::object();
        // Primary realistic HBM-Streaming Tile-GEMM metrics
        ovlp["solo_streaming_gemm_tflops"] = solo_gemm_tflops;
        ovlp["solo_streaming_gemm_hbm_tile_read_gbps"] = solo_gemm_hbm_gbps;
        ovlp["with_d2d_ce_streaming_gemm_tflops"] = gemm_with_d2d_ce.metrics[0].median;
        ovlp["with_d2d_ce_streaming_gemm_slowdown_pct"] = gemm_d2d_slowdown_pct;
        ovlp["with_d2d_ce_concurrent_hbm_traffic_gbps"] = gemm_with_d2d_ce.metrics[1].median;
        ovlp["with_pcie_h2d_ce_streaming_gemm_tflops"] = gemm_with_h2d_ce.metrics[0].median;
        ovlp["with_pcie_h2d_ce_streaming_gemm_slowdown_pct"] = gemm_h2d_slowdown_pct;
        ovlp["with_pcie_h2d_ce_concurrent_gbps"] = gemm_with_h2d_ce.metrics[1].median;

        // Movement BW degradation under 100% active GEMM load
        ovlp["d2d_ce_hbm_gbps_under_full_gemm"] = ce_under_bg_gemm.metrics[0].median;
        ovlp["d2d_ce_bw_slowdown_under_gemm_pct"] = ce_d2d_bw_drop_pct;
        ovlp["pcie_h2d_ce_gbps_under_full_gemm"] = ce_under_bg_gemm.metrics[1].median;
        ovlp["pcie_h2d_ce_bw_slowdown_under_gemm_pct"] = ce_h2d_bw_drop_pct;

        // Pure On-Chip Register/SMEM TC Control (isolates crossbar/scheduler interference from HBM contention)
        ovlp["solo_onchip_tc_control_tflops"] = solo_onchip_tflops;
        ovlp["with_d2d_ce_onchip_tc_control_tflops"] = onchip_with_d2d_ce.metrics[0].median;
        ovlp["with_d2d_ce_onchip_tc_slowdown_pct"] =
            (solo_onchip_tflops > 1e-9)
                ? (100.0 * (solo_onchip_tflops - onchip_with_d2d_ce.metrics[0].median) / solo_onchip_tflops)
                : 0.0;

        // Backwards-compatible aliases mapped to realistic streaming GEMM
        ovlp["solo_full_chip_tc_tflops"] = solo_gemm_tflops;
        ovlp["with_d2d_ce_tc_tflops"] = gemm_with_d2d_ce.metrics[0].median;
        ovlp["with_d2d_ce_compute_slowdown_pct"] = gemm_d2d_slowdown_pct;
        ovlp["with_pcie_h2d_ce_tc_tflops"] = gemm_with_h2d_ce.metrics[0].median;
        ovlp["with_pcie_h2d_ce_compute_slowdown_pct"] = gemm_h2d_slowdown_pct;

        ovlp["dedicated_copy_sm_partition_sweep"] = std::move(sm_carve_lut);
        out["compute_movement_overlap_interference"] = std::move(ovlp);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(s0));
    CUDA_CHECK(cudaStreamDestroy(s1));
    CUDA_CHECK(cudaFreeHost(h_pinned_a));
    CUDA_CHECK(cudaFreeHost(h_pinned_b));

    return out;
}

}  // namespace movement
}  // namespace gpucalib
