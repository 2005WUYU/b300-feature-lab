#include "02_memory/memory_bench.cuh"
#include "core/adaptive_sweeper.hpp"
#include "core/background_stress.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace gpucalib {
namespace memory {

namespace {

__constant__ uint32_t g_const_lut[4096];

// ============================================================================
// 1. Pointer-Chasing Latency Kernels across All Memory Spaces & Cache Hints
//    (Backed by Sattolo Random Single-Cycle Permutations — Zero Linear Stride!)
// ============================================================================

enum class CacheHintMode : int {
    kGlobalCa = 0,  // L1 + L2 cached
    kGlobalCg,      // Bypass L1, cache in L2
    kGlobalCs,      // Cache streaming
    kGlobalNc       // Non-coherent read-only path
};

template <CacheHintMode Hint>
__global__ void probe_global_pchase_kernel(
    const uint64_t* __restrict__ ring, int chase_steps,
    uint64_t* io_cursor, uint64_t* out_cycles_and_ns, uint64_t* sink) {
    uint64_t curr = (io_cursor != nullptr) ? *io_cursor : 0ull;

    hal::cta_barrier();
    const uint64_t t0_ns = hal::read_globaltimer();
    const uint64_t c0 = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < chase_steps; ++i) {
        CALIB_REP_32({
            const uint64_t* ptr = ring + curr;
            if constexpr (Hint == CacheHintMode::kGlobalCa) {
                curr = hal::ld_global_ca_u64(ptr);
            } else if constexpr (Hint == CacheHintMode::kGlobalCg) {
                curr = hal::ld_global_cg_u64(ptr);
            } else if constexpr (Hint == CacheHintMode::kGlobalCs) {
                curr = hal::ld_global_cs_u64(ptr);
            } else if constexpr (Hint == CacheHintMode::kGlobalNc) {
                curr = hal::ld_global_nc_u64(ptr);
            }
        })
    }

    // Scoreboard dependency drain before reading end clocks:
    // Force `curr` completion via shared store + CTA barrier before sampling clock64/globaltimer.
    __shared__ volatile uint64_t s_drain;
    s_drain = curr;
    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    const uint64_t t1_ns = hal::read_globaltimer();

    if (io_cursor != nullptr) *io_cursor = curr;
    out_cycles_and_ns[0] = c1 - c0;
    out_cycles_and_ns[1] = (t1_ns > t0_ns) ? (t1_ns - t0_ns) : 0ull;
    hal::prevent_dce_u64(s_drain, sink);
}

__global__ void warmup_pchase_ring_lines_kernel(
    const uint64_t* __restrict__ ring, size_t num_nodes, size_t stride_u64, uint64_t* sink) {
    const size_t idx = hal::global_thread_id();
    const size_t step = hal::total_grid_threads();
    uint64_t acc = 0ull;
    for (size_t i = idx; i < num_nodes; i += step) {
        acc ^= hal::ld_global_cg_u64(ring + i * stride_u64);
    }
    hal::prevent_dce_u64(acc, sink);
}

// Shared Memory Pointer Chasing Latency (Sattolo single-cycle ring pre-generated on host)
__global__ void probe_shared_pchase_kernel(
    const uint32_t* __restrict__ d_sattolo_2048,
    int chase_steps, uint64_t* out_cycles, uint32_t* sink) {
    __shared__ uint32_t smem_ring[2048];
    for (uint32_t i = threadIdx.x; i < 2048u; i += blockDim.x) {
        smem_ring[i] = d_sattolo_2048[i];
    }
    hal::cta_barrier();

    if (threadIdx.x == 0u) {
        const uint32_t base_smem = hal::cvta_smem_u32(smem_ring);
        uint32_t curr_off = 0u;

        const uint64_t c0 = hal::read_clock64();
        #pragma unroll 1
        for (int i = 0; i < chase_steps; ++i) {
            CALIB_REP_64({
                const uint32_t addr = base_smem + curr_off * 4u;
                curr_off = hal::ld_shared_u32(addr);
            })
        }
        smem_ring[0] = curr_off;
        hal::cta_barrier();
        const uint64_t c1 = hal::read_clock64();
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(curr_off, sink);
    } else {
        hal::cta_barrier();
    }
}

// Constant Memory Probe: Uniform Broadcast vs Full-Wave Lane-Divergent Serialization
template <bool Divergent>
__global__ void probe_constant_mem_kernel(int iters, uint64_t* out_cycles, uint32_t* sink) {
    const uint32_t lane = hal::lane_id();
    uint32_t idx = Divergent ? lane : 0u;

    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        CALIB_REP_64({
            idx = (g_const_lut[idx & 4095u] + (Divergent ? lane : 0u)) & 4095u;
        })
    }

    __shared__ volatile uint32_t s_drain[hal::kWaveSize];
    s_drain[lane] = idx;
    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();

    if (lane == 0u && blockIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(s_drain[0], sink);
    }
}

// Local Memory Spill Latency/Throughput Probe:
// Runtime dynamic indexing into thread-local Sattolo ring forces `.local` memory placement.
__global__ void probe_local_mem_spill_kernel(
    const uint32_t* __restrict__ d_sattolo_128,
    int iters, uint64_t* out_cycles, uint32_t* sink) {
    uint32_t lmem_ring[128];
    #pragma unroll
    for (uint32_t i = 0; i < 128u; ++i) {
        lmem_ring[i] = d_sattolo_128[i];
    }

    uint32_t curr = threadIdx.x & 127u;
    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        CALIB_REP_32({
            curr = lmem_ring[curr & 127u];
        })
    }

    __shared__ volatile uint32_t s_drain;
    if (threadIdx.x == 0u) s_drain = curr;
    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();

    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(s_drain, sink);
    } else {
        hal::prevent_dce_u32(curr, sink);
    }
}

// Hopper sm_90a Cluster Distributed Shared Memory (DSMEM) Remote SM Pointer-Chasing Probe
[[maybe_unused]] __global__ void probe_cluster_dsmem_pchase_kernel(
    const uint32_t* __restrict__ d_sattolo_1024,
    int chase_steps, uint64_t* out_cycles, uint32_t* sink) {
    __shared__ uint32_t smem_ring[1024];
    for (uint32_t i = threadIdx.x; i < 1024u; i += blockDim.x) {
        smem_ring[i] = d_sattolo_1024[i];
    }

    const uint32_t cta_rank = hal::cluster_ctaid_x();
    const uint32_t cluster_dim = hal::cluster_nctaid_x();
    hal::cluster_barrier();

    if (cta_rank == 0u && threadIdx.x == 0u) {
        const uint32_t target_rank = (cluster_dim > 1u) ? 1u : 0u;
        const uint32_t local_smem_u32 = hal::cvta_smem_u32(smem_ring);
        const uint32_t remote_base = hal::mapa_shared_cluster(local_smem_u32, target_rank);

        uint32_t curr = 0u;
        const uint64_t c0 = hal::read_clock64();
        #pragma unroll 1
        for (int i = 0; i < chase_steps; ++i) {
            CALIB_REP_32({
                const uint32_t addr = remote_base + curr * 4u;
                curr = hal::ld_shared_cluster_u32(addr);
            })
        }
        smem_ring[0] = curr;
        const uint64_t c1 = hal::read_clock64();
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(curr, sink);
    }

    hal::cluster_barrier();
}

// ============================================================================
// 2. Dual-L2 Partition Near vs Far Hit Latency Distribution Probe
// ============================================================================

__global__ void probe_l2_per_line_latencies_kernel(
    const uint64_t* __restrict__ buf, size_t stride_u64, int num_probes,
    uint32_t* out_latencies, uint64_t* sink) {
    __shared__ uint64_t s_dep;
    const uint32_t s_addr = hal::cvta_smem_u32(&s_dep);
    uint64_t acc = 0;
    for (int i = 0; i < num_probes; ++i) {
        const uint64_t* ptr = buf + static_cast<size_t>(i) * stride_u64;
        const uint64_t c0 = hal::read_clock64();
        const uint64_t val = hal::ld_global_cg_u64(ptr);
        hal::st_shared_u64(s_addr, val);
        const uint64_t c1 = hal::read_clock64();
        out_latencies[i] = static_cast<uint32_t>(c1 - c0);
        acc ^= val;
    }
    hal::prevent_dce_u64(acc ^ s_dep, sink);
}

__global__ void probe_clock_overhead_kernel(uint32_t* out_ovh, uint64_t* sink) {
    __shared__ uint64_t s_dep;
    const uint32_t s_addr = hal::cvta_smem_u32(&s_dep);
    const uint64_t v = 123ull;
    const uint64_t c0 = hal::read_clock64();
    hal::st_shared_u64(s_addr, v);
    const uint64_t c1 = hal::read_clock64();
    out_ovh[0] = static_cast<uint32_t>(c1 - c0);
    hal::prevent_dce_u64(s_dep, sink);
}

// Multi-SM L2 Cross-Die (NV-HBI) vs Intra-Die Latency Probe:
// Every SM probes the exact same L2 home cache line (`buf[0]`) via `.cg` (bypassing L1)
// with a true data dependency chain, serialized across SMs via `turn_token` (with a generous
// cycle timeout guard) so concurrent L2 slice port queueing does not mask true near-die vs
// remote-die NV-HBI latency.
__global__ void probe_l2_multism_die_asymmetry_kernel(
    const uint64_t* __restrict__ buf, int num_probes, uint32_t* turn_token,
    uint32_t* out_sm_min_cycles, uint32_t* out_smids, uint64_t* sink) {
    if (threadIdx.x != 0u) return;
    __shared__ uint64_t s_dep;
    const uint32_t s_addr = hal::cvta_smem_u32(&s_dep);
    uint64_t val = 0ull;
    uint64_t acc = 0ull;
    uint64_t min_lat = ~0ull;

    // Turn-based serialization so only one SM probes the fixed L2 slice line at a time
    constexpr uint64_t kTurnTimeoutCycles = 200000000ull;
    const uint64_t wait_start = hal::read_clock64();
    while (hal::ld_acquire_gpu_u32(turn_token) < static_cast<uint32_t>(blockIdx.x)) {
        if ((hal::read_clock64() - wait_start) >= kTurnTimeoutCycles) {
            break;
        }
        hal::nanosleep_u32(250u);
    }

    // Warm the home L2 line into L2 and stabilize instruction cache
    for (int w = 0; w < 8; ++w) {
        val = hal::ld_global_cg_u64(buf + (val & 0ull));
        acc ^= val;
    }

    const int outer = std::max(1, num_probes / 4);
    for (int i = 0; i < outer; ++i) {
        CALIB_REP_4({
            const uint64_t* ptr = buf + (val & 0ull);
            const uint64_t c0 = hal::read_clock64();
            val = hal::ld_global_cg_u64(ptr);
            hal::st_shared_u64(s_addr, val);
            const uint64_t c1 = hal::read_clock64();
            const uint64_t dt = (c1 > c0) ? (c1 - c0) : 0ull;
            if (dt > 0ull && dt < min_lat) min_lat = dt;
            acc ^= val;
        })
    }
    hal::fence_acq_rel_gpu();
    hal::atom_acq_rel_gpu_add_u32(turn_token, 1u);

    out_sm_min_cycles[blockIdx.x] = static_cast<uint32_t>(min_lat == ~0ull ? 0ull : min_lat);
    out_smids[blockIdx.x] = hal::read_smid();
    hal::prevent_dce_u64(acc ^ s_dep ^ min_lat, sink);
}

// ============================================================================
// 3. Unloaded Bandwidth vs Concurrency (Little's Law In-Flight Bytes Sweep)
// ============================================================================

__global__ void probe_hbm_concurrency_bw_kernel(
    const uint4* __restrict__ buf, size_t n_vec4, int loops, uint32_t* sink) {
    const size_t tid = hal::global_thread_id();
    const size_t total_threads = hal::total_grid_threads();
    uint32_t acc = 0u;

    for (int r = 0; r < loops; ++r) {
        const size_t idx = (tid + static_cast<size_t>(r) * total_threads) % n_vec4;
        const uint4 v = hal::ld_global_cg_v4(buf + idx);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    hal::prevent_dce_u32(acc, sink);
}

// ============================================================================
// 4. Automatic Plateau Segmentation for Cache Hierarchy Detection
// ============================================================================

struct SweepPoint {
    size_t bytes = 0;
    double cycles = 0.0;
    double latency_ns = 0.0;
};

JsonValue detect_cache_levels_from_curve(const std::vector<SweepPoint>& curve) {
    JsonValue levels = JsonValue::array();
    if (curve.empty()) return levels;

    size_t seg_start = 0;
    int level_idx = 1;

    for (size_t i = 1; i < curve.size(); ++i) {
        std::vector<double> seg_vals;
        std::vector<double> seg_ns;
        for (size_t k = seg_start; k < i; ++k) {
            seg_vals.push_back(curve[k].cycles);
            seg_ns.push_back(curve[k].latency_ns);
        }
        std::sort(seg_vals.begin(), seg_vals.end());
        std::sort(seg_ns.begin(), seg_ns.end());
        const double seg_med = seg_vals[seg_vals.size() / 2];
        const double seg_med_ns = seg_ns[seg_ns.size() / 2];

        const bool jump_here =
            (curve[i].cycles > seg_med * 1.28) && ((curve[i].cycles - seg_med) > 15.0);
        const bool jump_confirmed =
            (i + 1 >= curve.size()) ||
            ((curve[i + 1].cycles > seg_med * 1.25) && ((curve[i + 1].cycles - seg_med) > 15.0));

        if (jump_here && jump_confirmed && (i - seg_start) >= 2) {
            JsonValue lv = JsonValue::object();
            lv["cache_level"] = "L" + std::to_string(level_idx);
            lv["approx_capacity_bytes"] = static_cast<uint64_t>(curve[i - 1].bytes);
            lv["approx_capacity_kb"] = static_cast<double>(curve[i - 1].bytes) / 1024.0;
            lv["hit_latency_cycles"] = seg_med;
            lv["hit_latency_ns"] = seg_med_ns;
            levels.push_back(std::move(lv));
            seg_start = i;
            ++level_idx;
        }
    }

    std::vector<double> tail_vals;
    std::vector<double> tail_ns;
    for (size_t k = seg_start; k < curve.size(); ++k) {
        tail_vals.push_back(curve[k].cycles);
        tail_ns.push_back(curve[k].latency_ns);
    }
    std::sort(tail_vals.begin(), tail_vals.end());
    std::sort(tail_ns.begin(), tail_ns.end());
    JsonValue mem_lv = JsonValue::object();
    mem_lv["cache_level"] = "HBM_Main_Memory";
    mem_lv["zero_load_latency_cycles"] = tail_vals[tail_vals.size() / 2];
    mem_lv["zero_load_latency_ns"] = tail_ns[tail_ns.size() / 2];
    levels.push_back(std::move(mem_lv));

    return levels;
}

template <CacheHintMode Hint>
SweepPoint run_sattolo_pchase_point(
    const DeviceContext& ctx, L2FlushController& l2_flusher,
    DeviceBuffer<uint64_t>& d_ring, DeviceBuffer<uint64_t>& d_cursor,
    size_t num_nodes, size_t stride_bytes,
    const BenchmarkConfig& cfg, DeviceBuffer<uint64_t>& d_clk_ns, DeviceBuffer<uint64_t>& d_sink) {
    const size_t safe_nodes = std::max<size_t>(16, num_nodes);
    const size_t stride_u64 = std::max<size_t>(1, stride_bytes / sizeof(uint64_t));
    const size_t working_bytes = safe_nodes * stride_bytes;

    // Build guaranteed single-cycle random Sattolo permutation on device (eliminates hardware
    // linear stream prefetcher leakage and stride/working-set GCD wrap-around).
    build_sattolo_u64_ring_on_device(
        d_ring.data(), safe_nodes, stride_u64,
        0x9e3779b97f4a7c15ull ^ (safe_nodes * 1315423911ull + stride_bytes));
    d_cursor.zero();

    // Populate cache lines properly before measuring:
    // - Small L1 rings (<= 512 KB): single-CTA pointer chase warms L1/L2 directly on SM 0.
    // - Larger rings (> 512 KB): if working set <= 2*L2, stream all nodes through L2 so L2-resident
    //   sets (e.g. 64 MB on B300 128 MB L2) stay 100% warm; if > 2*L2, flush L2 first so HBM reads
    //   hit cold DRAM instead of leftover cache lines.
    if (working_bytes <= (512ull << 10)) {
        const int warm_steps = static_cast<int>(
            std::min<size_t>(2048, std::max<size_t>(32, (safe_nodes + 31) / 32)));
        probe_global_pchase_kernel<Hint><<<1, 1>>>(
            d_ring.data(), warm_steps, d_cursor.data(), d_clk_ns.data(), d_sink.data());
        CUDA_CHECK(cudaDeviceSynchronize());
    } else if (working_bytes <= std::max<size_t>(128ull << 20, ctx.reported_l2_bytes() * 2ull)) {
        const int warm_blocks = std::min<int>(std::max(1, ctx.sm_count() * 4), 1024);
        warmup_pchase_ring_lines_kernel<<<warm_blocks, 256>>>(
            d_ring.data(), safe_nodes, stride_u64, d_sink.data());
        CUDA_CHECK(cudaDeviceSynchronize());
    } else {
        l2_flusher.flush();
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    constexpr int kStepsLo = 16;
    constexpr int kStepsHi = 80;
    constexpr double kDeltaLoads = static_cast<double>(kStepsHi - kStepsLo) * 32.0;

    auto st = run_calibrated_multi_metric<2>(cfg, [&]() -> std::array<double, 2> {
        uint64_t lo_pair[2] = {0, 0};
        uint64_t hi_pair[2] = {0, 0};
        probe_global_pchase_kernel<Hint><<<1, 1>>>(
            d_ring.data(), kStepsLo, d_cursor.data(), d_clk_ns.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(lo_pair, d_clk_ns.data(), 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        probe_global_pchase_kernel<Hint><<<1, 1>>>(
            d_ring.data(), kStepsHi, d_cursor.data(), d_clk_ns.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(hi_pair, d_clk_ns.data(), 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        const double cyc = (hi_pair[0] > lo_pair[0]) ? static_cast<double>(hi_pair[0] - lo_pair[0]) / kDeltaLoads : 0.0;
        const double ns = (hi_pair[1] > lo_pair[1]) ? static_cast<double>(hi_pair[1] - lo_pair[1]) / kDeltaLoads : 0.0;
        return {cyc, ns};
    });

    SweepPoint pt{};
    pt.bytes = working_bytes;
    pt.cycles = st.metrics[0].median;
    pt.latency_ns = st.metrics[1].median;
    return pt;
}

// Build randomized single-cycle page-walk ring in a single batched H2D copy via scatter kernel
double measure_tlb_span_cycles(
    DeviceBuffer<uint64_t>& d_arena, size_t num_pages, size_t page_stride_bytes,
    const BenchmarkConfig& cfg, DeviceBuffer<uint64_t>& d_clk_ns, DeviceBuffer<uint64_t>& d_sink) {
    const size_t stride_u64 = page_stride_bytes / sizeof(uint64_t);
    const std::vector<uint32_t> next_page = generate_sattolo_single_cycle(
        num_pages, 0x9e3779b97f4a7c15ull ^ (num_pages * 2654435761ull + page_stride_bytes));

    constexpr size_t kPageLineSlots = 32ull;
    for (size_t p = 0; p < num_pages; ++p) {
        const size_t np = next_page[p];
        const size_t curr_idx = p * stride_u64 + ((p % kPageLineSlots) * 16ull);
        const size_t next_idx = np * stride_u64 + ((np % kPageLineSlots) * 16ull);
        CUDA_CHECK(cudaMemcpy(
            d_arena.data() + curr_idx, &next_idx, sizeof(uint64_t), cudaMemcpyHostToDevice));
    }

    const int warm_steps = static_cast<int>((num_pages + 31) / 32) + 4;
    probe_global_pchase_kernel<CacheHintMode::kGlobalCg><<<1, 1>>>(
        d_arena.data(), warm_steps, nullptr, d_clk_ns.data(), d_sink.data());
    CUDA_CHECK(cudaDeviceSynchronize());

    constexpr int kLo = 16;
    constexpr int kHi = 64;
    constexpr double kDelta = static_cast<double>(kHi - kLo) * 32.0;

    auto st = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t c0 = 0, c1 = 0;
        probe_global_pchase_kernel<CacheHintMode::kGlobalCg><<<1, 1>>>(
            d_arena.data(), kLo, nullptr, d_clk_ns.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c0, d_clk_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        probe_global_pchase_kernel<CacheHintMode::kGlobalCg><<<1, 1>>>(
            d_arena.data(), kHi, nullptr, d_clk_ns.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c1, d_clk_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return (c1 > c0) ? static_cast<double>(c1 - c0) / kDelta : 0.0;
    });
    return st.median;
}

}  // namespace

JsonValue run_hierarchy_topology_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher) {
    if (cfg.verbose) {
        std::printf("\n=== [Memory 1/4] Cache/TLB Hierarchy, Sattolo P-Chase, Dual-L2 & Loaded Latency ===\n");
    }

    DeviceBuffer<uint64_t> d_clk_ns(4);
    DeviceBuffer<uint64_t> d_sink64(4);
    DeviceBuffer<uint32_t> d_sink32(4);
    d_clk_ns.zero();
    d_sink64.zero();
    d_sink32.zero();

    // Pre-build small Sattolo permutations for Shared (2048), DSMEM (1024), and Local (128) rings
    DeviceBuffer<uint32_t> d_sat_2048(2048);
    DeviceBuffer<uint32_t> d_sat_1024(1024);
    DeviceBuffer<uint32_t> d_sat_128(128);
    {
        auto h2048 = generate_sattolo_single_cycle(2048, 0x1111222233334444ull);
        auto h1024 = generate_sattolo_single_cycle(1024, 0x5555666677778888ull);
        auto h128 = generate_sattolo_single_cycle(128, 0x9999aaaabbbbccccull);
        CUDA_CHECK(cudaMemcpy(d_sat_2048.data(), h2048.data(), 2048 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sat_1024.data(), h1024.data(), 1024 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sat_128.data(), h128.data(), 128 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    JsonValue out = JsonValue::object();

    // ------------------------------------------------------------------------
    // 1. Adaptive Sattolo Pointer-Chasing Working Set Sweep (4 KB -> 512 MB / 4x L2)
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [Hierarchy] Adaptive Sattolo pointer-chasing working set sweep (4 KB -> 4x L2) ...\n");
    }
    const size_t max_ring_bytes = std::max<size_t>(
        cfg.quick_mode ? (256ull << 20) : (512ull << 20),
        static_cast<size_t>(4) * ctx.reported_l2_bytes());
    DeviceBuffer<uint64_t> d_ring(max_ring_bytes / sizeof(uint64_t));
    DeviceBuffer<uint64_t> d_cursor(1);
    d_cursor.zero();

    // Fine 6-step/octave candidate grid (~1.12x geometric spacing); AdaptiveSweeper probes
    // 1.5x–2x coarse grid first and automatically bisects L1->L2 and L2->HBM capacity cliffs.
    const std::vector<size_t> ws_candidates =
        build_aligned_geometric_grid(4096ull, max_ring_bytes, 6, 1024ull);

    AdaptiveSweepOptions ws_sweep_opts{};
    ws_sweep_opts.enabled = cfg.enable_adaptive_sweep;
    ws_sweep_opts.coarse_stride = cfg.enable_adaptive_sweep ? 4 : 3;
    ws_sweep_opts.max_refinement_depth = 3;
    ws_sweep_opts.second_diff_threshold = 0.25;
    ws_sweep_opts.rel_jump_threshold = 0.16;

    auto ws_sweep_res = run_adaptive_table_sweep(
        ws_candidates,
        ws_sweep_opts,
        [&](size_t bytes) -> SweepPoint {
            const size_t nodes = std::max<size_t>(32, bytes / 128ull);
            return run_sattolo_pchase_point<CacheHintMode::kGlobalCa>(
                ctx, l2_flusher, d_ring, d_cursor, nodes, 128ull, cfg, d_clk_ns, d_sink64);
        },
        [](const SweepPoint& p) { return static_cast<double>(p.bytes); },
        [](const SweepPoint& p) { return std::max(1.0, p.cycles); });

    const std::vector<SweepPoint>& ca_curve_pts = ws_sweep_res.points;
    JsonValue curve_json = JsonValue::array();
    for (const auto& pt : ca_curve_pts) {
        JsonValue row = JsonValue::object();
        row["working_set_bytes"] = static_cast<uint64_t>(pt.bytes);
        row["working_set_kb"] = static_cast<double>(pt.bytes) / 1024.0;
        row["latency_ca_cycles"] = pt.cycles;
        row["latency_ca_ns"] = pt.latency_ns;
        curve_json.push_back(std::move(row));
    }

    JsonValue auto_levels = detect_cache_levels_from_curve(ca_curve_pts);
    out["pointer_chase_ring_generator"] = "sattolo_single_cycle_random_permutation";
    out["pointer_chase_adaptive_meta"] = ws_sweep_res.metadata_to_json();
    out["pointer_chase_ca_curve"] = std::move(curve_json);
    out["auto_detected_cache_levels"] = auto_levels;

    // Cache-line / Sector Stride Sensitivity inside L1:
    // Keep node count >= 128 (`max(128, 16384 / s_bytes)`) so actual L1 footprint stays fixed
    // at 16 KB across all strides 16B..512B (span <= 64 KB, 100% L1-resident, zero GCD wrap-around!).
    JsonValue stride_probe = JsonValue::array();
    for (size_t s_bytes : {16ull, 32ull, 64ull, 128ull, 256ull, 512ull}) {
        const size_t num_nodes = std::max<size_t>(128, 16384ull / s_bytes);
        const SweepPoint sp = run_sattolo_pchase_point<CacheHintMode::kGlobalCa>(
            ctx, l2_flusher, d_ring, d_cursor, num_nodes, s_bytes, cfg, d_clk_ns, d_sink64);
        JsonValue row = JsonValue::object();
        row["stride_bytes"] = static_cast<uint64_t>(s_bytes);
        row["ring_nodes_visited"] = static_cast<uint64_t>(num_nodes);
        row["virtual_span_bytes"] = static_cast<uint64_t>(num_nodes * s_bytes);
        row["l1_pchase_cycles"] = sp.cycles;
        stride_probe.push_back(std::move(row));
    }
    out["l1_sector_and_line_stride_probe"] = std::move(stride_probe);

    // ------------------------------------------------------------------------
    // 2. Dual-L2 Partition Asymmetry Probe (Near vs Far Xbar L2 Partition)
    // ------------------------------------------------------------------------
    JsonValue l2_numa = JsonValue::object();
    if (cfg.verbose) {
        std::printf("  [Hierarchy] Probing L2 partition latency distribution (Near vs Far Xbar) ...\n");
    }
    {
        constexpr int kNumProbes = 512;
        constexpr size_t kStrideBytes = 16384;  // 16 KB spacing -> 8 MB span inside L2
        const size_t stride_u64 = kStrideBytes / sizeof(uint64_t);

        build_sattolo_u64_ring_on_device(d_ring.data(), kNumProbes, stride_u64, 0xabcdef0123456789ull);
        probe_global_pchase_kernel<CacheHintMode::kGlobalCg><<<1, 1>>>(
            d_ring.data(), 32, nullptr, d_clk_ns.data(), d_sink64.data());
        CUDA_CHECK(cudaDeviceSynchronize());

        DeviceBuffer<uint32_t> d_lats(kNumProbes);
        DeviceBuffer<uint32_t> d_ovh(1);
        probe_clock_overhead_kernel<<<1, 1>>>(d_ovh.data(), d_sink64.data());
        probe_l2_per_line_latencies_kernel<<<1, 1>>>(
            d_ring.data(), stride_u64, kNumProbes, d_lats.data(), d_sink64.data());
        CUDA_CHECK(cudaDeviceSynchronize());

        uint32_t ovh = 0;
        std::vector<uint32_t> h_lats(kNumProbes);
        CUDA_CHECK(cudaMemcpy(&ovh, d_ovh.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_lats.data(), d_lats.data(), kNumProbes * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        std::vector<double> adj;
        adj.reserve(kNumProbes);
        for (uint32_t raw : h_lats) {
            const double v = (raw > ovh) ? static_cast<double>(raw - ovh) : static_cast<double>(raw);
            if (v < 600.0) adj.push_back(v);
        }
        std::sort(adj.begin(), adj.end());

        if (adj.size() >= 16) {
            const double p20 = adj[adj.size() * 20 / 100];
            const double p50 = adj[adj.size() * 50 / 100];
            const double p80 = adj[adj.size() * 80 / 100];
            const double delta = p80 - p20;
            l2_numa["near_l2_partition_p20_cycles"] = p20;
            l2_numa["median_l2_cycles"] = p50;
            l2_numa["far_l2_partition_p80_cycles"] = p80;
            l2_numa["cross_xbar_penalty_cycles"] = delta;
            l2_numa["dual_partition_asymmetry_detected"] = (delta > 20.0);
        }

        // Multi-SM cross-die L2 latency asymmetry probe (for dual-die Blackwell NV-HBI)
        const int n_sms = std::max(1, ctx.sm_count());
        DeviceBuffer<uint32_t> d_turn_token(1);
        d_turn_token.zero();
        DeviceBuffer<uint32_t> d_sm_lats(n_sms);
        DeviceBuffer<uint32_t> d_smids(n_sms);
        probe_l2_multism_die_asymmetry_kernel<<<n_sms, 32>>>(
            d_ring.data(), 64, d_turn_token.data(), d_sm_lats.data(), d_smids.data(), d_sink64.data());
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint32_t> h_sm_lats(n_sms);
        CUDA_CHECK(cudaMemcpy(h_sm_lats.data(), d_sm_lats.data(), n_sms * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::vector<double> sm_adj;
        sm_adj.reserve(n_sms);
        for (uint32_t raw : h_sm_lats) {
            if (raw == 0u) continue;
            const double v = (raw > ovh) ? static_cast<double>(raw - ovh) : static_cast<double>(raw);
            if (v > 0.0 && v < 600.0) sm_adj.push_back(v);
        }
        std::sort(sm_adj.begin(), sm_adj.end());
        if (sm_adj.size() >= 4) {
            const double sm_p10 = sm_adj[sm_adj.size() * 10 / 100];
            const double sm_p50 = sm_adj[sm_adj.size() * 50 / 100];
            const double sm_p90 = sm_adj[sm_adj.size() * 90 / 100];
            l2_numa["multism_l2_p10_cycles"] = sm_p10;
            l2_numa["multism_l2_p50_cycles"] = sm_p50;
            l2_numa["multism_l2_p90_cycles"] = sm_p90;
            l2_numa["multism_cross_die_spread_cycles"] = sm_p90 - sm_p10;
        } else {
            l2_numa["multism_cross_die_spread_cycles"] = 0.0;
        }
        out["l2_partition_asymmetry"] = l2_numa;
    }

    // ------------------------------------------------------------------------
    // 3. Special Memory Spaces & Cache Modifiers Comparison
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [Hierarchy] Probing Shared, Constant, Local Spill, Cache Hints & DSMEM ...\n");
    }
    JsonValue paths = JsonValue::object();

    // Shared memory Sattolo pointer-chase latency
    double smem_hit_cyc = 0.0;
    {
        constexpr int kLo = 16, kHi = 80;
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_shared_pchase_kernel<<<1, hal::kWaveSize>>>(
                d_sat_2048.data(), kLo, d_clk_ns.data(), d_sink32.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_shared_pchase_kernel<<<1, hal::kWaveSize>>>(
                d_sat_2048.data(), kHi, d_clk_ns.data(), d_sink32.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) / ((kHi - kLo) * 64.0) : 0.0;
        });
        smem_hit_cyc = st.median;
        paths["shared_mem_hit_cycles"] = smem_hit_cyc;
    }

    paths["ld_global_ca_l1_hit_cycles"] =
        run_sattolo_pchase_point<CacheHintMode::kGlobalCa>(
            ctx, l2_flusher, d_ring, d_cursor, 128, 128, cfg, d_clk_ns, d_sink64).cycles;
    paths["ld_global_cg_l2_hit_cycles"] =
        run_sattolo_pchase_point<CacheHintMode::kGlobalCg>(
            ctx, l2_flusher, d_ring, d_cursor, (4ull << 20) / 128ull, 128, cfg, d_clk_ns, d_sink64).cycles;
    paths["ld_global_cs_l2_hit_cycles"] =
        run_sattolo_pchase_point<CacheHintMode::kGlobalCs>(
            ctx, l2_flusher, d_ring, d_cursor, (4ull << 20) / 128ull, 128, cfg, d_clk_ns, d_sink64).cycles;
    paths["ld_global_nc_l1tex_hit_cycles"] =
        run_sattolo_pchase_point<CacheHintMode::kGlobalNc>(
            ctx, l2_flusher, d_ring, d_cursor, 128, 128, cfg, d_clk_ns, d_sink64).cycles;

    // Constant memory uniform vs full-wave divergent latency
    {
        std::vector<uint32_t> h_const = generate_sattolo_single_cycle(4096, 0x13579bdf2468ace0ull);
        CUDA_CHECK(cudaMemcpyToSymbol(g_const_lut, h_const.data(), sizeof(uint32_t) * 4096));

        auto measure_const = [&](auto div_tag) -> double {
            constexpr bool Div = decltype(div_tag)::value;
            constexpr int kLo = 16, kHi = 64;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_constant_mem_kernel<Div><<<1, hal::kWaveSize>>>(kLo, d_clk_ns.data(), d_sink32.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_constant_mem_kernel<Div><<<1, hal::kWaveSize>>>(kHi, d_clk_ns.data(), d_sink32.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? static_cast<double>(c1 - c0) / ((kHi - kLo) * 64.0) : 0.0;
            });
            return st.median;
        };
        const double u_cyc = measure_const(std::false_type{});
        const double d_cyc = measure_const(std::true_type{});
        paths["const_uniform_broadcast_cycles"] = u_cyc;
        paths["const_wave_divergent_cycles"] = d_cyc;
        paths["const_32way_divergent_cycles"] = d_cyc;
        paths["const_divergence_penalty_ratio"] = (u_cyc > 1e-6) ? (d_cyc / u_cyc) : 1.0;
    }

    // Local memory spill (L1-resident 1-thread vs L1-overflow 512-thread per SM)
    {
        auto measure_local = [&](int blocks, int threads) -> double {
            constexpr int kLo = 8, kHi = 32;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_local_mem_spill_kernel<<<blocks, threads>>>(
                    d_sat_128.data(), kLo, d_clk_ns.data(), d_sink32.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_local_mem_spill_kernel<<<blocks, threads>>>(
                    d_sat_128.data(), kHi, d_clk_ns.data(), d_sink32.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? static_cast<double>(c1 - c0) / ((kHi - kLo) * 32.0) : 0.0;
            });
            return st.median;
        };
        paths["local_mem_spill_l1_hit_cycles"] = measure_local(1, 1);
        paths["local_mem_spill_l1_overflow_cycles"] = measure_local(ctx.sm_count(), 512);
    }

    // Hopper / Blackwell Cluster DSMEM SM-to-SM Latency (Cluster Size = 2 and 4)
#if !CALIB_BACKEND_METAX_MACA && defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
    if (ctx.supports_cluster_dsmem()) {
        auto measure_dsmem = [&](unsigned int cluster_sz) -> double {
            cudaLaunchConfig_t launch_cfg{};
            launch_cfg.gridDim = dim3(cluster_sz, 1, 1);
            launch_cfg.blockDim = dim3(hal::kWaveSize, 1, 1);
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeClusterDimension;
            attr.val.clusterDim.x = cluster_sz;
            attr.val.clusterDim.y = 1;
            attr.val.clusterDim.z = 1;
            launch_cfg.attrs = &attr;
            launch_cfg.numAttrs = 1;

            constexpr int kLo = 16, kHi = 64;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                CUDA_CHECK(cudaLaunchKernelEx(
                    &launch_cfg, probe_cluster_dsmem_pchase_kernel,
                    d_sat_1024.data(), kLo, d_clk_ns.data(), d_sink32.data()));
                CUDA_CHECK(cudaMemcpy(&c0, d_clk_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaLaunchKernelEx(
                    &launch_cfg, probe_cluster_dsmem_pchase_kernel,
                    d_sat_1024.data(), kHi, d_clk_ns.data(), d_sink32.data()));
                CUDA_CHECK(cudaMemcpy(&c1, d_clk_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? static_cast<double>(c1 - c0) / ((kHi - kLo) * 32.0) : 0.0;
            });
            return st.median;
        };
        paths["hopper_dsmem_cluster2_remote_sm_cycles"] = measure_dsmem(2);
        paths["hopper_dsmem_cluster4_remote_sm_cycles"] = measure_dsmem(4);
    }
#endif
    out["memory_paths_latency"] = paths;

    // Release `d_ring` before allocating large TLB / Loaded-Latency arenas
    d_ring = DeviceBuffer<uint64_t>();

    // ------------------------------------------------------------------------
    // 4. Multi-level TLB Reach & Page-Walk Penalty Sweep
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [Hierarchy] Probing TLB reach & page-walk latency (64KB & 2MB strides) ...\n");
    }
    const size_t max_tlb_arena = std::min<size_t>(
        cfg.quick_mode ? (1ull << 30) : (2ull << 30),
        std::max<size_t>(64ull << 20, ctx.prop.totalGlobalMem / 4));
    DeviceBuffer<uint64_t> d_tlb_arena(max_tlb_arena / sizeof(uint64_t));

    JsonValue tlb_64k = JsonValue::array();
    for (size_t np : {8ull, 16ull, 32ull, 64ull, 128ull, 256ull, 512ull, 1024ull, 2048ull, 4096ull, 8192ull}) {
        const size_t span = np * (64ull << 10);
        if (span + (64ull << 10) > max_tlb_arena) break;
        JsonValue row = JsonValue::object();
        row["pages_touched"] = static_cast<uint64_t>(np);
        row["virtual_span_mb"] = static_cast<double>(span) / (1024.0 * 1024.0);
        row["l2_hot_pchase_cycles"] =
            measure_tlb_span_cycles(d_tlb_arena, np, 64ull << 10, cfg, d_clk_ns, d_sink64);
        tlb_64k.push_back(std::move(row));
    }

    JsonValue tlb_2m = JsonValue::array();
    for (size_t np : {8ull, 16ull, 32ull, 64ull, 128ull, 256ull, 512ull, 960ull}) {
        const size_t span = np * (2ull << 20);
        if (span + (2ull << 20) > max_tlb_arena) break;
        JsonValue row = JsonValue::object();
        row["pages_touched"] = static_cast<uint64_t>(np);
        row["virtual_span_mb"] = static_cast<double>(span) / (1024.0 * 1024.0);
        row["l2_hot_pchase_cycles"] =
            measure_tlb_span_cycles(d_tlb_arena, np, 2ull << 20, cfg, d_clk_ns, d_sink64);
        tlb_2m.push_back(std::move(row));
    }
    d_tlb_arena = DeviceBuffer<uint64_t>();

    JsonValue tlb_obj = JsonValue::object();
    tlb_obj["stride_64kb_sweep"] = std::move(tlb_64k);
    tlb_obj["stride_2mb_sweep"] = std::move(tlb_2m);
    out["tlb_hierarchy_probe"] = std::move(tlb_obj);

    // ------------------------------------------------------------------------
    // 5. HBM Bandwidth vs In-Flight Concurrency (Little's Law Curve)
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [Hierarchy] Sweeping HBM bandwidth saturation vs active waves (Little's Law) ...\n");
    }
    const size_t hbm_buf_bytes = std::max<size_t>(256ull << 20, 4ull * ctx.reported_l2_bytes());
    DeviceBuffer<uint4> d_hbm(hbm_buf_bytes / sizeof(uint4));
    d_hbm.zero();

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    struct LittlePoint {
        int total_waves;
        size_t inflight_bytes_16b_per_thread;
        double bw_gbps;
    };
    std::vector<LittlePoint> little_pts;

    const int ws = static_cast<int>(hal::kWaveSize);
    const std::vector<std::pair<int, int>> grid_configs = {
        {1, ws},
        {4, ws},
        {16, 2 * ws},
        {std::max(1, ctx.sm_count() / 2), 4 * ws},
        {ctx.sm_count(), 4 * ws},
        {ctx.sm_count(), 8 * ws},
        {ctx.sm_count() * 2, 8 * ws},
        {ctx.sm_count() * 4, 8 * ws},
        {ctx.sm_count() * 8, 8 * ws}
    };

    double peak_bw = 0.0;
    for (const auto& gc : grid_configs) {
        const int blocks = std::max(1, gc.first);
        const int threads = std::min(1024, gc.second);
        const int total_waves = (blocks * threads) / ws;
        const size_t total_threads = static_cast<size_t>(blocks) * threads;
        const int loops = static_cast<int>(std::clamp<size_t>(
            (128ull << 20) / (total_threads * 16ull), 4ull, 4096ull));
        const double bytes_moved = static_cast<double>(total_threads) * loops * 16.0;

        auto st = run_calibrated_metric(cfg, [&]() -> double {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            probe_hbm_concurrency_bw_kernel<<<blocks, threads>>>(
                d_hbm.data(), d_hbm.size(), loops, d_sink32.data());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms > 0.0f) ? (bytes_moved / (ms * 1e-3)) * 1e-9 : 0.0;
        });
        peak_bw = std::max(peak_bw, st.median);
        little_pts.push_back(LittlePoint{total_waves, total_threads * 16ull, st.median});
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    size_t min_bytes_50pct = 0;
    size_t min_bytes_90pct = 0;
    size_t min_bytes_95pct = 0;
    JsonValue little_json = JsonValue::array();
    for (const auto& lp : little_pts) {
        if (min_bytes_50pct == 0 && lp.bw_gbps >= 0.50 * peak_bw) {
            min_bytes_50pct = lp.inflight_bytes_16b_per_thread;
        }
        if (min_bytes_90pct == 0 && lp.bw_gbps >= 0.90 * peak_bw) {
            min_bytes_90pct = lp.inflight_bytes_16b_per_thread;
        }
        if (min_bytes_95pct == 0 && lp.bw_gbps >= 0.95 * peak_bw) {
            min_bytes_95pct = lp.inflight_bytes_16b_per_thread;
        }
        JsonValue row = JsonValue::object();
        row["active_warps_chipwide"] = lp.total_waves;
        row["nominal_inflight_bytes"] = static_cast<uint64_t>(lp.inflight_bytes_16b_per_thread);
        row["achieved_hbm_bw_gbps"] = lp.bw_gbps;
        little_json.push_back(std::move(row));
    }

    JsonValue sat = JsonValue::object();
    sat["peak_hbm_read_bw_gbps"] = peak_bw;
    sat["half_bandwidth_inflight_bytes_v_half"] = static_cast<uint64_t>(min_bytes_50pct);
    sat["min_inflight_bytes_for_90pct_bw"] = static_cast<uint64_t>(min_bytes_90pct);
    sat["min_inflight_bytes_for_95pct_bw"] = static_cast<uint64_t>(min_bytes_95pct);
    sat["concurrency_curve"] = std::move(little_json);
    out["hbm_littles_law_saturation"] = sat;

    // ------------------------------------------------------------------------
    // 6. Simultaneous Loaded Latency vs HBM Bandwidth Utilization (Spec 3.2.4)
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [Hierarchy] Measuring Simultaneous Loaded Latency under HBM traffic stress ...\n");
    }
    JsonValue loaded_lat_obj = JsonValue::object();
    {
        const size_t bg_bytes = std::max<size_t>(128ull << 20, 3ull * ctx.reported_l2_bytes());
        DeviceBuffer<uint4> d_bg_dst(bg_bytes / sizeof(uint4));
        d_bg_dst.zero();

        const size_t fg_ring_bytes = std::max<size_t>(256ull << 20, 4ull * ctx.reported_l2_bytes());
        DeviceBuffer<uint64_t> d_fg_ring(fg_ring_bytes / sizeof(uint64_t));
        DeviceBuffer<uint64_t> d_fg_cursor(1);
        d_fg_cursor.zero();
        const size_t fg_nodes = fg_ring_bytes / 128ull;
        build_sattolo_u64_ring_on_device(d_fg_ring.data(), fg_nodes, 128ull / sizeof(uint64_t), 0xfeedfacecafebeefull);

        cudaStream_t fg_stream = 0;
        CUDA_CHECK(cudaStreamCreateWithFlags(&fg_stream, cudaStreamNonBlocking));
        BackgroundStressController stress_ctrl;

        const int sm = std::max(2, ctx.sm_count());
        const std::vector<int> bg_block_sweep = {
            0,
            std::max(1, sm / 8),
            std::max(1, sm / 4),
            std::max(1, sm / 2),
            std::max(1, sm - 2),
            std::max(1, (sm * 3) / 2 - 2),
            std::max(1, sm * 2 - 2)
        };

        constexpr int kChaseSteps = 96;  // 96 * 32 = 3072 cold HBM hops per measurement
        constexpr double kTotalHops = static_cast<double>(kChaseSteps) * 32.0;

        double unloaded_cyc = 0.0, unloaded_ns = 0.0;
        double max_loaded_cyc = 0.0, max_loaded_ns = 0.0, max_bg_bw = 0.0;
        JsonValue loaded_curve = JsonValue::array();

        for (int bg_blocks : bg_block_sweep) {
            auto st = run_calibrated_multi_metric<3>(cfg, [&]() -> std::array<double, 3> {
                if (bg_blocks > 0) {
                    stress_ctrl.start_hbm_rw_stream(
                        d_hbm.data(), d_bg_dst.data(),
                        std::min(d_hbm.size(), d_bg_dst.size()),
                        bg_blocks, 256);
                } else {
                    l2_flusher.flush(fg_stream);
                }
                probe_global_pchase_kernel<CacheHintMode::kGlobalCg><<<1, 1, 0, fg_stream>>>(
                    d_fg_ring.data(), kChaseSteps, d_fg_cursor.data(), d_clk_ns.data(), d_sink64.data());
                CUDA_CHECK(cudaStreamSynchronize(fg_stream));

                BackgroundStressMetrics bgm{};
                if (bg_blocks > 0) {
                    bgm = stress_ctrl.stop();
                }

                uint64_t pair[2] = {0, 0};
                CUDA_CHECK(cudaMemcpy(pair, d_clk_ns.data(), 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return {
                    static_cast<double>(pair[0]) / kTotalHops,
                    static_cast<double>(pair[1]) / kTotalHops,
                    bgm.achieved_hbm_bw_gbps
                };
            });

            const double cyc = st.metrics[0].median;
            const double ns = st.metrics[1].median;
            const double bg_bw = st.metrics[2].median;
            if (bg_blocks == 0) {
                unloaded_cyc = cyc;
                unloaded_ns = ns;
            }
            max_loaded_cyc = std::max(max_loaded_cyc, cyc);
            max_loaded_ns = std::max(max_loaded_ns, ns);
            max_bg_bw = std::max(max_bg_bw, bg_bw);

            JsonValue row = JsonValue::object();
            row["background_stress_blocks"] = bg_blocks;
            row["background_achieved_hbm_bw_gbps"] = bg_bw;
            row["foreground_pchase_latency_cycles"] = cyc;
            row["foreground_pchase_latency_ns"] = ns;
            row["latency_inflation_vs_unloaded"] = (unloaded_cyc > 1e-6) ? (cyc / unloaded_cyc) : 1.0;
            loaded_curve.push_back(std::move(row));
        }

        CUDA_CHECK(cudaStreamDestroy(fg_stream));

        loaded_lat_obj["unloaded_hbm_latency_cycles"] = unloaded_cyc;
        loaded_lat_obj["unloaded_hbm_latency_ns"] = unloaded_ns;
        loaded_lat_obj["max_loaded_hbm_latency_cycles"] = max_loaded_cyc;
        loaded_lat_obj["max_loaded_hbm_latency_ns"] = max_loaded_ns;
        loaded_lat_obj["peak_concurrent_background_hbm_gbps"] = max_bg_bw;
        loaded_lat_obj["max_loaded_latency_multiplier"] =
            (unloaded_cyc > 1e-6) ? (max_loaded_cyc / unloaded_cyc) : 1.0;
        loaded_lat_obj["curve"] = std::move(loaded_curve);
    }
    out["loaded_latency_vs_bandwidth"] = loaded_lat_obj;

    // ------------------------------------------------------------------------
    // 7. Build Spec 7.2 `detected_hierarchy` Summary Object
    // ------------------------------------------------------------------------
    JsonValue det = JsonValue::object();
    {
        const auto& lv_arr = auto_levels.as_array();
        JsonValue l1_j = JsonValue::object();
        JsonValue l2_j = JsonValue::object();
        JsonValue hbm_j = JsonValue::object();

        if (!lv_arr.empty() && lv_arr[0].find("approx_capacity_bytes")) {
            l1_j["capacity_per_sm_bytes"] = lv_arr[0].find("approx_capacity_bytes")->as_uint64();
            l1_j["line_size_bytes"] = 128;
            l1_j["sector_size_bytes"] = 32;
            l1_j["hit_latency_cycles"] = lv_arr[0].find("hit_latency_cycles")->as_double();
        } else {
            l1_j["hit_latency_cycles"] = paths.find("ld_global_ca_l1_hit_cycles")->as_double();
        }

        if (lv_arr.size() >= 3 && lv_arr[1].find("approx_capacity_bytes")) {
            l2_j["total_capacity_bytes"] = lv_arr[1].find("approx_capacity_bytes")->as_uint64();
            l2_j["hit_latency_cycles"] = lv_arr[1].find("hit_latency_cycles")->as_double();
        } else {
            l2_j["total_capacity_bytes"] = static_cast<uint64_t>(ctx.reported_l2_bytes());
            l2_j["hit_latency_cycles"] = paths.find("ld_global_cg_l2_hit_cycles")->as_double();
        }
        if (const auto* near_p = l2_numa.find("near_l2_partition_p20_cycles")) {
            l2_j["near_partition_hit_cycles"] = near_p->as_double();
            l2_j["far_partition_hit_cycles"] = l2_numa.find("far_l2_partition_p80_cycles")->as_double();
            l2_j["partition_count"] = l2_numa.find("dual_partition_asymmetry_detected")->as_bool() ? 2 : 1;
        }

        hbm_j["unloaded_latency_cycles"] =
            loaded_lat_obj.find("unloaded_hbm_latency_cycles")->as_double();
        hbm_j["unloaded_latency_ns"] =
            loaded_lat_obj.find("unloaded_hbm_latency_ns")->as_double();
        hbm_j["max_loaded_latency_cycles"] =
            loaded_lat_obj.find("max_loaded_hbm_latency_cycles")->as_double();
        hbm_j["sustained_peak_read_bw_gbps"] = peak_bw;
        hbm_j["min_inflight_bytes_for_95pct_bw"] = static_cast<uint64_t>(min_bytes_95pct);

        JsonValue smem_j = JsonValue::object();
        smem_j["hit_latency_cycles"] = smem_hit_cyc;
        smem_j["max_per_sm_bytes"] = static_cast<uint64_t>(ctx.max_smem_per_sm());
        smem_j["num_banks"] = static_cast<int>(hal::kWaveSize);

        det["l1_data_cache"] = std::move(l1_j);
        det["l2_cache"] = std::move(l2_j);
        det["hbm_main_memory"] = std::move(hbm_j);
        det["shared_memory"] = std::move(smem_j);
    }
    out["detected_hierarchy"] = std::move(det);

    return out;
}

}  // namespace memory
}  // namespace gpucalib
