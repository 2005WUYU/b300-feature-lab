#include "05_consistency_atomics/consistency_atomics_bench.cuh"
#include "core/adaptive_sweeper.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

namespace gpucalib {
namespace consistency {

namespace {

// ============================================================================
// Scenario 1: Single-Unit Atomic Baseline (1 SM, 1 Thread, Zero Contention)
// ============================================================================

enum class SingleAtomicKind : int {
    kAtomAddU32 = 0,
    kRedAddU32,
    kAtomAddU64,
    kAtomAddF32,
    kRedAddF32,
    kAtomAddF16x2,
    kRedAddF16x2,
    kAtomAddBf16x2,
    kRedAddBf16x2,
    kAtomAddF64,
    kAtomCasB32,
    kAtomCasB64,
    kSharedAtomAddU32,
    kSharedRedAddU32
};

template <SingleAtomicKind Kind, bool DependentRtt>
__global__ void probe_single_unit_atomic_kernel(
    uint64_t* __restrict__ g_buf, int iters, uint64_t* out_cycles, uint32_t* sink) {
    __shared__ uint32_t s_buf[64];
    s_buf[threadIdx.x & 63u] = 0u;
    hal::cta_barrier();

    const uint32_t s_addr = hal::cvta_smem_u32(&s_buf[0]);
    uint32_t* g_u32 = reinterpret_cast<uint32_t*>(g_buf);
    float* g_f32 = reinterpret_cast<float*>(g_buf);
    double* g_f64 = reinterpret_cast<double*>(g_buf);

    const uint32_t zero_mask = hal::opaque_zero_u32(sink + 1);
    uint32_t dep_u32 = 0u;
    uint64_t dep_u64 = 0ull;
    float dep_f32 = 0.0f;
    double dep_f64 = 0.0;

    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    if (threadIdx.x == 0u) {
        uint32_t step_cnt = 0u;
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            CALIB_REP_32({
                ++step_cnt;
                const size_t slot = DependentRtt ? static_cast<size_t>(dep_u32)
                                                 : static_cast<size_t>(step_cnt & 1023u) * 32ull;

                if constexpr (Kind == SingleAtomicKind::kAtomAddU32) {
                    const uint32_t ret = hal::atom_global_add_u32(g_u32 + slot, 1u);
                    if constexpr (DependentRtt) dep_u32 = ret & zero_mask;
                    else dep_u32 ^= ret;
                } else if constexpr (Kind == SingleAtomicKind::kRedAddU32) {
                    hal::red_global_add_u32(g_u32 + slot, 1u);
                } else if constexpr (Kind == SingleAtomicKind::kAtomAddU64) {
                    const uint64_t ret = hal::atom_global_add_u64(g_buf + slot, 1ull);
                    if constexpr (DependentRtt) dep_u32 = static_cast<uint32_t>(ret) & zero_mask;
                    else dep_u64 ^= ret;
                } else if constexpr (Kind == SingleAtomicKind::kAtomAddF32) {
                    const float ret = hal::atom_global_add_f32(g_f32 + slot, 1.0f);
                    if constexpr (DependentRtt) dep_u32 = hal::bitcast_f32_to_u32(ret) & zero_mask;
                    else dep_f32 += ret;
                } else if constexpr (Kind == SingleAtomicKind::kRedAddF32) {
                    hal::red_global_add_f32(g_f32 + slot, 1.0f);
                } else if constexpr (Kind == SingleAtomicKind::kAtomAddF16x2) {
                    const uint32_t ret = hal::atom_global_add_f16x2(g_u32 + slot, 0x3c003c00u);
                    if constexpr (DependentRtt) dep_u32 = ret & zero_mask;
                    else dep_u32 ^= ret;
                } else if constexpr (Kind == SingleAtomicKind::kRedAddF16x2) {
                    hal::red_global_add_f16x2(g_u32 + slot, 0x3c003c00u);
                } else if constexpr (Kind == SingleAtomicKind::kAtomAddBf16x2) {
                    const uint32_t ret = hal::atom_global_add_bf16x2(g_u32 + slot, 0x3f803f80u);
                    if constexpr (DependentRtt) dep_u32 = ret & zero_mask;
                    else dep_u32 ^= ret;
                } else if constexpr (Kind == SingleAtomicKind::kRedAddBf16x2) {
                    hal::red_global_add_bf16x2(g_u32 + slot, 0x3f803f80u);
                } else if constexpr (Kind == SingleAtomicKind::kAtomAddF64) {
                    const double ret = hal::atom_global_add_f64(g_f64 + slot, 1.0);
                    if constexpr (DependentRtt) dep_u32 = hal::low_u32_from_f64(ret) & zero_mask;
                    else dep_f64 += ret;
                } else if constexpr (Kind == SingleAtomicKind::kAtomCasB32) {
                    const uint32_t ret = hal::atom_global_cas_b32(g_u32 + slot, dep_u32, dep_u32 + 1u);
                    if constexpr (DependentRtt) dep_u32 = ret & zero_mask;
                    else dep_u32 ^= ret;
                } else if constexpr (Kind == SingleAtomicKind::kAtomCasB64) {
                    const uint64_t ret = hal::atom_global_cas_b64(g_buf + slot, dep_u64, dep_u64 + 1ull);
                    if constexpr (DependentRtt) dep_u32 = static_cast<uint32_t>(ret) & zero_mask;
                    else dep_u64 ^= ret;
                } else if constexpr (Kind == SingleAtomicKind::kSharedAtomAddU32) {
                    const uint32_t sa = s_addr + (DependentRtt ? (dep_u32) : 0u);
                    const uint32_t ret = hal::atom_shared_add_u32(sa, 1u);
                    if constexpr (DependentRtt) dep_u32 = ret & zero_mask;
                    else dep_u32 ^= ret;
                } else if constexpr (Kind == SingleAtomicKind::kSharedRedAddU32) {
                    hal::red_shared_add_u32(s_addr, 1u);
                }
            })
        }
        s_buf[0] = dep_u32 ^ static_cast<uint32_t>(dep_u64) ^
                   hal::bitcast_f32_to_u32(dep_f32) ^ hal::low_u32_from_f64(dep_f64);
    }

    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    if (threadIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(s_buf[0], sink);
    }
}

// ============================================================================
// Scenario 2: Concurrent Non-Colliding Atomics (Full-Chip Distinct Addresses)
// ============================================================================

enum class ConcurrentAtomicOp : int {
    kAtomAddU32 = 0,
    kRedAddU32,
    kAtomAddF32,
    kRedAddF32,
    kRedAddF16x2,
    kRedAddBf16x2,
    kAtomCasB32
};

template <ConcurrentAtomicOp Op, int AddressLayout>
__global__ void probe_concurrent_uncontended_atomic_kernel(
    uint32_t* __restrict__ g_buf, size_t mask_words, int loops, uint32_t* sink) {
    const size_t gid = hal::global_thread_id();
    const size_t total_threads = hal::total_grid_threads();
    const uint32_t lane = hal::lane_id();
    uint32_t acc = 0u;

    for (int r = 0; r < loops; ++r) {
        const size_t logical_id = gid + static_cast<size_t>(r) * total_threads;
        size_t word_idx = logical_id & mask_words;
        if constexpr (AddressLayout == 1) {
            // 37 is coprime with powers of two -> visits distinct cache lines without collision
            word_idx = ((logical_id * 37ull) * 64ull + lane) & mask_words;
        } else if constexpr (AddressLayout == 2) {
            // Step by 64 KiB between waves. On returning to row zero,
            // advance one wave-width column instead of overwriting old words.
            const size_t rows = (mask_words + 1) / 16384u;
            const size_t wave = logical_id >> hal::kWaveLog2;
            word_idx = (wave % rows) * 16384u + (wave / rows) * hal::kWaveSize + lane;
        }

        uint32_t* p_u32 = g_buf + word_idx;
        float* p_f32 = reinterpret_cast<float*>(p_u32);

        if constexpr (Op == ConcurrentAtomicOp::kAtomAddU32) {
            acc ^= hal::atom_global_add_u32(p_u32, 1u);
        } else if constexpr (Op == ConcurrentAtomicOp::kRedAddU32) {
            hal::red_global_add_u32(p_u32, 1u);
        } else if constexpr (Op == ConcurrentAtomicOp::kAtomAddF32) {
            acc ^= hal::bitcast_f32_to_u32(hal::atom_global_add_f32(p_f32, 1.0f));
        } else if constexpr (Op == ConcurrentAtomicOp::kRedAddF32) {
            hal::red_global_add_f32(p_f32, 1.0f);
        } else if constexpr (Op == ConcurrentAtomicOp::kRedAddF16x2) {
            hal::red_global_add_f16x2(p_u32, 0x3c003c00u);
        } else if constexpr (Op == ConcurrentAtomicOp::kRedAddBf16x2) {
            hal::red_global_add_bf16x2(p_u32, 0x3f803f80u);
        } else if constexpr (Op == ConcurrentAtomicOp::kAtomCasB32) {
            acc ^= hal::atom_global_cas_b32(p_u32, 0u, 1u);
        }
    }
    hal::prevent_dce_u32(acc, sink);
}

// ============================================================================
// Scenario 3: Address Collision & Hotspot Contention
// ============================================================================

enum class CollisionImpl : int {
    kRawPtxAtomAddF32 = 0,     // Disables compiler wave pre-aggregation
    kRawPtxRedAddF32,          // Hardware fire-and-forget reduction under collision
    kRawPtxAtomCasB32,         // Non-reducible CAS under collision
    kCompilerAtomicAddF32,     // Standard C++ atomicAdd (allows compiler match/redux optimization)
    kSharedRawPtxAtomAddU32    // Shared Memory atomic unit lock contention
};

template <CollisionImpl Impl>
__global__ void probe_intrawarp_collision_kernel(
    float* __restrict__ g_buf, int collision_degree, int iters,
    uint64_t* out_cycles, uint32_t* sink) {
    __shared__ uint32_t s_bins[512];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = hal::lane_id();
    const uint32_t wave = hal::wave_id_in_cta();
    for (uint32_t i = tid; i < 512u; i += blockDim.x) s_bins[i] = 0u;
    hal::cta_barrier();

    const uint32_t group_id = lane / static_cast<uint32_t>(collision_degree);
    float* g_target = g_buf + (wave * 128u + group_id) * 32u;  // Distinct 128B lines across groups
    const uint32_t s_target = hal::cvta_smem_u32(&s_bins[(wave * 64u + group_id) & 511u]);

    float acc_f = 0.0f;
    uint32_t acc_u = 0u;

    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        CALIB_REP_16({
            if constexpr (Impl == CollisionImpl::kRawPtxAtomAddF32) {
                acc_f += hal::atom_global_add_f32(g_target, 1.0f);
            } else if constexpr (Impl == CollisionImpl::kRawPtxRedAddF32) {
                hal::red_global_add_f32(g_target, 1.0f);
            } else if constexpr (Impl == CollisionImpl::kRawPtxAtomCasB32) {
                acc_u ^= hal::atom_global_cas_b32(reinterpret_cast<uint32_t*>(g_target), 0u, 1u);
            } else if constexpr (Impl == CollisionImpl::kCompilerAtomicAddF32) {
                acc_f += atomicAdd(g_target, 1.0f);
            } else if constexpr (Impl == CollisionImpl::kSharedRawPtxAtomAddU32) {
                acc_u ^= hal::atom_shared_add_u32(s_target, 1u);
            }
        })
    }

    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    hal::prevent_dce_u32(hal::bitcast_f32_to_u32(acc_f) ^ acc_u ^ s_bins[0], sink);
    if (tid == 0u && blockIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
    }
}

template <bool UseRedInsteadOfAtom>
__global__ void probe_intersm_hotspot_buckets_kernel(
    uint32_t* __restrict__ g_buckets, uint32_t bucket_mask, int loops_per_thread, uint32_t* sink) {
    const uint32_t gid = static_cast<uint32_t>(hal::global_thread_id());
    uint32_t acc = 0u;
    for (int i = 0; i < loops_per_thread; ++i) {
        const uint32_t b = ((gid + static_cast<uint32_t>(i)) & bucket_mask) * 32u;
        if constexpr (UseRedInsteadOfAtom) {
            hal::red_global_add_u32(g_buckets + b, 1u);
        } else {
            acc ^= hal::atom_global_add_u32(g_buckets + b, 1u);
        }
    }
    hal::prevent_dce_u32(acc, sink);
}

__global__ void probe_hotspot_sm_fairness_kernel(
    uint32_t* __restrict__ hotspot_word, uint64_t cycle_budget, uint32_t* per_sm_completed_ops) {
    const uint32_t smid = hal::read_smid();
    hal::cta_barrier();

    if (threadIdx.x == 0u) {
        uint32_t count = 0u;
        const uint64_t start = hal::read_clock64();
        while ((hal::read_clock64() - start) < cycle_budget) {
            (void)hal::atom_acq_rel_gpu_add_u32(hotspot_word, 1u);
            ++count;
        }
        (void)hal::atom_global_add_u32(&per_sm_completed_ops[smid], count);
    }
}

// ============================================================================
// Scenario 4: Consistency Scope & Memory Ordering Performance Delta Matrix
// ============================================================================

template <hal::ScopedAtomicSpec Spec>
__global__ void probe_scope_single_lat_kernel(
    uint32_t* __restrict__ g_buf, int iters, uint64_t* out_cycles, uint32_t* sink) {
    const uint32_t zero_mask = hal::opaque_zero_u32(sink + 1);
    __shared__ uint32_t s_dep;
    uint32_t dep = 0u;
    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();
    if (threadIdx.x == 0u) {
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            CALIB_REP_16({
                const uint32_t r = hal::exec_scoped_atomic_u32<Spec>(g_buf + (dep));
                dep = r & zero_mask;
            })
        }
        s_dep = dep;
    }
    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    if (threadIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(s_dep, sink);
    }
}

template <hal::ScopedAtomicSpec Spec, bool HotspotContended>
__global__ void probe_scope_throughput_kernel(
    uint32_t* __restrict__ g_buf, size_t mask_words, int loops, uint32_t* sink) {
    const size_t gid = hal::global_thread_id();
    const size_t step = hal::total_grid_threads();
    uint32_t acc = 0u;

    for (int r = 0; r < loops; ++r) {
        const size_t idx = HotspotContended
                               ? 0ull
                               : (((gid + static_cast<size_t>(r) * step) * 37ull * 32ull) & mask_words);
        acc ^= hal::exec_scoped_atomic_u32<Spec>(g_buf + idx);
    }
    hal::prevent_dce_u32(acc, sink);
}

struct HotspotBucketPoint {
    uint32_t buckets = 1;
    double atom_gops = 0.0;
    double red_gops = 0.0;
    double atom_p99_batch_ms = 0.0;
    double atom_cv_pct = 0.0;
};

}  // namespace

JsonValue run_atomics_full_suite_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher) {
    if (cfg.verbose) {
        std::printf("\n=== [Consistency 2/2] Atomic Operations Four-Scenario Full Suite ===\n");
    }

    const int blocks = ctx.sm_count() * 4;
    constexpr int kThreads = 256;
    const int conc_loops = cfg.quick_mode ? 32 : 64;
    const int u_loops = cfg.quick_mode ? 16 : 32;
    const size_t grid = static_cast<size_t>(blocks) * kThreads;
    // 37 is odd. The masked permutations have periods words/64 and
    // words/32. Size one common arena for both complete launches.
    static_assert(hal::kWaveSize <= 64 && 16384 % hal::kWaveSize == 0);
    const size_t need = grid * std::max(64 * conc_loops, 32 * u_loops);
    size_t pow2_words = 16384;
    while (pow2_words < need) pow2_words <<= 1;
    const size_t arena_bytes = std::max<size_t>(pow2_words * sizeof(uint32_t),
        std::max<size_t>(cfg.quick_mode ? (128ull << 20) : (256ull << 20),
                         static_cast<size_t>(4) * ctx.reported_l2_bytes()));
    DeviceBuffer<uint64_t> d_arena(arena_bytes / sizeof(uint64_t));
    DeviceBuffer<uint64_t> d_clk(4);
    DeviceBuffer<uint32_t> d_sink(4);
    d_arena.zero();
    d_clk.zero();
    d_sink.zero();

    const size_t mask_words = pow2_words - 1;

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    JsonValue out = JsonValue::object();
    out["address_plan_version"] = 2;
    out["masked_u32_words"] = static_cast<uint64_t>(pow2_words);
    out["arena_bytes"] = static_cast<uint64_t>(arena_bytes);
    out["scenario2_operations"] = static_cast<uint64_t>(grid * conc_loops);
    out["scenario4_distributed_operations"] = static_cast<uint64_t>(grid * u_loops);
    out["layout2_pattern"] = "64 KiB row stride, advance column after each sweep. L2 slice unknown.";
    out["throughput_units"] = "1e9 logical thread operations per second";

    // ========================================================================
    // Scenario 1: Single-Unit Uncontended Latency & Issue Rate
    // ========================================================================
    if (cfg.verbose) {
        std::printf("  [Atomics 1/4] Probing Single-Unit uncontended RTT latency & issue rate ...\n");
    }
    auto measure_single = [&](auto kind_tag) -> JsonValue {
        constexpr SingleAtomicKind K = decltype(kind_tag)::value;
        probe_single_unit_atomic_kernel<K, true><<<1, hal::kWaveSize>>>(d_arena.data(), 2, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaDeviceSynchronize());

        constexpr int kLo = 8, kHi = 32;
        constexpr double kDelta = static_cast<double>(kHi - kLo) * 32.0;

        auto rtt_st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_single_unit_atomic_kernel<K, true><<<1, hal::kWaveSize>>>(d_arena.data(), kLo, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_single_unit_atomic_kernel<K, true><<<1, hal::kWaveSize>>>(d_arena.data(), kHi, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) / kDelta : 0.0;
        });

        auto issue_st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_single_unit_atomic_kernel<K, false><<<1, hal::kWaveSize>>>(d_arena.data(), kLo, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_single_unit_atomic_kernel<K, false><<<1, hal::kWaveSize>>>(d_arena.data(), kHi, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) / kDelta : 0.0;
        });

        JsonValue j = JsonValue::object();
        constexpr bool has_return = K != SingleAtomicKind::kRedAddU32 &&
            K != SingleAtomicKind::kRedAddF32 && K != SingleAtomicKind::kRedAddF16x2 &&
            K != SingleAtomicKind::kRedAddBf16x2 && K != SingleAtomicKind::kSharedRedAddU32;
        if constexpr (has_return) j["dependent_rtt_cycles"] = rtt_st.median;
        else {
            j["dependent_rtt_cycles"] = nullptr;
            j["same_address_issue_cycles"] = rtt_st.median;
        }
        j["pipelined_issue_cycles_per_op"] = issue_st.median;
        return j;
    };

    JsonValue s1 = JsonValue::object();
    s1["atom.global.add.u32"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kAtomAddU32>{});
    s1["red.global.add.u32"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kRedAddU32>{});
    s1["atom.global.add.u64"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kAtomAddU64>{});
    s1["atom.global.add.f32"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kAtomAddF32>{});
    s1["red.global.add.f32"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kRedAddF32>{});
    s1["atom.global.add.f16x2"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kAtomAddF16x2>{});
    s1["red.global.add.f16x2"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kRedAddF16x2>{});
    if (ctx.is_hopper_sm90() || ctx.supports_tcgen05()) {
        s1["atom.global.add.bf16x2"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kAtomAddBf16x2>{});
        s1["red.global.add.bf16x2"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kRedAddBf16x2>{});
    } else if (ctx.sm_count() < 0) {
        (void)measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kAtomAddBf16x2>{});
        (void)measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kRedAddBf16x2>{});
    }
    s1["atom.global.add.f64"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kAtomAddF64>{});
    s1["atom.global.cas.b32"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kAtomCasB32>{});
    s1["atom.global.cas.b64"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kAtomCasB64>{});
    s1["atom.shared.add.u32"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kSharedAtomAddU32>{});
    s1["red.shared.add.u32"] = measure_single(std::integral_constant<SingleAtomicKind, SingleAtomicKind::kSharedRedAddU32>{});
    out["scenario1_single_unit_baseline"] = std::move(s1);

    // ========================================================================
    // Scenario 2: High-Concurrency Non-Colliding Atomics (Full Chip, GOps/s)
    // ========================================================================
    if (cfg.verbose) {
        std::printf("  [Atomics 2/4] Probing Concurrent Non-Colliding throughput (Coalesced vs Distributed) ...\n");
    }
    const double total_conc_ops = static_cast<double>(blocks) * kThreads * conc_loops;

    auto measure_conc = [&](auto op_tag, auto layout_tag) -> double {
        constexpr ConcurrentAtomicOp Op = decltype(op_tag)::value;
        constexpr int L = decltype(layout_tag)::value;
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            probe_concurrent_uncontended_atomic_kernel<Op, L><<<blocks, kThreads>>>(
                reinterpret_cast<uint32_t*>(d_arena.data()), mask_words, conc_loops, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms > 0.0f) ? (total_conc_ops / (ms * 1e-3)) * 1e-9 : 0.0;
        });
        return st.median;
    };

    auto make_conc_entry = [&](auto op_tag) -> JsonValue {
        JsonValue j = JsonValue::object();
        j["coalesced_same_line_distinct_word_gops"] = measure_conc(op_tag, std::integral_constant<int, 0>{});
        j["distributed_distinct_cacheline_gops"] = measure_conc(op_tag, std::integral_constant<int, 1>{});
        j["concentrated_l2_slice_stride_gops"] = measure_conc(op_tag, std::integral_constant<int, 2>{});
        return j;
    };

    JsonValue s2 = JsonValue::object();
    s2["atom.add.u32"] = make_conc_entry(std::integral_constant<ConcurrentAtomicOp, ConcurrentAtomicOp::kAtomAddU32>{});
    s2["red.add.u32"] = make_conc_entry(std::integral_constant<ConcurrentAtomicOp, ConcurrentAtomicOp::kRedAddU32>{});
    s2["atom.add.f32"] = make_conc_entry(std::integral_constant<ConcurrentAtomicOp, ConcurrentAtomicOp::kAtomAddF32>{});
    s2["red.add.f32"] = make_conc_entry(std::integral_constant<ConcurrentAtomicOp, ConcurrentAtomicOp::kRedAddF32>{});
    s2["red.add.f16x2_instructions"] = make_conc_entry(std::integral_constant<ConcurrentAtomicOp, ConcurrentAtomicOp::kRedAddF16x2>{});
    if (ctx.is_hopper_sm90() || ctx.supports_tcgen05()) {
        s2["red.add.bf16x2_instructions"] = make_conc_entry(std::integral_constant<ConcurrentAtomicOp, ConcurrentAtomicOp::kRedAddBf16x2>{});
    } else if (ctx.sm_count() < 0) {
        (void)make_conc_entry(std::integral_constant<ConcurrentAtomicOp, ConcurrentAtomicOp::kRedAddBf16x2>{});
    }
    s2["atom.cas.b32"] = make_conc_entry(std::integral_constant<ConcurrentAtomicOp, ConcurrentAtomicOp::kAtomCasB32>{});
    out["scenario2_concurrent_non_colliding"] = std::move(s2);

    // ========================================================================
    // Scenario 3: Address Collision & Hotspot Contention
    // ========================================================================
    if (cfg.verbose) {
        std::printf("  [Atomics 3/4] Probing Address Collision (Raw PTX vs Compiler), Adaptive Buckets & SM Fairness ...\n");
    }
    JsonValue s3 = JsonValue::object();

    // 3A: Intra-Wave Collision Sweep (1 .. hal::kWaveSize lanes per address on 1 SM = 8 Waves)
    constexpr int kCollWaves = 8;
    constexpr int kCollThreads = kCollWaves * static_cast<int>(hal::kWaveSize);
    std::vector<int> coll_degrees = {1, 2, 4, 8, 16, 32};
    if (hal::kWaveSize >= 64u) coll_degrees.push_back(64);

    JsonValue warp_coll_lut = JsonValue::array();
    for (int deg : coll_degrees) {
        auto measure_wcoll = [&](auto impl_tag) -> double {
            constexpr CollisionImpl Im = decltype(impl_tag)::value;
            constexpr int kLo = 8, kHi = 32;
            const double delta_thread_ops = static_cast<double>(kHi - kLo) * 16.0 * kCollThreads;
            probe_intrawarp_collision_kernel<Im><<<1, kCollThreads>>>(
                reinterpret_cast<float*>(d_arena.data()), deg, 2, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaDeviceSynchronize());
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_intrawarp_collision_kernel<Im><<<1, kCollThreads>>>(
                    reinterpret_cast<float*>(d_arena.data()), deg, kLo, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_intrawarp_collision_kernel<Im><<<1, kCollThreads>>>(
                    reinterpret_cast<float*>(d_arena.data()), deg, kHi, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? (delta_thread_ops / static_cast<double>(c1 - c0)) : 0.0;
            });
            return st.median;
        };

        JsonValue row = JsonValue::object();
        row["collision_lanes_per_addr"] = deg;
        row["raw_ptx_atom_add_f32_ops_per_cyc_sm"] =
            measure_wcoll(std::integral_constant<CollisionImpl, CollisionImpl::kRawPtxAtomAddF32>{});
        row["raw_ptx_red_add_f32_ops_per_cyc_sm"] =
            measure_wcoll(std::integral_constant<CollisionImpl, CollisionImpl::kRawPtxRedAddF32>{});
        row["raw_ptx_atom_cas_b32_ops_per_cyc_sm"] =
            measure_wcoll(std::integral_constant<CollisionImpl, CollisionImpl::kRawPtxAtomCasB32>{});
        row["compiler_cpp_atomicAdd_f32_ops_per_cyc_sm"] =
            measure_wcoll(std::integral_constant<CollisionImpl, CollisionImpl::kCompilerAtomicAddF32>{});
        row["shared_mem_raw_atom_u32_ops_per_cyc_sm"] =
            measure_wcoll(std::integral_constant<CollisionImpl, CollisionImpl::kSharedRawPtxAtomAddU32>{});
        warp_coll_lut.push_back(std::move(row));
    }
    s3["intrawarp_collision_raw_ptx_vs_compiler"] = std::move(warp_coll_lut);

    // 3B: Adaptive Inter-SM Chip-Wide Hotspot Bucket Count Sweep (B = 1 .. 16384) + P99 Tail Latency
    const std::vector<uint32_t> bucket_candidates = {
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u
    };
    AdaptiveSweepOptions bucket_sweep_opts{};
    bucket_sweep_opts.enabled = cfg.enable_adaptive_sweep;
    bucket_sweep_opts.coarse_stride = cfg.enable_adaptive_sweep ? 2 : 2;
    bucket_sweep_opts.max_refinement_depth = 2;
    bucket_sweep_opts.second_diff_threshold = 0.25;
    bucket_sweep_opts.rel_jump_threshold = 0.25;

    auto bucket_sweep_res = run_adaptive_table_sweep(
        bucket_candidates,
        bucket_sweep_opts,
        [&](uint32_t nb) -> HotspotBucketPoint {
            const int h_loops = (nb <= 4u) ? 8 : 32;
            const double h_ops = static_cast<double>(ctx.sm_count()) * 128.0 * h_loops;
            auto atom_ms_st = run_calibrated_metric(cfg, [&]() -> double {
                CUDA_CHECK(cudaEventRecord(ev0));
                probe_intersm_hotspot_buckets_kernel<false><<<ctx.sm_count(), 128>>>(
                    reinterpret_cast<uint32_t*>(d_arena.data()), nb - 1u, h_loops, d_sink.data());
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return static_cast<double>(ms);
            });
            auto red_ms_st = run_calibrated_metric(cfg, [&]() -> double {
                CUDA_CHECK(cudaEventRecord(ev0));
                probe_intersm_hotspot_buckets_kernel<true><<<ctx.sm_count(), 128>>>(
                    reinterpret_cast<uint32_t*>(d_arena.data()), nb - 1u, h_loops, d_sink.data());
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return static_cast<double>(ms);
            });
            HotspotBucketPoint hp{};
            hp.buckets = nb;
            hp.atom_gops = (atom_ms_st.median > 1e-6) ? (h_ops / (atom_ms_st.median * 1e-3)) * 1e-9 : 0.0;
            hp.red_gops = (red_ms_st.median > 1e-6) ? (h_ops / (red_ms_st.median * 1e-3)) * 1e-9 : 0.0;
            hp.atom_p99_batch_ms = atom_ms_st.p99;
            hp.atom_cv_pct = atom_ms_st.cv_pct;
            return hp;
        },
        [](const HotspotBucketPoint& p) { return static_cast<double>(p.buckets); },
        [](const HotspotBucketPoint& p) { return std::max(1e-6, p.atom_gops); });

    JsonValue hotspot_lut = JsonValue::array();
    for (const auto& hp : bucket_sweep_res.points) {
        JsonValue row = JsonValue::object();
        row["shared_hotspot_buckets"] = hp.buckets;
        row["atom_add_u32_chipwide_gops"] = hp.atom_gops;
        row["red_add_u32_chipwide_gops"] = hp.red_gops;
        row["atom_batch_p99_ms"] = hp.atom_p99_batch_ms;
        row["atom_batch_cv_pct"] = hp.atom_cv_pct;
        hotspot_lut.push_back(std::move(row));
    }
    s3["intersm_hotspot_adaptive_meta"] = bucket_sweep_res.metadata_to_json();
    s3["intersm_hotspot_bucket_sweep"] = std::move(hotspot_lut);

    // 3C: Cross-SM Hotspot Starvation & Dual-L2 Fairness Detector (with P99 across SMs)
    {
        const int max_sm_slots = std::max(256, ctx.sm_count() * 2);
        DeviceBuffer<uint32_t> d_sm_counts(max_sm_slots);
        d_sm_counts.zero();

        constexpr uint64_t kCycleBudget = 500000ull;
        probe_hotspot_sm_fairness_kernel<<<ctx.sm_count(), hal::kWaveSize>>>(
            reinterpret_cast<uint32_t*>(d_arena.data()), kCycleBudget, d_sm_counts.data());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint32_t> h_counts(max_sm_slots);
        CUDA_CHECK(cudaMemcpy(
            h_counts.data(), d_sm_counts.data(), max_sm_slots * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        std::vector<double> active_counts;
        for (uint32_t c : h_counts) {
            if (c > 0u) active_counts.push_back(static_cast<double>(c));
        }

        JsonValue fair = JsonValue::object();
        if (!active_counts.empty()) {
            const MetricStats st = compute_stats(active_counts);
            fair["participating_sms"] = static_cast<int>(active_counts.size());
            fair["min_ops_won_by_slowest_sm"] = st.min_val;
            fair["median_ops_per_sm"] = st.median;
            fair["p99_ops_per_sm"] = st.p99;
            fair["max_ops_won_by_fastest_sm"] = st.max_val;
            fair["max_to_min_unfairness_ratio"] =
                (st.min_val > 0.0) ? (st.max_val / st.min_val) : 1.0;
            fair["across_sm_cv_pct"] = st.cv_pct;
            fair["cross_partition_starvation_detected"] =
                (st.min_val > 0.0 && (st.max_val / st.min_val) > 1.5);
        }
        s3["single_hotspot_cross_sm_fairness"] = std::move(fair);
    }
    out["scenario3_collision_and_contention"] = std::move(s3);

    // ========================================================================
    // Scenario 4: Consistency Scope & Memory Ordering Performance Delta Matrix
    // ========================================================================
    if (cfg.verbose) {
        std::printf("  [Atomics 4/4] Probing Scope (.cta/.cluster/.gpu/.sys) x Ordering Delta Matrix ...\n");
    }
    auto measure_scope_spec = [&](auto spec_tag) -> JsonValue {
        constexpr hal::ScopedAtomicSpec Sp = decltype(spec_tag)::value;

        probe_scope_single_lat_kernel<Sp><<<1, hal::kWaveSize>>>(
            reinterpret_cast<uint32_t*>(d_arena.data()), 2, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaDeviceSynchronize());
        constexpr int kLo = 8, kHi = 32;
        auto lat_st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_scope_single_lat_kernel<Sp><<<1, hal::kWaveSize>>>(
                reinterpret_cast<uint32_t*>(d_arena.data()), kLo, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_scope_single_lat_kernel<Sp><<<1, hal::kWaveSize>>>(
                reinterpret_cast<uint32_t*>(d_arena.data()), kHi, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) / ((kHi - kLo) * 16.0) : 0.0;
        });

        const double u_ops = static_cast<double>(blocks) * kThreads * u_loops;
        auto uncont_st = run_calibrated_metric(cfg, [&]() -> double {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            probe_scope_throughput_kernel<Sp, false><<<blocks, kThreads>>>(
                reinterpret_cast<uint32_t*>(d_arena.data()), mask_words, u_loops, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms > 0.0f) ? (u_ops / (ms * 1e-3)) * 1e-9 : 0.0;
        });

        const int c_loops = 4;
        // One shared address needs mutually inclusive scopes. No multi-CTA
        // cluster is launched here, so local scopes use one CTA only.
        using S = hal::ScopedAtomicSpec;
        constexpr bool local = Sp == S::kAtom_Relaxed_Cta || Sp == S::kAtom_Relaxed_Cluster ||
                               Sp == S::kAtom_AcqRel_Cta || Sp == S::kAtom_AcqRel_Cluster ||
                               Sp == S::kRed_Relaxed_Cta || Sp == S::kRed_Relaxed_Cluster ||
                               Sp == S::kRed_Release_Cta || Sp == S::kRed_Release_Cluster;
        const int hot_blocks = local ? 1 : ctx.sm_count();
        const double c_ops = static_cast<double>(hot_blocks) * 64.0 * c_loops;
        auto cont_st = run_calibrated_metric(cfg, [&]() -> double {
            CUDA_CHECK(cudaEventRecord(ev0));
            probe_scope_throughput_kernel<Sp, true><<<hot_blocks, 64>>>(
                reinterpret_cast<uint32_t*>(d_arena.data()), mask_words, c_loops, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms > 0.0f) ? (c_ops / (ms * 1e-3)) * 1e-9 : 0.0;
        });

        JsonValue j = JsonValue::object();
        j["single_thread_cycles"] = lat_st.median;
        j["uncontended_distributed_gops"] = uncont_st.median;
        j["single_hotspot_contended_gops"] = cont_st.median;
        j["hotspot_ctas"] = hot_blocks;
        j["hotspot_logical_operations"] = static_cast<uint64_t>(c_ops);
        return j;
    };

    using Spec = hal::ScopedAtomicSpec;
    JsonValue s4 = JsonValue::object();
    s4["atom.relaxed.cta"] = measure_scope_spec(std::integral_constant<Spec, Spec::kAtom_Relaxed_Cta>{});
    if (ctx.supports_cluster_dsmem() || ctx.sm_count() < 0) {
        s4["atom.relaxed.cluster"] = measure_scope_spec(std::integral_constant<Spec, Spec::kAtom_Relaxed_Cluster>{});
    }
    s4["atom.relaxed.gpu"] = measure_scope_spec(std::integral_constant<Spec, Spec::kAtom_Relaxed_Gpu>{});
    s4["atom.relaxed.sys"] = measure_scope_spec(std::integral_constant<Spec, Spec::kAtom_Relaxed_Sys>{});

    s4["atom.acq_rel.cta"] = measure_scope_spec(std::integral_constant<Spec, Spec::kAtom_AcqRel_Cta>{});
    if (ctx.supports_cluster_dsmem() || ctx.sm_count() < 0) {
        s4["atom.acq_rel.cluster"] = measure_scope_spec(std::integral_constant<Spec, Spec::kAtom_AcqRel_Cluster>{});
    }
    s4["atom.acq_rel.gpu"] = measure_scope_spec(std::integral_constant<Spec, Spec::kAtom_AcqRel_Gpu>{});
    s4["atom.acq_rel.sys"] = measure_scope_spec(std::integral_constant<Spec, Spec::kAtom_AcqRel_Sys>{});

    s4["red.relaxed.cta"] = measure_scope_spec(std::integral_constant<Spec, Spec::kRed_Relaxed_Cta>{});
    if (ctx.supports_cluster_dsmem() || ctx.sm_count() < 0) {
        s4["red.relaxed.cluster"] = measure_scope_spec(std::integral_constant<Spec, Spec::kRed_Relaxed_Cluster>{});
    }
    s4["red.relaxed.gpu"] = measure_scope_spec(std::integral_constant<Spec, Spec::kRed_Relaxed_Gpu>{});
    s4["red.relaxed.sys"] = measure_scope_spec(std::integral_constant<Spec, Spec::kRed_Relaxed_Sys>{});

    s4["red.release.cta"] = measure_scope_spec(std::integral_constant<Spec, Spec::kRed_Release_Cta>{});
    if (ctx.supports_cluster_dsmem() || ctx.sm_count() < 0) {
        s4["red.release.cluster"] = measure_scope_spec(std::integral_constant<Spec, Spec::kRed_Release_Cluster>{});
    }
    s4["red.release.gpu"] = measure_scope_spec(std::integral_constant<Spec, Spec::kRed_Release_Gpu>{});
    s4["red.release.sys"] = measure_scope_spec(std::integral_constant<Spec, Spec::kRed_Release_Sys>{});
    out["scenario4_scope_and_ordering_matrix"] = std::move(s4);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return out;
}

}  // namespace consistency
}  // namespace gpucalib
