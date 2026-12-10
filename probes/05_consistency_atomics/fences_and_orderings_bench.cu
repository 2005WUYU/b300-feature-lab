#include "05_consistency_atomics/consistency_atomics_bench.cuh"

#include <algorithm>
#include <cstdio>
#include <string>

namespace gpucalib {
namespace consistency {

namespace {

// ============================================================================
// 1. Barrier & Fence Latency / Store-Drain Overhead Kernels via HAL
// ============================================================================

enum class FenceKind : int {
    kBarSyncCta = 0,
    kClusterBarrier,
    kFenceAcqRelCta,
    kFenceAcqRelCluster,
    kFenceAcqRelGpu,
    kFenceAcqRelSys,
    kFenceScCta,
    kFenceScCluster,
    kFenceScGpu,
    kFenceScSys,
    kFenceProxyAsyncShared,
    kFenceProxyAsyncGeneric
};

template <FenceKind Kind, int PrecedingStores>
__global__ void probe_fence_latency_kernel(
    uint32_t* __restrict__ g_buf, int iters, uint64_t* out_cycles, uint32_t* sink) {
    __shared__ uint32_t s_buf[64];
    const uint32_t tid = threadIdx.x;
    if (tid < 64u) s_buf[tid] = tid;
    hal::cta_barrier();

    if constexpr (Kind == FenceKind::kClusterBarrier) {
        hal::cluster_barrier();
    }

    uint32_t val = tid + 1u;
    const uint64_t c0 = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        CALIB_REP_16({
            if constexpr (PrecedingStores > 0) {
                if (tid == 0u) {
                    _Pragma("unroll")
                    for (int s = 0; s < PrecedingStores; ++s) {
                        uint32_t* dst = g_buf + (((static_cast<uint32_t>(i * 16 + s)) * 32u) & 65535u);
                        val += 1u;
                        hal::st_global_wt_u32(dst, val);
                    }
                }
            }

            if constexpr (Kind == FenceKind::kBarSyncCta) {
                hal::cta_barrier();
            } else if constexpr (Kind == FenceKind::kClusterBarrier) {
                hal::cluster_barrier();
            } else if constexpr (Kind == FenceKind::kFenceAcqRelCta) {
                if (tid == 0u) hal::fence_acq_rel_cta();
            } else if constexpr (Kind == FenceKind::kFenceAcqRelCluster) {
                if (tid == 0u) hal::fence_acq_rel_cluster();
            } else if constexpr (Kind == FenceKind::kFenceAcqRelGpu) {
                if (tid == 0u) hal::fence_acq_rel_gpu();
            } else if constexpr (Kind == FenceKind::kFenceAcqRelSys) {
                if (tid == 0u) hal::fence_acq_rel_sys();
            } else if constexpr (Kind == FenceKind::kFenceScCta) {
                if (tid == 0u) hal::fence_sc_cta();
            } else if constexpr (Kind == FenceKind::kFenceScCluster) {
                if (tid == 0u) hal::fence_sc_cluster();
            } else if constexpr (Kind == FenceKind::kFenceScGpu) {
                if (tid == 0u) hal::fence_sc_gpu();
            } else if constexpr (Kind == FenceKind::kFenceScSys) {
                if (tid == 0u) hal::fence_sc_sys();
            } else if constexpr (Kind == FenceKind::kFenceProxyAsyncShared) {
                if (tid == 0u) hal::fence_proxy_async_shared();
            } else if constexpr (Kind == FenceKind::kFenceProxyAsyncGeneric) {
                if (tid == 0u) hal::fence_proxy_async_generic();
            }
        })
    }

    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    if (tid == 0u && blockIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(val ^ s_buf[0], sink);
    }
}

// ============================================================================
// 2. Scoped & Ordered Load/Store Instruction Latency & Bandwidth Kernels
// ============================================================================

enum class OrderedMemOp : int {
    kLdWeakCa = 0,
    kLdRelaxedCta,
    kLdRelaxedCluster,
    kLdRelaxedGpu,
    kLdRelaxedSys,
    kLdAcquireCta,
    kLdAcquireCluster,
    kLdAcquireGpu,
    kLdAcquireSys,
    kStWeakWb,
    kStRelaxedCta,
    kStRelaxedGpu,
    kStRelaxedSys,
    kStReleaseCta,
    kStReleaseGpu,
    kStReleaseSys
};

template <OrderedMemOp Op>
__global__ void probe_ordered_ldst_bw_kernel(
    uint32_t* __restrict__ g_buf, size_t n_elems, uint32_t* sink) {
    const size_t idx = hal::global_thread_id();
    const size_t step = hal::total_grid_threads();
    uint32_t acc = 0u;

    for (size_t i = idx; i < n_elems; i += step) {
        uint32_t* ptr = g_buf + i;
        const uint32_t v = static_cast<uint32_t>(i);
        if constexpr (Op == OrderedMemOp::kLdWeakCa) {
            acc ^= hal::ld_weak_ca_u32(ptr);
        } else if constexpr (Op == OrderedMemOp::kLdRelaxedCta) {
            acc ^= hal::ld_relaxed_cta_u32(ptr);
        } else if constexpr (Op == OrderedMemOp::kLdRelaxedCluster) {
            acc ^= hal::ld_relaxed_cluster_u32(ptr);
        } else if constexpr (Op == OrderedMemOp::kLdRelaxedGpu) {
            acc ^= hal::ld_relaxed_gpu_u32(ptr);
        } else if constexpr (Op == OrderedMemOp::kLdRelaxedSys) {
            acc ^= hal::ld_relaxed_sys_u32(ptr);
        } else if constexpr (Op == OrderedMemOp::kLdAcquireCta) {
            acc ^= hal::ld_acquire_cta_u32(ptr);
        } else if constexpr (Op == OrderedMemOp::kLdAcquireCluster) {
            acc ^= hal::ld_acquire_cluster_u32(ptr);
        } else if constexpr (Op == OrderedMemOp::kLdAcquireGpu) {
            acc ^= hal::ld_acquire_gpu_u32(ptr);
        } else if constexpr (Op == OrderedMemOp::kLdAcquireSys) {
            acc ^= hal::ld_acquire_sys_u32(ptr);
        } else if constexpr (Op == OrderedMemOp::kStWeakWb) {
            hal::st_weak_wb_u32(ptr, v);
        } else if constexpr (Op == OrderedMemOp::kStRelaxedCta) {
            hal::st_relaxed_cta_u32(ptr, v);
        } else if constexpr (Op == OrderedMemOp::kStRelaxedGpu) {
            hal::st_relaxed_gpu_u32(ptr, v);
        } else if constexpr (Op == OrderedMemOp::kStRelaxedSys) {
            hal::st_relaxed_sys_u32(ptr, v);
        } else if constexpr (Op == OrderedMemOp::kStReleaseCta) {
            hal::st_release_cta_u32(ptr, v);
        } else if constexpr (Op == OrderedMemOp::kStReleaseGpu) {
            hal::st_release_gpu_u32(ptr, v);
        } else if constexpr (Op == OrderedMemOp::kStReleaseSys) {
            hal::st_release_sys_u32(ptr, v);
        }
    }
    hal::prevent_dce_u32(acc, sink);
}

// Single-thread L1-warmed Sattolo read latency comparison across Weak(.ca) vs Acquire(.cta / .gpu / .sys)
template <OrderedMemOp Op>
__global__ void probe_ordered_ld_l1warm_latency_kernel(
    const uint32_t* __restrict__ ring, int iters, uint64_t* out_cycles, uint32_t* sink) {
    __shared__ uint32_t s_dep;
    const uint32_t s_addr = hal::cvta_smem_u32(&s_dep);
    uint32_t curr = 0u;

    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        CALIB_REP_32({
            const uint32_t* p = ring + curr;
            if constexpr (Op == OrderedMemOp::kLdWeakCa) {
                curr = hal::ld_weak_ca_u32(p);
            } else if constexpr (Op == OrderedMemOp::kLdAcquireCta) {
                curr = hal::ld_acquire_cta_u32(p);
            } else if constexpr (Op == OrderedMemOp::kLdAcquireGpu) {
                curr = hal::ld_acquire_gpu_u32(p);
            } else if constexpr (Op == OrderedMemOp::kLdAcquireSys) {
                curr = hal::ld_acquire_sys_u32(p);
            }
        })
    }

    hal::st_shared_u32(s_addr, curr);
    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    out_cycles[0] = c1 - c0;
    hal::prevent_dce_u32(s_dep, sink);
}

}  // namespace

JsonValue run_fences_and_orderings_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher) {
    if (cfg.verbose) {
        std::printf("\n=== [Consistency 1/2] Memory Fences, Proxy Fences & Scoped Orderings ===\n");
    }

    const size_t arena_bytes = cfg.quick_mode ? (64ull << 20) : (128ull << 20);
    DeviceBuffer<uint32_t> d_buf(arena_bytes / sizeof(uint32_t));
    DeviceBuffer<uint64_t> d_clk(4);
    DeviceBuffer<uint32_t> d_sink(4);
    d_buf.zero();
    d_clk.zero();
    d_sink.zero();

    JsonValue out = JsonValue::object();

    // ------------------------------------------------------------------------
    // 1. Fence & Barrier Latencies (Pending Stores N in {0, 1, 4, 8, 16, 64} per Spec 6.2.1)
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [Consistency] Measuring CTA/Cluster barriers, acq_rel/sc & proxy fences (N=0..64 stores) ...\n");
    }
    auto measure_fence = [&](auto kind_tag) -> JsonValue {
        constexpr FenceKind K = decltype(kind_tag)::value;
        auto run_s = [&](auto stores_tag) -> double {
            constexpr int S = decltype(stores_tag)::value;
            constexpr int kLo = 8, kHi = 40;
            constexpr double kDelta = static_cast<double>(kHi - kLo) * 16.0;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_fence_latency_kernel<K, S><<<1, 128>>>(d_buf.data(), kLo, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_fence_latency_kernel<K, S><<<1, 128>>>(d_buf.data(), kHi, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? static_cast<double>(c1 - c0) / kDelta : 0.0;
            });
            return st.median;
        };
        JsonValue j = JsonValue::object();
        j["empty_pipe_cycles"] = run_s(std::integral_constant<int, 0>{});
        j["with_1_pending_wt_store_cycles"] = run_s(std::integral_constant<int, 1>{});
        j["with_4_pending_wt_stores_cycles"] = run_s(std::integral_constant<int, 4>{});
        j["with_8_pending_wt_stores_cycles"] = run_s(std::integral_constant<int, 8>{});
        j["with_16_pending_wt_stores_cycles"] = run_s(std::integral_constant<int, 16>{});
        j["with_64_pending_wt_stores_cycles"] = run_s(std::integral_constant<int, 64>{});
        return j;
    };

    JsonValue fences = JsonValue::object();
    fences["bar.sync.cta"] = measure_fence(std::integral_constant<FenceKind, FenceKind::kBarSyncCta>{});
    fences["fence.acq_rel.cta"] = measure_fence(std::integral_constant<FenceKind, FenceKind::kFenceAcqRelCta>{});
    fences["fence.acq_rel.gpu"] = measure_fence(std::integral_constant<FenceKind, FenceKind::kFenceAcqRelGpu>{});
    fences["fence.acq_rel.sys"] = measure_fence(std::integral_constant<FenceKind, FenceKind::kFenceAcqRelSys>{});
    fences["fence.sc.cta"] = measure_fence(std::integral_constant<FenceKind, FenceKind::kFenceScCta>{});
    fences["fence.sc.gpu"] = measure_fence(std::integral_constant<FenceKind, FenceKind::kFenceScGpu>{});
    fences["fence.sc.sys"] = measure_fence(std::integral_constant<FenceKind, FenceKind::kFenceScSys>{});

    if (ctx.supports_cluster_dsmem()) {
        fences["fence.acq_rel.cluster"] =
            measure_fence(std::integral_constant<FenceKind, FenceKind::kFenceAcqRelCluster>{});
        fences["fence.sc.cluster"] =
            measure_fence(std::integral_constant<FenceKind, FenceKind::kFenceScCluster>{});
        fences["fence.proxy.async.shared_cta"] =
            measure_fence(std::integral_constant<FenceKind, FenceKind::kFenceProxyAsyncShared>{});
        fences["fence.proxy.async.generic"] =
            measure_fence(std::integral_constant<FenceKind, FenceKind::kFenceProxyAsyncGeneric>{});

#if !CALIB_BACKEND_METAX_MACA && defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
        cudaLaunchConfig_t lcfg{};
        lcfg.gridDim = dim3(4, 1, 1);
        lcfg.blockDim = dim3(128, 1, 1);
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {4u, 1u, 1u};
        lcfg.attrs = &attr;
        lcfg.numAttrs = 1;
        constexpr int kLo = 8, kHi = 40;
        auto cbar_st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            CUDA_CHECK(cudaLaunchKernelEx(
                &lcfg, probe_fence_latency_kernel<FenceKind::kClusterBarrier, 0>,
                d_buf.data(), kLo, d_clk.data(), d_sink.data()));
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaLaunchKernelEx(
                &lcfg, probe_fence_latency_kernel<FenceKind::kClusterBarrier, 0>,
                d_buf.data(), kHi, d_clk.data(), d_sink.data()));
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) / ((kHi - kLo) * 16.0) : 0.0;
        });
        fences["barrier.cluster.4sm_cycles"] = cbar_st.median;
#endif
    }
    out["fence_and_barrier_latencies"] = std::move(fences);

    // ------------------------------------------------------------------------
    // 2. L1-Warm Sattolo Ordered Load Latency (Verifies L1 Bypass on .gpu / .sys Scopes)
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [Consistency] Probing Sattolo L1-warm latency & full-chip BW of scoped ld/st ...\n");
    }
    // 512 nodes * 32B (8 u32s) = 16 KB Sattolo single-cycle random ring inside L1
    build_sattolo_u32_ring_on_device(d_buf.data(), 512, 8, 0x2468ace013579bdfull);

    auto measure_l1_ord = [&](auto op_tag) -> double {
        constexpr OrderedMemOp Op = decltype(op_tag)::value;
        probe_ordered_ld_l1warm_latency_kernel<OrderedMemOp::kLdWeakCa><<<1, 1>>>(
            d_buf.data(), 16, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaDeviceSynchronize());

        constexpr int kLo = 8, kHi = 40;
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_ordered_ld_l1warm_latency_kernel<Op><<<1, 1>>>(d_buf.data(), kLo, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_ordered_ld_l1warm_latency_kernel<Op><<<1, 1>>>(d_buf.data(), kHi, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) / ((kHi - kLo) * 32.0) : 0.0;
        });
        return st.median;
    };

    JsonValue l1_coherence = JsonValue::object();
    l1_coherence["ld_weak_ca_l1_hit_cycles"] =
        measure_l1_ord(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdWeakCa>{});
    l1_coherence["ld_acquire_cta_cycles"] =
        measure_l1_ord(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdAcquireCta>{});
    l1_coherence["ld_acquire_gpu_l2_coherence_cycles"] =
        measure_l1_ord(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdAcquireGpu>{});
    l1_coherence["ld_acquire_sys_system_coherence_cycles"] =
        measure_l1_ord(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdAcquireSys>{});
    out["l1_vs_coherence_domain_read_latency"] = std::move(l1_coherence);

    // ------------------------------------------------------------------------
    // 3. Full-Chip Ordered Load & Store Sustained Bandwidth Matrix
    // ------------------------------------------------------------------------
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int blocks = ctx.sm_count() * 4;

    auto measure_ord_bw = [&](auto op_tag) -> double {
        constexpr OrderedMemOp Op = decltype(op_tag)::value;
        const double bytes = static_cast<double>(d_buf.bytes());
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            probe_ordered_ldst_bw_kernel<Op><<<blocks, 256>>>(d_buf.data(), d_buf.size(), d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms > 0.0f) ? (bytes / (ms * 1e-3)) * 1e-9 : 0.0;
        });
        return st.median;
    };

    JsonValue ord_bw = JsonValue::object();
    ord_bw["ld.weak.ca_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdWeakCa>{});
    ord_bw["ld.relaxed.cta_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdRelaxedCta>{});
    ord_bw["ld.relaxed.gpu_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdRelaxedGpu>{});
    ord_bw["ld.relaxed.sys_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdRelaxedSys>{});
    ord_bw["ld.acquire.cta_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdAcquireCta>{});
    ord_bw["ld.acquire.gpu_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdAcquireGpu>{});
    ord_bw["ld.acquire.sys_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdAcquireSys>{});
    if (ctx.supports_cluster_dsmem()) {
        ord_bw["ld.relaxed.cluster_gbps"] =
            measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdRelaxedCluster>{});
        ord_bw["ld.acquire.cluster_gbps"] =
            measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kLdAcquireCluster>{});
    }
    ord_bw["st.weak.wb_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kStWeakWb>{});
    ord_bw["st.relaxed.cta_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kStRelaxedCta>{});
    ord_bw["st.relaxed.gpu_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kStRelaxedGpu>{});
    ord_bw["st.relaxed.sys_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kStRelaxedSys>{});
    ord_bw["st.release.cta_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kStReleaseCta>{});
    ord_bw["st.release.gpu_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kStReleaseGpu>{});
    ord_bw["st.release.sys_gbps"] = measure_ord_bw(std::integral_constant<OrderedMemOp, OrderedMemOp::kStReleaseSys>{});
    out["ordered_ldst_sustained_bw"] = std::move(ord_bw);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return out;
}

}  // namespace consistency
}  // namespace gpucalib
