#include "04_interconnect_rdma/interconnect_rdma_bench.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace gpucalib {
namespace interconnect {

namespace {

// ============================================================================
// 1. Inter-GPU NVLink One-Sided Load/Store RDMA Ping-Pong Kernels via HAL
// ============================================================================

__global__ void probe_nvlink_ptx_pingpong_initiator_kernel(
    uint32_t* __restrict__ local_flag, uint4* __restrict__ local_payload,
    uint32_t* __restrict__ remote_flag, uint4* __restrict__ remote_payload,
    int roundtrips, uint64_t* out_ns, uint64_t* out_cycles, uint32_t* sink) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;

    uint32_t acc = 0u;
    const uint64_t t0 = hal::read_globaltimer();
    const uint64_t c0 = hal::read_clock64();

    for (uint32_t seq = 1u; seq <= static_cast<uint32_t>(roundtrips); ++seq) {
        hal::st_relaxed_sys_v4(remote_payload, make_uint4(seq, seq + 1u, seq + 2u, seq + 3u));
        hal::st_release_sys_u32(remote_flag, seq);

        uint32_t got = 0u;
        do {
            got = hal::ld_acquire_sys_u32(local_flag);
        } while (got != seq);

        const uint4 reply = hal::ld_relaxed_sys_v4(local_payload);
        acc ^= reply.x ^ reply.w;
    }

    const uint64_t c1 = hal::read_clock64();
    const uint64_t t1 = hal::read_globaltimer();
    out_ns[0] = t1 - t0;
    out_cycles[0] = c1 - c0;
    hal::prevent_dce_u32(acc, sink);
}

__global__ void probe_nvlink_ptx_pingpong_responder_kernel(
    uint32_t* __restrict__ my_flag, uint4* __restrict__ my_payload,
    uint32_t* __restrict__ peer_flag, uint4* __restrict__ peer_payload,
    int roundtrips, uint32_t* sink) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    uint32_t acc = 0u;

    for (uint32_t seq = 1u; seq <= static_cast<uint32_t>(roundtrips); ++seq) {
        uint32_t got = 0u;
        do {
            got = hal::ld_acquire_sys_u32(my_flag);
        } while (got != seq);

        const uint4 req = hal::ld_relaxed_sys_v4(my_payload);
        acc ^= req.x;

        hal::st_relaxed_sys_v4(peer_payload, make_uint4(req.x + 1u, req.y, req.z, req.w));
        hal::st_release_sys_u32(peer_flag, seq);
    }
    hal::prevent_dce_u32(acc, sink);
}

// ============================================================================
// 2. Kernel-Initiated RDMA (IBGDA) Control-Plane Primitives via HAL
//    (WQE Store -> fence.acq_rel.sys -> st.mmio.relaxed.sys Doorbell -> CQE ld.acquire.sys)
// ============================================================================

__global__ void probe_ibgda_control_plane_latency_kernel(
    uint4* __restrict__ wqe_ring, uint64_t* __restrict__ uar_doorbell_base,
    uint32_t uar_slot_mask,
    uint32_t* __restrict__ mapped_cqe_slot, int iters,
    uint64_t* out_pcie_read_ns, uint64_t* out_ibgda_step_ns,
    uint64_t* out_ibgda_step_cycles, uint32_t* sink) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;

    // Part A: Pure PCIe zero-copy `ld.acquire.sys` dependent read latency
    uint32_t dep = 0u;
    const uint32_t zero_mask = hal::opaque_zero_u32(sink + 1);
    const uint64_t tr0 = hal::read_globaltimer();
    for (int i = 0; i < iters; ++i) {
        const uint32_t* p = mapped_cqe_slot + ((static_cast<uint32_t>(i) * 32u + dep) & 1023u);
        const uint32_t v = hal::ld_acquire_sys_u32(p);
        dep = v & zero_mask;
    }
    const uint64_t tr1 = hal::read_globaltimer();
    out_pcie_read_ns[0] = tr1 - tr0;

    // Part B: Full IBGDA WQE Post + System Fence + MMIO Doorbell Write + CQE Poll Step
    uint32_t acc = dep;
    const uint64_t ti0 = hal::read_globaltimer();
    const uint64_t ci0 = hal::read_clock64();

    for (int i = 0; i < iters; ++i) {
        uint4* wqe = wqe_ring + ((i & 255) * 4);
        const uint32_t seq = static_cast<uint32_t>(i + 1);
        wqe[0] = make_uint4(seq, 0x0a000000u, 64u, 0u);
        wqe[1] = make_uint4(0x1000u, 0u, 0x2000u, 0u);
        wqe[2] = make_uint4(0u, 0u, 0u, 0u);
        wqe[3] = make_uint4(0u, 0u, 0u, seq);

        hal::fence_acq_rel_sys();
        hal::mmio_doorbell_write_u64(
            uar_doorbell_base + (static_cast<uint32_t>(i) & uar_slot_mask),
            static_cast<uint64_t>(seq));

        const uint32_t cqe_val = hal::ld_acquire_sys_u32(mapped_cqe_slot + (i & 255) * 16);
        acc ^= cqe_val;
    }

    const uint64_t ci1 = hal::read_clock64();
    const uint64_t ti1 = hal::read_globaltimer();
    out_ibgda_step_ns[0] = ti1 - ti0;
    out_ibgda_step_cycles[0] = ci1 - ci0;
    hal::prevent_dce_u32(acc, sink);
}

// Multi-Wave Concurrent Doorbell Ring Rate (Shared Single UAR vs Per-Wave Dedicated UAR)
template <bool DistinctUarPerWave>
__global__ void probe_mmio_doorbell_throughput_kernel(
    uint64_t* __restrict__ uar_doorbell_pages, uint32_t distinct_mask, int bells_per_wave) {
    if (hal::lane_id() != 0u) return;  // 1 leader thread per Wave rings the QP Doorbell

    const uint32_t global_wave = static_cast<uint32_t>(hal::global_wave_id());
    uint64_t* uar_slot = DistinctUarPerWave
                             ? (uar_doorbell_pages + ((global_wave & distinct_mask) * 64u))
                             : uar_doorbell_pages;

    for (int i = 0; i < bells_per_wave; ++i) {
        hal::fence_acq_rel_sys();
        hal::mmio_doorbell_write_u64(
            uar_slot, static_cast<uint64_t>(global_wave * 1024u + static_cast<uint32_t>(i)));
    }
}

// ============================================================================
// 3. Hardware RDMA Consistency Boundaries & Async Proxy Fence Overhead (Sec 5.3)
// ============================================================================

template <int ReceiverMode>
__global__ void probe_rdma_receiver_coherence_idiom_kernel(
    const uint32_t* __restrict__ flag_slot, const uint4* __restrict__ payload_buf,
    size_t payload_vec4_count, int msgs, uint64_t* out_cycles, uint32_t* sink) {
    alignas(128) __shared__ uint8_t smem_tma[16384];
    alignas(8) __shared__ uint64_t mbar;
    const uint32_t tid = threadIdx.x;

    const uint32_t s_tile = hal::cvta_smem_u32(smem_tma);
    const uint32_t s_mbar = hal::cvta_smem_u32(&mbar);
    if (tid == 0u) {
        hal::mbarrier_init(s_mbar, 1u);
    }
    hal::cta_barrier();

    uint32_t acc = 0u;
    uint32_t phase = 0u;
    const uint64_t c0 = hal::read_clock64();

    constexpr int kMsgRingSlots = 32;
    for (int m = 0; m < msgs; ++m) {
        const int slot = m % kMsgRingSlots;
        const uint4* msg_ptr = payload_buf + static_cast<size_t>(slot) * payload_vec4_count;

        if constexpr (ReceiverMode == 0) {
            for (size_t i = tid; i < payload_vec4_count; i += blockDim.x) {
                const uint4 v = hal::ld_weak_ca_v4(msg_ptr + i);
                acc ^= v.x ^ v.w;
            }
        } else if constexpr (ReceiverMode == 1) {
            const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(msg_ptr);
            const size_t n_words = payload_vec4_count * 4ull;
            for (size_t i = tid; i < n_words; i += blockDim.x) {
                acc ^= hal::ld_acquire_sys_u32(w_ptr + i);
            }
        } else if constexpr (ReceiverMode == 2) {
            if (tid == 0u) {
                acc ^= hal::ld_acquire_sys_u32(flag_slot + slot);
            }
            hal::cta_barrier();
            for (size_t i = tid; i < payload_vec4_count; i += blockDim.x) {
                const uint4 v = hal::ld_global_cg_v4(msg_ptr + i);
                acc ^= v.x ^ v.w;
            }
        } else if constexpr (ReceiverMode == 3) {
            if (tid == 0u) {
                acc ^= hal::ld_acquire_sys_u32(flag_slot + slot);
                hal::fence_proxy_async_generic();
                constexpr uint32_t kBytes16k = 16384u;
                hal::mbarrier_arrive_expect_tx(s_mbar, kBytes16k);
                hal::tma_g2s_bulk_1d(s_tile, msg_ptr, kBytes16k, s_mbar);
            }
            hal::mbarrier_wait_parity(s_mbar, phase);
            phase ^= 1u;
            if (tid == 0u) acc ^= *reinterpret_cast<const uint32_t*>(&smem_tma[0]);
        }
        hal::cta_barrier();
    }

    const uint64_t c1 = hal::read_clock64();
    hal::prevent_dce_u32(acc, sink);
    if (tid == 0u && blockIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
    }
}

}  // namespace

JsonValue run_ptx_rdma_and_consistency_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher) {
    (void)l2_flusher;
    if (cfg.verbose) {
        std::printf("\n=== [Interconnect 2/2] PTX-Level RDMA, IBGDA MMIO Doorbell & Consistency ===\n");
    }

    DeviceBuffer<uint64_t> d_clk(4);
    DeviceBuffer<uint64_t> d_ns(4);
    DeviceBuffer<uint32_t> d_sink(4);
    d_clk.zero();
    d_ns.zero();
    d_sink.zero();

    JsonValue out = JsonValue::object();

    // ------------------------------------------------------------------------
    // 1. Inter-GPU NVLink PTX One-Sided Load/Store RDMA Ping-Pong Latency
    // ------------------------------------------------------------------------
    int num_gpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&num_gpus));
    if (num_gpus >= 2) {
        const int peer_dev = (ctx.device_id == 0) ? 1 : 0;
        int can_p2p = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_p2p, ctx.device_id, peer_dev));
        if (can_p2p) {
            if (cfg.verbose) {
                std::printf("  [PTX-RDMA] Measuring GPU %d <-> GPU %d NVLink PTX Ping-Pong RTT ...\n",
                            ctx.device_id, peer_dev);
            }
            cudaError_t e0 = cudaDeviceEnablePeerAccess(peer_dev, 0);
            if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            CUDA_CHECK(cudaSetDevice(peer_dev));
            cudaError_t e1 = cudaDeviceEnablePeerAccess(ctx.device_id, 0);
            if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();

            uint32_t* peer_flag = nullptr;
            uint4* peer_payload = nullptr;
            uint32_t* peer_sink = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&peer_flag), 64 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&peer_payload), 64 * sizeof(uint4)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&peer_sink), sizeof(uint32_t)));
            cudaStream_t s_peer;
            CUDA_CHECK(cudaStreamCreateWithFlags(&s_peer, cudaStreamNonBlocking));

            CUDA_CHECK(cudaSetDevice(ctx.device_id));
            DeviceBuffer<uint32_t> local_flag(64);
            DeviceBuffer<uint4> local_payload(64);
            cudaStream_t s_local;
            CUDA_CHECK(cudaStreamCreateWithFlags(&s_local, cudaStreamNonBlocking));

            constexpr int kRoundtrips = 512;
            auto rtt_st = run_calibrated_multi_metric<2>(cfg, [&]() -> std::array<double, 2> {
                local_flag.zero();
                CUDA_CHECK(cudaSetDevice(peer_dev));
                CUDA_CHECK(cudaMemsetAsync(peer_flag, 0, 64 * sizeof(uint32_t), s_peer));
                CUDA_CHECK(cudaStreamSynchronize(s_peer));

                probe_nvlink_ptx_pingpong_responder_kernel<<<1, hal::kWaveSize, 0, s_peer>>>(
                    peer_flag, peer_payload, local_flag.data(), local_payload.data(),
                    kRoundtrips, peer_sink);

                CUDA_CHECK(cudaSetDevice(ctx.device_id));
                probe_nvlink_ptx_pingpong_initiator_kernel<<<1, hal::kWaveSize, 0, s_local>>>(
                    local_flag.data(), local_payload.data(), peer_flag, peer_payload,
                    kRoundtrips, d_ns.data(), d_clk.data(), d_sink.data());

                CUDA_CHECK(cudaStreamSynchronize(s_local));
                CUDA_CHECK(cudaSetDevice(peer_dev));
                CUDA_CHECK(cudaStreamSynchronize(s_peer));
                CUDA_CHECK(cudaSetDevice(ctx.device_id));

                uint64_t total_ns = 0, total_clk = 0;
                CUDA_CHECK(cudaMemcpy(&total_ns, d_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&total_clk, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return {
                    static_cast<double>(total_ns) / kRoundtrips,
                    static_cast<double>(total_clk) / kRoundtrips
                };
            });

            JsonValue nv_pp = JsonValue::object();
            nv_pp["roundtrip_latency_ns"] = rtt_st.metrics[0].median;
            nv_pp["roundtrip_latency_cycles"] = rtt_st.metrics[1].median;
            nv_pp["one_way_latency_ns"] = 0.5 * rtt_st.metrics[0].median;
            out["nvlink_ptx_onesided_pingpong"] = std::move(nv_pp);

            CUDA_CHECK(cudaStreamDestroy(s_local));
            CUDA_CHECK(cudaSetDevice(peer_dev));
            CUDA_CHECK(cudaStreamDestroy(s_peer));
            CUDA_CHECK(cudaFree(peer_flag));
            CUDA_CHECK(cudaFree(peer_payload));
            CUDA_CHECK(cudaFree(peer_sink));
            CUDA_CHECK(cudaSetDevice(ctx.device_id));
        }
    } else if (ctx.sm_count() < 0) {
        probe_nvlink_ptx_pingpong_initiator_kernel<<<1, hal::kWaveSize>>>(
            nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr);
        probe_nvlink_ptx_pingpong_responder_kernel<<<1, hal::kWaveSize>>>(
            nullptr, nullptr, nullptr, nullptr, 0, nullptr);
    }

    // ------------------------------------------------------------------------
    // 2. Kernel-Initiated RDMA (IBGDA) Control-Plane & MMIO Doorbell Benchmarks
    //    (Fixes Defect 6: Explicit Simulation vs Physical BAR0 Labeling + MultiMetric Medians)
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [PTX-RDMA] Calibrating IBGDA PTX WQE + fence.sys + st.mmio Doorbell + CQE poll ...\n");
    }
    {
        constexpr size_t kMappedBytes = 2ull << 20;  // 2 MB zero-copy PCIe system memory
        void* h_mapped = nullptr;
        void* d_mapped = nullptr;
        CUDA_CHECK(cudaHostAlloc(&h_mapped, kMappedBytes, cudaHostAllocMapped));
        std::memset(h_mapped, 0, kMappedBytes);
        CUDA_CHECK(cudaHostGetDevicePointer(&d_mapped, h_mapped, 0));

        DeviceBuffer<uint4> d_wqe_ring(4096);
        d_wqe_ring.zero();
        DeviceBuffer<uint64_t> d_pcie_ns(1);
        DeviceBuffer<uint64_t> d_ibgda_ns(1);
        DeviceBuffer<uint64_t> d_ibgda_clk(1);

        const bool using_physical_bar0 = (cfg.ibgda_uar_bar_ptr != 0ull);
        uint64_t* uar_dev_ptr = using_physical_bar0
                                    ? reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(cfg.ibgda_uar_bar_ptr))
                                    : reinterpret_cast<uint64_t*>(d_mapped);
        // Physical UAR BAR0 page typically exposes one 64-bit BlueFlame/Doorbell register -> mask = 0
        const uint32_t lat_uar_mask = using_physical_bar0 ? 0u : 31u;
        const uint32_t tput_distinct_mask = using_physical_bar0 ? 0u : 63u;
        uint32_t* cqe_dev_ptr = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(d_mapped) + (1ull << 20));

        constexpr int kIters = 512;
        auto ibgda_lat_st = run_calibrated_multi_metric<3>(cfg, [&]() -> std::array<double, 3> {
            probe_ibgda_control_plane_latency_kernel<<<1, hal::kWaveSize>>>(
                d_wqe_ring.data(), uar_dev_ptr, lat_uar_mask, cqe_dev_ptr, kIters,
                d_pcie_ns.data(), d_ibgda_ns.data(), d_ibgda_clk.data(), d_sink.data());
            CUDA_CHECK(cudaDeviceSynchronize());
            uint64_t p_ns = 0, i_ns = 0, i_clk = 0;
            CUDA_CHECK(cudaMemcpy(&p_ns, d_pcie_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&i_ns, d_ibgda_ns.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&i_clk, d_ibgda_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return {
                static_cast<double>(i_ns) / kIters,
                static_cast<double>(i_clk) / kIters,
                static_cast<double>(p_ns) / kIters
            };
        });

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        auto measure_db_rate_mdbps = [&](auto distinct_uar_tag, int blocks, int waves_per_blk) -> double {
            constexpr bool D = decltype(distinct_uar_tag)::value;
            constexpr int kBellsPerWave = 256;
            const double total_bells = static_cast<double>(blocks) * waves_per_blk * kBellsPerWave;
            const int threads = waves_per_blk * static_cast<int>(hal::kWaveSize);
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                CUDA_CHECK(cudaEventRecord(ev0));
                probe_mmio_doorbell_throughput_kernel<D><<<blocks, threads>>>(
                    uar_dev_ptr, tput_distinct_mask, kBellsPerWave);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (ms > 0.0f) ? (total_bells / (ms * 1e-3)) * 1e-6 : 0.0;  // Million Doorbells/s
            });
            return st.median;
        };

        JsonValue ibgda = JsonValue::object();
        ibgda["software_stack_tier"] = "S2";
        ibgda["simulated_via_host_mapped_memory"] = !using_physical_bar0;
        ibgda["measurement_mode"] = using_physical_bar0
                                        ? "physical_rnic_pcie_bar0_uar"
                                        : "simulated_host_pinned_pcie_mapped_memory";
        if (!using_physical_bar0) {
            ibgda["simulation_caveat"] =
                "Doorbell target uses cudaHostAllocMapped host DRAM over PCIe rather than physical RNIC BAR0 UAR "
                "non-posted MMIO credits; pass --ibgda-uar-bar-addr <hex> with a GPU-mapped mlx5 UAR BAR pointer "
                "to calibrate physical NIC doorbell credit limits.";
        }
        ibgda["pcie_sys_acquire_poll_miss_latency_ns"] = ibgda_lat_st.metrics[2].median;
        ibgda["single_qp_wqe_fence_mmio_cqe_step_ns"] = ibgda_lat_st.metrics[0].median;
        ibgda["single_qp_wqe_fence_mmio_cqe_step_cycles"] = ibgda_lat_st.metrics[1].median;
        ibgda["single_warp_doorbell_rate_mops"] = measure_db_rate_mdbps(std::true_type{}, 1, 1);
        ibgda["contended_single_uar_32warps_doorbell_rate_mops"] =
            measure_db_rate_mdbps(std::false_type{}, 8, 4);
        ibgda["multi_qp_distinct_uar_32warps_doorbell_rate_mops"] =
            measure_db_rate_mdbps(std::true_type{}, 8, 4);
        out["ibgda_kernel_initiated_rdma_primitives"] = std::move(ibgda);

        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        CUDA_CHECK(cudaFreeHost(h_mapped));
    }

    // ------------------------------------------------------------------------
    // 3. Hardware RDMA Receiver Coherence Idioms & Async Proxy Fence Overhead
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [PTX-RDMA] Calibrating RDMA receiver L1/L2 coherence idioms & fence.proxy.async ...\n");
    }
    {
        constexpr size_t kMsgBytes = 16384;
        constexpr size_t kMsgVec4 = kMsgBytes / sizeof(uint4);
        DeviceBuffer<uint32_t> d_flags(64);
        DeviceBuffer<uint4> d_payload(64 * kMsgVec4);
        d_flags.zero();
        d_payload.zero();

        auto measure_idiom_cyc = [&](auto mode_tag) -> double {
            constexpr int M = decltype(mode_tag)::value;
            probe_rdma_receiver_coherence_idiom_kernel<M><<<1, 128>>>(
                d_flags.data(), d_payload.data(), kMsgVec4, 4, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaDeviceSynchronize());

            constexpr int kLo = 8, kHi = 40;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_rdma_receiver_coherence_idiom_kernel<M><<<1, 128>>>(
                    d_flags.data(), d_payload.data(), kMsgVec4, kLo, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_rdma_receiver_coherence_idiom_kernel<M><<<1, 128>>>(
                    d_flags.data(), d_payload.data(), kMsgVec4, kHi, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? static_cast<double>(c1 - c0) / (kHi - kLo) : 0.0;
            });
            return st.median;
        };

        const double cyc_weak_ca = measure_idiom_cyc(std::integral_constant<int, 0>{});
        const double cyc_per_word_acq = measure_idiom_cyc(std::integral_constant<int, 1>{});
        const double cyc_flag_acq_plus_cg = measure_idiom_cyc(std::integral_constant<int, 2>{});

        JsonValue coh = JsonValue::object();
        coh["msg_tile_bytes"] = static_cast<uint32_t>(kMsgBytes);
        coh["unsafe_weak_ca_l1_cached_cycles"] = cyc_weak_ca;
        coh["naive_per_word_ld_acquire_sys_cycles"] = cyc_per_word_acq;
        coh["optimal_flag_acquire_sys_plus_bulk_cg_cycles"] = cyc_flag_acq_plus_cg;
        coh["optimal_vs_naive_acquire_speedup"] =
            (cyc_flag_acq_plus_cg > 1e-6) ? (cyc_per_word_acq / cyc_flag_acq_plus_cg) : 1.0;

        if (ctx.supports_tma()) {
            coh["tma_flag_acquire_sys_plus_proxy_fence_cycles"] =
                measure_idiom_cyc(std::integral_constant<int, 3>{});
            if (ctx.is_hopper_sm90()) {
                coh["hopper_flag_acquire_sys_plus_proxy_fence_tma_cycles"] =
                    *coh.find("tma_flag_acquire_sys_plus_proxy_fence_cycles");
            }
        } else if (ctx.sm_count() < 0) {
            probe_rdma_receiver_coherence_idiom_kernel<3><<<1, 128>>>(
                nullptr, nullptr, 0, 0, nullptr, nullptr);
        }
        out["rdma_receiver_coherence_boundaries"] = std::move(coh);
    }

    return out;
}

}  // namespace interconnect
}  // namespace gpucalib
