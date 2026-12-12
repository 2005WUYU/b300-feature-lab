#include "03_movement/movement_bench.cuh"

#include <algorithm>
#include <cstdio>
#include <string>

namespace gpucalib {
namespace movement {

namespace {

// ============================================================================
// 1. Global -> Shared Movement: LSU Register-Staged vs cp.async Multi-Stage
// ============================================================================

__global__ void probe_g2s_lsu_reg_staged_kernel(
    const uint4* __restrict__ g_src, size_t n_vec4, uint32_t* sink) {
    alignas(128) __shared__ uint4 smem_stage[256];
    const uint32_t tid = threadIdx.x;
    const size_t idx = hal::global_thread_id();
    const size_t stride = hal::total_grid_threads();
    const uint32_t s_addr = hal::cvta_smem_u32(&smem_stage[tid]);
    uint32_t acc = 0u;

    for (size_t i = idx; i < n_vec4; i += stride) {
        const uint4 v = hal::ld_global_cg_v4(g_src + i);
        hal::st_shared_v4(s_addr, v);
        hal::cta_barrier();
        acc ^= smem_stage[(tid + 1u) & 255u].x;
        hal::cta_barrier();
    }
    hal::prevent_dce_u32(acc, sink);
}

enum class CpAsyncMode : int {
    kCa4B = 0,
    kCa8B,
    kCa16B,
    kCg16B
};

template <CpAsyncMode Mode>
__global__ void probe_cp_async_width_kernel(
    const uint8_t* __restrict__ g_src, size_t total_bytes, uint32_t* sink) {
    alignas(128) __shared__ uint8_t smem_buf[256 * 16];
    const uint32_t tid = threadIdx.x;
    constexpr size_t kElemBytes =
        (Mode == CpAsyncMode::kCa4B) ? 4 : ((Mode == CpAsyncMode::kCa8B) ? 8 : 16);

    const size_t n_items = total_bytes / kElemBytes;
    const size_t idx = hal::global_thread_id();
    const size_t stride = hal::total_grid_threads();
    const uint32_t s_addr = hal::cvta_smem_u32(&smem_buf[tid * 16u]);
    uint32_t acc = 0u;

    for (size_t i = idx; i < n_items; i += stride) {
        const uint8_t* g_ptr = g_src + i * kElemBytes;
        if constexpr (Mode == CpAsyncMode::kCa4B) {
            hal::cp_async_ca_4b(s_addr, g_ptr);
        } else if constexpr (Mode == CpAsyncMode::kCa8B) {
            hal::cp_async_ca_8b(s_addr, g_ptr);
        } else if constexpr (Mode == CpAsyncMode::kCa16B) {
            hal::cp_async_ca_16b(s_addr, g_ptr);
        } else {
            hal::cp_async_cg_16b(s_addr, g_ptr);
        }
        hal::cp_async_commit();
        hal::cp_async_wait<0>();
        hal::cta_barrier();
        acc ^= *reinterpret_cast<const uint32_t*>(&smem_buf[((tid + 1u) & 255u) * 16u]);
        hal::cta_barrier();
    }
    hal::prevent_dce_u32(acc, sink);
}

// Multi-stage cp.async.cg 16B Pipeline Depth Sweep (Stages = 2, 3, 4) with Compute Overlap
template <int Stages, int FmaPerStage>
__global__ void probe_cp_async_multistage_pipeline_kernel(
    const uint4* __restrict__ g_src, int tiles_per_cta, size_t mask_vec4, uint32_t* sink) {
    alignas(128) __shared__ uint4 smem_pipe[Stages][256];
    const uint32_t tid = threadIdx.x;
    const size_t cta_base = static_cast<size_t>(blockIdx.x) * 256ull;

    float f0 = 1.0f + static_cast<float>(tid) * 1e-6f, f1 = 1.1f, f2 = 1.2f, f3 = 1.3f;
    uint32_t acc = 0u;

    #pragma unroll
    for (int s = 0; s < Stages - 1; ++s) {
        const uint32_t dst_s = hal::cvta_smem_u32(&smem_pipe[s][tid]);
        const uint4* src_g = g_src + ((cta_base + static_cast<size_t>(s) * gridDim.x * 256ull + tid) & mask_vec4);
        hal::cp_async_cg_16b(dst_s, src_g);
        hal::cp_async_commit();
    }

    for (int t = 0; t < tiles_per_cta; ++t) {
        const int write_stage = (t + Stages - 1) % Stages;
        const int read_stage = t % Stages;
        const uint32_t dst_s = hal::cvta_smem_u32(&smem_pipe[write_stage][tid]);
        const uint4* src_g =
            g_src + ((cta_base + static_cast<size_t>(t + Stages - 1) * gridDim.x * 256ull + tid) & mask_vec4);
        hal::cp_async_cg_16b(dst_s, src_g);
        hal::cp_async_commit();

        hal::cp_async_wait<Stages - 1>();
        hal::cta_barrier();

        const uint4 v = smem_pipe[read_stage][(tid + 1u) & 255u];
        acc ^= v.x;
        if constexpr (FmaPerStage > 0) {
            const float vx = hal::bitcast_u32_to_f32((v.x & 0x007fffffu) | 0x3f800000u);
            #pragma unroll
            for (int k = 0; k < FmaPerStage; ++k) {
                hal::alu_fp32_fma_imm(f0, vx);
                hal::alu_fp32_fma_imm(f1, vx);
                hal::alu_fp32_fma_imm(f2, vx);
                hal::alu_fp32_fma_imm(f3, vx);
            }
        }
        hal::cta_barrier();
    }

    hal::cp_async_wait<0>();
    hal::prevent_dce_u32(acc ^ hal::bitcast_f32_to_u32(f0 + f1 + f2 + f3), sink);
}

// ============================================================================
// 2. Shared <-> Register Matrix Units (`ldmatrix` & Hopper `stmatrix`)
// ============================================================================

enum class MatrixMoveOp : int {
    kLdMatrixX1 = 0,
    kLdMatrixX2,
    kLdMatrixX4,
    kLdMatrixX4Trans,
    kStMatrixX4,
    kStMatrixX4Trans
};

template <MatrixMoveOp Op>
__global__ void probe_ldst_matrix_kernel(int iters, uint64_t* out_cycles, uint32_t* sink) {
    alignas(128) __shared__ uint4 smem_mat[512];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = hal::wave_id_in_cta();
    const uint32_t lane = hal::lane_id();

    for (uint32_t i = tid; i < 512u; i += blockDim.x) {
        smem_mat[i] = make_uint4(i + 1u, i + 2u, i + 3u, i + 4u);
    }
    hal::cta_barrier();

    uint32_t row_idx = ((wave_id & 7u) * 64u) + (lane & hal::kWaveMask);
    if constexpr (Op == MatrixMoveOp::kLdMatrixX1) {
        row_idx = ((wave_id & 7u) * 64u) + (lane & 7u);
    } else if constexpr (Op == MatrixMoveOp::kLdMatrixX2) {
        row_idx = ((wave_id & 7u) * 64u) + (lane & 15u);
    }
    const uint32_t s_addr = hal::cvta_smem_u32(&smem_mat[row_idx]);

    uint32_t r0 = lane + 1u, r1 = lane + 2u, r2 = lane + 3u, r3 = lane + 4u;
    uint32_t acc = 0u;

    // Same-address ldmatrix chains are CSE'd and same-address stmatrix chains
    // are dead-store-eliminated by ptxas, silently collapsing the whole matrix
    // movement pattern. Opaque-provenance masks (oz == 0 at runtime, read from
    // the host-zeroed sink buffer) keep all 64 ops with identical runtime
    // addresses.
    const uint32_t oz = hal::opaque_zero_u32(sink);

    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < 64; ++k) {
            const uint32_t addr_k = s_addr ^ (oz & static_cast<uint32_t>(k + 1));
            if constexpr (Op == MatrixMoveOp::kLdMatrixX1) {
                hal::ldmatrix_m8n8_x1(r0, addr_k);
                acc ^= r0;
            } else if constexpr (Op == MatrixMoveOp::kLdMatrixX2) {
                hal::ldmatrix_m8n8_x2(r0, r1, addr_k);
                acc ^= r0 ^ r1;
            } else if constexpr (Op == MatrixMoveOp::kLdMatrixX4) {
                hal::ldmatrix_m8n8_x4(r0, r1, r2, r3, addr_k);
                acc ^= r0 ^ r1 ^ r2 ^ r3;
            } else if constexpr (Op == MatrixMoveOp::kLdMatrixX4Trans) {
                hal::ldmatrix_m8n8_x4_trans(r0, r1, r2, r3, addr_k);
                acc ^= r0 ^ r1 ^ r2 ^ r3;
            } else if constexpr (Op == MatrixMoveOp::kStMatrixX4) {
                hal::stmatrix_m8n8_x4(addr_k, r0, r1, r2, r3);
                r0 += 1u;
            } else if constexpr (Op == MatrixMoveOp::kStMatrixX4Trans) {
                hal::stmatrix_m8n8_x4_trans(addr_k, r0, r1, r2, r3);
                r0 += 1u;
            }
        }
    }

    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();

    hal::prevent_dce_u32(acc ^ r0 ^ smem_mat[lane & hal::kWaveMask].x, sink);
    if (tid == 0u && blockIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
    }
}

// ============================================================================
// 3. Wave Register Shuffle Crossbar (`wave_shfl_*`) Latency & Throughput
// ============================================================================

template <bool DependentLatency>
__global__ void probe_warp_shuffle_kernel(int iters, uint64_t* out_cycles, uint32_t* sink) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = hal::lane_id();
    uint32_t v0 = tid + 1u, v1 = tid + 2u, v2 = tid + 3u, v3 = tid + 4u;

    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        if constexpr (DependentLatency) {
            CALIB_REP_128({
                v0 = hal::wave_shfl_bfly(v0, 1);
            })
        } else {
            CALIB_REP_32({
                const uint32_t o0 = hal::wave_shfl_bfly(v0, 1);
                const uint32_t o1 = hal::wave_shfl_bfly(v1, 2);
                const uint32_t o2 = hal::wave_shfl_idx(v2, 0);
                const uint32_t o3 = hal::wave_shfl_up(v3, 1);
                v0 ^= o3; v1 ^= o0; v2 ^= o1; v3 ^= o2;
            })
        }
    }

    __shared__ uint32_t s_drain[hal::kWaveSize];
    if (tid < hal::kWaveSize) s_drain[lane] = v0 ^ v1 ^ v2 ^ v3;
    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();

    if (tid == 0u && blockIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(s_drain[0], sink);
    }
}

// ============================================================================
// 4. Blackwell TMEM Bandwidth (tcgen05.ld/st/cp), CLC & st.async Probes
// ============================================================================

template <int Mode>  // 0 = tcgen05.ld.32x32b.x16, 1 = tcgen05.st.32x32b.x4, 2 = tcgen05.cp.32x128b
__global__ __launch_bounds__(128, 1)
void probe_tmem_bw_kernel(int iters, uint64_t* out_cycles, uint32_t* sink) {
    alignas(1024) __shared__ uint32_t smem_src[1024];  // 4 KB
    __shared__ uint32_t s_tmem_addr;
    alignas(8) __shared__ uint64_t s_mbar;

    const uint32_t tid = threadIdx.x;
    for (uint32_t idx = tid; idx < 1024u; idx += blockDim.x) smem_src[idx] = 0x3c003c00u ^ idx;
    if (tid == 0u) {
        s_tmem_addr = 0u;
        hal::mbarrier_init(hal::cvta_smem_u32(&s_mbar), 1u);
    }
    hal::cta_barrier();

    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(&s_tmem_addr), 256u);
    }
    hal::cta_barrier();

    const uint32_t tmem_base = s_tmem_addr;
    const uint32_t tmem_warp_addr = hal::tcgen05_tmem_warp_addr(tmem_base, hal::wave_id_in_cta());
    const uint32_t s_mbar_u32 = hal::cvta_smem_u32(&s_mbar);
    const uint64_t sdesc = hal::make_tcgen05_smem_desc(smem_src, 16, 128, hal::Tcgen05SmemSwizzle::kNone);
    uint32_t r16[16];
    for (int k = 0; k < 16; ++k) r16[k] = tid + static_cast<uint32_t>(k);
    uint32_t acc_ld = 0u;

    const uint32_t oz = hal::opaque_zero_u32(sink + 1);
    if constexpr (Mode == 0) {
        // Initialize the entire read footprint outside the timed loop.
        #pragma unroll
        for (int k = 0; k < 32; ++k)
            hal::tcgen05_st_32x32b_x4(tmem_warp_addr + 4*k, tid, k, tid+k, tid^k);
        hal::tcgen05_wait_st();
    }
    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();
    if constexpr (Mode == 0) {
        // Two groups of eight x16 loads avoid needing 256 live registers.
        uint32_t r_ld[8][16];
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            #pragma unroll
            for (int batch = 0; batch < 2; ++batch) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t addr = (tmem_warp_addr + 16*k) ^ (oz & (i*16 + batch*8 + k));
                    hal::tcgen05_ld_32x32b_x16(r_ld[k], addr);
                }
                hal::tcgen05_wait_ld();
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    #pragma unroll
                    for (int col = 0; col < 16; ++col) acc_ld += r_ld[k][col];
                }
            }
        }
    } else if constexpr (Mode == 1) {
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            CALIB_REP_16({
                hal::tcgen05_st_32x32b_x4(tmem_warp_addr, r16[0], r16[1], r16[2], r16[3]);
                hal::tcgen05_st_32x32b_x4(tmem_warp_addr + 4u, r16[4], r16[5], r16[6], r16[7]);
            })
            hal::tcgen05_wait_st();
        }
    } else {
        uint32_t cp_phase = 0u;
        if (tid == 0u) {
            hal::tcgen05_fence_after_thread_sync();
            #pragma unroll 1
            for (int i = 0; i < iters; ++i) {
                CALIB_REP_16({
                    hal::tcgen05_cp_32x128b_warpx4_1sm(tmem_base, sdesc);
                })
                hal::tcgen05_commit_mbar_1sm(s_mbar_u32);
                hal::mbarrier_wait_parity(s_mbar_u32, cp_phase);
                cp_phase ^= 1u;
            }
            hal::tcgen05_fence_before_thread_sync();
        }
    }

    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();

    uint32_t mix = 0u;
    for (int k = 0; k < 16; ++k) mix ^= r16[k];
    mix ^= acc_ld;
    if (hal::wave_id_in_cta() == 0u) {
        mix ^= hal::tcgen05_ld_32x32b_x1(tmem_warp_addr);
        hal::tcgen05_wait_ld();
    }
    hal::prevent_dce_u32(mix, sink);

    hal::cta_barrier();
    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_dealloc_1sm(tmem_base, 256u);
    }
    if (tid == 0u && blockIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
    }
}

__global__ void probe_clc_try_cancel_kernel(uint64_t* out_cycles) {
    alignas(16) __shared__ uint4 s_resp;
    alignas(8)  __shared__ uint64_t s_mbar;

    if (threadIdx.x == 0u) {
        s_resp = make_uint4(0u, 0u, 0u, 0u);
        hal::mbarrier_init(hal::cvta_smem_u32(&s_mbar), 1u);
    }
    hal::cta_barrier();

    const uint32_t s_resp_u32 = hal::cvta_smem_u32(&s_resp);
    const uint32_t s_mbar_u32 = hal::cvta_smem_u32(&s_mbar);
    // One attempt per executing CTA. After a failed cancellation it is not
    // valid to issue further attempts on this work queue from that CTA.
    if (threadIdx.x == 0u) {
        const uint64_t c0 = hal::read_clock64();
        hal::mbarrier_arrive_expect_tx(s_mbar_u32, 16u);
        hal::clc_try_cancel_1sm(s_resp_u32, s_mbar_u32);
        hal::mbarrier_wait_parity(s_mbar_u32, 0u);
        const uint32_t ok = hal::clc_query_cancel_is_canceled(s_resp);
        const uint64_t dt = hal::read_clock64() - c0;
        out_cycles[blockIdx.x] = (dt << 1) | ok;
    }
}

[[maybe_unused]] __global__ void probe_st_async_cluster_kernel(
    int iters, uint64_t* out_cycles, uint32_t* sink) {
    alignas(128) __shared__ uint4 s_buf[16 * 128];
    alignas(8)   __shared__ uint64_t s_mbar;

    const uint32_t tid = threadIdx.x;
    const uint32_t cta_rank = hal::cluster_ctaid_x();
    const uint32_t cluster_dim = hal::cluster_nctaid_x();
    const uint32_t peer_rank = (cluster_dim > 1u) ? (cta_rank ^ 1u) : cta_rank;

    s_buf[tid & 255u] = make_uint4(tid, tid + 1u, tid + 2u, tid + 3u);
    if (tid == 0u) {
        hal::mbarrier_init(hal::cvta_smem_u32(&s_mbar), 1u);
    }
    hal::cluster_barrier();

    const uint32_t remote_dst = hal::mapa_shared_cluster(
        hal::cvta_smem_u32(&s_buf[tid & 255u]), peer_rank);
    const uint32_t remote_mbar = hal::mapa_shared_cluster(
        hal::cvta_smem_u32(&s_mbar), peer_rank);
    const uint32_t local_mbar = hal::cvta_smem_u32(&s_mbar);
    const uint4 payload = make_uint4(tid + 11u, tid + 22u, tid + 33u, tid + 44u);
    uint32_t phase = 0u;

    hal::cluster_barrier();
    const uint64_t c0 = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        if (tid == 0u) {
            hal::mbarrier_arrive_expect_tx(local_mbar, blockDim.x * 16u * 16u);
        }
        hal::cluster_barrier();
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            hal::st_async_shared_cluster_v4(remote_dst + j * blockDim.x * 16u, payload, remote_mbar);
        hal::mbarrier_wait_parity(local_mbar, phase);
        phase ^= 1u;
    }

    hal::cluster_barrier();
    const uint64_t c1 = hal::read_clock64();

    hal::prevent_dce_u32(s_buf[tid & 255u].x, sink);
    if (tid == 0u && blockIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
    }
}

}  // namespace

JsonValue run_intra_sm_movement_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher) {
    if (cfg.verbose) {
        std::printf("\n=== [Movement 1/3] Intra-SM Movement: cp.async, ldmatrix/stmatrix & shfl ===\n");
    }

    const size_t arena_bytes = std::max<size_t>(
        cfg.quick_mode ? (128ull << 20) : (256ull << 20),
        static_cast<size_t>(4) * ctx.reported_l2_bytes());
    DeviceBuffer<uint4> d_src(arena_bytes / sizeof(uint4));
    DeviceBuffer<uint64_t> d_clk(4);
    DeviceBuffer<uint32_t> d_sink(4);
    d_src.zero();
    d_clk.zero();
    d_sink.zero();

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const int blocks = ctx.sm_count() * 2;
    constexpr int kThreads = 256;

    JsonValue out = JsonValue::object();

    if (cfg.verbose) {
        std::printf("  [Movement] Comparing Global->Shared LSU register-staged vs cp.async ...\n");
    }
    auto measure_g2s_bw = [&](auto launcher) -> double {
        const double total_bytes = static_cast<double>(d_src.bytes());
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            launcher();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms > 0.0f) ? (total_bytes / (ms * 1e-3)) * 1e-9 : 0.0;
        });
        return st.median;
    };

    JsonValue g2s_cmp = JsonValue::object();
    g2s_cmp["lsu_reg_staged_16B_gbps"] = measure_g2s_bw([&]() {
        probe_g2s_lsu_reg_staged_kernel<<<blocks, kThreads>>>(d_src.data(), d_src.size(), d_sink.data());
    });
    g2s_cmp["cp_async_ca_4B_gbps"] = measure_g2s_bw([&]() {
        probe_cp_async_width_kernel<CpAsyncMode::kCa4B><<<blocks, kThreads>>>(
            reinterpret_cast<const uint8_t*>(d_src.data()), d_src.bytes(), d_sink.data());
    });
    g2s_cmp["cp_async_ca_8B_gbps"] = measure_g2s_bw([&]() {
        probe_cp_async_width_kernel<CpAsyncMode::kCa8B><<<blocks, kThreads>>>(
            reinterpret_cast<const uint8_t*>(d_src.data()), d_src.bytes(), d_sink.data());
    });
    g2s_cmp["cp_async_ca_16B_gbps"] = measure_g2s_bw([&]() {
        probe_cp_async_width_kernel<CpAsyncMode::kCa16B><<<blocks, kThreads>>>(
            reinterpret_cast<const uint8_t*>(d_src.data()), d_src.bytes(), d_sink.data());
    });
    g2s_cmp["cp_async_cg_bypass_l1_16B_gbps"] = measure_g2s_bw([&]() {
        probe_cp_async_width_kernel<CpAsyncMode::kCg16B><<<blocks, kThreads>>>(
            reinterpret_cast<const uint8_t*>(d_src.data()), d_src.bytes(), d_sink.data());
    });
    out["global_to_shared_width_comparison"] = std::move(g2s_cmp);

    if (cfg.verbose) {
        std::printf("  [Movement] Sweeping cp.async multi-stage pipeline depth (2..4 stages) ...\n");
    }
    size_t p2_vec4 = 1;
    while ((p2_vec4 << 1) <= d_src.size()) p2_vec4 <<= 1;
    const size_t mask_v4 = p2_vec4 - 1;
    const int tiles_per_cta = cfg.quick_mode ? 256 : 512;
    const double pipe_bytes = static_cast<double>(blocks) * tiles_per_cta * 256.0 * 16.0;

    auto run_pipe = [&](auto stg_tag, auto fma_tag) -> double {
        constexpr int S = decltype(stg_tag)::value;
        constexpr int F = decltype(fma_tag)::value;
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            probe_cp_async_multistage_pipeline_kernel<S, F><<<blocks, kThreads>>>(
                d_src.data(), tiles_per_cta, mask_v4, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms > 0.0f) ? (pipe_bytes / (ms * 1e-3)) * 1e-9 : 0.0;
        });
        return st.median;
    };

    JsonValue pipe_lut = JsonValue::array();
    auto add_stage_row = [&](auto stg_tag) {
        JsonValue row = JsonValue::object();
        row["pipeline_stages"] = decltype(stg_tag)::value;
        row["pure_copy_effective_gbps"] = run_pipe(stg_tag, std::integral_constant<int, 0>{});
        row["with_64_fma_compute_effective_gbps"] = run_pipe(stg_tag, std::integral_constant<int, 16>{});
        pipe_lut.push_back(std::move(row));
    };
    add_stage_row(std::integral_constant<int, 2>{});
    add_stage_row(std::integral_constant<int, 3>{});
    add_stage_row(std::integral_constant<int, 4>{});
    out["cp_async_multistage_pipeline"] = std::move(pipe_lut);

    if (cfg.verbose) {
        std::printf("  [Movement] Calibrating ldmatrix & Hopper stmatrix (.trans vs non-trans) ...\n");
    }
    auto measure_mat_move = [&](auto op_tag, double bytes_per_wave_inst) -> double {
        constexpr MatrixMoveOp Op = decltype(op_tag)::value;
        constexpr int kWaves = 8;
        constexpr int kMatThreads = kWaves * static_cast<int>(hal::kWaveSize);
        constexpr int kLo = 16, kHi = 64;
        const double delta_bytes =
            static_cast<double>(kHi - kLo) * 64.0 * kWaves * bytes_per_wave_inst;
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_ldst_matrix_kernel<Op><<<1, kMatThreads>>>(kLo, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_ldst_matrix_kernel<Op><<<1, kMatThreads>>>(kHi, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? (delta_bytes / static_cast<double>(c1 - c0)) : 0.0;
        });
        return st.median;
    };

    JsonValue mat_move = JsonValue::object();
    mat_move["ldmatrix_m8n8_x1_bytes_per_cycle_sm"] =
        measure_mat_move(std::integral_constant<MatrixMoveOp, MatrixMoveOp::kLdMatrixX1>{}, 128.0);
    mat_move["ldmatrix_m8n8_x2_bytes_per_cycle_sm"] =
        measure_mat_move(std::integral_constant<MatrixMoveOp, MatrixMoveOp::kLdMatrixX2>{}, 256.0);
    mat_move["ldmatrix_m8n8_x4_bytes_per_cycle_sm"] =
        measure_mat_move(std::integral_constant<MatrixMoveOp, MatrixMoveOp::kLdMatrixX4>{}, 512.0);
    mat_move["ldmatrix_m8n8_x4_trans_bytes_per_cycle_sm"] =
        measure_mat_move(std::integral_constant<MatrixMoveOp, MatrixMoveOp::kLdMatrixX4Trans>{}, 512.0);

    if (ctx.supports_tma()) {
        mat_move["stmatrix_m8n8_x4_bytes_per_cycle_sm"] =
            measure_mat_move(std::integral_constant<MatrixMoveOp, MatrixMoveOp::kStMatrixX4>{}, 512.0);
        mat_move["stmatrix_m8n8_x4_trans_bytes_per_cycle_sm"] =
            measure_mat_move(std::integral_constant<MatrixMoveOp, MatrixMoveOp::kStMatrixX4Trans>{}, 512.0);
        if (ctx.is_hopper_sm90()) {
            mat_move["hopper_stmatrix_m8n8_x4_bytes_per_cycle_sm"] =
                *mat_move.find("stmatrix_m8n8_x4_bytes_per_cycle_sm");
            mat_move["hopper_stmatrix_m8n8_x4_trans_bytes_per_cycle_sm"] =
                *mat_move.find("stmatrix_m8n8_x4_trans_bytes_per_cycle_sm");
        }
    }
    out["warp_matrix_smem_reg_units"] = std::move(mat_move);

    if (ctx.supports_tcgen05()) {
        if (cfg.verbose) {
            std::printf("  [Movement] Calibrating Blackwell TMEM (tcgen05.ld/st/cp), CLC & st.async ...\n");
        }
        JsonValue bw_move = JsonValue::object();
        auto measure_tmem_bpc = [&](auto mode_tag, double bytes_per_iter) -> double {
            constexpr int M = decltype(mode_tag)::value;
            constexpr int kLo = 4, kHi = 20;
            const double delta_bytes = static_cast<double>(kHi - kLo) * bytes_per_iter;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_tmem_bw_kernel<M><<<1, 128>>>(kLo, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_tmem_bw_kernel<M><<<1, 128>>>(kHi, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? (delta_bytes / static_cast<double>(c1 - c0)) : 0.0;
            });
            return st.median;
        };
        // ld.x16 = 16 regs * 4B * 128 threads * 16 reps = 131,072 B/iter
        bw_move["tmem_ld_32x32b_x16_bytes_per_cycle_sm"] =
            measure_tmem_bpc(std::integral_constant<int, 0>{}, 16.0 * 16.0 * 4.0 * 128.0);
        // st.x4 x 2 = 8 regs * 4B * 128 threads * 16 reps = 65,536 B/iter
        bw_move["tmem_st_32x32b_x4_bytes_per_cycle_sm"] =
            measure_tmem_bpc(std::integral_constant<int, 1>{}, 16.0 * 8.0 * 4.0 * 128.0);
        // cp.32x128b.warpx4 = 32 lanes * 16B * 4 warps = 2048 B per op * 16 reps = 32,768 B/iter
        bw_move["tmem_cp_32x128b_warpx4_bytes_per_cycle_sm"] =
            measure_tmem_bpc(std::integral_constant<int, 2>{}, 16.0 * 2048.0);

        {
            const int n = ctx.sm_count() * 128;
            DeviceBuffer<uint64_t> result(n);
            std::vector<uint64_t> host(n);
            std::vector<double> successes, failures;
            size_t skipped = 0;
            for (int r = -cfg.effective_warmup(); r < cfg.effective_rounds(); ++r) {
                result.zero();
                probe_clc_try_cancel_kernel<<<n, 32>>>(result.data());
                CUDA_CHECK(cudaMemcpy(host.data(), result.data(), n*sizeof(uint64_t), cudaMemcpyDeviceToHost));
                if (r < 0) continue;
                for (uint64_t t : host) {
                    if (!t) { ++skipped; continue; }
                    (t & 1 ? successes : failures).push_back(static_cast<double>(t >> 1));
                }
            }
            bw_move["clc_attempt_grid_blocks"] = n;
            bw_move["clc_success_count"] = static_cast<int>(successes.size());
            bw_move["clc_failure_count"] = static_cast<int>(failures.size());
            bw_move["clc_canceled_ctas"] = static_cast<int>(skipped);
            bw_move["clc_accounting_ok"] = skipped == successes.size();
            bw_move["clc_success_cycles"] = successes.empty() ? JsonValue(nullptr) : compute_stats(successes).to_json();
            bw_move["clc_failure_cycles"] = failures.empty() ? JsonValue(nullptr) : compute_stats(failures).to_json();
        }

        // st.async.shared::cluster v4 remote SMEM push bandwidth (Cluster=2)
#if !CALIB_BACKEND_METAX_MACA && defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
        {
            constexpr int kLo = 4, kHi = 20;
            constexpr int kThreadsAsync = 128;
            cudaLaunchConfig_t lcfg{};
            lcfg.gridDim = dim3(2u, 1u, 1u);
            lcfg.blockDim = dim3(kThreadsAsync, 1u, 1u);
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeClusterDimension;
            attr.val.clusterDim = {2u, 1u, 1u};
            lcfg.attrs = &attr;
            lcfg.numAttrs = 1u;
            const double delta_bytes = static_cast<double>(kHi - kLo) * kThreadsAsync * 16.0 * 16.0;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                CUDA_CHECK(cudaLaunchKernelEx(&lcfg, probe_st_async_cluster_kernel, kLo, d_clk.data(), d_sink.data()));
                CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaLaunchKernelEx(&lcfg, probe_st_async_cluster_kernel, kHi, d_clk.data(), d_sink.data()));
                CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? (delta_bytes / static_cast<double>(c1 - c0)) : 0.0;
            });
            bw_move["st_async_cluster_v4_bytes_per_cycle_per_cta"] = st.median;
        }
#endif
        out["blackwell_tmem_and_clc_movement"] = std::move(bw_move);
    }

    if (cfg.verbose) {
        std::printf("  [Movement] Calibrating Wave Register Shuffle (wave_shfl_*) ...\n");
    }
    JsonValue shfl = JsonValue::object();
    {
        constexpr int kLo = 16, kHi = 64;
        auto lat_st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_warp_shuffle_kernel<true><<<1, hal::kWaveSize>>>(kLo, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_warp_shuffle_kernel<true><<<1, hal::kWaveSize>>>(kHi, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) / ((kHi - kLo) * 128.0) : 0.0;
        });

        constexpr int kWaves = 8;
        constexpr int kShflThreads = kWaves * static_cast<int>(hal::kWaveSize);
        const double bytes_per_wave_shfl = static_cast<double>(hal::kWaveSize) * 4.0;
        const double delta_bytes =
            static_cast<double>(kHi - kLo) * 128.0 * kWaves * bytes_per_wave_shfl;
        auto tput_st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_warp_shuffle_kernel<false><<<1, kShflThreads>>>(kLo, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_warp_shuffle_kernel<false><<<1, kShflThreads>>>(kHi, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? (delta_bytes / static_cast<double>(c1 - c0)) : 0.0;
        });

        shfl["true_latency_cycles"] = lat_st.median;
        shfl["peak_shuffle_bytes_per_cycle_sm"] = tput_st.median;
    }
    out["warp_shuffle_unit"] = std::move(shfl);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return out;
}

}  // namespace movement
}  // namespace gpucalib
