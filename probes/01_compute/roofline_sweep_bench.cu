#include "01_compute/compute_bench.cuh"
#include "core/adaptive_sweeper.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

namespace gpucalib {
namespace compute {

namespace {

enum class RooflineMemTier : int {
    kHbmStream = 0,
    kL2Resident,
    kSharedMem
};

enum class RooflineIoMix : int {
    kReadOnly_1R = 0,
    kMixed_2R1W = 1
};

enum class RooflinePipe : int {
    kFp32Fma = 0,
    kBf16x2Simd,
    kSfuEx2,
    kTensorCoreBf16,
    kHopperWgmmaBf16,
    kBlackwellTcgen05Bf16,
    kBlackwellTcgen05Fp4
};

template <RooflineMemTier Tier, RooflineIoMix IoMix, RooflinePipe Pipe, int KSteps>
__global__ void probe_roofline_sweep_kernel(
    const uint4* __restrict__ gmem_src0,
    const uint4* __restrict__ gmem_src1,
    uint4* __restrict__ gmem_dst,
    size_t mask_or_limit, int smem_loops,
    uint32_t* sink) {
    constexpr bool kIsTcgen05 =
        (Pipe == RooflinePipe::kBlackwellTcgen05Bf16 || Pipe == RooflinePipe::kBlackwellTcgen05Fp4);
    alignas(1024) __shared__ uint4 smem_buf[768];  // 12 KB (A=4KB, B=8KB)
    alignas(128)  __shared__ uint32_t smem_sf[256];
    __shared__ uint32_t s_tmem_addr;
    alignas(8) __shared__ uint64_t s_mbar;

    const uint32_t tid = threadIdx.x;
    if constexpr (Tier == RooflineMemTier::kSharedMem || Pipe == RooflinePipe::kHopperWgmmaBf16 || kIsTcgen05) {
        smem_buf[tid & 511u] = make_uint4(0x3c003c00u + tid, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u);
        smem_buf[256u + (tid & 511u)] = make_uint4(0x3c003c00u, 0x3c003c00u + tid, 0x3c003c00u, 0x3c003c00u);
        if constexpr (kIsTcgen05) {
            if (tid < 256u) smem_sf[tid] = 0x38383838u;
            if (tid == 0u) {
                s_tmem_addr = 0u;
                hal::mbarrier_init(hal::cvta_smem_u32(&s_mbar), 1u);
            }
        }
        hal::cta_barrier();
    }

    uint32_t tc5_tmem_base = 0u;
    uint32_t tc5_tmem_sfa = 0u;
    uint32_t tc5_tmem_sfb = 0u;
    uint32_t tc5_mbar_u32 = hal::cvta_smem_u32(&s_mbar);
    uint32_t tc5_phase = 0u;
    if constexpr (kIsTcgen05) {
        if (hal::wave_id_in_cta() == 0u) {
            hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(&s_tmem_addr), 256u);
        }
        hal::cta_barrier();
        tc5_tmem_base = s_tmem_addr;
        tc5_tmem_sfa = tc5_tmem_base + 128u;
        tc5_tmem_sfb = tc5_tmem_base + 192u;
        if constexpr (Pipe == RooflinePipe::kBlackwellTcgen05Fp4) {
            if (tid == 0u) {
                const uint64_t sf_desc = hal::make_tcgen05_smem_desc(
                    smem_sf, 16, 128, hal::Tcgen05SmemSwizzle::kNone);
                hal::tcgen05_fence_after_thread_sync();
                hal::tcgen05_cp_32x128b_warpx4_1sm(tc5_tmem_sfa, sf_desc);
                hal::tcgen05_cp_32x128b_warpx4_1sm(tc5_tmem_sfb, sf_desc);
                hal::tcgen05_commit_mbar_1sm(tc5_mbar_u32);
                hal::mbarrier_wait_parity(tc5_mbar_u32, tc5_phase);
                hal::tcgen05_fence_before_thread_sync();
            }
            // The commit above consumes one mbarrier phase. Flip the parity
            // tracker UNIFORMLY for every thread: keeping the flip inside the
            // tid==0 branch desyncs tid0 from the rest of the CTA, and the
            // second compute_body() commit deadlocks the whole kernel (observed
            // as a 100% SM spin on B300 sm_103a, full-run roofline L2/fp4).
            tc5_phase ^= 1u;
            hal::cta_barrier();
        }
        if (tid == 0u) hal::tcgen05_fence_after_thread_sync();
    }

    float f0 = 1.0f, f1 = 1.1f, f2 = 1.2f, f3 = 1.3f;
    uint32_t h0 = 0x3f803f80u, h1 = 0x3f803f80u, h2 = 0x3f803f80u, h3 = 0x3f803f80u;
    float tc_d[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t tc_b[2] = {0x3f803f80u, 0x3f803f80u};
    (void)tc_b;

    constexpr int kWgmmaRegs = (Pipe == RooflinePipe::kHopperWgmmaBf16) ? 64 : 1;
    float wg_d[kWgmmaRegs];
    #pragma unroll
    for (int r = 0; r < kWgmmaRegs; ++r) wg_d[r] = 0.0f;
    const uint64_t wg_da = hal::make_wgmma_smem_desc(&smem_buf[0], 16, 128, hal::WgmmaSwizzle::k128B);
    const uint64_t wg_db = hal::make_wgmma_smem_desc(&smem_buf[256], 16, 128, hal::WgmmaSwizzle::k128B);
    const uint64_t tc5_da = hal::make_tcgen05_smem_desc(&smem_buf[0], 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint64_t tc5_db = hal::make_tcgen05_smem_desc(&smem_buf[256], 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint32_t tc5_idesc = (Pipe == RooflinePipe::kBlackwellTcgen05Fp4)
        ? hal::make_tcgen05_mx_instr_desc(1u, 1u, 128u, 128u, 0u, 0u, 0u)
        : hal::make_tcgen05_instr_desc(1u, 1u, 1u, 128u, 128u);
    (void)wg_da; (void)wg_db; (void)tc5_da; (void)tc5_db; (void)tc5_idesc;

    auto compute_body = [&](uint4 v) {
        if constexpr (KSteps == 0) {
            f0 += hal::bitcast_u32_to_f32((v.x & 0x007fffffu) | 0x3f800000u);
            h0 ^= v.y ^ v.z ^ v.w;
        } else if constexpr (Pipe == RooflinePipe::kFp32Fma) {
            const float vx = hal::bitcast_u32_to_f32((v.x & 0x007fffffu) | 0x3f000000u);
            const float vy = hal::bitcast_u32_to_f32((v.y & 0x007fffffu) | 0x3f000000u);
            const float vz = hal::bitcast_u32_to_f32((v.z & 0x007fffffu) | 0x3f000000u);
            const float vw = hal::bitcast_u32_to_f32((v.w & 0x007fffffu) | 0x3f000000u);
            #pragma unroll
            for (int k = 0; k < KSteps; ++k) {
                hal::alu_fp32_fma_imm(f0, vx);
                hal::alu_fp32_fma_imm(f1, vy);
                hal::alu_fp32_fma_imm(f2, vz);
                hal::alu_fp32_fma_imm(f3, vw);
            }
        } else if constexpr (Pipe == RooflinePipe::kBf16x2Simd) {
            const uint32_t c_bf = 0x38d138d1u;
            #pragma unroll
            for (int k = 0; k < KSteps; ++k) {
                hal::alu_bf16x2_fma(h0, v.x, c_bf);
                hal::alu_bf16x2_fma(h1, v.y, c_bf);
                hal::alu_bf16x2_fma(h2, v.z, c_bf);
                hal::alu_bf16x2_fma(h3, v.w, c_bf);
            }
        } else if constexpr (Pipe == RooflinePipe::kSfuEx2) {
            float vx = hal::bitcast_u32_to_f32((v.x & 0x007fffffu) | 0x3f000000u);
            float vy = hal::bitcast_u32_to_f32((v.y & 0x007fffffu) | 0x3f000000u);
            float vz = hal::bitcast_u32_to_f32((v.z & 0x007fffffu) | 0x3f000000u);
            float vw = hal::bitcast_u32_to_f32((v.w & 0x007fffffu) | 0x3f000000u);
            #pragma unroll
            for (int k = 0; k < KSteps; ++k) {
                const float s0 = hal::sfu_ex2(vx);
                const float s1 = hal::sfu_ex2(vy);
                const float s2 = hal::sfu_ex2(vz);
                const float s3 = hal::sfu_ex2(vw);
                vx = s0 * 0.5f; vy = s1 * 0.5f; vz = s2 * 0.5f; vw = s3 * 0.5f;
            }
            f0 += vx + vy + vz + vw;
        } else if constexpr (Pipe == RooflinePipe::kTensorCoreBf16) {
            const uint32_t frag_a[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < KSteps; ++k) {
                hal::mma_m16n8k16_f32_bf16(tc_d, frag_a, tc_b);
            }
        } else if constexpr (Pipe == RooflinePipe::kHopperWgmmaBf16) {
            // Deposit streamed vector into shared tile without stalling, then issue KSteps async WGMMAs
            smem_buf[tid & 255u].x = v.x;
            hal::wgmma_fence();
            #pragma unroll
            for (int k = 0; k < KSteps; ++k) {
                hal::wgmma_bf16_m64n128k16(wg_d, wg_da, wg_db, 1);
            }
            hal::wgmma_commit();
            hal::wgmma_wait<0>();
        } else if constexpr (Pipe == RooflinePipe::kBlackwellTcgen05Bf16) {
            smem_buf[tid & 255u].x = v.x;
            hal::cta_barrier();
            if (tid == 0u) {
                hal::tcgen05_fence_after_thread_sync();
                #pragma unroll
                for (int k = 0; k < KSteps; ++k) {
                    hal::tcgen05_mma_f16_1sm(tc5_tmem_base, tc5_da, tc5_db, tc5_idesc, 1);
                }
                hal::tcgen05_commit_mbar_1sm(tc5_mbar_u32);
            }
            hal::mbarrier_wait_parity(tc5_mbar_u32, tc5_phase);
            tc5_phase ^= 1u;
            hal::cta_barrier();
        } else if constexpr (Pipe == RooflinePipe::kBlackwellTcgen05Fp4) {
            smem_buf[tid & 255u].x = v.x;
            hal::cta_barrier();
            if (tid == 0u) {
                hal::tcgen05_fence_after_thread_sync();
                #pragma unroll
                for (int k = 0; k < KSteps; ++k) {
                    hal::tcgen05_mma_mxf4nvf4_1sm(
                        tc5_tmem_base, tc5_da, tc5_db, tc5_idesc, tc5_tmem_sfa, tc5_tmem_sfb, 1);
                }
                hal::tcgen05_commit_mbar_1sm(tc5_mbar_u32);
            }
            hal::mbarrier_wait_parity(tc5_mbar_u32, tc5_phase);
            tc5_phase ^= 1u;
            hal::cta_barrier();
        }
    };

    if constexpr (Tier == RooflineMemTier::kHbmStream) {
        // Note: For WarpGroup WGMMA / tcgen05, ensure CTA-uniform loop count
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
        const size_t aligned_limit =
            (Pipe == RooflinePipe::kHopperWgmmaBf16 || kIsTcgen05)
                ? ((mask_or_limit / blockDim.x) * blockDim.x)
                : mask_or_limit;
        size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
        for (size_t i = idx; i < aligned_limit; i += stride) {
            const uint4 v0 = hal::ld_global_cg_v4(gmem_src0 + i);
            if constexpr (IoMix == RooflineIoMix::kMixed_2R1W) {
                const uint4 v1 = hal::ld_global_cg_v4(gmem_src1 + i);
                const uint4 vmix = make_uint4(v0.x ^ v1.x, v0.y + v1.y, v0.z ^ v1.z, v0.w + v1.w);
                compute_body(vmix);
                const uint4 out_v = make_uint4(
                    hal::bitcast_f32_to_u32(f0 + tc_d[0] + wg_d[0]) ^ h0, vmix.y, vmix.z, vmix.w);
                hal::st_global_cs_v4(gmem_dst + i, out_v);
            } else {
                compute_body(v0);
            }
        }
    } else if constexpr (Tier == RooflineMemTier::kL2Resident) {
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
        const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
        #pragma unroll 1
        for (int r = 0; r < smem_loops; ++r) {
            const size_t off = (idx + static_cast<size_t>(r) * step) & mask_or_limit;
            const uint4 v0 = hal::ld_global_cg_v4(gmem_src0 + off);
            if constexpr (IoMix == RooflineIoMix::kMixed_2R1W) {
                const uint4 v1 = hal::ld_global_cg_v4(gmem_src1 + off);
                const uint4 vmix = make_uint4(v0.x ^ v1.x, v0.y + v1.y, v0.z ^ v1.z, v0.w + v1.w);
                compute_body(vmix);
                hal::st_global_wb_v4(gmem_dst + off, vmix);
            } else {
                compute_body(v0);
            }
        }
    } else if constexpr (Tier == RooflineMemTier::kSharedMem) {
        const uint32_t s_idx = tid & 511u;
        #pragma unroll 1
        for (int r = 0; r < smem_loops; ++r) {
            const uint32_t sp = hal::cvta_smem_u32(&smem_buf[(s_idx + static_cast<uint32_t>(r)) & 511u]);
            const uint4 v = hal::ld_shared_v4(sp);
            compute_body(v);
        }
    }

    uint32_t tc5_drain = 0u;
    if constexpr (kIsTcgen05) {
        if (tid == 0u) hal::tcgen05_fence_before_thread_sync();
        hal::cta_barrier();
        if (hal::wave_id_in_cta() == 0u) {
            hal::tcgen05_fence_after_thread_sync();
            tc5_drain = hal::tcgen05_ld_32x32b_x1(tc5_tmem_base);
            hal::tcgen05_wait_ld();
        }
        hal::cta_barrier();
        if (hal::wave_id_in_cta() == 0u) {
            hal::tcgen05_dealloc_1sm(tc5_tmem_base, 256u);
        }
    }

    uint32_t out_mix = hal::bitcast_f32_to_u32(
                           f0 + f1 + f2 + f3 + tc_d[0] + tc_d[1] + tc_d[2] + tc_d[3] +
                           wg_d[0] + wg_d[kWgmmaRegs - 1]) ^
                       h0 ^ h1 ^ h2 ^ h3 ^ tc5_drain;
    hal::prevent_dce_u32(out_mix, sink);
}

struct RooflinePoint {
    int k_steps = 0;
    double arithmetic_intensity = 0.0;
    double achieved_bw_gbps = 0.0;
    double achieved_tflops = 0.0;
};

template <RooflineMemTier Tier, RooflineIoMix IoMix, RooflinePipe Pipe, int KSteps>
RooflinePoint run_single_roofline_point(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher,
    const DeviceBuffer<uint4>& d_src0,
    const DeviceBuffer<uint4>& d_src1,
    DeviceBuffer<uint4>& d_dst,
    size_t l2_mask, DeviceBuffer<uint32_t>& d_sink) {
    constexpr bool kIsTcgen05 =
        (Pipe == RooflinePipe::kBlackwellTcgen05Bf16 || Pipe == RooflinePipe::kBlackwellTcgen05Fp4);
    constexpr int kThreads = kIsTcgen05 ? 128 : 256;
    const int blocks = kIsTcgen05 ? ctx.sm_count()
                                  : ((Pipe == RooflinePipe::kHopperWgmmaBf16) ? (ctx.sm_count() * 2)
                                                                            : (ctx.sm_count() * 4));

    // Bytes transferred per thread step: 16B for 1R, 48B (32B read + 16B write) for 2R1W
    constexpr double kBytesPerStep = (IoMix == RooflineIoMix::kMixed_2R1W) ? 48.0 : 16.0;

    // Math ops per thread step per KStep
    double ops_per_step_per_k = 8.0;
    if constexpr (Pipe == RooflinePipe::kFp32Fma) {
        ops_per_step_per_k = 8.0;
    } else if constexpr (Pipe == RooflinePipe::kBf16x2Simd) {
        ops_per_step_per_k = 16.0;
    } else if constexpr (Pipe == RooflinePipe::kSfuEx2) {
        ops_per_step_per_k = 4.0;  // pure SFU EX2 count
    } else if constexpr (Pipe == RooflinePipe::kTensorCoreBf16) {
#if CALIB_BACKEND_METAX_MACA
        ops_per_step_per_k = (2.0 * 16.0 * 16.0 * 16.0) / static_cast<double>(hal::kWaveSize);
#else
        ops_per_step_per_k = (2.0 * 16.0 * 8.0 * 16.0) / static_cast<double>(hal::kWaveSize);  // 128 FLOPs/thread
#endif
    } else if constexpr (Pipe == RooflinePipe::kHopperWgmmaBf16) {
        // 2 * 64 * 128 * 16 = 262,144 FLOPs per WarpGroup (128 threads) = 2048 FLOPs/thread
        ops_per_step_per_k = (2.0 * 64.0 * 128.0 * 16.0) / 128.0;
    } else if constexpr (Pipe == RooflinePipe::kBlackwellTcgen05Bf16) {
        // 2 * 128 * 128 * 16 = 524,288 FLOPs per CTA (128 threads) = 4096 FLOPs/thread
        ops_per_step_per_k = (2.0 * 128.0 * 128.0 * 16.0) / static_cast<double>(kThreads);
    } else if constexpr (Pipe == RooflinePipe::kBlackwellTcgen05Fp4) {
        // 2 * 128 * 128 * 64 = 2,097,152 FLOPs per CTA (128 threads) = 16384 FLOPs/thread
        ops_per_step_per_k = (2.0 * 128.0 * 128.0 * 64.0) / static_cast<double>(kThreads);
    }

    const double ai = (static_cast<double>(KSteps) * ops_per_step_per_k) / kBytesPerStep;

    size_t hbm_vec4_count = d_src0.size();
    if (KSteps >= 128 || ((Pipe == RooflinePipe::kHopperWgmmaBf16 || kIsTcgen05) && KSteps >= 16)) {
        hbm_vec4_count = std::max<size_t>(d_src0.size() / 8, 1024 * 1024);
    } else if (KSteps >= 32 || ((Pipe == RooflinePipe::kHopperWgmmaBf16 || kIsTcgen05) && KSteps >= 4)) {
        hbm_vec4_count = std::max<size_t>(d_src0.size() / 4, 1024 * 1024);
    }
    if constexpr (Pipe == RooflinePipe::kHopperWgmmaBf16 || kIsTcgen05) {
        hbm_vec4_count = (hbm_vec4_count / kThreads) * kThreads;
    }

    int loops = cfg.quick_mode ? 256 : 1024;
    if (KSteps >= 128) loops = std::max(32, loops / 8);
    else if (KSteps >= 32) loops = std::max(64, loops / 4);

    double total_steps = 0.0;
    if constexpr (Tier == RooflineMemTier::kHbmStream) {
        total_steps = static_cast<double>(hbm_vec4_count);
    } else {
        total_steps = static_cast<double>(blocks) * kThreads * loops;
    }
    const double total_bytes = total_steps * kBytesPerStep;
    const double total_ops = total_steps * (static_cast<double>(KSteps) * ops_per_step_per_k);

    if constexpr (Tier == RooflineMemTier::kL2Resident) {
        probe_roofline_sweep_kernel<Tier, IoMix, Pipe, 0><<<blocks, kThreads>>>(
            d_src0.data(), d_src1.data(), d_dst.data(), l2_mask, 32, d_sink.data());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto sec_stats = run_calibrated_metric(cfg, [&]() -> double {
        if constexpr (Tier == RooflineMemTier::kHbmStream) {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        CUDA_CHECK(cudaEventRecord(ev0));
        if constexpr (Tier == RooflineMemTier::kHbmStream) {
            probe_roofline_sweep_kernel<Tier, IoMix, Pipe, KSteps><<<blocks, kThreads>>>(
                d_src0.data(), d_src1.data(), d_dst.data(), hbm_vec4_count, 0, d_sink.data());
        } else {
            probe_roofline_sweep_kernel<Tier, IoMix, Pipe, KSteps><<<blocks, kThreads>>>(
                d_src0.data(), d_src1.data(), d_dst.data(), l2_mask, loops, d_sink.data());
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return static_cast<double>(ms) * 1e-3;
    });

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    RooflinePoint pt{};
    pt.k_steps = KSteps;
    pt.arithmetic_intensity = ai;
    if (sec_stats.median > 1e-9) {
        pt.achieved_bw_gbps = (total_bytes / sec_stats.median) * 1e-9;
        pt.achieved_tflops = (total_ops / sec_stats.median) * 1e-12;
    }
    return pt;
}

template <RooflineMemTier Tier, RooflineIoMix IoMix, RooflinePipe Pipe, int... Ks>
RooflinePoint dispatch_roofline_k(
    int target_k,
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher,
    const DeviceBuffer<uint4>& d_src0, const DeviceBuffer<uint4>& d_src1, DeviceBuffer<uint4>& d_dst,
    size_t l2_mask, DeviceBuffer<uint32_t>& d_sink,
    std::integer_sequence<int, Ks...>) {
    RooflinePoint result{};
    bool matched = false;
    auto try_one = [&](auto k_const) {
        constexpr int KVal = decltype(k_const)::value;
        if (!matched && target_k == KVal) {
            result = run_single_roofline_point<Tier, IoMix, Pipe, KVal>(
                ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink);
            matched = true;
        }
    };
    (try_one(std::integral_constant<int, Ks>{}), ...);
    return result;
}

template <RooflineMemTier Tier, RooflineIoMix IoMix, RooflinePipe Pipe, int... Ks>
JsonValue run_adaptive_roofline_curve(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher,
    const DeviceBuffer<uint4>& d_src0, const DeviceBuffer<uint4>& d_src1, DeviceBuffer<uint4>& d_dst,
    size_t l2_mask, DeviceBuffer<uint32_t>& d_sink,
    std::integer_sequence<int, Ks...> seq) {
    const std::vector<int> candidates = {Ks...};

    AdaptiveSweepOptions sweep_opts{};
    sweep_opts.enabled = cfg.enable_adaptive_sweep;
    sweep_opts.coarse_stride = cfg.enable_adaptive_sweep ? 3 : 2;
    sweep_opts.max_refinement_depth = 3;
    sweep_opts.second_diff_threshold = 0.22;
    sweep_opts.rel_jump_threshold = 0.20;

    auto sweep_res = run_adaptive_table_sweep(
        candidates,
        sweep_opts,
        [&](int k_val) -> RooflinePoint {
            return dispatch_roofline_k<Tier, IoMix, Pipe>(
                k_val, ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, seq);
        },
        [](const RooflinePoint& p) { return p.arithmetic_intensity; },
        [](const RooflinePoint& p) { return std::max(1e-6, p.achieved_tflops); });

    const auto& pts = sweep_res.points;
    const double peak_bw = pts.empty() ? 0.0 : pts.front().achieved_bw_gbps;
    double peak_compute = 0.0;
    for (const auto& p : pts) {
        peak_compute = std::max(peak_compute, p.achieved_tflops);
    }

    const double ideal_ridge_ai = (peak_bw > 1e-9) ? ((peak_compute * 1000.0) / peak_bw) : 0.0;

    // Linearly interpolate actual achieved TFLOPS at ideal_ridge_ai to quantify knee rounding loss
    double achieved_at_ridge = peak_compute;
    for (size_t i = 1; i < pts.size(); ++i) {
        if (pts[i - 1].arithmetic_intensity <= ideal_ridge_ai &&
            pts[i].arithmetic_intensity >= ideal_ridge_ai) {
            const double span = pts[i].arithmetic_intensity - pts[i - 1].arithmetic_intensity;
            const double alpha =
                (span > 1e-9) ? ((ideal_ridge_ai - pts[i - 1].arithmetic_intensity) / span) : 0.0;
            achieved_at_ridge =
                pts[i - 1].achieved_tflops + alpha * (pts[i].achieved_tflops - pts[i - 1].achieved_tflops);
            break;
        }
    }
    const double knee_efficiency =
        (peak_compute > 1e-9) ? std::clamp(achieved_at_ridge / peak_compute, 0.0, 1.0) : 0.0;

    // Analytical estimate of Smooth-Roofline exponent p from knee_efficiency = 2^(-1/p)
    double est_p = 4.0;
    if (knee_efficiency > 0.5001 && knee_efficiency < 0.995) {
        est_p = -std::log(2.0) / std::log(knee_efficiency);
    }

    JsonValue curve = JsonValue::array();
    for (const auto& p : pts) {
        JsonValue row = JsonValue::object();
        row["k_steps_per_step"] = p.k_steps;
        row["k_steps_per_16b"] = p.k_steps;
        row["arithmetic_intensity_ops_per_byte"] = p.arithmetic_intensity;
        row["achieved_bandwidth_gbps"] = p.achieved_bw_gbps;
        row["achieved_compute_tflops_or_tops"] = p.achieved_tflops;
        curve.push_back(std::move(row));
    }

    JsonValue summary = JsonValue::object();
    summary["io_pattern"] = (IoMix == RooflineIoMix::kMixed_2R1W) ? "2R1W_mixed" : "1R_readonly";
    summary["zero_compute_peak_bw_gbps"] = peak_bw;
    summary["asymptotic_peak_tflops_or_tops"] = peak_compute;
    summary["empirical_ridge_point_ops_per_byte"] = ideal_ridge_ai;
    summary["ridge_point_efficiency_ratio"] = knee_efficiency;
    summary["estimated_lp_norm_exponent_p"] = est_p;
    summary["adaptive_sweep_meta"] = sweep_res.metadata_to_json();
    summary["sweep_points"] = std::move(curve);
    return summary;
}

inline JsonValue extract_compact_lut_curve(const JsonValue& summary) {
    JsonValue compact = JsonValue::object();
    if (const auto* r = summary.find("empirical_ridge_point_ops_per_byte")) {
        compact["ridge_ai_ops_per_byte"] = r->as_double();
    }
    if (const auto* e = summary.find("ridge_point_efficiency_ratio")) {
        compact["ridge_efficiency"] = e->as_double();
    }
    if (const auto* p = summary.find("estimated_lp_norm_exponent_p")) {
        compact["lp_exponent_p"] = p->as_double();
    }
    if (const auto* pts = summary.find("sweep_points")) {
        compact["points"] = *pts;
    }
    return compact;
}

}  // namespace

JsonValue run_roofline_sweep_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher) {
    if (cfg.verbose) {
        std::printf("\n=== [5/5] Empirical Roofline Arithmetic Intensity Sweep (1R & 2R1W + Adaptive Knee) ===\n");
    }

    // Allocate HBM streaming buffers: max(256 MB, 3x L2 size) per stream so 2R1W fits comfortably on any HBM GPU
    const size_t per_buf_bytes = std::max<size_t>(
        cfg.quick_mode ? (192ull << 20) : (384ull << 20),
        3ull * ctx.reported_l2_bytes());
    const size_t n_vec4 = per_buf_bytes / sizeof(uint4);
    DeviceBuffer<uint4> d_src0(n_vec4);
    DeviceBuffer<uint4> d_src1(n_vec4);
    DeviceBuffer<uint4> d_dst(n_vec4);
    d_src0.zero();
    d_src1.zero();
    d_dst.zero();

    // L2 resident working set: largest power-of-two <= min(12 MB, reported_l2 / 3) so 2R1W stays L2-resident
    const size_t target_l2_bytes = std::min<size_t>(
        12ull << 20, std::max<size_t>(2ull << 20, ctx.reported_l2_bytes() / 3));
    size_t l2_vec4 = 1;
    while ((l2_vec4 << 1) <= (target_l2_bytes / sizeof(uint4))) {
        l2_vec4 <<= 1;
    }
    const size_t l2_mask = l2_vec4 - 1;

    DeviceBuffer<uint32_t> d_sink(4);
    d_sink.zero();

    // Dense 21-point candidate table; AdaptiveSweeper evaluates coarse grid first and refines knees!
    using DenseSeq = std::integer_sequence<
        int, 0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128, 192, 256, 512>;
    using WgmmaSeq = std::integer_sequence<
        int, 0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64>;

    JsonValue out = JsonValue::object();
    JsonValue lut = JsonValue::object();

    if (cfg.verbose) std::printf("  [Roofline] Sweeping HBM Cold-Cache tier (1R Read-Only + 2R1W Mixed) ...\n");
    JsonValue hbm_tier = JsonValue::object();
    hbm_tier["fp32_fma"] = run_adaptive_roofline_curve<
        RooflineMemTier::kHbmStream, RooflineIoMix::kReadOnly_1R, RooflinePipe::kFp32Fma>(
        ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, DenseSeq{});
    hbm_tier["fp32_fma_2r1w"] = run_adaptive_roofline_curve<
        RooflineMemTier::kHbmStream, RooflineIoMix::kMixed_2R1W, RooflinePipe::kFp32Fma>(
        ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, DenseSeq{});
    hbm_tier["bf16x2_simd"] = run_adaptive_roofline_curve<
        RooflineMemTier::kHbmStream, RooflineIoMix::kReadOnly_1R, RooflinePipe::kBf16x2Simd>(
        ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, DenseSeq{});
    hbm_tier["sfu_ex2"] = run_adaptive_roofline_curve<
        RooflineMemTier::kHbmStream, RooflineIoMix::kReadOnly_1R, RooflinePipe::kSfuEx2>(
        ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, DenseSeq{});
    hbm_tier["tensor_core_bf16"] = run_adaptive_roofline_curve<
        RooflineMemTier::kHbmStream, RooflineIoMix::kReadOnly_1R, RooflinePipe::kTensorCoreBf16>(
        ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, DenseSeq{});
    hbm_tier["tensor_core_bf16_2r1w"] = run_adaptive_roofline_curve<
        RooflineMemTier::kHbmStream, RooflineIoMix::kMixed_2R1W, RooflinePipe::kTensorCoreBf16>(
        ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, DenseSeq{});

    if (ctx.is_hopper_sm90()) {
        hbm_tier["hopper_wgmma_bf16"] = run_adaptive_roofline_curve<
            RooflineMemTier::kHbmStream, RooflineIoMix::kReadOnly_1R, RooflinePipe::kHopperWgmmaBf16>(
            ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, WgmmaSeq{});
        lut["hbm_hopper_wgmma_bf16"] = extract_compact_lut_curve(*hbm_tier.find("hopper_wgmma_bf16"));
    }
    if (ctx.supports_tcgen05()) {
        hbm_tier["blackwell_tcgen05_bf16"] = run_adaptive_roofline_curve<
            RooflineMemTier::kHbmStream, RooflineIoMix::kReadOnly_1R, RooflinePipe::kBlackwellTcgen05Bf16>(
            ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, WgmmaSeq{});
        hbm_tier["blackwell_tcgen05_nvfp4"] = run_adaptive_roofline_curve<
            RooflineMemTier::kHbmStream, RooflineIoMix::kReadOnly_1R, RooflinePipe::kBlackwellTcgen05Fp4>(
            ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, WgmmaSeq{});
        lut["hbm_blackwell_tcgen05_bf16"] =
            extract_compact_lut_curve(*hbm_tier.find("blackwell_tcgen05_bf16"));
        lut["hbm_blackwell_tcgen05_nvfp4"] =
            extract_compact_lut_curve(*hbm_tier.find("blackwell_tcgen05_nvfp4"));
    }

    lut["hbm_fp32_fma"] = extract_compact_lut_curve(*hbm_tier.find("fp32_fma"));
    lut["hbm_2r1w_fp32_fma"] = extract_compact_lut_curve(*hbm_tier.find("fp32_fma_2r1w"));
    lut["hbm_bf16_tc"] = extract_compact_lut_curve(*hbm_tier.find("tensor_core_bf16"));
    lut["hbm_2r1w_bf16_tc"] = extract_compact_lut_curve(*hbm_tier.find("tensor_core_bf16_2r1w"));
    out["hbm_cold_tier"] = std::move(hbm_tier);

    if (cfg.verbose) std::printf("  [Roofline] Sweeping L2 Cache Resident tier ...\n");
    JsonValue l2_tier = JsonValue::object();
    l2_tier["fp32_fma"] = run_adaptive_roofline_curve<
        RooflineMemTier::kL2Resident, RooflineIoMix::kReadOnly_1R, RooflinePipe::kFp32Fma>(
        ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, DenseSeq{});
    l2_tier["fp32_fma_2r1w"] = run_adaptive_roofline_curve<
        RooflineMemTier::kL2Resident, RooflineIoMix::kMixed_2R1W, RooflinePipe::kFp32Fma>(
        ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, DenseSeq{});
    l2_tier["tensor_core_bf16"] = run_adaptive_roofline_curve<
        RooflineMemTier::kL2Resident, RooflineIoMix::kReadOnly_1R, RooflinePipe::kTensorCoreBf16>(
        ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, DenseSeq{});
    lut["l2_bf16_tc"] = extract_compact_lut_curve(*l2_tier.find("tensor_core_bf16"));
    if (ctx.supports_tcgen05()) {
        l2_tier["blackwell_tcgen05_bf16"] = run_adaptive_roofline_curve<
            RooflineMemTier::kL2Resident, RooflineIoMix::kReadOnly_1R, RooflinePipe::kBlackwellTcgen05Bf16>(
            ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, WgmmaSeq{});
        l2_tier["blackwell_tcgen05_nvfp4"] = run_adaptive_roofline_curve<
            RooflineMemTier::kL2Resident, RooflineIoMix::kReadOnly_1R, RooflinePipe::kBlackwellTcgen05Fp4>(
            ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, WgmmaSeq{});
        lut["l2_blackwell_tcgen05_bf16"] =
            extract_compact_lut_curve(*l2_tier.find("blackwell_tcgen05_bf16"));
        lut["l2_blackwell_tcgen05_nvfp4"] =
            extract_compact_lut_curve(*l2_tier.find("blackwell_tcgen05_nvfp4"));
    }
    out["l2_resident_tier"] = std::move(l2_tier);

    if (cfg.verbose) std::printf("  [Roofline] Sweeping Shared Memory tier ...\n");
    JsonValue smem_tier = JsonValue::object();
    smem_tier["fp32_fma"] = run_adaptive_roofline_curve<
        RooflineMemTier::kSharedMem, RooflineIoMix::kReadOnly_1R, RooflinePipe::kFp32Fma>(
        ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, DenseSeq{});
    smem_tier["sfu_ex2"] = run_adaptive_roofline_curve<
        RooflineMemTier::kSharedMem, RooflineIoMix::kReadOnly_1R, RooflinePipe::kSfuEx2>(
        ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, DenseSeq{});
    smem_tier["tensor_core_bf16"] = run_adaptive_roofline_curve<
        RooflineMemTier::kSharedMem, RooflineIoMix::kReadOnly_1R, RooflinePipe::kTensorCoreBf16>(
        ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, DenseSeq{});
    lut["smem_bf16_tc"] = extract_compact_lut_curve(*smem_tier.find("tensor_core_bf16"));
    if (ctx.supports_tcgen05()) {
        smem_tier["blackwell_tcgen05_bf16"] = run_adaptive_roofline_curve<
            RooflineMemTier::kSharedMem, RooflineIoMix::kReadOnly_1R, RooflinePipe::kBlackwellTcgen05Bf16>(
            ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, WgmmaSeq{});
        smem_tier["blackwell_tcgen05_nvfp4"] = run_adaptive_roofline_curve<
            RooflineMemTier::kSharedMem, RooflineIoMix::kReadOnly_1R, RooflinePipe::kBlackwellTcgen05Fp4>(
            ctx, cfg, l2_flusher, d_src0, d_src1, d_dst, l2_mask, d_sink, WgmmaSeq{});
        lut["smem_blackwell_tcgen05_bf16"] =
            extract_compact_lut_curve(*smem_tier.find("blackwell_tcgen05_bf16"));
        lut["smem_blackwell_tcgen05_nvfp4"] =
            extract_compact_lut_curve(*smem_tier.find("blackwell_tcgen05_nvfp4"));
    }
    out["shared_mem_tier"] = std::move(smem_tier);

    out["empirical_roofline_lut"] = std::move(lut);
    return out;
}

}  // namespace compute
}  // namespace gpucalib
