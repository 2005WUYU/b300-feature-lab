#include "01_compute/compute_bench.cuh"

#include <cstdio>
#include <string>

namespace gpucalib {
namespace compute {

namespace {

// ============================================================================
// Part A: Wave-level Synchronous Tensor Core Probes (HAL mma_*)
// ============================================================================

enum class WarpMmaKind : int {
    kF16AccF32 = 0,
    kF16AccF16,
    kBf16AccF32,
    kTf32AccF32,
    kFp8E4m3AccF32,
    kFp8E4m3AccF16,
    kInt8AccS32,
    kFp64M8N8K4,
    kFp64M16N8K16,
    kSparse2to4F16AccF32
};

template <WarpMmaKind Kind, bool DependentLatency>
__global__ void probe_warp_mma_kernel(
    int iters, uint32_t seed_u32, uint64_t* out_cycles, uint32_t* sink) {
    const uint32_t tid = threadIdx.x;
    uint32_t a[4] = {seed_u32 + tid, seed_u32 ^ 1u, seed_u32 + 2u, seed_u32 ^ 3u};
    uint32_t b[4] = {seed_u32 + 5u, seed_u32 ^ 7u, seed_u32 + 9u, seed_u32 ^ 11u};
    // Valid 2:4 ordered metadata nibble 0x4 (idx0=0, idx1=1) repeated across 8 nibbles
    const uint32_t sp_meta = 0x44444444u;

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.1f, 0.1f, 0.1f, 0.1f};
    float d2[4] = {0.2f, 0.2f, 0.2f, 0.2f};
    float d3[4] = {0.3f, 0.3f, 0.3f, 0.3f};

    uint32_t h0[2] = {0, 0}, h1[2] = {1, 1}, h2[2] = {2, 2}, h3[2] = {3, 3};
    int32_t s0[4] = {0, 0, 0, 0}, s1[4] = {1, 1, 1, 1}, s2[4] = {2, 2, 2, 2}, s3[4] = {3, 3, 3, 3};

    double fd_a[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    double fd_b[4] = {1.0, 1.0, 1.0, 1.0};
    double fd0[4] = {0.0, 0.0, 0.0, 0.0};
    double fd1[4] = {0.1, 0.1, 0.1, 0.1};
    (void)a; (void)b; (void)sp_meta; (void)fd_a; (void)fd_b;

    hal::cta_barrier();
    const uint64_t start_clk = hal::read_clock64();

    // On sm_103a, m16n8k16 FP64 expands to 8 DMMA.884 operations.
    // Use four PTX MMAs in that case to keep the loop in the instruction cache.
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        if constexpr (Kind == WarpMmaKind::kF16AccF32) {
            if constexpr (DependentLatency) {
                CALIB_REP_64(hal::mma_m16n8k16_f32_f16(d0, a, b);)
            } else {
                CALIB_REP_16({
                    hal::mma_m16n8k16_f32_f16(d0, a, b);
                    hal::mma_m16n8k16_f32_f16(d1, a, b);
                    hal::mma_m16n8k16_f32_f16(d2, a, b);
                    hal::mma_m16n8k16_f32_f16(d3, a, b);
                })
            }
        } else if constexpr (Kind == WarpMmaKind::kF16AccF16) {
            if constexpr (DependentLatency) {
                CALIB_REP_64(hal::mma_m16n8k16_f16_f16(h0, a, b);)
            } else {
                CALIB_REP_16({
                    hal::mma_m16n8k16_f16_f16(h0, a, b);
                    hal::mma_m16n8k16_f16_f16(h1, a, b);
                    hal::mma_m16n8k16_f16_f16(h2, a, b);
                    hal::mma_m16n8k16_f16_f16(h3, a, b);
                })
            }
        } else if constexpr (Kind == WarpMmaKind::kBf16AccF32) {
            if constexpr (DependentLatency) {
                CALIB_REP_64(hal::mma_m16n8k16_f32_bf16(d0, a, b);)
            } else {
                CALIB_REP_16({
                    hal::mma_m16n8k16_f32_bf16(d0, a, b);
                    hal::mma_m16n8k16_f32_bf16(d1, a, b);
                    hal::mma_m16n8k16_f32_bf16(d2, a, b);
                    hal::mma_m16n8k16_f32_bf16(d3, a, b);
                })
            }
        } else if constexpr (Kind == WarpMmaKind::kTf32AccF32) {
            if constexpr (DependentLatency) {
                CALIB_REP_64(hal::mma_m16n8k8_f32_tf32(d0, a, b);)
            } else {
                CALIB_REP_16({
                    hal::mma_m16n8k8_f32_tf32(d0, a, b);
                    hal::mma_m16n8k8_f32_tf32(d1, a, b);
                    hal::mma_m16n8k8_f32_tf32(d2, a, b);
                    hal::mma_m16n8k8_f32_tf32(d3, a, b);
                })
            }
        } else if constexpr (Kind == WarpMmaKind::kFp8E4m3AccF32) {
            if constexpr (DependentLatency) {
                CALIB_REP_64(hal::mma_m16n8k32_f32_e4m3(d0, a, b);)
            } else {
                CALIB_REP_16({
                    hal::mma_m16n8k32_f32_e4m3(d0, a, b);
                    hal::mma_m16n8k32_f32_e4m3(d1, a, b);
                    hal::mma_m16n8k32_f32_e4m3(d2, a, b);
                    hal::mma_m16n8k32_f32_e4m3(d3, a, b);
                })
            }
        } else if constexpr (Kind == WarpMmaKind::kFp8E4m3AccF16) {
            if constexpr (DependentLatency) {
                CALIB_REP_64(hal::mma_m16n8k32_f16_e4m3(h0, a, b);)
            } else {
                CALIB_REP_16({
                    hal::mma_m16n8k32_f16_e4m3(h0, a, b);
                    hal::mma_m16n8k32_f16_e4m3(h1, a, b);
                    hal::mma_m16n8k32_f16_e4m3(h2, a, b);
                    hal::mma_m16n8k32_f16_e4m3(h3, a, b);
                })
            }
        } else if constexpr (Kind == WarpMmaKind::kInt8AccS32) {
            if constexpr (DependentLatency) {
                CALIB_REP_64(hal::mma_m16n8k32_s32_s8(s0, a, b);)
            } else {
                CALIB_REP_16({
                    hal::mma_m16n8k32_s32_s8(s0, a, b);
                    hal::mma_m16n8k32_s32_s8(s1, a, b);
                    hal::mma_m16n8k32_s32_s8(s2, a, b);
                    hal::mma_m16n8k32_s32_s8(s3, a, b);
                })
            }
        } else if constexpr (Kind == WarpMmaKind::kFp64M8N8K4) {
            if constexpr (DependentLatency) {
                CALIB_REP_64(hal::mma_m8n8k4_f64(fd0, fd_a[0], fd_b[0]);)
            } else {
                CALIB_REP_32({
                    hal::mma_m8n8k4_f64(fd0, fd_a[0], fd_b[0]);
                    hal::mma_m8n8k4_f64(fd1, fd_a[0], fd_b[0]);
                })
            }
        } else if constexpr (Kind == WarpMmaKind::kFp64M16N8K16) {
            if constexpr (DependentLatency) {
                CALIB_REP_4(hal::mma_m16n8k16_f64(fd0, fd_a, fd_b);)
            } else {
                CALIB_REP_2({
                    hal::mma_m16n8k16_f64(fd0, fd_a, fd_b);
                    hal::mma_m16n8k16_f64(fd1, fd_a, fd_b);
                })
            }
        } else if constexpr (Kind == WarpMmaKind::kSparse2to4F16AccF32) {
            if constexpr (DependentLatency) {
                CALIB_REP_64(hal::mma_sp_2to4_m16n8k32_f32_f16(d0, a, b, sp_meta);)
            } else {
                CALIB_REP_16({
                    hal::mma_sp_2to4_m16n8k32_f32_f16(d0, a, b, sp_meta);
                    hal::mma_sp_2to4_m16n8k32_f32_f16(d1, a, b, sp_meta);
                    hal::mma_sp_2to4_m16n8k32_f32_f16(d2, a, b, sp_meta);
                    hal::mma_sp_2to4_m16n8k32_f32_f16(d3, a, b, sp_meta);
                })
            }
        }
    }

    hal::cta_barrier();
    const uint64_t end_clk = hal::read_clock64();

    uint32_t mix = hal::bitcast_f32_to_u32(
                       (d0[0] + d0[1] + d0[2] + d0[3]) +
                       (d1[0] + d1[1] + d1[2] + d1[3]) +
                       (d2[0] + d2[1] + d2[2] + d2[3]) +
                       (d3[0] + d3[1] + d3[2] + d3[3])) ^
                   (h0[0] ^ h0[1] ^ h1[0] ^ h1[1] ^ h2[0] ^ h2[1] ^ h3[0] ^ h3[1]) ^
                   static_cast<uint32_t>(
                       (s0[0] ^ s0[1] ^ s0[2] ^ s0[3]) ^
                       (s1[0] ^ s1[1] ^ s1[2] ^ s1[3]) ^
                       (s2[0] ^ s2[1] ^ s2[2] ^ s2[3]) ^
                       (s3[0] ^ s3[1] ^ s3[2] ^ s3[3])) ^
                   hal::low_u32_from_f64(
                       (fd0[0] + fd0[1] + fd0[2] + fd0[3]) +
                       (fd1[0] + fd1[1] + fd1[2] + fd1[3]));
    hal::prevent_dce_u32(mix, sink);

    record_cta_span(start_clk, end_clk, out_cycles);
}

// ============================================================================
// Part B: Hopper (sm_90a) Asynchronous Warp-Group WGMMA Probes (Full N Sweep)
// ============================================================================

enum class WgmmaKind : int {
    kBf16M64N8K16_F32 = 0,
    kBf16M64N16K16_F32,
    kBf16M64N32K16_F32,
    kBf16M64N64K16_F32,
    kBf16M64N128K16_F32,
    kBf16M64N256K16_F32,
    kF16M64N128K16_F32,
    kTf32M64N128K8_F32,
    kE4m3M64N128K32_F32,
    kE4m3M64N256K32_F32,
    kE4m3M64N128K32_F16,
    kS8M64N128K32_S32
};

template <WgmmaKind Kind>
constexpr bool is_n256_wgmma() {
    return Kind == WgmmaKind::kBf16M64N256K16_F32 ||
           Kind == WgmmaKind::kE4m3M64N256K32_F32;
}

template <WgmmaKind Kind>
constexpr int wgmma_max_threads_per_cta() {
    return is_n256_wgmma<Kind>() ? 128 : 256;
}

template <WgmmaKind Kind, bool SingleGroupLatency>
__global__ __launch_bounds__(wgmma_max_threads_per_cta<Kind>(), 1)
void probe_wgmma_kernel(int iters, uint64_t* out_cycles, uint32_t* sink) {
    alignas(1024) __shared__ uint32_t smem_a[1024];  // 4 KB
    alignas(1024) __shared__ uint32_t smem_b[2048];  // 8 KB

    for (uint32_t idx = threadIdx.x; idx < 1024u; idx += blockDim.x) {
        smem_a[idx] = 0x3c003c00u ^ (idx & 15u);
    }
    for (uint32_t idx = threadIdx.x; idx < 2048u; idx += blockDim.x) {
        smem_b[idx] = 0x3c003c00u ^ (idx & 15u);
    }
    hal::cta_barrier();

    const uint64_t desc_a = hal::make_wgmma_smem_desc(smem_a, 16, 128, hal::WgmmaSwizzle::k128B);
    const uint64_t desc_b = hal::make_wgmma_smem_desc(smem_b, 16, 128, hal::WgmmaSwizzle::k128B);

    constexpr int kF32AccRegs = is_n256_wgmma<Kind>() ? 128 : 64;
    float acc_f32[kF32AccRegs];
    #pragma unroll
    for (int k = 0; k < kF32AccRegs; ++k) acc_f32[k] = 0.0f;

    uint32_t acc_f16[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) acc_f16[k] = 0u;

    int32_t acc_s32[64];
    #pragma unroll
    for (int k = 0; k < 64; ++k) acc_s32[k] = 0;

    hal::cta_barrier();
    const uint64_t start_clk = hal::read_clock64();

    // Each outer iteration executes 16 WGMMA instructions per WarpGroup (128 threads)
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        auto step_op = [&]() {
            if constexpr (Kind == WgmmaKind::kBf16M64N8K16_F32) {
                hal::wgmma_bf16_m64n8k16(acc_f32, desc_a, desc_b, 1);
            } else if constexpr (Kind == WgmmaKind::kBf16M64N16K16_F32) {
                hal::wgmma_bf16_m64n16k16(acc_f32, desc_a, desc_b, 1);
            } else if constexpr (Kind == WgmmaKind::kBf16M64N32K16_F32) {
                hal::wgmma_bf16_m64n32k16(acc_f32, desc_a, desc_b, 1);
            } else if constexpr (Kind == WgmmaKind::kBf16M64N64K16_F32) {
                hal::wgmma_bf16_m64n64k16(acc_f32, desc_a, desc_b, 1);
            } else if constexpr (Kind == WgmmaKind::kBf16M64N128K16_F32) {
                hal::wgmma_bf16_m64n128k16(acc_f32, desc_a, desc_b, 1);
            } else if constexpr (Kind == WgmmaKind::kBf16M64N256K16_F32) {
                hal::wgmma_bf16_m64n256k16(acc_f32, desc_a, desc_b, 1);
            } else if constexpr (Kind == WgmmaKind::kF16M64N128K16_F32) {
                hal::wgmma_f16_m64n128k16(acc_f32, desc_a, desc_b, 1);
            } else if constexpr (Kind == WgmmaKind::kTf32M64N128K8_F32) {
                hal::wgmma_tf32_m64n128k8(acc_f32, desc_a, desc_b, 1);
            } else if constexpr (Kind == WgmmaKind::kE4m3M64N128K32_F32) {
                hal::wgmma_e4m3_m64n128k32_f32(acc_f32, desc_a, desc_b, 1);
            } else if constexpr (Kind == WgmmaKind::kE4m3M64N256K32_F32) {
                hal::wgmma_e4m3_m64n256k32_f32(acc_f32, desc_a, desc_b, 1);
            } else if constexpr (Kind == WgmmaKind::kE4m3M64N128K32_F16) {
                hal::wgmma_e4m3_m64n128k32_f16(acc_f16, desc_a, desc_b, 1);
            } else if constexpr (Kind == WgmmaKind::kS8M64N128K32_S32) {
                hal::wgmma_s8_m64n128k32_s32(acc_s32, desc_a, desc_b, 1);
            }
        };

        if constexpr (SingleGroupLatency) {
            CALIB_REP_16({
                hal::wgmma_fence();
                step_op();
                hal::wgmma_commit();
                hal::wgmma_wait<0>();
            })
        } else {
            // Pipelined async execution: 4 groups of 4 back-to-back WGMMAs = 16 WGMMAs per iter,
            // keeping 1 committed group in flight across group boundaries.
            CALIB_REP_4({
                hal::wgmma_fence();
                step_op();
                step_op();
                step_op();
                step_op();
                hal::wgmma_commit();
                hal::wgmma_wait<1>();
            })
        }
    }
    hal::wgmma_wait<0>();
    hal::cta_barrier();
    const uint64_t end_clk = hal::read_clock64();

    uint32_t mix = hal::bitcast_f32_to_u32(
                       acc_f32[0] + acc_f32[kF32AccRegs / 2] + acc_f32[kF32AccRegs - 1]) ^
                   acc_f16[0] ^ static_cast<uint32_t>(acc_s32[0]);
    hal::prevent_dce_u32(mix, sink);

    record_cta_span(start_clk, end_clk, out_cycles);
}

template <WarpMmaKind Kind>
JsonValue calibrate_warp_mma(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, double nvidia_ops_per_mma,
    DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
#if CALIB_BACKEND_METAX_MACA
    // On MetaX C550 xcore1002, native mma16x16x16 executes 2 * 16 * 16 * 16 = 8192 ops per wave instruction
    const double ops_per_mma =
        (Kind == WarpMmaKind::kF16AccF32 || Kind == WarpMmaKind::kBf16AccF32 || Kind == WarpMmaKind::kInt8AccS32)
            ? (2.0 * 16.0 * 16.0 * 16.0)
            : nvidia_ops_per_mma;
#else
    const double ops_per_mma = nvidia_ops_per_mma;
#endif

    constexpr int kLo = 8;
    constexpr int kHi = 40;
    constexpr int kMmaCount = Kind == WarpMmaKind::kFp64M16N8K16 ? 4 : 64;
    constexpr double kDeltaMma = static_cast<double>(kHi - kLo) * kMmaCount;

    auto lat_st = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t c0 = 0, c1 = 0;
        probe_warp_mma_kernel<Kind, true><<<1, hal::kWaveSize>>>(kLo, 0x3c003c00u, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        probe_warp_mma_kernel<Kind, true><<<1, hal::kWaveSize>>>(kHi, 0x3c003c00u, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return (c1 > c0) ? static_cast<double>(c1 - c0) / kDeltaMma : 0.0;
    });

    constexpr int kWavesPerBlock = 8;
    constexpr int kThreads = kWavesPerBlock * static_cast<int>(hal::kWaveSize);
    auto sm_st = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t c0 = 0, c1 = 0;
        probe_warp_mma_kernel<Kind, false><<<1, kThreads>>>(kLo, 0x3c003c00u, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        probe_warp_mma_kernel<Kind, false><<<1, kThreads>>>(kHi, 0x3c003c00u, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        const double total_ops = kDeltaMma * kWavesPerBlock * ops_per_mma;
        return (c1 > c0) ? (total_ops / static_cast<double>(c1 - c0)) : 0.0;
    });

    // Full-chip sustained TFLOPS/TOPS
    const int full_blocks = ctx.sm_count() * 2;
    const int full_iters = cfg.quick_mode ? 64 : 256;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto chip_st = run_calibrated_metric(cfg, [&]() -> double {
        CUDA_CHECK(cudaEventRecord(ev0));
        probe_warp_mma_kernel<Kind, false><<<full_blocks, kThreads>>>(
            full_iters, 0x3c003c00u, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        const double total_ops =
            static_cast<double>(full_blocks) * kWavesPerBlock * full_iters * kMmaCount * ops_per_mma;
        return (ms > 0.0f) ? (total_ops / (ms * 1e-3)) * 1e-12 : 0.0;
    });
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    JsonValue j = JsonValue::object();
    j["ptx_mma_count_per_iteration"] = kMmaCount;
    if constexpr (Kind == WarpMmaKind::kFp64M16N8K16)
        j["ptx_mma_latency_cycles"] = lat_st.median;
    else
        j["true_latency_cycles"] = lat_st.median;
    j["peak_math_ops_per_cycle_per_sm"] = sm_st.median;
    j["full_chip_sustained_tflops_or_tops"] = chip_st.median;
    j["software_stack_tier"] = "S1_bare_isa_toolchain";
    return j;
}

template <WgmmaKind Kind>
JsonValue calibrate_wgmma(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, double ops_per_wgmma, int warpgroups_per_cta,
    DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
    constexpr int kLo = 8;
    constexpr int kHi = 40;
    constexpr double kDeltaWgmma = static_cast<double>(kHi - kLo) * 16.0;

    auto lat_st = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t c0 = 0, c1 = 0;
        probe_wgmma_kernel<Kind, true><<<1, 128>>>(kLo, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        probe_wgmma_kernel<Kind, true><<<1, 128>>>(kHi, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return (c1 > c0) ? static_cast<double>(c1 - c0) / kDeltaWgmma : 0.0;
    });

    const int threads = warpgroups_per_cta * 128;
    auto sm_st = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t c0 = 0, c1 = 0;
        probe_wgmma_kernel<Kind, false><<<1, threads>>>(kLo, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        probe_wgmma_kernel<Kind, false><<<1, threads>>>(kHi, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        const double total_ops = kDeltaWgmma * warpgroups_per_cta * ops_per_wgmma;
        return (c1 > c0) ? (total_ops / static_cast<double>(c1 - c0)) : 0.0;
    });

    const int full_blocks = ctx.sm_count();
    const int full_iters = cfg.quick_mode ? 64 : 256;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto chip_st = run_calibrated_metric(cfg, [&]() -> double {
        CUDA_CHECK(cudaEventRecord(ev0));
        probe_wgmma_kernel<Kind, false><<<full_blocks, threads>>>(full_iters, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        const double total_ops =
            static_cast<double>(full_blocks) * warpgroups_per_cta * full_iters * 16.0 * ops_per_wgmma;
        return (ms > 0.0f) ? (total_ops / (ms * 1e-3)) * 1e-12 : 0.0;
    });
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    JsonValue j = JsonValue::object();
    j["single_group_drain_cycles"] = lat_st.median;
    j["pipelined_ops_per_cycle_per_sm"] = sm_st.median;
    j["full_chip_sustained_tflops_or_tops"] = chip_st.median;
    j["warpgroups_per_sm"] = warpgroups_per_cta;
    j["software_stack_tier"] = "S1_bare_isa_toolchain";
    return j;
}

// ============================================================================
// Part C: Blackwell (sm_100a / sm_103a) 5th-Gen Tensor Core (tcgen05) Probes
// ============================================================================

enum class Tcgen05Kind : int {
    kBf16M128N128K16 = 0,
    kBf16M128N256K16,
    kF16M128N128K16,
    kF16M128N256K16,
    kTf32M128N128K8,
    kFp8E4m3M128N128K32_F32,
    kFp8E4m3M128N256K32_F32,
    kFp8E4m3M128N128K32_F16,
    kNvfp4E2m1M128N128K64,
    kNvfp4E2m1M128N256K64,
    kInt8M128N128K32
};

template <Tcgen05Kind Kind>
constexpr bool tcgen05_uses_n256() {
    return Kind == Tcgen05Kind::kBf16M128N256K16 ||
           Kind == Tcgen05Kind::kF16M128N256K16 ||
           Kind == Tcgen05Kind::kFp8E4m3M128N256K32_F32 ||
           Kind == Tcgen05Kind::kNvfp4E2m1M128N256K64;
}

template <Tcgen05Kind Kind>
constexpr bool tcgen05_is_nvfp4() {
    return Kind == Tcgen05Kind::kNvfp4E2m1M128N128K64 ||
           Kind == Tcgen05Kind::kNvfp4E2m1M128N256K64;
}

template <Tcgen05Kind Kind>
__device__ __forceinline__ uint32_t build_tcgen05_idesc_for_kind(bool two_sm) {
    const uint32_t m_dim = two_sm ? 256u : 128u;
    const uint32_t n_dim = tcgen05_uses_n256<Kind>() ? 256u : 128u;
    if constexpr (Kind == Tcgen05Kind::kBf16M128N128K16 || Kind == Tcgen05Kind::kBf16M128N256K16) {
        return hal::make_tcgen05_instr_desc(1u, 1u, 1u, m_dim, n_dim);
    } else if constexpr (Kind == Tcgen05Kind::kF16M128N128K16 || Kind == Tcgen05Kind::kF16M128N256K16) {
        return hal::make_tcgen05_instr_desc(1u, 0u, 0u, m_dim, n_dim);
    } else if constexpr (Kind == Tcgen05Kind::kTf32M128N128K8) {
        return hal::make_tcgen05_instr_desc(1u, 2u, 2u, m_dim, n_dim);
    } else if constexpr (Kind == Tcgen05Kind::kFp8E4m3M128N128K32_F32 || Kind == Tcgen05Kind::kFp8E4m3M128N256K32_F32) {
        return hal::make_tcgen05_instr_desc(1u, 0u, 0u, m_dim, n_dim);
    } else if constexpr (Kind == Tcgen05Kind::kFp8E4m3M128N128K32_F16) {
        return hal::make_tcgen05_instr_desc(0u, 0u, 0u, m_dim, n_dim);
    } else if constexpr (Kind == Tcgen05Kind::kNvfp4E2m1M128N128K64 || Kind == Tcgen05Kind::kNvfp4E2m1M128N256K64) {
        // scale_fmt=0 (UE4M3), a_fmt=1 (E2M1), b_fmt=1 (E2M1)
        return hal::make_tcgen05_mx_instr_desc(1u, 1u, m_dim, n_dim, 0u, 0u, 0u);
    } else {
        // INT8: c_fmt=2 (S32), a_fmt=1 (S8), b_fmt=1 (S8)
        return hal::make_tcgen05_instr_desc(2u, 1u, 1u, m_dim, n_dim);
    }
}

template <Tcgen05Kind Kind>
__device__ __forceinline__ void issue_tcgen05_mma_1sm_op(
    uint32_t tmem_d, uint64_t da, uint64_t db, uint32_t idesc,
    uint32_t tmem_sfa, uint32_t tmem_sfb, int enable_d) {
    if constexpr (Kind == Tcgen05Kind::kBf16M128N128K16 || Kind == Tcgen05Kind::kBf16M128N256K16 ||
                  Kind == Tcgen05Kind::kF16M128N128K16 || Kind == Tcgen05Kind::kF16M128N256K16) {
        hal::tcgen05_mma_f16_1sm(tmem_d, da, db, idesc, enable_d);
    } else if constexpr (Kind == Tcgen05Kind::kTf32M128N128K8) {
        hal::tcgen05_mma_tf32_1sm(tmem_d, da, db, idesc, enable_d);
    } else if constexpr (Kind == Tcgen05Kind::kFp8E4m3M128N128K32_F32 ||
                         Kind == Tcgen05Kind::kFp8E4m3M128N256K32_F32 ||
                         Kind == Tcgen05Kind::kFp8E4m3M128N128K32_F16) {
        hal::tcgen05_mma_f8f6f4_1sm(tmem_d, da, db, idesc, enable_d);
    } else if constexpr (Kind == Tcgen05Kind::kNvfp4E2m1M128N128K64 || Kind == Tcgen05Kind::kNvfp4E2m1M128N256K64) {
        hal::tcgen05_mma_mxf4nvf4_1sm(tmem_d, da, db, idesc, tmem_sfa, tmem_sfb, enable_d);
    } else {
        hal::tcgen05_mma_i8_1sm(tmem_d, da, db, idesc, enable_d);
    }
}

template <Tcgen05Kind Kind>
__device__ __forceinline__ void issue_tcgen05_mma_2sm_op(
    uint32_t tmem_d, uint64_t da, uint64_t db, uint32_t idesc,
    uint32_t tmem_sfa, uint32_t tmem_sfb, int enable_d) {
    if constexpr (Kind == Tcgen05Kind::kBf16M128N128K16 || Kind == Tcgen05Kind::kBf16M128N256K16 ||
                  Kind == Tcgen05Kind::kF16M128N128K16 || Kind == Tcgen05Kind::kF16M128N256K16) {
        hal::tcgen05_mma_f16_2sm(tmem_d, da, db, idesc, enable_d);
    } else if constexpr (Kind == Tcgen05Kind::kTf32M128N128K8) {
        hal::tcgen05_mma_tf32_2sm(tmem_d, da, db, idesc, enable_d);
    } else if constexpr (Kind == Tcgen05Kind::kFp8E4m3M128N128K32_F32 ||
                         Kind == Tcgen05Kind::kFp8E4m3M128N256K32_F32 ||
                         Kind == Tcgen05Kind::kFp8E4m3M128N128K32_F16) {
        hal::tcgen05_mma_f8f6f4_2sm(tmem_d, da, db, idesc, enable_d);
    } else if constexpr (Kind == Tcgen05Kind::kNvfp4E2m1M128N128K64 || Kind == Tcgen05Kind::kNvfp4E2m1M128N256K64) {
        hal::tcgen05_mma_mxf4nvf4_2sm(tmem_d, da, db, idesc, tmem_sfa, tmem_sfb, enable_d);
    } else {
        hal::tcgen05_mma_i8_2sm(tmem_d, da, db, idesc, enable_d);
    }
}

template <Tcgen05Kind Kind, bool SingleGroupLatency>
__global__ __launch_bounds__(128, 1)
void probe_tcgen05_mma_1sm_kernel(int iters, uint64_t* out_cycles, uint32_t* sink) {
    alignas(1024) __shared__ uint32_t smem_a[1024];  // 4 KB
    alignas(1024) __shared__ uint32_t smem_b[2048];  // 8 KB
    alignas(128)  __shared__ uint32_t smem_sf[256];  // 1 KB scale factors
    __shared__ uint32_t s_tmem_addr;
    alignas(8) __shared__ uint64_t s_mbar;

    const uint32_t tid = threadIdx.x;
    for (uint32_t idx = tid; idx < 1024u; idx += blockDim.x) smem_a[idx] = 0x3c003c00u ^ (idx & 15u);
    for (uint32_t idx = tid; idx < 2048u; idx += blockDim.x) smem_b[idx] = 0x3c003c00u ^ (idx & 15u);
    for (uint32_t idx = tid; idx < 256u; idx += blockDim.x)  smem_sf[idx] = 0x38383838u;  // UE4M3=1.0
    hal::fence_proxy_async_shared();
    if (tid == 0u) {
        s_tmem_addr = 0u;
        hal::mbarrier_init(hal::cvta_smem_u32(&s_mbar), 1u);
    }
    hal::cta_barrier();

    constexpr uint32_t kTmemCols = tcgen05_is_nvfp4<Kind>() ? 512u : 256u;
    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(&s_tmem_addr), kTmemCols);
        hal::tcgen05_relinquish_alloc_permit_1sm();
    }
    hal::cta_barrier();

    const uint32_t tmem_base = s_tmem_addr;
    const uint32_t tmem_sfa = tmem_base + 256u;
    const uint32_t tmem_sfb = tmem_base + 320u;
    const uint32_t s_mbar_u32 = hal::cvta_smem_u32(&s_mbar);

    uint32_t mbar_phase = 0u;

    if constexpr (tcgen05_is_nvfp4<Kind>()) {
        if (tid == 0u) {
            const uint64_t sfa_desc = hal::make_tcgen05_smem_desc(smem_sf, 16, 128, hal::Tcgen05SmemSwizzle::kNone);
            hal::tcgen05_fence_after_thread_sync();
            hal::tcgen05_cp_32x128b_warpx4_1sm(tmem_sfa, sfa_desc);
            hal::tcgen05_cp_32x128b_warpx4_1sm(tmem_sfb, sfa_desc);
            // At K=64, one warpx4 copy fills four scale columns (N=128).
            // The source is uniform UE4M3 one, so both halves can reuse it.
            if constexpr (tcgen05_uses_n256<Kind>()) {
                hal::tcgen05_cp_32x128b_warpx4_1sm(tmem_sfb + 4u, sfa_desc);
            }
            hal::tcgen05_commit_mbar_1sm(s_mbar_u32);
            hal::mbarrier_wait_parity(s_mbar_u32, mbar_phase);
            mbar_phase ^= 1u;
            hal::tcgen05_fence_before_thread_sync();
        }
        hal::cta_barrier();
    }

    const uint64_t da = hal::make_tcgen05_smem_desc(smem_a, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint64_t db = hal::make_tcgen05_smem_desc(smem_b, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint32_t idesc = build_tcgen05_idesc_for_kind<Kind>(false);

    hal::cta_barrier();
    const uint64_t start_clk = hal::read_clock64();

    if (tid == 0u) {
        hal::tcgen05_fence_after_thread_sync();
        // Initialize the accumulator instead of adding into uninitialized TMEM.
        // This constant extra instruction cancels in both differential timings.
        issue_tcgen05_mma_1sm_op<Kind>(tmem_base, da, db, idesc, tmem_sfa, tmem_sfb, 0);
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            if constexpr (SingleGroupLatency) {
                CALIB_REP_16({
                    issue_tcgen05_mma_1sm_op<Kind>(tmem_base, da, db, idesc, tmem_sfa, tmem_sfb, 1);
                    hal::tcgen05_commit_mbar_1sm(s_mbar_u32);
                    hal::mbarrier_wait_parity(s_mbar_u32, mbar_phase);
                    mbar_phase ^= 1u;
                })
            } else {
                CALIB_REP_32({
                    issue_tcgen05_mma_1sm_op<Kind>(tmem_base, da, db, idesc, tmem_sfa, tmem_sfb, 1);
                })
            }
        }
        if constexpr (!SingleGroupLatency) {
            hal::tcgen05_commit_mbar_1sm(s_mbar_u32);
            hal::mbarrier_wait_parity(s_mbar_u32, mbar_phase);
        }
        hal::tcgen05_fence_before_thread_sync();
    }
    hal::cta_barrier();
    const uint64_t end_clk = hal::read_clock64();

    uint32_t mix = 0u;
    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_fence_after_thread_sync();
        uint32_t out4[4] = {0u, 0u, 0u, 0u};
        hal::tcgen05_ld_32x32b_x4(out4, tmem_base);
        hal::tcgen05_wait_ld();
        mix = out4[0] ^ out4[1] ^ out4[2] ^ out4[3];
    }
    hal::prevent_dce_u32(mix, sink);

    hal::cta_barrier();
    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_dealloc_1sm(tmem_base, kTmemCols);
    }
    record_cta_span(start_clk, end_clk, out_cycles);
}

template <Tcgen05Kind Kind, bool SingleGroupLatency>
__global__ __launch_bounds__(128, 1)
void probe_tcgen05_mma_2sm_kernel(int iters, uint64_t* out_cycles, uint32_t* sink) {
    alignas(1024) __shared__ uint32_t smem_a[1024];  // 4 KB
    alignas(1024) __shared__ uint32_t smem_b[2048];  // 8 KB
    alignas(128)  __shared__ uint32_t smem_sf[256];  // 1 KB
    __shared__ uint32_t s_tmem_addr;
    alignas(8) __shared__ uint64_t s_mbar;

    const uint32_t tid = threadIdx.x;
    const uint32_t cta_rank = hal::cluster_ctaid_x();
    for (uint32_t idx = tid; idx < 1024u; idx += blockDim.x) smem_a[idx] = 0x3c003c00u ^ (idx & 15u);
    for (uint32_t idx = tid; idx < 2048u; idx += blockDim.x) smem_b[idx] = 0x3c003c00u ^ (idx & 15u);
    for (uint32_t idx = tid; idx < 256u; idx += blockDim.x)  smem_sf[idx] = 0x38383838u;
    hal::fence_proxy_async_shared();
    if (tid == 0u) {
        s_tmem_addr = 0u;
        hal::mbarrier_init(hal::cvta_smem_u32(&s_mbar), 1u);
    }
    hal::cluster_barrier();

    constexpr uint32_t kTmemCols = tcgen05_is_nvfp4<Kind>() ? 512u : 256u;
    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_alloc_2sm(hal::cvta_smem_u32(&s_tmem_addr), kTmemCols);
        hal::tcgen05_relinquish_alloc_permit_2sm();
    }
    hal::cluster_barrier();

    const uint32_t tmem_base = s_tmem_addr;
    const uint32_t tmem_sfa = tmem_base + 256u;
    const uint32_t tmem_sfb = tmem_base + 320u;
    const uint32_t s_mbar_u32 = hal::cvta_smem_u32(&s_mbar);
    const uint32_t s_mbar_cluster_u32 = hal::mapa_shared_cluster(s_mbar_u32, 0u);

    uint32_t mbar_phase = 0u;

    if constexpr (tcgen05_is_nvfp4<Kind>()) {
        if (cta_rank == 0u && tid == 0u) {
            const uint64_t sfa_desc = hal::make_tcgen05_smem_desc(smem_sf, 16, 128, hal::Tcgen05SmemSwizzle::kNone);
            hal::tcgen05_fence_after_thread_sync();
            hal::tcgen05_cp_32x128b_warpx4_2sm(tmem_sfa, sfa_desc);
            hal::tcgen05_cp_32x128b_warpx4_2sm(tmem_sfb, sfa_desc);
            // At K=64, one warpx4 copy fills four scale columns (N=128).
            // The source is uniform UE4M3 one, so both halves can reuse it.
            if constexpr (tcgen05_uses_n256<Kind>()) {
                hal::tcgen05_cp_32x128b_warpx4_2sm(tmem_sfb + 4u, sfa_desc);
            }
            hal::tcgen05_commit_mbar_2sm(s_mbar_cluster_u32);
            hal::mbarrier_wait_parity(s_mbar_u32, mbar_phase);
            mbar_phase ^= 1u;
            hal::tcgen05_fence_before_thread_sync();
        }
        hal::cluster_barrier();
    }

    const uint64_t da = hal::make_tcgen05_smem_desc(smem_a, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint64_t db = hal::make_tcgen05_smem_desc(smem_b, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint32_t idesc = build_tcgen05_idesc_for_kind<Kind>(true);

    hal::cluster_barrier();
    const uint64_t start_clk = hal::read_clock64();

    if (cta_rank == 0u && tid == 0u) {
        hal::tcgen05_fence_after_thread_sync();
        // Initialize the accumulator instead of adding into uninitialized TMEM.
        // This constant extra instruction cancels in both differential timings.
        issue_tcgen05_mma_2sm_op<Kind>(tmem_base, da, db, idesc, tmem_sfa, tmem_sfb, 0);
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            if constexpr (SingleGroupLatency) {
                CALIB_REP_16({
                    issue_tcgen05_mma_2sm_op<Kind>(tmem_base, da, db, idesc, tmem_sfa, tmem_sfb, 1);
                    hal::tcgen05_commit_mbar_2sm(s_mbar_cluster_u32);
                    hal::mbarrier_wait_parity(s_mbar_u32, mbar_phase);
                    mbar_phase ^= 1u;
                })
            } else {
                CALIB_REP_32({
                    issue_tcgen05_mma_2sm_op<Kind>(tmem_base, da, db, idesc, tmem_sfa, tmem_sfb, 1);
                })
            }
        }
        if constexpr (!SingleGroupLatency) {
            hal::tcgen05_commit_mbar_2sm(s_mbar_cluster_u32);
            hal::mbarrier_wait_parity(s_mbar_u32, mbar_phase);
        }
        hal::tcgen05_fence_before_thread_sync();
    }
    hal::cluster_barrier();
    const uint64_t end_clk = hal::read_clock64();

    uint32_t mix = 0u;
    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_fence_after_thread_sync();
        uint32_t out4[4] = {0u, 0u, 0u, 0u};
        hal::tcgen05_ld_32x32b_x4(out4, tmem_base);
        hal::tcgen05_wait_ld();
        mix = out4[0] ^ out4[1] ^ out4[2] ^ out4[3];
    }
    hal::prevent_dce_u32(mix, sink);

    hal::cluster_barrier();
    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_dealloc_2sm(tmem_base, kTmemCols);
    }
    record_cta_span(start_clk, end_clk, out_cycles);
}

// Difference two kernel lengths to cancel launch and TMEM setup/teardown.
// Serialize the event pairs to avoid hiding either launch behind host enqueue.
template <class Launch>
MetricStats measure_tcgen05_chip(
    const BenchmarkConfig& cfg, double ops_per_iteration, Launch launch) {
    const int lo = cfg.quick_mode ? 128 : 1024;
    const int hi = cfg.quick_mode ? 1024 : 8192;
    cudaEvent_t ev0{}, ev1{};
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto elapsed_ms = [&](int iters) {
        CUDA_CHECK(cudaEventRecord(ev0));
        launch(iters);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms;
    };
    const auto stats = run_calibrated_metric(cfg, [&]() -> double {
        const double short_ms = elapsed_ms(lo);
        const double delta_ms = elapsed_ms(hi) - short_ms;
        return delta_ms > 0.0 ? ops_per_iteration * (hi - lo) * 1e-9 / delta_ms : 0.0;
    });
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return stats;
}

template <Tcgen05Kind Kind>
JsonValue calibrate_tcgen05_1sm(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, double ops_per_mma,
    DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
    constexpr int kThreads = 128;
    constexpr int kLo = 4;
    constexpr int kHi = 20;
    const double delta_lat_groups = static_cast<double>(kHi - kLo) * 16.0;
    const double delta_sm_ops = static_cast<double>(kHi - kLo) * 32.0 * ops_per_mma;

    auto lat_st = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t c0 = 0, c1 = 0;
        probe_tcgen05_mma_1sm_kernel<Kind, true><<<1, kThreads>>>(kLo, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        probe_tcgen05_mma_1sm_kernel<Kind, true><<<1, kThreads>>>(kHi, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return (c1 > c0) ? static_cast<double>(c1 - c0) / delta_lat_groups : 0.0;
    });

    auto sm_st = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t c0 = 0, c1 = 0;
        probe_tcgen05_mma_1sm_kernel<Kind, false><<<1, kThreads>>>(kLo, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        probe_tcgen05_mma_1sm_kernel<Kind, false><<<1, kThreads>>>(kHi, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return (c1 > c0) ? delta_sm_ops / static_cast<double>(c1 - c0) : 0.0;
    });

    const int full_blocks = ctx.sm_count();
    auto chip_st = measure_tcgen05_chip(cfg, full_blocks * 32.0 * ops_per_mma, [&](int iters) {
        probe_tcgen05_mma_1sm_kernel<Kind, false><<<full_blocks, kThreads>>>(
            iters, d_clk.data(), d_sink.data());
    });

    JsonValue j = JsonValue::object();
    j["single_group_drain_cycles"] = lat_st.median;
    j["pipelined_ops_per_cycle_per_sm"] = sm_st.median;
    j["full_chip_sustained_tflops_or_tops"] = chip_st.median;
    j["cta_group_size"] = 1;
    j["full_chip_iteration_lo"] = cfg.quick_mode ? 128 : 1024;
    j["full_chip_iteration_hi"] = cfg.quick_mode ? 1024 : 8192;
    j["full_chip_differential_stats"] = chip_st.to_json();
    j["single_group_drain_stats"] = lat_st.to_json();
    j["pipelined_sm_stats"] = sm_st.to_json();
    j["software_stack_tier"] = "S1_bare_isa_toolchain";
    return j;
}

template <Tcgen05Kind Kind>
JsonValue calibrate_tcgen05_2sm(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, double ops_per_mma_2sm,
    DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
#if !CALIB_BACKEND_METAX_MACA && defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
    constexpr int kThreads = 128;
    constexpr int kLo = 4;
    constexpr int kHi = 20;
    const double delta_lat_groups = static_cast<double>(kHi - kLo) * 16.0;
    // Report ops_per_cycle_per_sm normalized per SM (ops_per_mma_2sm / 2)
    const double delta_sm_ops = static_cast<double>(kHi - kLo) * 32.0 * (ops_per_mma_2sm * 0.5);

    auto launch_2sm = [&](unsigned int grid_ctas, bool lat_mode, int iters) {
        cudaLaunchConfig_t lcfg{};
        lcfg.gridDim = dim3(grid_ctas, 1u, 1u);
        lcfg.blockDim = dim3(kThreads, 1u, 1u);
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {2u, 1u, 1u};
        lcfg.attrs = &attr;
        lcfg.numAttrs = 1u;
        if (lat_mode) {
            CUDA_CHECK(cudaLaunchKernelEx(
                &lcfg, probe_tcgen05_mma_2sm_kernel<Kind, true>,
                iters, d_clk.data(), d_sink.data()));
        } else {
            CUDA_CHECK(cudaLaunchKernelEx(
                &lcfg, probe_tcgen05_mma_2sm_kernel<Kind, false>,
                iters, d_clk.data(), d_sink.data()));
        }
    };

    auto lat_st = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t c0 = 0, c1 = 0;
        launch_2sm(2u, true, kLo);
        CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        launch_2sm(2u, true, kHi);
        CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return (c1 > c0) ? static_cast<double>(c1 - c0) / delta_lat_groups : 0.0;
    });

    auto sm_st = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t c0 = 0, c1 = 0;
        launch_2sm(2u, false, kLo);
        CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        launch_2sm(2u, false, kHi);
        CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return (c1 > c0) ? delta_sm_ops / static_cast<double>(c1 - c0) : 0.0;
    });

    const unsigned int full_blocks = static_cast<unsigned int>((ctx.sm_count() / 2) * 2);
    const unsigned int num_pairs = std::max(1u, full_blocks / 2u);
    auto chip_st = measure_tcgen05_chip(cfg, num_pairs * 32.0 * ops_per_mma_2sm, [&](int iters) {
        launch_2sm(num_pairs * 2u, false, iters);
    });

    JsonValue j = JsonValue::object();
    j["single_group_drain_cycles"] = lat_st.median;
    j["pipelined_ops_per_cycle_per_sm"] = sm_st.median;
    j["full_chip_sustained_tflops_or_tops"] = chip_st.median;
    j["cta_group_size"] = 2;
    j["full_chip_iteration_lo"] = cfg.quick_mode ? 128 : 1024;
    j["full_chip_iteration_hi"] = cfg.quick_mode ? 1024 : 8192;
    j["full_chip_differential_stats"] = chip_st.to_json();
    j["single_group_drain_stats"] = lat_st.to_json();
    j["pipelined_sm_stats"] = sm_st.to_json();
    j["software_stack_tier"] = "S1_bare_isa_toolchain";
    return j;
#else
    (void)ctx; (void)cfg; (void)ops_per_mma_2sm; (void)d_clk; (void)d_sink;
    return JsonValue::object();
#endif
}

}  // namespace

JsonValue run_tensor_core_benchmarks(const DeviceContext& ctx, const BenchmarkConfig& cfg) {
    if (cfg.verbose) {
        std::printf("\n=== [3/5] Tensor Core (Wave MMA, Hopper WGMMA & Blackwell tcgen05) ===\n");
    }
    DeviceBuffer<uint64_t> d_clk(4);
    DeviceBuffer<uint32_t> d_sink(4);
    d_clk.zero();
    d_sink.zero();

    JsonValue out = JsonValue::object();

    // 1. Wave-level mma.sync
    if (cfg.verbose) {
        std::printf("  [TC] Calibrating Wave-level mma.sync (dense + 2:4 sparse) ...\n");
    }
    JsonValue warp_mma = JsonValue::object();
    warp_mma["m16n8k16.f32.f16.f16.f32"] =
        calibrate_warp_mma<WarpMmaKind::kF16AccF32>(ctx, cfg, 2.0 * 16 * 8 * 16, d_clk, d_sink);
    warp_mma["m16n8k16.f16.f16.f16.f16"] =
        calibrate_warp_mma<WarpMmaKind::kF16AccF16>(ctx, cfg, 2.0 * 16 * 8 * 16, d_clk, d_sink);
    warp_mma["m16n8k16.f32.bf16.bf16.f32"] =
        calibrate_warp_mma<WarpMmaKind::kBf16AccF32>(ctx, cfg, 2.0 * 16 * 8 * 16, d_clk, d_sink);
    warp_mma["m16n8k8.f32.tf32.tf32.f32"] =
        calibrate_warp_mma<WarpMmaKind::kTf32AccF32>(ctx, cfg, 2.0 * 16 * 8 * 8, d_clk, d_sink);
    // mma.sync FP8 (m16n8k32.e4m3/e5m2) does not exist on sm_100a/sm_103a; ptxas
    // silently EMULATES it (F2FP unpack + HMMA.F32 + FADD), so running these
    // kinds on Blackwell would record emulated numbers as hardware truth.
    // Only run on Hopper where the instruction is native.
    if (ctx.is_hopper_sm90()) {
        warp_mma["m16n8k32.f32.e4m3.e4m3.f32"] =
            calibrate_warp_mma<WarpMmaKind::kFp8E4m3AccF32>(ctx, cfg, 2.0 * 16 * 8 * 32, d_clk, d_sink);
        warp_mma["m16n8k32.f16.e4m3.e4m3.f16"] =
            calibrate_warp_mma<WarpMmaKind::kFp8E4m3AccF16>(ctx, cfg, 2.0 * 16 * 8 * 32, d_clk, d_sink);
    } else {
        warp_mma["m16n8k32.f32.e4m3.e4m3.f32"] = JsonValue(nullptr);
        warp_mma["m16n8k32.f16.e4m3.e4m3.f16"] = JsonValue(nullptr);
        warp_mma["note_fp8_warp_mma_removed_on_sm100plus"] =
            "mma.sync FP8 not present in sm_100a/sm_103a SASS; use tcgen05 FP8 instead (measured separately)";
    }
    warp_mma["m16n8k32.s32.s8.s8.s32"] =
        calibrate_warp_mma<WarpMmaKind::kInt8AccS32>(ctx, cfg, 2.0 * 16 * 8 * 32, d_clk, d_sink);
    warp_mma["m8n8k4.f64.f64.f64.f64"] =
        calibrate_warp_mma<WarpMmaKind::kFp64M8N8K4>(ctx, cfg, 2.0 * 8 * 8 * 4, d_clk, d_sink);
    warp_mma["m16n8k16.f64.f64.f64.f64"] =
        calibrate_warp_mma<WarpMmaKind::kFp64M16N8K16>(ctx, cfg, 2.0 * 16 * 8 * 16, d_clk, d_sink);
    warp_mma["sp_2to4.m16n8k32.f32.f16.f16.f32"] =
        calibrate_warp_mma<WarpMmaKind::kSparse2to4F16AccF32>(ctx, cfg, 2.0 * 16 * 8 * 32, d_clk, d_sink);
    out["warp_mma_sync"] = std::move(warp_mma);

    // 2. Hopper Warp-Group Asynchronous wgmma.mma_async (sm_90a)
    if (ctx.is_hopper_sm90()) {
        if (cfg.verbose) {
            std::printf("  [TC] Calibrating Hopper sm_90a Warp-Group async wgmma (N=8..256 + FP8/FP16/TF32/INT8) ...\n");
        }
        JsonValue wgmma = JsonValue::object();
        // Complete BF16 N-dimension utilization curve: N in {8, 16, 32, 64, 128, 256}
        wgmma["m64n8k16.f32.bf16.bf16"] =
            calibrate_wgmma<WgmmaKind::kBf16M64N8K16_F32>(ctx, cfg, 2.0 * 64 * 8 * 16, 2, d_clk, d_sink);
        wgmma["m64n16k16.f32.bf16.bf16"] =
            calibrate_wgmma<WgmmaKind::kBf16M64N16K16_F32>(ctx, cfg, 2.0 * 64 * 16 * 16, 2, d_clk, d_sink);
        wgmma["m64n32k16.f32.bf16.bf16"] =
            calibrate_wgmma<WgmmaKind::kBf16M64N32K16_F32>(ctx, cfg, 2.0 * 64 * 32 * 16, 2, d_clk, d_sink);
        wgmma["m64n64k16.f32.bf16.bf16"] =
            calibrate_wgmma<WgmmaKind::kBf16M64N64K16_F32>(ctx, cfg, 2.0 * 64 * 64 * 16, 2, d_clk, d_sink);
        wgmma["m64n128k16.f32.bf16.bf16"] =
            calibrate_wgmma<WgmmaKind::kBf16M64N128K16_F32>(ctx, cfg, 2.0 * 64 * 128 * 16, 2, d_clk, d_sink);
        // N=256 uses 128 acc regs per thread -> 1 WarpGroup (128 threads, __launch_bounds__(128,1)) per CTA
        wgmma["m64n256k16.f32.bf16.bf16"] =
            calibrate_wgmma<WgmmaKind::kBf16M64N256K16_F32>(ctx, cfg, 2.0 * 64 * 256 * 16, 1, d_clk, d_sink);

        wgmma["m64n128k16.f32.f16.f16"] =
            calibrate_wgmma<WgmmaKind::kF16M64N128K16_F32>(ctx, cfg, 2.0 * 64 * 128 * 16, 2, d_clk, d_sink);
        wgmma["m64n128k8.f32.tf32.tf32"] =
            calibrate_wgmma<WgmmaKind::kTf32M64N128K8_F32>(ctx, cfg, 2.0 * 64 * 128 * 8, 2, d_clk, d_sink);

        // FP8 E4M3: N=128 & N=256 FP32 accumulator + N=128 FP16 accumulator fast-promote comparison
        wgmma["m64n128k32.f32.e4m3.e4m3"] =
            calibrate_wgmma<WgmmaKind::kE4m3M64N128K32_F32>(ctx, cfg, 2.0 * 64 * 128 * 32, 2, d_clk, d_sink);
        wgmma["m64n256k32.f32.e4m3.e4m3"] =
            calibrate_wgmma<WgmmaKind::kE4m3M64N256K32_F32>(ctx, cfg, 2.0 * 64 * 256 * 32, 1, d_clk, d_sink);
        wgmma["m64n128k32.f16.e4m3.e4m3"] =
            calibrate_wgmma<WgmmaKind::kE4m3M64N128K32_F16>(ctx, cfg, 2.0 * 64 * 128 * 32, 2, d_clk, d_sink);

        wgmma["m64n128k32.s32.s8.s8"] =
            calibrate_wgmma<WgmmaKind::kS8M64N128K32_S32>(ctx, cfg, 2.0 * 64 * 128 * 32, 2, d_clk, d_sink);

        out["hopper_wgmma_async"] = std::move(wgmma);
    }

    // 3. Blackwell 5th-Gen Tensor Core tcgen05.mma (sm_100a / sm_103a)
    if (ctx.supports_tcgen05()) {
        if (cfg.verbose) {
            std::printf("  [TC] Calibrating Blackwell 5th-Gen tcgen05.mma (cta_group::1 & cta_group::2, NVFP4/FP8/BF16/FP16/TF32) ...\n");
        }
        JsonValue tc5 = JsonValue::object();
        tc5["1sm_m128n128k16.f32.bf16.bf16"] =
            calibrate_tcgen05_1sm<Tcgen05Kind::kBf16M128N128K16>(ctx, cfg, 2.0 * 128 * 128 * 16, d_clk, d_sink);
        tc5["1sm_m128n256k16.f32.bf16.bf16"] =
            calibrate_tcgen05_1sm<Tcgen05Kind::kBf16M128N256K16>(ctx, cfg, 2.0 * 128 * 256 * 16, d_clk, d_sink);
        tc5["1sm_m128n128k16.f32.f16.f16"] =
            calibrate_tcgen05_1sm<Tcgen05Kind::kF16M128N128K16>(ctx, cfg, 2.0 * 128 * 128 * 16, d_clk, d_sink);
        tc5["1sm_m128n256k16.f32.f16.f16"] =
            calibrate_tcgen05_1sm<Tcgen05Kind::kF16M128N256K16>(ctx, cfg, 2.0 * 128 * 256 * 16, d_clk, d_sink);
        tc5["1sm_m128n128k8.f32.tf32.tf32"] =
            calibrate_tcgen05_1sm<Tcgen05Kind::kTf32M128N128K8>(ctx, cfg, 2.0 * 128 * 128 * 8, d_clk, d_sink);
        tc5["1sm_m128n128k32.f32.e4m3.e4m3"] =
            calibrate_tcgen05_1sm<Tcgen05Kind::kFp8E4m3M128N128K32_F32>(ctx, cfg, 2.0 * 128 * 128 * 32, d_clk, d_sink);
        tc5["1sm_m128n256k32.f32.e4m3.e4m3"] =
            calibrate_tcgen05_1sm<Tcgen05Kind::kFp8E4m3M128N256K32_F32>(ctx, cfg, 2.0 * 128 * 256 * 32, d_clk, d_sink);
        tc5["1sm_m128n128k32.f16.e4m3.e4m3"] =
            calibrate_tcgen05_1sm<Tcgen05Kind::kFp8E4m3M128N128K32_F16>(ctx, cfg, 2.0 * 128 * 128 * 32, d_clk, d_sink);
        tc5["1sm_m128n128k64.f32.nvfp4.e2m1"] =
            calibrate_tcgen05_1sm<Tcgen05Kind::kNvfp4E2m1M128N128K64>(ctx, cfg, 2.0 * 128 * 128 * 64, d_clk, d_sink);
        tc5["1sm_m128n256k64.f32.nvfp4.e2m1"] =
            calibrate_tcgen05_1sm<Tcgen05Kind::kNvfp4E2m1M128N256K64>(ctx, cfg, 2.0 * 128 * 256 * 64, d_clk, d_sink);
        if (ctx.supports_tcgen05_i8()) {
            tc5["1sm_m128n128k32.s32.s8.s8"] =
                calibrate_tcgen05_1sm<Tcgen05Kind::kInt8M128N128K32>(ctx, cfg, 2.0 * 128 * 128 * 32, d_clk, d_sink);
        }

        // 2SM Cooperative UMMA (cta_group::2)
        if (ctx.sm_count() >= 2) {
            tc5["2sm_m256n256k16.f32.bf16.bf16"] =
                calibrate_tcgen05_2sm<Tcgen05Kind::kBf16M128N256K16>(ctx, cfg, 2.0 * 256 * 256 * 16, d_clk, d_sink);
            tc5["2sm_m256n256k16.f32.f16.f16"] =
                calibrate_tcgen05_2sm<Tcgen05Kind::kF16M128N256K16>(ctx, cfg, 2.0 * 256 * 256 * 16, d_clk, d_sink);
            tc5["2sm_m256n128k8.f32.tf32.tf32"] =
                calibrate_tcgen05_2sm<Tcgen05Kind::kTf32M128N128K8>(ctx, cfg, 2.0 * 256 * 128 * 8, d_clk, d_sink);
            tc5["2sm_m256n256k32.f32.e4m3.e4m3"] =
                calibrate_tcgen05_2sm<Tcgen05Kind::kFp8E4m3M128N256K32_F32>(ctx, cfg, 2.0 * 256 * 256 * 32, d_clk, d_sink);
            tc5["2sm_m256n256k64.f32.nvfp4.e2m1"] =
                calibrate_tcgen05_2sm<Tcgen05Kind::kNvfp4E2m1M128N256K64>(ctx, cfg, 2.0 * 256 * 256 * 64, d_clk, d_sink);
            if (ctx.supports_tcgen05_i8()) {
                tc5["2sm_m256n128k32.s32.s8.s8"] =
                    calibrate_tcgen05_2sm<Tcgen05Kind::kInt8M128N128K32>(ctx, cfg, 2.0 * 256 * 128 * 32, d_clk, d_sink);
            }
        }
        out["blackwell_tcgen05"] = std::move(tc5);
    }

    return out;
}

}  // namespace compute
}  // namespace gpucalib
