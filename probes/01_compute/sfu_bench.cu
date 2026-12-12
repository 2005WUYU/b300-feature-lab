#include "01_compute/compute_bench.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace gpucalib {
namespace compute {

namespace {

enum class SfuOp : int {
    kEx2Approx = 0,
    kEx2Lg2Pair,
    kSinApprox,
    kCosApprox,
    kSqrtApprox,
    kRsqrtApprox,
    kRcpApprox,
    kTanhF32Approx,
    kTanhF16x2Approx,
    kEx2F16x2Approx,
    kEx2Bf16x2Approx,
    kTanhBf16x2Approx,
    kEx2Bf16x2Control
};

// Numerically stable finite-fixed-point dependent chains for SFU True Latency.
// Every outer iteration executes 256 dependent hardware SFU instructions per lane.
template <SfuOp Op>
__global__ void probe_sfu_latency_kernel(
    int iters, float init_f32, uint32_t init_f16x2,
    uint64_t* out_cycles, uint32_t* sink) {
    __shared__ volatile uint32_t smem_drain[hal::kWaveSize];
    const uint32_t lane = hal::lane_id();

    float x = init_f32 + static_cast<float>(lane) * 1e-6f;
    uint32_t h2 = init_f16x2;

    hal::cta_barrier();
    const uint64_t start_clk = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        if constexpr (Op == SfuOp::kEx2Approx) {
            // f(x) = 2^(-x) converges stably to 0.64118574f without overflow/underflow.
            CALIB_REP_256(hal::sfu_ex2_neg_chain(x);)
        } else if constexpr (Op == SfuOp::kEx2Lg2Pair) {
            // 128 pairs of (ex2 -> lg2) = 256 SFU ops; log2(2^x) == x stays finite around 0.7f.
            CALIB_REP_128({
                x = hal::sfu_ex2(x);
                x = hal::sfu_lg2(x);
            })
        } else if constexpr (Op == SfuOp::kSinApprox) {
            CALIB_REP_256(x = hal::sfu_sin(x);)
        } else if constexpr (Op == SfuOp::kCosApprox) {
            // Converges to Dottie fixed point 0.73908513f
            CALIB_REP_256(x = hal::sfu_cos(x);)
        } else if constexpr (Op == SfuOp::kSqrtApprox) {
            // Converges to 1.0f
            CALIB_REP_256(x = hal::sfu_sqrt(x);)
        } else if constexpr (Op == SfuOp::kRsqrtApprox) {
            // Converges to 1.0f
            CALIB_REP_256(x = hal::sfu_rsqrt(x);)
        } else if constexpr (Op == SfuOp::kRcpApprox) {
            // The negation is a MUFU source modifier and prevents ptxas
            // from folding consecutive reciprocals. Both steps stay FTZ.
            CALIB_REP_256(x = hal::sfu_rcp(-x);)
        } else if constexpr (Op == SfuOp::kTanhF32Approx) {
            CALIB_REP_256(x = hal::sfu_tanh_f32(x);)
        } else if constexpr (Op == SfuOp::kTanhF16x2Approx) {
            CALIB_REP_256(h2 = hal::sfu_tanh_f16x2(h2);)
        } else if constexpr (Op == SfuOp::kEx2F16x2Approx) {
            // Packed FP16 can use a native negative source modifier.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
            CALIB_REP_256(asm volatile("{ .reg .b32 nx; neg.f16x2 nx, %0; "
                                       "ex2.approx.f16x2 %0, nx; }" : "+r"(h2));)
#else
            CALIB_REP_256(h2 = hal::sfu_ex2_f16x2(h2 ^ 0x80008000u);)
#endif
        } else if constexpr (Op == SfuOp::kEx2Bf16x2Approx ||
                             Op == SfuOp::kEx2Bf16x2Control) {
            // BF16 sign flips may need a separate instruction. Keep exactly
            // 128 flips in both chains and measure the extra 128 EX2 calls.
            CALIB_REP_128({
                h2 = hal::sfu_ex2_bf16x2(h2 ^ 0x80008000u);
                if constexpr (Op == SfuOp::kEx2Bf16x2Approx)
                    h2 = hal::sfu_ex2_bf16x2(h2);
            })
        } else if constexpr (Op == SfuOp::kTanhBf16x2Approx) {
            CALIB_REP_256(h2 = hal::sfu_tanh_bf16x2(h2);)
        }
    }

    smem_drain[lane] = hal::bitcast_f32_to_u32(x) ^ h2;
    hal::cta_barrier();
    const uint64_t end_clk = hal::read_clock64();

    if (lane == 0u) {
        out_cycles[0] = end_clk - start_clk;
        hal::prevent_dce_u32(smem_drain[0], sink);
    }
}

// Independent SFU Throughput Kernels (non-accumulating inputs keep values strictly in normal range)
enum class SfuTputMode : int {
    kPtxEx2 = 0,
    kPtxLg2,
    kPtxSin,
    kPtxCos,
    kPtxSqrt,
    kPtxRsqrt,
    kPtxRcp,
    kPtxTanhF32,
    kPtxTanhF16x2,
    kPtxEx2F16x2,
    kPtxEx2Bf16x2,
    kPtxTanhBf16x2,
    kIeeeExpf,
    kIeeeLog2f,
    kIeeeSinf,
    kIeeeCosf,
    kIeeeSqrtf
};

template <SfuTputMode Mode>
__global__ void probe_sfu_throughput_kernel(
    int iters, float base_val, float step_eps,
    uint64_t* out_sm_cycles, uint32_t* sink) {
    const uint32_t tid = threadIdx.x;
    float x0 = base_val + static_cast<float>(tid) * 1e-6f;
    float x1 = x0 + 0.01f, x2 = x0 + 0.02f, x3 = x0 + 0.03f;
    float x4 = x0 + 0.04f, x5 = x0 + 0.05f, x6 = x0 + 0.06f, x7 = x0 + 0.07f;

    float y0 = 0.f, y1 = 0.f, y2 = 0.f, y3 = 0.f;
    float y4 = 0.f, y5 = 0.f, y6 = 0.f, y7 = 0.f;

    uint32_t h0 = 0x38003800u + (tid & 0x3fu), h1 = h0 + 1u, h2 = h0 + 2u, h3 = h0 + 3u;
    uint32_t h4 = h0 + 4u, h5 = h0 + 5u, h6 = h0 + 6u, h7 = h0 + 7u;
    uint32_t b0 = 0x3f003f00u + (tid & 0x3fu), b1 = b0 + 1u, b2 = b0 + 2u, b3 = b0 + 3u;
    uint32_t b4 = b0 + 4u, b5 = b0 + 5u, b6 = b0 + 6u, b7 = b0 + 7u;
    uint32_t hy0 = 0, hy1 = 0, hy2 = 0, hy3 = 0, hy4 = 0, hy5 = 0, hy6 = 0, hy7 = 0;

    hal::cta_barrier();
    const uint64_t start_clk = hal::read_clock64();

    // 32 * 8 = 256 SFU calls per thread per outer iteration; tiny input perturbation
    // once per 8 ops prevents CSE/LICM while FP32 FMA co-issues without bottlenecking SFU.
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        if constexpr (Mode == SfuTputMode::kPtxEx2) {
            CALIB_REP_32({
                y0 = hal::sfu_ex2(x0); y1 = hal::sfu_ex2(x1); y2 = hal::sfu_ex2(x2); y3 = hal::sfu_ex2(x3);
                y4 = hal::sfu_ex2(x4); y5 = hal::sfu_ex2(x5); y6 = hal::sfu_ex2(x6); y7 = hal::sfu_ex2(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        } else if constexpr (Mode == SfuTputMode::kPtxLg2) {
            CALIB_REP_32({
                y0 = hal::sfu_lg2(x0); y1 = hal::sfu_lg2(x1); y2 = hal::sfu_lg2(x2); y3 = hal::sfu_lg2(x3);
                y4 = hal::sfu_lg2(x4); y5 = hal::sfu_lg2(x5); y6 = hal::sfu_lg2(x6); y7 = hal::sfu_lg2(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        } else if constexpr (Mode == SfuTputMode::kPtxSin) {
            CALIB_REP_32({
                y0 = hal::sfu_sin(x0); y1 = hal::sfu_sin(x1); y2 = hal::sfu_sin(x2); y3 = hal::sfu_sin(x3);
                y4 = hal::sfu_sin(x4); y5 = hal::sfu_sin(x5); y6 = hal::sfu_sin(x6); y7 = hal::sfu_sin(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        } else if constexpr (Mode == SfuTputMode::kPtxCos) {
            CALIB_REP_32({
                y0 = hal::sfu_cos(x0); y1 = hal::sfu_cos(x1); y2 = hal::sfu_cos(x2); y3 = hal::sfu_cos(x3);
                y4 = hal::sfu_cos(x4); y5 = hal::sfu_cos(x5); y6 = hal::sfu_cos(x6); y7 = hal::sfu_cos(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        } else if constexpr (Mode == SfuTputMode::kPtxSqrt) {
            CALIB_REP_32({
                y0 = hal::sfu_sqrt(x0); y1 = hal::sfu_sqrt(x1); y2 = hal::sfu_sqrt(x2); y3 = hal::sfu_sqrt(x3);
                y4 = hal::sfu_sqrt(x4); y5 = hal::sfu_sqrt(x5); y6 = hal::sfu_sqrt(x6); y7 = hal::sfu_sqrt(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        } else if constexpr (Mode == SfuTputMode::kPtxRsqrt) {
            CALIB_REP_32({
                y0 = hal::sfu_rsqrt(x0); y1 = hal::sfu_rsqrt(x1); y2 = hal::sfu_rsqrt(x2); y3 = hal::sfu_rsqrt(x3);
                y4 = hal::sfu_rsqrt(x4); y5 = hal::sfu_rsqrt(x5); y6 = hal::sfu_rsqrt(x6); y7 = hal::sfu_rsqrt(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        } else if constexpr (Mode == SfuTputMode::kPtxRcp) {
            CALIB_REP_32({
                y0 = hal::sfu_rcp(x0); y1 = hal::sfu_rcp(x1); y2 = hal::sfu_rcp(x2); y3 = hal::sfu_rcp(x3);
                y4 = hal::sfu_rcp(x4); y5 = hal::sfu_rcp(x5); y6 = hal::sfu_rcp(x6); y7 = hal::sfu_rcp(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        } else if constexpr (Mode == SfuTputMode::kPtxTanhF32) {
            CALIB_REP_32({
                y0 = hal::sfu_tanh_f32(x0); y1 = hal::sfu_tanh_f32(x1); y2 = hal::sfu_tanh_f32(x2); y3 = hal::sfu_tanh_f32(x3);
                y4 = hal::sfu_tanh_f32(x4); y5 = hal::sfu_tanh_f32(x5); y6 = hal::sfu_tanh_f32(x6); y7 = hal::sfu_tanh_f32(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        } else if constexpr (Mode == SfuTputMode::kPtxTanhF16x2) {
            CALIB_REP_32({
                hy0 = hal::sfu_tanh_f16x2(h0); hy1 = hal::sfu_tanh_f16x2(h1);
                hy2 = hal::sfu_tanh_f16x2(h2); hy3 = hal::sfu_tanh_f16x2(h3);
                hy4 = hal::sfu_tanh_f16x2(h4); hy5 = hal::sfu_tanh_f16x2(h5);
                hy6 = hal::sfu_tanh_f16x2(h6); hy7 = hal::sfu_tanh_f16x2(h7);
                h0 ^= (hy7 & 1u); h1 ^= (hy0 & 1u); h2 ^= (hy1 & 1u); h3 ^= (hy2 & 1u);
                h4 ^= (hy3 & 1u); h5 ^= (hy4 & 1u); h6 ^= (hy5 & 1u); h7 ^= (hy6 & 1u);
            })
        } else if constexpr (Mode == SfuTputMode::kPtxEx2F16x2) {
            CALIB_REP_32({
                hy0 = hal::sfu_ex2_f16x2(h0); hy1 = hal::sfu_ex2_f16x2(h1);
                hy2 = hal::sfu_ex2_f16x2(h2); hy3 = hal::sfu_ex2_f16x2(h3);
                hy4 = hal::sfu_ex2_f16x2(h4); hy5 = hal::sfu_ex2_f16x2(h5);
                hy6 = hal::sfu_ex2_f16x2(h6); hy7 = hal::sfu_ex2_f16x2(h7);
                h0 ^= (hy7 & 1u); h1 ^= (hy0 & 1u); h2 ^= (hy1 & 1u); h3 ^= (hy2 & 1u);
                h4 ^= (hy3 & 1u); h5 ^= (hy4 & 1u); h6 ^= (hy5 & 1u); h7 ^= (hy6 & 1u);
            })
        } else if constexpr (Mode == SfuTputMode::kPtxEx2Bf16x2) {
            CALIB_REP_32({
                hy0 = hal::sfu_ex2_bf16x2(b0); hy1 = hal::sfu_ex2_bf16x2(b1);
                hy2 = hal::sfu_ex2_bf16x2(b2); hy3 = hal::sfu_ex2_bf16x2(b3);
                hy4 = hal::sfu_ex2_bf16x2(b4); hy5 = hal::sfu_ex2_bf16x2(b5);
                hy6 = hal::sfu_ex2_bf16x2(b6); hy7 = hal::sfu_ex2_bf16x2(b7);
                b0 ^= (hy7 & 1u); b1 ^= (hy0 & 1u); b2 ^= (hy1 & 1u); b3 ^= (hy2 & 1u);
                b4 ^= (hy3 & 1u); b5 ^= (hy4 & 1u); b6 ^= (hy5 & 1u); b7 ^= (hy6 & 1u);
            })
        } else if constexpr (Mode == SfuTputMode::kPtxTanhBf16x2) {
            CALIB_REP_32({
                hy0 = hal::sfu_tanh_bf16x2(b0); hy1 = hal::sfu_tanh_bf16x2(b1);
                hy2 = hal::sfu_tanh_bf16x2(b2); hy3 = hal::sfu_tanh_bf16x2(b3);
                hy4 = hal::sfu_tanh_bf16x2(b4); hy5 = hal::sfu_tanh_bf16x2(b5);
                hy6 = hal::sfu_tanh_bf16x2(b6); hy7 = hal::sfu_tanh_bf16x2(b7);
                b0 ^= (hy7 & 1u); b1 ^= (hy0 & 1u); b2 ^= (hy1 & 1u); b3 ^= (hy2 & 1u);
                b4 ^= (hy3 & 1u); b5 ^= (hy4 & 1u); b6 ^= (hy5 & 1u); b7 ^= (hy6 & 1u);
            })
        } else if constexpr (Mode == SfuTputMode::kIeeeExpf) {
            CALIB_REP_16({
                y0 = expf(x0); y1 = expf(x1); y2 = expf(x2); y3 = expf(x3);
                y4 = expf(x4); y5 = expf(x5); y6 = expf(x6); y7 = expf(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        } else if constexpr (Mode == SfuTputMode::kIeeeLog2f) {
            CALIB_REP_16({
                y0 = log2f(x0); y1 = log2f(x1); y2 = log2f(x2); y3 = log2f(x3);
                y4 = log2f(x4); y5 = log2f(x5); y6 = log2f(x6); y7 = log2f(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        } else if constexpr (Mode == SfuTputMode::kIeeeSinf) {
            CALIB_REP_16({
                y0 = sinf(x0); y1 = sinf(x1); y2 = sinf(x2); y3 = sinf(x3);
                y4 = sinf(x4); y5 = sinf(x5); y6 = sinf(x6); y7 = sinf(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        } else if constexpr (Mode == SfuTputMode::kIeeeCosf) {
            CALIB_REP_16({
                y0 = cosf(x0); y1 = cosf(x1); y2 = cosf(x2); y3 = cosf(x3);
                y4 = cosf(x4); y5 = cosf(x5); y6 = cosf(x6); y7 = cosf(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        } else if constexpr (Mode == SfuTputMode::kIeeeSqrtf) {
            CALIB_REP_16({
                y0 = sqrtf(x0); y1 = sqrtf(x1); y2 = sqrtf(x2); y3 = sqrtf(x3);
                y4 = sqrtf(x4); y5 = sqrtf(x5); y6 = sqrtf(x6); y7 = sqrtf(x7);
                x0 += step_eps * y7; x1 += step_eps * y0; x2 += step_eps * y1; x3 += step_eps * y2;
                x4 += step_eps * y3; x5 += step_eps * y4; x6 += step_eps * y5; x7 += step_eps * y6;
            })
        }
    }

    hal::cta_barrier();
    const uint64_t end_clk = hal::read_clock64();

    uint32_t out_mix = hal::bitcast_f32_to_u32(
                           y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7 +
                           x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7) ^
                       h0 ^ h1 ^ h2 ^ h3 ^ h4 ^ h5 ^ h6 ^ h7 ^
                       b0 ^ b1 ^ b2 ^ b3 ^ b4 ^ b5 ^ b6 ^ b7 ^
                       hy0 ^ hy1 ^ hy2 ^ hy3 ^ hy4 ^ hy5 ^ hy6 ^ hy7;
    hal::prevent_dce_u32(out_mix, sink);

    record_cta_span(start_clk, end_clk, out_sm_cycles);
}

template <SfuOp Op>
double measure_sfu_lat(
    float init_val, const BenchmarkConfig& cfg,
    DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
    constexpr int kLo = 16;
    constexpr int kHi = 64;
    constexpr double kDelta = static_cast<double>(kHi - kLo) * 256.0;
    constexpr uint32_t kInitHalf =
        (Op == SfuOp::kEx2Bf16x2Approx || Op == SfuOp::kEx2Bf16x2Control || Op == SfuOp::kTanhBf16x2Approx) ? 0x3f003f00u : 0x38003800u;

    auto st = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t c0 = 0, c1 = 0;
        probe_sfu_latency_kernel<Op><<<1, hal::kWaveSize>>>(
            kLo, init_val, kInitHalf, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        probe_sfu_latency_kernel<Op><<<1, hal::kWaveSize>>>(
            kHi, init_val, kInitHalf, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return (c1 > c0) ? static_cast<double>(c1 - c0) / kDelta : 0.0;
    });
    return st.median;
}

template <SfuTputMode Mode>
double measure_sfu_tput_per_sm(
    float base_val, double calls_per_iter, const BenchmarkConfig& cfg,
    DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
    constexpr int kThreads = 8 * static_cast<int>(hal::kWaveSize);
    constexpr int kLo = 8;
    constexpr int kHi = 40;
    const double delta_calls = static_cast<double>(kHi - kLo) * calls_per_iter * kThreads;

    auto st = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t c0 = 0, c1 = 0;
        probe_sfu_throughput_kernel<Mode><<<1, kThreads>>>(
            kLo, base_val, 1e-7f, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        probe_sfu_throughput_kernel<Mode><<<1, kThreads>>>(
            kHi, base_val, 1e-7f, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return (c1 > c0) ? (delta_calls / static_cast<double>(c1 - c0)) : 0.0;
    });
    return st.median;
}

}  // namespace

JsonValue run_sfu_benchmarks(const DeviceContext& ctx, const BenchmarkConfig& cfg) {
    (void)ctx;
    if (cfg.verbose) {
        std::printf("\n=== [2/5] SFU (Special Function Unit) Calibration ===\n");
    }
    DeviceBuffer<uint64_t> d_clk(4);
    DeviceBuffer<uint32_t> d_sink(4);
    d_clk.zero();
    d_sink.zero();

    JsonValue out = JsonValue::object();

    // 1. Hardware Native .approx Instructions (SASS MUFU.*)
    const double lat_ex2 = measure_sfu_lat<SfuOp::kEx2Approx>(0.64f, cfg, d_clk, d_sink);
    const double lat_pair = measure_sfu_lat<SfuOp::kEx2Lg2Pair>(0.70f, cfg, d_clk, d_sink);
    // Pair measures (Lat(ex2) + Lat(lg2)) / 2 per instruction; reconstruct pure lg2 latency
    const double lat_lg2 = std::max(0.0, 2.0 * lat_pair - lat_ex2);

    const double tput_ex2_hw = measure_sfu_tput_per_sm<SfuTputMode::kPtxEx2>(0.5f, 256.0, cfg, d_clk, d_sink);
    const double tput_lg2_hw = measure_sfu_tput_per_sm<SfuTputMode::kPtxLg2>(1.5f, 256.0, cfg, d_clk, d_sink);
    const double tput_sin_hw = measure_sfu_tput_per_sm<SfuTputMode::kPtxSin>(0.7f, 256.0, cfg, d_clk, d_sink);
    const double tput_cos_hw = measure_sfu_tput_per_sm<SfuTputMode::kPtxCos>(0.7f, 256.0, cfg, d_clk, d_sink);
    const double tput_sqrt_hw = measure_sfu_tput_per_sm<SfuTputMode::kPtxSqrt>(2.0f, 256.0, cfg, d_clk, d_sink);

    auto make_hw_entry = [&](double lat, double ops_per_cyc) {
        JsonValue j = JsonValue::object();
        j["true_latency_cycles"] = lat;
        j["peak_ops_per_cycle_per_sm"] = ops_per_cyc;
        j["software_stack_tier"] = "S0_silicon_invariant";
        return j;
    };

    JsonValue hw = JsonValue::object();
    hw["ex2.approx.ftz.f32"] = make_hw_entry(lat_ex2, tput_ex2_hw);
    hw["lg2.approx.ftz.f32"] = make_hw_entry(lat_lg2, tput_lg2_hw);
    hw["sin.approx.ftz.f32"] = make_hw_entry(
        measure_sfu_lat<SfuOp::kSinApprox>(0.8f, cfg, d_clk, d_sink), tput_sin_hw);
    hw["cos.approx.ftz.f32"] = make_hw_entry(
        measure_sfu_lat<SfuOp::kCosApprox>(0.7f, cfg, d_clk, d_sink), tput_cos_hw);
    hw["sin.approx.ftz.f32"]["latency_scope"] = "PTX sin, including argument scaling";
    hw["cos.approx.ftz.f32"]["latency_scope"] = "PTX cos, including argument scaling";
    hw["sqrt.approx.ftz.f32"] = make_hw_entry(
        measure_sfu_lat<SfuOp::kSqrtApprox>(2.0f, cfg, d_clk, d_sink), tput_sqrt_hw);
    hw["rsqrt.approx.ftz.f32"] = make_hw_entry(
        measure_sfu_lat<SfuOp::kRsqrtApprox>(1.5f, cfg, d_clk, d_sink),
        measure_sfu_tput_per_sm<SfuTputMode::kPtxRsqrt>(1.5f, 256.0, cfg, d_clk, d_sink));
    hw["rcp.approx.ftz.f32"] = make_hw_entry(
        measure_sfu_lat<SfuOp::kRcpApprox>(1.3f, cfg, d_clk, d_sink),
        measure_sfu_tput_per_sm<SfuTputMode::kPtxRcp>(1.3f, 256.0, cfg, d_clk, d_sink));
    hw["tanh.approx.f32"] = make_hw_entry(
        measure_sfu_lat<SfuOp::kTanhF32Approx>(0.5f, cfg, d_clk, d_sink),
        measure_sfu_tput_per_sm<SfuTputMode::kPtxTanhF32>(0.5f, 256.0, cfg, d_clk, d_sink));
    // f16x2 packs 2 FP16 lanes per instruction -> report both instruction rate and scalar op rate
    const double tput_tanh_f16x2_inst =
        measure_sfu_tput_per_sm<SfuTputMode::kPtxTanhF16x2>(0.5f, 256.0, cfg, d_clk, d_sink);
    JsonValue j_tanh_f16x2 = make_hw_entry(
        measure_sfu_lat<SfuOp::kTanhF16x2Approx>(0.5f, cfg, d_clk, d_sink),
        tput_tanh_f16x2_inst * 2.0);
    j_tanh_f16x2["peak_insts_per_cycle_per_sm"] = tput_tanh_f16x2_inst;
    hw["tanh.approx.f16x2"] = std::move(j_tanh_f16x2);

    if (!CALIB_BACKEND_METAX_MACA && ctx.prop.major >= 8) {
        const double tput_ex2_f16x2_inst =
            measure_sfu_tput_per_sm<SfuTputMode::kPtxEx2F16x2>(0.5f, 256.0, cfg, d_clk, d_sink);
        JsonValue j_ex2_f16x2 = make_hw_entry(
            measure_sfu_lat<SfuOp::kEx2F16x2Approx>(0.5f, cfg, d_clk, d_sink),
            tput_ex2_f16x2_inst * 2.0);
        j_ex2_f16x2["peak_insts_per_cycle_per_sm"] = tput_ex2_f16x2_inst;
        hw["ex2.approx.f16x2"] = std::move(j_ex2_f16x2);
    }
    if (!CALIB_BACKEND_METAX_MACA && ctx.prop.major >= 9) {
        const double tput_ex2_bf16x2_inst =
            measure_sfu_tput_per_sm<SfuTputMode::kPtxEx2Bf16x2>(0.5f, 256.0, cfg, d_clk, d_sink);
        // Both chains use 256 as the normalization denominator.
        const double two = measure_sfu_lat<SfuOp::kEx2Bf16x2Approx>(0.5f, cfg, d_clk, d_sink);
        const double one = measure_sfu_lat<SfuOp::kEx2Bf16x2Control>(0.5f, cfg, d_clk, d_sink);
        JsonValue j_ex2_bf16x2 = make_hw_entry(2.0 * (two - one), tput_ex2_bf16x2_inst * 2.0);
        j_ex2_bf16x2["two_ex2_plus_sign_cycles"] = 2.0 * two;
        j_ex2_bf16x2["one_ex2_plus_sign_cycles"] = 2.0 * one;
        j_ex2_bf16x2["peak_insts_per_cycle_per_sm"] = tput_ex2_bf16x2_inst;
        hw["ex2.approx.ftz.bf16x2"] = std::move(j_ex2_bf16x2);

        const double tput_tanh_bf16x2_inst =
            measure_sfu_tput_per_sm<SfuTputMode::kPtxTanhBf16x2>(0.5f, 256.0, cfg, d_clk, d_sink);
        JsonValue j_tanh_bf16x2 = make_hw_entry(
            measure_sfu_lat<SfuOp::kTanhBf16x2Approx>(0.5f, cfg, d_clk, d_sink),
            tput_tanh_bf16x2_inst * 2.0);
        j_tanh_bf16x2["peak_insts_per_cycle_per_sm"] = tput_tanh_bf16x2_inst;
        hw["tanh.approx.bf16x2"] = std::move(j_tanh_bf16x2);
    }

    out["hardware_approx_mufu"] = std::move(hw);

    // 2. IEEE-754 Exact Software Expansion vs Hardware .approx Comparison (S1 toolchain sensitivity)
    if (cfg.verbose) {
        std::printf("  [SFU] Comparing IEEE exact math functions vs MUFU .approx ...\n");
    }
    auto make_ieee_cmp = [&](double hw_tput, double ieee_tput) {
        JsonValue j = JsonValue::object();
        j["hw_approx_ops_per_cycle_sm"] = hw_tput;
        j["ieee_exact_ops_per_cycle_sm"] = ieee_tput;
        j["ieee_slowdown_factor"] = (ieee_tput > 1e-9) ? (hw_tput / ieee_tput) : 0.0;
        j["software_stack_tier"] = "S1_bare_isa_toolchain";
        return j;
    };

    const double sin_small = measure_sfu_tput_per_sm<SfuTputMode::kIeeeSinf>(0.7f, 128.0, cfg, d_clk, d_sink);
    JsonValue ieee_cmp = JsonValue::object();
    ieee_cmp["expf_vs_ex2"] = make_ieee_cmp(
        tput_ex2_hw, measure_sfu_tput_per_sm<SfuTputMode::kIeeeExpf>(0.5f, 128.0, cfg, d_clk, d_sink));
    ieee_cmp["log2f_vs_lg2"] = make_ieee_cmp(
        tput_lg2_hw, measure_sfu_tput_per_sm<SfuTputMode::kIeeeLog2f>(1.5f, 128.0, cfg, d_clk, d_sink));
    ieee_cmp["sinf_vs_sin_approx"] = make_ieee_cmp(tput_sin_hw, sin_small);
    ieee_cmp["cosf_vs_cos_approx"] = make_ieee_cmp(
        tput_cos_hw, measure_sfu_tput_per_sm<SfuTputMode::kIeeeCosf>(0.7f, 128.0, cfg, d_clk, d_sink));
    ieee_cmp["sqrtf_vs_sqrt_approx"] = make_ieee_cmp(
        tput_sqrt_hw, measure_sfu_tput_per_sm<SfuTputMode::kIeeeSqrtf>(2.0f, 128.0, cfg, d_clk, d_sink));
    out["ieee_vs_approx_comparison"] = std::move(ieee_cmp);

    // 3. Input Domain Range-Reduction Sensitivity (Trig Fast Path vs Payne-Hanek Slow Path)
    if (cfg.verbose) {
        std::printf("  [SFU] Probing trigonometric input range-reduction sensitivity ...\n");
    }
    JsonValue range_sens = JsonValue::object();
    const double sin_med = measure_sfu_tput_per_sm<SfuTputMode::kIeeeSinf>(1024.5f, 128.0, cfg, d_clk, d_sink);
    const double sin_huge = measure_sfu_tput_per_sm<SfuTputMode::kIeeeSinf>(1e7f, 128.0, cfg, d_clk, d_sink);
    range_sens["ieee_sinf_small_arg_ops_per_cyc_sm"] = sin_small;
    range_sens["ieee_sinf_1e3_arg_ops_per_cyc_sm"] = sin_med;
    range_sens["ieee_sinf_1e7_arg_slow_path_ops_per_cyc_sm"] = sin_huge;
    range_sens["slow_range_reduction_drop_ratio"] = (sin_small > 1e-9) ? (sin_huge / sin_small) : 0.0;
    out["range_reduction_sensitivity"] = std::move(range_sens);

    return out;
}

}  // namespace compute
}  // namespace gpucalib
