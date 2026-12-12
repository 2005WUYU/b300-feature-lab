#include "01_compute/compute_bench.cuh"
#include "hal/hal_common.cuh"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace gpucalib {
namespace compute {

namespace {

// ============================================================================
// 1. Complete 19-Entry Instruction Enumeration & Exact Dependent Chain Lengths
// ============================================================================

enum class IsaOp : int {
    kFp32Add = 0,
    kFp32Mul,
    kFp32Fma,
    kFp32FmaFtz,
    kFp64Add,
    kFp64Fma,
    kFp16x2Add,
    kFp16x2Fma,
    kBf16x2Add,
    kBf16x2Fma,
    kInt32Add,
    kInt32Mad,
    kInt64Add,
    kBitwiseLop3,
    kFunnelShift,
    kCvtF16x2Roundtrip,
    kCvtBf16x2Roundtrip,
    kCvtE4m3x2Roundtrip,
    kCvtS32F32Roundtrip,
    kCvtE2m1x2Roundtrip
};

template <IsaOp Op>
constexpr int latency_insts_per_iter() {
    // kCvtE4m3x2Roundtrip executes 128 x 3 = 384 chained hardware CVT ops
    // (cvt.e4m3x2.f32 -> cvt.f16x2.e4m3x2 -> cvt.f32.f16).
    // kCvtE2m1x2Roundtrip executes 128 x 3 = 384 chained hardware CVT ops
    // (cvt.e2m1x2.f32 -> cvt.f16x2.e2m1x2 -> cvt.f32.f16). All other ops execute 256 ops.
    if constexpr (Op == IsaOp::kCvtE4m3x2Roundtrip || Op == IsaOp::kCvtE2m1x2Roundtrip) {
        return 384;
    }
    return 256;
}

template <IsaOp Op>
__global__ void probe_isa_latency_kernel(
    int iters, uint32_t seed_u32, float seed_f32, double seed_f64,
    uint64_t* out_cycles, uint32_t* sink) {
    __shared__ volatile uint32_t smem_drain[hal::kWaveSize];
    const uint32_t lane = hal::lane_id();

    float a_f = seed_f32 + static_cast<float>(lane) * 1e-6f;
    float b_f = seed_f32;
    float c_f = 1e-5f * seed_f32;

    double a_d = seed_f64 + static_cast<double>(lane) * 1e-9;
    double b_d = seed_f64;
    double c_d = 1e-7 * seed_f64;

    uint32_t a_u = seed_u32 + lane;
    uint32_t b_u = (seed_u32 | 1u);
    uint32_t c_u = 0x1234567u;

    uint64_t a_u64 = static_cast<uint64_t>(seed_u32) + lane;
    uint64_t b_u64 = static_cast<uint64_t>(b_u);

    hal::cta_barrier();
    uint64_t start_clk = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        if constexpr (Op == IsaOp::kFp32Add) {
            CALIB_REP_256(hal::alu_fp32_add(a_f, c_f);)
        } else if constexpr (Op == IsaOp::kFp32Mul) {
            CALIB_REP_256(hal::alu_fp32_mul(a_f, b_f);)
        } else if constexpr (Op == IsaOp::kFp32Fma) {
            CALIB_REP_256(hal::alu_fp32_fma(a_f, b_f, c_f);)
        } else if constexpr (Op == IsaOp::kFp32FmaFtz) {
            CALIB_REP_256(hal::alu_fp32_fma_ftz(a_f, b_f, c_f);)
        } else if constexpr (Op == IsaOp::kFp64Add) {
            CALIB_REP_256(hal::alu_fp64_add(a_d, c_d);)
        } else if constexpr (Op == IsaOp::kFp64Fma) {
            CALIB_REP_256(hal::alu_fp64_fma(a_d, b_d, c_d);)
        } else if constexpr (Op == IsaOp::kFp16x2Add) {
            CALIB_REP_256(hal::alu_fp16x2_add(a_u, b_u);)
        } else if constexpr (Op == IsaOp::kFp16x2Fma) {
            CALIB_REP_256(hal::alu_fp16x2_fma(a_u, b_u, c_u);)
        } else if constexpr (Op == IsaOp::kBf16x2Add) {
            CALIB_REP_256(hal::alu_bf16x2_add(a_u, b_u);)
        } else if constexpr (Op == IsaOp::kBf16x2Fma) {
            CALIB_REP_256(hal::alu_bf16x2_fma(a_u, b_u, c_u);)
        } else if constexpr (Op == IsaOp::kInt32Add) {
            // Fibonacci recurrence keeps every intermediate live.
            CALIB_REP_128({hal::alu_int32_add(a_u, b_u); hal::alu_int32_add(b_u, a_u);})
        } else if constexpr (Op == IsaOp::kInt32Mad) {
            CALIB_REP_256(hal::alu_int32_mad(a_u, b_u, c_u);)
        } else if constexpr (Op == IsaOp::kInt64Add) {
            CALIB_REP_128({hal::alu_int64_add(a_u64, b_u64); hal::alu_int64_add(b_u64, a_u64);})
        } else if constexpr (Op == IsaOp::kBitwiseLop3) {
            CALIB_REP_256(hal::alu_lop3(a_u, b_u, c_u);)
        } else if constexpr (Op == IsaOp::kFunnelShift) {
            CALIB_REP_256(hal::alu_funnel_shift(a_u, b_u, c_u);)
        } else if constexpr (Op == IsaOp::kCvtF16x2Roundtrip) {
            CALIB_REP_128(hal::cvt_roundtrip_f16x2_2ops(a_f, a_f);)
        } else if constexpr (Op == IsaOp::kCvtBf16x2Roundtrip) {
            CALIB_REP_128(hal::cvt_roundtrip_bf16x2_2ops(a_f, a_f);)
        } else if constexpr (Op == IsaOp::kCvtE4m3x2Roundtrip) {
            CALIB_REP_128(hal::cvt_roundtrip_e4m3x2_3ops(a_f, a_f);)
        } else if constexpr (Op == IsaOp::kCvtS32F32Roundtrip) {
            CALIB_REP_128(hal::cvt_roundtrip_s32_f32_2ops(a_f);)
        } else if constexpr (Op == IsaOp::kCvtE2m1x2Roundtrip) {
            CALIB_REP_128(hal::cvt_roundtrip_e2m1x2_3ops(a_f, a_f);)
        }
    }

    uint32_t combined = a_u ^ b_u ^ static_cast<uint32_t>(a_u64 ^ (a_u64 >> 32)) ^
                        static_cast<uint32_t>(b_u64 ^ (b_u64 >> 32)) ^
                        hal::bitcast_f32_to_u32(a_f) ^ hal::low_u32_from_f64(a_d);
    smem_drain[lane] = combined;
    hal::cta_barrier();
    uint64_t end_clk = hal::read_clock64();

    if (lane == 0u) {
        out_cycles[0] = end_clk - start_clk;
        hal::prevent_dce_u32(smem_drain[0], sink);
    }
}

// ============================================================================
// 2. Peak Throughput Kernels (All 19 IsaOp Branches Implemented via HAL)
// ============================================================================

template <IsaOp Op>
__global__ void probe_isa_throughput_kernel(
    int iters, uint32_t seed_u32, float seed_f32, double seed_f64,
    uint64_t* out_sm_cycles, uint32_t* sink) {
    const uint32_t tid = threadIdx.x;
    float f0 = seed_f32 + tid * 1e-6f, f1 = f0 + 0.1f, f2 = f0 + 0.2f, f3 = f0 + 0.3f;
    float f4 = f0 + 0.4f, f5 = f0 + 0.5f, f6 = f0 + 0.6f, f7 = f0 + 0.7f;
    float fb = seed_f32, fc = 1e-5f * seed_f32;

    double d0 = seed_f64 + tid * 1e-8, d1 = d0 + 0.1, d2 = d0 + 0.2, d3 = d0 + 0.3;
    double d4 = d0 + 0.4, d5 = d0 + 0.5, d6 = d0 + 0.6, d7 = d0 + 0.7;
    double db = seed_f64, dc = 1e-7 * seed_f64;

    uint32_t r0 = seed_u32 + tid, r1 = r0 + 1u, r2 = r0 + 2u, r3 = r0 + 3u;
    uint32_t r4 = r0 + 4u, r5 = r0 + 5u, r6 = r0 + 6u, r7 = r0 + 7u;
    uint32_t rb = seed_u32 | 3u, rc = 0x9e3779b9u;

    uint64_t l0 = r0, l1 = r1, l2 = r2, l3 = r3, l4 = r4, l5 = r5, l6 = r6, l7 = r7;

    hal::cta_barrier();
    uint64_t start_clk = hal::read_clock64();

    // Each outer iteration executes 32 * 8 = 256 independent target instructions per thread
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        if constexpr (Op == IsaOp::kFp32Add) {
            CALIB_REP_32({
                hal::alu_fp32_add(f0, fc); hal::alu_fp32_add(f1, fc);
                hal::alu_fp32_add(f2, fc); hal::alu_fp32_add(f3, fc);
                hal::alu_fp32_add(f4, fc); hal::alu_fp32_add(f5, fc);
                hal::alu_fp32_add(f6, fc); hal::alu_fp32_add(f7, fc);
            })
        } else if constexpr (Op == IsaOp::kFp32Mul) {
            CALIB_REP_32({
                hal::alu_fp32_mul(f0, fb); hal::alu_fp32_mul(f1, fb);
                hal::alu_fp32_mul(f2, fb); hal::alu_fp32_mul(f3, fb);
                hal::alu_fp32_mul(f4, fb); hal::alu_fp32_mul(f5, fb);
                hal::alu_fp32_mul(f6, fb); hal::alu_fp32_mul(f7, fb);
            })
        } else if constexpr (Op == IsaOp::kFp32Fma) {
            CALIB_REP_32({
                hal::alu_fp32_fma(f0, fb, fc); hal::alu_fp32_fma(f1, fb, fc);
                hal::alu_fp32_fma(f2, fb, fc); hal::alu_fp32_fma(f3, fb, fc);
                hal::alu_fp32_fma(f4, fb, fc); hal::alu_fp32_fma(f5, fb, fc);
                hal::alu_fp32_fma(f6, fb, fc); hal::alu_fp32_fma(f7, fb, fc);
            })
        } else if constexpr (Op == IsaOp::kFp32FmaFtz) {
            CALIB_REP_32({
                hal::alu_fp32_fma_ftz(f0, fb, fc); hal::alu_fp32_fma_ftz(f1, fb, fc);
                hal::alu_fp32_fma_ftz(f2, fb, fc); hal::alu_fp32_fma_ftz(f3, fb, fc);
                hal::alu_fp32_fma_ftz(f4, fb, fc); hal::alu_fp32_fma_ftz(f5, fb, fc);
                hal::alu_fp32_fma_ftz(f6, fb, fc); hal::alu_fp32_fma_ftz(f7, fb, fc);
            })
        } else if constexpr (Op == IsaOp::kFp64Add) {
            CALIB_REP_32({
                hal::alu_fp64_add(d0, dc); hal::alu_fp64_add(d1, dc);
                hal::alu_fp64_add(d2, dc); hal::alu_fp64_add(d3, dc);
                hal::alu_fp64_add(d4, dc); hal::alu_fp64_add(d5, dc);
                hal::alu_fp64_add(d6, dc); hal::alu_fp64_add(d7, dc);
            })
        } else if constexpr (Op == IsaOp::kFp64Fma) {
            CALIB_REP_32({
                hal::alu_fp64_fma(d0, db, dc); hal::alu_fp64_fma(d1, db, dc);
                hal::alu_fp64_fma(d2, db, dc); hal::alu_fp64_fma(d3, db, dc);
                hal::alu_fp64_fma(d4, db, dc); hal::alu_fp64_fma(d5, db, dc);
                hal::alu_fp64_fma(d6, db, dc); hal::alu_fp64_fma(d7, db, dc);
            })
        } else if constexpr (Op == IsaOp::kFp16x2Add) {
            CALIB_REP_32({
                hal::alu_fp16x2_add(r0, rb); hal::alu_fp16x2_add(r1, rb);
                hal::alu_fp16x2_add(r2, rb); hal::alu_fp16x2_add(r3, rb);
                hal::alu_fp16x2_add(r4, rb); hal::alu_fp16x2_add(r5, rb);
                hal::alu_fp16x2_add(r6, rb); hal::alu_fp16x2_add(r7, rb);
            })
        } else if constexpr (Op == IsaOp::kFp16x2Fma) {
            CALIB_REP_32({
                hal::alu_fp16x2_fma(r0, rb, rc); hal::alu_fp16x2_fma(r1, rb, rc);
                hal::alu_fp16x2_fma(r2, rb, rc); hal::alu_fp16x2_fma(r3, rb, rc);
                hal::alu_fp16x2_fma(r4, rb, rc); hal::alu_fp16x2_fma(r5, rb, rc);
                hal::alu_fp16x2_fma(r6, rb, rc); hal::alu_fp16x2_fma(r7, rb, rc);
            })
        } else if constexpr (Op == IsaOp::kBf16x2Add) {
            CALIB_REP_32({
                hal::alu_bf16x2_add(r0, rb); hal::alu_bf16x2_add(r1, rb);
                hal::alu_bf16x2_add(r2, rb); hal::alu_bf16x2_add(r3, rb);
                hal::alu_bf16x2_add(r4, rb); hal::alu_bf16x2_add(r5, rb);
                hal::alu_bf16x2_add(r6, rb); hal::alu_bf16x2_add(r7, rb);
            })
        } else if constexpr (Op == IsaOp::kBf16x2Fma) {
            CALIB_REP_32({
                hal::alu_bf16x2_fma(r0, rb, rc); hal::alu_bf16x2_fma(r1, rb, rc);
                hal::alu_bf16x2_fma(r2, rb, rc); hal::alu_bf16x2_fma(r3, rb, rc);
                hal::alu_bf16x2_fma(r4, rb, rc); hal::alu_bf16x2_fma(r5, rb, rc);
                hal::alu_bf16x2_fma(r6, rb, rc); hal::alu_bf16x2_fma(r7, rb, rc);
            })
        } else if constexpr (Op == IsaOp::kInt32Add) {
            // Each result has two consumers. ptxas cannot fuse consecutive
            // additions into half as many three-input instructions.
            CALIB_REP_32({
                hal::alu_int32_add(r0, r4); hal::alu_int32_add(r1, r5);
                hal::alu_int32_add(r2, r6); hal::alu_int32_add(r3, r7);
                hal::alu_int32_add(r4, r1); hal::alu_int32_add(r5, r2);
                hal::alu_int32_add(r6, r3); hal::alu_int32_add(r7, r0);
            })
        } else if constexpr (Op == IsaOp::kInt32Mad) {
            CALIB_REP_32({
                hal::alu_int32_mad(r0, rb, rc); hal::alu_int32_mad(r1, rb, rc);
                hal::alu_int32_mad(r2, rb, rc); hal::alu_int32_mad(r3, rb, rc);
                hal::alu_int32_mad(r4, rb, rc); hal::alu_int32_mad(r5, rb, rc);
                hal::alu_int32_mad(r6, rb, rc); hal::alu_int32_mad(r7, rb, rc);
            })
        } else if constexpr (Op == IsaOp::kInt64Add) {
            CALIB_REP_32({
                hal::alu_int64_add(l0, l4); hal::alu_int64_add(l1, l5);
                hal::alu_int64_add(l2, l6); hal::alu_int64_add(l3, l7);
                hal::alu_int64_add(l4, l1); hal::alu_int64_add(l5, l2);
                hal::alu_int64_add(l6, l3); hal::alu_int64_add(l7, l0);
            })
        } else if constexpr (Op == IsaOp::kBitwiseLop3) {
            CALIB_REP_32({
                hal::alu_lop3(r0, rb, rc); hal::alu_lop3(r1, rb, rc);
                hal::alu_lop3(r2, rb, rc); hal::alu_lop3(r3, rb, rc);
                hal::alu_lop3(r4, rb, rc); hal::alu_lop3(r5, rb, rc);
                hal::alu_lop3(r6, rb, rc); hal::alu_lop3(r7, rb, rc);
            })
        } else if constexpr (Op == IsaOp::kFunnelShift) {
            CALIB_REP_32({
                hal::alu_funnel_shift(r0, rb, rc); hal::alu_funnel_shift(r1, rb, rc);
                hal::alu_funnel_shift(r2, rb, rc); hal::alu_funnel_shift(r3, rb, rc);
                hal::alu_funnel_shift(r4, rb, rc); hal::alu_funnel_shift(r5, rb, rc);
                hal::alu_funnel_shift(r6, rb, rc); hal::alu_funnel_shift(r7, rb, rc);
            })
        } else {
            // Feed the result bits back into each of eight independent lanes.
            // Every conversion is live, including the first 31 repetitions.
            auto convert = [&](float x) {
                uint32_t bits = 0;
                if constexpr (Op == IsaOp::kCvtF16x2Roundtrip)
                    bits = hal::cvt_f16x2_from_f32(fb, x);
                else if constexpr (Op == IsaOp::kCvtBf16x2Roundtrip)
                    bits = hal::cvt_bf16x2_from_f32(fb, x);
                else if constexpr (Op == IsaOp::kCvtE4m3x2Roundtrip) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                    asm volatile("{ .reg .b16 lo, hi; "
                                 "cvt.rn.satfinite.e4m3x2.f32 lo, %1, %2; "
                                 "cvt.rn.satfinite.e4m3x2.f32 hi, %2, %1; "
                                 "mov.b32 %0, {lo,hi}; }" : "=r"(bits) : "f"(x), "f"(fb));
#else
                    bits = hal::cvt_e4m3x2_from_f32(x, fb) |
                           (uint32_t(hal::cvt_e4m3x2_from_f32(fb, x)) << 16);
#endif
                } else if constexpr (Op == IsaOp::kCvtS32F32Roundtrip)
                    bits = static_cast<uint32_t>(hal::cvt_s32_from_f32(x));
                else if constexpr (Op == IsaOp::kCvtE2m1x2Roundtrip) {
#if HAL_NV_HAS_SM100_ALL
                    asm volatile("{ .reg .b8 a,b,c,d; "
                                 "cvt.rn.satfinite.e2m1x2.f32 a, %1, %2; "
                                 "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; "
                                 "cvt.rn.satfinite.e2m1x2.f32 c, %1, %3; "
                                 "cvt.rn.satfinite.e2m1x2.f32 d, %3, %1; "
                                 "mov.b32 %0, {a,b,c,d}; }" : "=r"(bits) : "f"(x), "f"(fb), "f"(fc));
#else
                    bits = hal::cvt_e2m1x4_from_f32(x, fb, fb, x) |
                           (uint32_t(hal::cvt_e2m1x4_from_f32(x, fc, fc, x)) << 16);
#endif
                }
                return hal::bitcast_u32_to_f32(bits);
            };
            constexpr int calls_per_pack = Op == IsaOp::kCvtE2m1x2Roundtrip ? 4 :
                                           Op == IsaOp::kCvtE4m3x2Roundtrip ? 2 : 1;
            #pragma unroll
            for (int k = 0; k < 32 / calls_per_pack; ++k) {
                f0 = convert(f0); f1 = convert(f1); f2 = convert(f2); f3 = convert(f3);
                f4 = convert(f4); f5 = convert(f5); f6 = convert(f6); f7 = convert(f7);
            }
        }
    }

    hal::cta_barrier();
    uint64_t end_clk = hal::read_clock64();

    const uint64_t lmix = l0 ^ l1 ^ l2 ^ l3 ^ l4 ^ l5 ^ l6 ^ l7;
    uint32_t mix = r0 ^ r1 ^ r2 ^ r3 ^ r4 ^ r5 ^ r6 ^ r7 ^
                   static_cast<uint32_t>(lmix ^ (lmix >> 32)) ^
                   hal::bitcast_f32_to_u32(f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7) ^
                   hal::low_u32_from_f64(d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7);
    hal::prevent_dce_u32(mix, sink);

    record_cta_span(start_clk, end_clk, out_sm_cycles);
}

// ============================================================================
// 3. ILP x TLP Saturation Sweep Kernel & Uniform Datapath (UDP) Probe
// ============================================================================

template <int ILP>
__global__ void probe_ilp_tlp_fp32_fma_kernel(
    int iters, float seed_f32, uint64_t* out_cycles, uint32_t* sink) {
    float acc[ILP];
    #pragma unroll
    for (int k = 0; k < ILP; ++k) {
        acc[k] = seed_f32 + static_cast<float>(threadIdx.x * ILP + k) * 1e-6f;
    }
    const float b = seed_f32;
    const float c = 1e-5f * seed_f32;

    hal::cta_barrier();
    uint64_t start_clk = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        CALIB_REP_64({
            _Pragma("unroll")
            for (int k = 0; k < ILP; ++k) {
                hal::alu_fp32_fma(acc[k], b, c);
            }
        })
    }

    hal::cta_barrier();
    uint64_t end_clk = hal::read_clock64();

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < ILP; ++k) sum += acc[k];
    hal::prevent_dce_f32(sum, sink);

    record_cta_span(start_clk, end_clk, out_cycles);
}

template <bool UniformOnly>
__global__ void probe_udp_vs_vector_int32_kernel(
    int iters, uint32_t u_seed, uint32_t u_step, uint64_t* out_cycles, uint32_t* sink) {
    uint32_t a0 = u_seed + (UniformOnly ? blockIdx.x : threadIdx.x);
    uint32_t a1 = a0 + u_step, a2 = a0 + 5u, a3 = a0 + 7u;

    hal::cta_barrier();
    uint64_t start_clk = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        CALIB_REP_64({
            a0 += a1;
            a2 += a3;
            a1 ^= a2;
            a3 ^= a0;
        })
    }

    hal::cta_barrier();
    uint64_t end_clk = hal::read_clock64();

    // Feed a uniform predicate instead of storing a vector result, which
    // otherwise causes ptxas to route the entire chain to GPRs.
    if ((a0 + a1 + a2 + a3) == 0u) atomicAdd(sink, 1u);
    record_cta_span(start_clk, end_clk, out_cycles);
}

// ============================================================================
// 4. Host Calibration Drivers
// ============================================================================

template <IsaOp Op>
double measure_isa_latency_cycles(
    const BenchmarkConfig& cfg, DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
    constexpr int kItersLo = 16;
    constexpr int kItersHi = 80;
    constexpr double kDeltaInsts =
        static_cast<double>(kItersHi - kItersLo) * static_cast<double>(latency_insts_per_iter<Op>());

    auto stats = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t clk_lo = 0, clk_hi = 0;
        probe_isa_latency_kernel<Op><<<1, hal::kWaveSize>>>(
            kItersLo, 0x3c003c00u, 1.000001f, 1.00000001, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&clk_lo, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));

        probe_isa_latency_kernel<Op><<<1, hal::kWaveSize>>>(
            kItersHi, 0x3c003c00u, 1.000001f, 1.00000001, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&clk_hi, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));

        return (clk_hi > clk_lo) ? static_cast<double>(clk_hi - clk_lo) / kDeltaInsts : 0.0;
    });
    return stats.median;
}

template <IsaOp Op>
JsonValue measure_isa_entry(
    const DeviceContext& ctx, const BenchmarkConfig& cfg,
    const std::string& name, int math_ops_per_inst,
    DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
    if (cfg.verbose) {
        std::printf("  [ISA] Calibrating %-24s ...\n", name.c_str());
    }

    const double lat_cycles = measure_isa_latency_cycles<Op>(cfg, d_clk, d_sink);

    constexpr int kWaves = 8;
    constexpr int kThreads = static_cast<int>(kWaves * hal::kWaveSize);
    constexpr int kItersLo = 16;
    constexpr int kItersHi = 80;
    constexpr double kDeltaInstsPerThread = static_cast<double>(kItersHi - kItersLo) * 256.0;
    constexpr double kTotalInstsPerSm = kDeltaInstsPerThread * kThreads;

    auto sm_tput_stats = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t clk_lo = 0, clk_hi = 0;
        probe_isa_throughput_kernel<Op><<<1, kThreads>>>(
            kItersLo, 0x3c003c00u, 1.000001f, 1.00000001, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&clk_lo, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));

        probe_isa_throughput_kernel<Op><<<1, kThreads>>>(
            kItersHi, 0x3c003c00u, 1.000001f, 1.00000001, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&clk_hi, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));

        return (clk_hi > clk_lo) ? kTotalInstsPerSm / static_cast<double>(clk_hi - clk_lo) : 0.0;
    });

    const int full_blocks = ctx.sm_count() * 4;
    const int full_iters = cfg.quick_mode ? 128 : 512;
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    auto chip_tops_stats = run_calibrated_metric(cfg, [&]() -> double {
        CUDA_CHECK(cudaEventRecord(ev_start));
        probe_isa_throughput_kernel<Op><<<full_blocks, kThreads>>>(
            full_iters, 0x3c003c00u, 1.000001f, 1.00000001, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        const double total_insts =
            static_cast<double>(full_blocks) * kThreads * full_iters * 256.0;
        const double total_math_ops = total_insts * math_ops_per_inst;
        return (ms > 0.0f) ? (total_math_ops / (ms * 1e-3)) * 1e-12 : 0.0;
    });

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    JsonValue entry = JsonValue::object();
    if constexpr (Op >= IsaOp::kCvtF16x2Roundtrip) {
        entry["roundtrip_mean_cycles_per_ptx_op"] = lat_cycles;
        entry["throughput_input"] = "bitwise feedback of packed output";
    } else {
        entry["true_latency_cycles"] = lat_cycles;
    }
    if constexpr (Op == IsaOp::kCvtE4m3x2Roundtrip || Op == IsaOp::kCvtE2m1x2Roundtrip)
        entry["throughput_scope"] = "packed conversion including 32-bit pack assembly";
    if constexpr (Op == IsaOp::kInt64Add)
        entry["throughput_scope"] = "PTX add.s64 including carry propagation";
    entry["throughput_sm_stats"] = sm_tput_stats.to_json();
    entry["latency_chain_insts_per_iter"] = latency_insts_per_iter<Op>();
    entry["peak_insts_per_cycle_per_sm"] = sm_tput_stats.median;
    entry["peak_ops_per_cycle_per_sm"] = sm_tput_stats.median * math_ops_per_inst;
    entry["peak_math_ops_per_cycle_per_sm"] = sm_tput_stats.median * math_ops_per_inst;
    entry["full_chip_sustained_tops_or_tflops"] = chip_tops_stats.median;
    entry["cv_pct"] = chip_tops_stats.cv_pct;
    return entry;
}

template <int ILP>
double run_ilp_tlp_point(
    int waves_per_sm, const BenchmarkConfig& cfg,
    DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
    const int threads = waves_per_sm * static_cast<int>(hal::kWaveSize);
    constexpr int kItersLo = 8;
    constexpr int kItersHi = 40;
    const double delta_insts =
        static_cast<double>(kItersHi - kItersLo) * 64.0 * ILP * threads;

    auto st = run_calibrated_metric(cfg, [&]() -> double {
        uint64_t c0 = 0, c1 = 0;
        probe_ilp_tlp_fp32_fma_kernel<ILP><<<1, threads>>>(
            kItersLo, 1.000001f, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        probe_ilp_tlp_fp32_fma_kernel<ILP><<<1, threads>>>(
            kItersHi, 1.000001f, d_clk.data(), d_sink.data());
        CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return (c1 > c0) ? (delta_insts / static_cast<double>(c1 - c0)) : 0.0;
    });
    return st.median;
}

}  // namespace

JsonValue run_single_isa_benchmarks(const DeviceContext& ctx, const BenchmarkConfig& cfg) {
    if (cfg.verbose) {
        std::printf("\n=== [1/5] Single-Instruction ISA Latency & Throughput ===\n");
    }
    DeviceBuffer<uint64_t> d_clk(4);
    DeviceBuffer<uint32_t> d_sink(4);
    d_clk.zero();
    d_sink.zero();

    JsonValue res = JsonValue::object();
    JsonValue insts = JsonValue::object();

    insts["add.rn.f32"] = measure_isa_entry<IsaOp::kFp32Add>(ctx, cfg, "add.rn.f32", 1, d_clk, d_sink);
    insts["mul.rn.f32"] = measure_isa_entry<IsaOp::kFp32Mul>(ctx, cfg, "mul.rn.f32", 1, d_clk, d_sink);
    insts["fma.rn.f32"] = measure_isa_entry<IsaOp::kFp32Fma>(ctx, cfg, "fma.rn.f32", 2, d_clk, d_sink);
    insts["fma.rn.ftz.f32"] = measure_isa_entry<IsaOp::kFp32FmaFtz>(ctx, cfg, "fma.rn.ftz.f32", 2, d_clk, d_sink);
    insts["add.rn.f64"] = measure_isa_entry<IsaOp::kFp64Add>(ctx, cfg, "add.rn.f64", 1, d_clk, d_sink);
    insts["fma.rn.f64"] = measure_isa_entry<IsaOp::kFp64Fma>(ctx, cfg, "fma.rn.f64", 2, d_clk, d_sink);
    insts["add.rn.f16x2"] = measure_isa_entry<IsaOp::kFp16x2Add>(ctx, cfg, "add.rn.f16x2", 2, d_clk, d_sink);
    insts["fma.rn.f16x2"] = measure_isa_entry<IsaOp::kFp16x2Fma>(ctx, cfg, "fma.rn.f16x2", 4, d_clk, d_sink);
    insts["add.rn.bf16x2"] = measure_isa_entry<IsaOp::kBf16x2Add>(ctx, cfg, "add.rn.bf16x2", 2, d_clk, d_sink);
    insts["fma.rn.bf16x2"] = measure_isa_entry<IsaOp::kBf16x2Fma>(ctx, cfg, "fma.rn.bf16x2", 4, d_clk, d_sink);
    insts["add.s32"] = measure_isa_entry<IsaOp::kInt32Add>(ctx, cfg, "add.s32", 1, d_clk, d_sink);
    insts["mad.lo.s32"] = measure_isa_entry<IsaOp::kInt32Mad>(ctx, cfg, "mad.lo.s32", 2, d_clk, d_sink);
    insts["add.s64"] = measure_isa_entry<IsaOp::kInt64Add>(ctx, cfg, "add.s64", 1, d_clk, d_sink);
    insts["lop3.b32"] = measure_isa_entry<IsaOp::kBitwiseLop3>(ctx, cfg, "lop3.b32", 1, d_clk, d_sink);
    insts["shf.l.wrap.b32"] = measure_isa_entry<IsaOp::kFunnelShift>(ctx, cfg, "shf.l.wrap.b32", 1, d_clk, d_sink);
    insts["cvt.rn.f16x2.f32"] = measure_isa_entry<IsaOp::kCvtF16x2Roundtrip>(ctx, cfg, "cvt.rn.f16x2.f32", 2, d_clk, d_sink);
    insts["cvt.rn.bf16x2.f32"] = measure_isa_entry<IsaOp::kCvtBf16x2Roundtrip>(ctx, cfg, "cvt.rn.bf16x2.f32", 2, d_clk, d_sink);
    insts["cvt.rn.e4m3x2.f32"] = measure_isa_entry<IsaOp::kCvtE4m3x2Roundtrip>(ctx, cfg, "cvt.rn.e4m3x2.f32", 2, d_clk, d_sink);
    insts["cvt.rni.s32.f32"] = measure_isa_entry<IsaOp::kCvtS32F32Roundtrip>(ctx, cfg, "cvt.rni.s32.f32", 1, d_clk, d_sink);
    if (ctx.supports_tcgen05()) {
        insts["cvt.rn.e2m1x2.f32"] = measure_isa_entry<IsaOp::kCvtE2m1x2Roundtrip>(ctx, cfg, "cvt.rn.e2m1x2.f32", 2, d_clk, d_sink);
    }

    // ILP x TLP Saturation Sweep on FP32 FMA (ILP in {1, 2, 4, 8, 16})
    if (cfg.verbose) {
        std::printf("  [ISA] Sweeping ILP x TLP saturation curve on fma.rn.f32 ...\n");
    }
    struct IlpTlpSample { int w; double ipc[5]; };
    std::vector<IlpTlpSample> grid_samples;
    double max_ipc = 0.0;
    const std::vector<int> wave_counts = {1, 2, 4, 8, 16, 32};
    for (int w : wave_counts) {
        if (w * static_cast<int>(hal::kWaveSize) > ctx.prop.maxThreadsPerBlock) continue;
        IlpTlpSample s{};
        s.w = w;
        s.ipc[0] = run_ilp_tlp_point<1>(w, cfg, d_clk, d_sink);
        s.ipc[1] = run_ilp_tlp_point<2>(w, cfg, d_clk, d_sink);
        s.ipc[2] = run_ilp_tlp_point<4>(w, cfg, d_clk, d_sink);
        s.ipc[3] = run_ilp_tlp_point<8>(w, cfg, d_clk, d_sink);
        s.ipc[4] = run_ilp_tlp_point<16>(w, cfg, d_clk, d_sink);
        for (double v : s.ipc) max_ipc = std::max(max_ipc, v);
        grid_samples.push_back(s);
    }

    int min_ilp_tlp_sat = 0;
    const int ilp_vals[5] = {1, 2, 4, 8, 16};
    JsonValue ilp_tlp_lut = JsonValue::array();
    for (const auto& s : grid_samples) {
        for (int idx = 0; idx < 5; ++idx) {
            if (max_ipc > 0.0 && s.ipc[idx] >= 0.95 * max_ipc) {
                const int prod = s.w * ilp_vals[idx];
                if (min_ilp_tlp_sat == 0 || prod < min_ilp_tlp_sat) {
                    min_ilp_tlp_sat = prod;
                }
            }
        }
        JsonValue row = JsonValue::object();
        row["warps_per_sm"] = s.w;
        row["ipc_ilp1"] = s.ipc[0];
        row["ipc_ilp2"] = s.ipc[1];
        row["ipc_ilp4"] = s.ipc[2];
        row["ipc_ilp8"] = s.ipc[3];
        row["ipc_ilp16"] = s.ipc[4];
        ilp_tlp_lut.push_back(std::move(row));
    }

    insts["fma.rn.f32"]["min_ilp_tlp_to_saturate"] = min_ilp_tlp_sat;

    // Expose Spec 7.2 standard top-level instruction keys alongside `instructions` map
    for (const auto& kv : insts.as_object()) {
        res[kv.first] = kv.second;
    }
    res["instructions"] = std::move(insts);
    res["fp32_fma_ilp_tlp_sweep"] = std::move(ilp_tlp_lut);
    res["fp32_fma_peak_ipc_per_sm"] = max_ipc;
    res["fp32_fma_min_ilp_tlp_to_saturate"] = min_ilp_tlp_sat;

    // Uniform Datapath (UDP) vs Vector INT32 comparison
    if (cfg.verbose) {
        std::printf("  [ISA] Probing Uniform Datapath (UDP) vs Vector INT32 path ...\n");
    }
    auto measure_udp_mode = [&](auto uniform_tag) -> double {
        constexpr bool U = decltype(uniform_tag)::value;
        constexpr int kWaves = 8;
        constexpr int kThreads = static_cast<int>(kWaves * hal::kWaveSize);
        constexpr int kLo = 8, kHi = 40;
        const double delta_ops = static_cast<double>(kHi - kLo) * 256.0 * kWaves;
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_udp_vs_vector_int32_kernel<U><<<1, kThreads>>>(kLo, 7u, 3u, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_udp_vs_vector_int32_kernel<U><<<1, kThreads>>>(kHi, 7u, 3u, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? (delta_ops / static_cast<double>(c1 - c0)) : 0.0;
        });
        return st.median;
    };
    const double udp_warp_ops_cyc = measure_udp_mode(std::true_type{});
    const double vec_warp_ops_cyc = measure_udp_mode(std::false_type{});
    JsonValue udp_cmp = JsonValue::object();
    udp_cmp["warp_uniform_scalar_warp_ops_per_cycle_sm"] = udp_warp_ops_cyc;
    udp_cmp["lane_divergent_vector_warp_ops_per_cycle_sm"] = vec_warp_ops_cyc;
    udp_cmp["operation"] = "128 add + 128 xor, uniform versus lane-varying inputs";
    udp_cmp["uniform_input_speedup"] = (vec_warp_ops_cyc > 1e-9) ? (udp_warp_ops_cyc / vec_warp_ops_cyc) : 0.0;
    udp_cmp["udp_speedup_ratio"] = nullptr;
    udp_cmp["interpretation"] = "Only attribute to UDP after checking UIADD3 and ULOP3 inside the loop";
    res["uniform_datapath_vs_vector"] = std::move(udp_cmp);

    return res;
}

}  // namespace compute
}  // namespace gpucalib
