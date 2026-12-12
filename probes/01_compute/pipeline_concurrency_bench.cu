#include "01_compute/compute_bench.cuh"

#include <algorithm>
#include <cstdio>
#include <string>
#include <type_traits>

namespace gpucalib {
namespace compute {

namespace {

enum class CoissuePair : int {
    kFp32Fma_Int32Add_1to1 = 0,
    kFp32Fma_Int32Add_2to1,
    kFp32Fma_Int32Add_1to2,
    kFp32Fma_Int32Mad_1to1,
    kFp32Fma_Lop3_1to1,
    kFp32Fma_SfuEx2_4to1,
    kFp32Fma_SharedLd_2to1,
    kFp32Fma_GlobalLdCg_2to1
};

// Volatile shared loads must actually execute on every repetition, even
// when the pair of addresses is invariant and an even XOR would cancel.
__device__ __forceinline__ uint4 shared_traffic(uint32_t addr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
#else
    return hal::ld_shared_v4(addr);
#endif
}

// Mode: 0 = Only Pipe A, 1 = Only Pipe B, 2 = Both A and B interleaved in every wave
template <CoissuePair Pair, int RunMode>
__global__ void probe_same_warp_coissue_kernel(
    int iters, float seed_f, uint32_t seed_u,
    const uint4* __restrict__ gmem_l2_tile, size_t gmem_mask,
    uint64_t* out_cycles, uint32_t* sink) {
    __shared__ uint4 smem_tile[256];
    const uint32_t tid = threadIdx.x;
    smem_tile[tid & 255u] = make_uint4(seed_u + tid, seed_u ^ 1u, seed_u + 2u, seed_u ^ 3u);
    hal::cta_barrier();

    float f0 = seed_f + static_cast<float>(tid) * 1e-6f, f1 = f0 + 0.1f, f2 = f0 + 0.2f, f3 = f0 + 0.3f;
    float fb = seed_f, fc = 1e-5f * seed_f;
    float ex2 = f0;

    uint32_t r0 = seed_u + tid, r1 = r0 + 1u, r2 = r0 + 2u, r3 = r0 + 3u;
    uint32_t rb = seed_u | 3u, rc = 0x9e3779b9u;

    const uint32_t smem_ptr = hal::cvta_smem_u32(&smem_tile[tid & 127u]);
    size_t g_cursor = tid & gmem_mask;
    uint4 v0 = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0);

    hal::cta_barrier();
    const uint64_t start_clk = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        if constexpr (Pair == CoissuePair::kFp32Fma_SharedLd_2to1 &&
                      (RunMode == 1 || RunMode == 2)) {
            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                if constexpr (RunMode == 2) {
                    hal::alu_fp32_fma(f0, fb, fc);
                    hal::alu_fp32_fma(f1, fb, fc);
                    hal::alu_fp32_fma(f2, fb, fc);
                    hal::alu_fp32_fma(f3, fb, fc);
                }
                v0 = shared_traffic(smem_ptr);
                v1 = shared_traffic(smem_ptr + 2048u);
                r0 ^= v0.x ^ v1.x;
            }
        } else {
            CALIB_REP_32({
                // Pipe A block
                if constexpr (RunMode == 0 || RunMode == 2) {
                    hal::alu_fp32_fma(f0, fb, fc);
                    hal::alu_fp32_fma(f1, fb, fc);
                    hal::alu_fp32_fma(f2, fb, fc);
                    hal::alu_fp32_fma(f3, fb, fc);
                    if constexpr (Pair == CoissuePair::kFp32Fma_Int32Add_2to1) {
                        hal::alu_fp32_fma(f0, fb, fc);
                        hal::alu_fp32_fma(f1, fb, fc);
                        hal::alu_fp32_fma(f2, fb, fc);
                        hal::alu_fp32_fma(f3, fb, fc);
                    }
                }

                // Pipe B block
                if constexpr (RunMode == 1 || RunMode == 2) {
                    if constexpr (Pair == CoissuePair::kFp32Fma_Int32Add_1to1 ||
                                  Pair == CoissuePair::kFp32Fma_Int32Add_2to1) {
                        hal::alu_int32_add(r0, r2);
                        hal::alu_int32_add(r1, r3);
                        hal::alu_int32_add(r2, r1);
                        hal::alu_int32_add(r3, r0);
                    } else if constexpr (Pair == CoissuePair::kFp32Fma_Int32Add_1to2) {
                        hal::alu_int32_add(r0, r2);
                        hal::alu_int32_add(r1, r3);
                        hal::alu_int32_add(r2, r1);
                        hal::alu_int32_add(r3, r0);
                        hal::alu_int32_add(r0, r2);
                        hal::alu_int32_add(r1, r3);
                        hal::alu_int32_add(r2, r1);
                        hal::alu_int32_add(r3, r0);
                    } else if constexpr (Pair == CoissuePair::kFp32Fma_Int32Mad_1to1) {
                        hal::alu_int32_mad(r0, rb, rc);
                        hal::alu_int32_mad(r1, rb, rc);
                        hal::alu_int32_mad(r2, rb, rc);
                        hal::alu_int32_mad(r3, rb, rc);
                    } else if constexpr (Pair == CoissuePair::kFp32Fma_Lop3_1to1) {
                        hal::alu_lop3(r0, rb, rc);
                        hal::alu_lop3(r1, rb, rc);
                        hal::alu_lop3(r2, rb, rc);
                        hal::alu_lop3(r3, rb, rc);
                    } else if constexpr (Pair == CoissuePair::kFp32Fma_SfuEx2_4to1) {
                        hal::sfu_ex2_neg_chain(ex2);
                    } else if constexpr (Pair == CoissuePair::kFp32Fma_SharedLd_2to1) {
                        // RunMode == 0: pipe B unused.
                    } else if constexpr (Pair == CoissuePair::kFp32Fma_GlobalLdCg_2to1) {
                        v0 = hal::ld_global_cg_v4(gmem_l2_tile + g_cursor);
                        g_cursor = (g_cursor + 256u) & gmem_mask;
                        v1 = hal::ld_global_cg_v4(gmem_l2_tile + g_cursor);
                        g_cursor = (g_cursor + 256u) & gmem_mask;
                        r0 ^= v0.x ^ v1.x; r1 ^= v0.y ^ v1.y;
                        r2 ^= v0.z ^ v1.z; r3 ^= v0.w ^ v1.w;
                    }
                }
            })
        }
    }

    hal::cta_barrier();
    const uint64_t end_clk = hal::read_clock64();

    uint32_t mix = hal::bitcast_f32_to_u32(f0 + f1 + f2 + f3 + ex2) ^ r0 ^ r1 ^ r2 ^ r3 ^ v0.y ^ v1.y;
    hal::prevent_dce_u32(mix, sink);

    record_cta_span(start_clk, end_clk, out_cycles);
}

// Cross-Wave Specialized Concurrency Kernel:
// 16 Waves (16 * hal::kWaveSize threads) on 1 SM/CU.
// Sub-partition balanced assignment: `(wave_id / 4) % 2 == 0` -> Role A (Waves 0..3, 8..11),
// `(wave_id / 4) % 2 == 1` -> Role B (Waves 4..7, 12..15).
// Every one of the 4 SM sub-partitions (`wave_id % 4`) receives 2 Waves of A and 2 Waves of B,
// and because `hal::wave_id_in_cta()` uses `hal::kWaveSize` (32 on NVIDIA, 64 on MetaX C550),
// zero intra-wave branch divergence ever occurs!
template <CoissuePair Pair, int RunMode>
__global__ void probe_cross_warp_coissue_kernel(
    int iters, float seed_f, uint32_t seed_u,
    const uint4* __restrict__ gmem_l2_tile, size_t gmem_mask,
    uint64_t* out_cycles, uint32_t* sink) {
    __shared__ uint4 smem_tile[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = hal::wave_id_in_cta();
    const bool is_role_a = (((wave_id / 4u) & 1u) == 0u);

    if (tid < 256u) {
        smem_tile[tid] = make_uint4(seed_u + tid, seed_u ^ 1u, seed_u + 2u, seed_u ^ 3u);
    }
    hal::cta_barrier();

    float f0 = seed_f + static_cast<float>(tid) * 1e-6f, f1 = f0 + 0.1f, f2 = f0 + 0.2f, f3 = f0 + 0.3f;
    float fb = seed_f, fc = 1e-5f * seed_f;
    uint32_t r0 = seed_u + tid, r1 = r0 + 1u, r2 = r0 + 2u, r3 = r0 + 3u;
    uint32_t rb = seed_u | 3u, rc = 0x9e3779b9u;
    const uint32_t smem_ptr = hal::cvta_smem_u32(&smem_tile[tid & 127u]);
    size_t g_cursor = tid & gmem_mask;

    hal::cta_barrier();
    const uint64_t start_clk = hal::read_clock64();

    if (is_role_a) {
        if constexpr (RunMode == 0 || RunMode == 2) {
            #pragma unroll 1
            for (int i = 0; i < iters; ++i) {
                CALIB_REP_64({
                    hal::alu_fp32_fma(f0, fb, fc);
                    hal::alu_fp32_fma(f1, fb, fc);
                    hal::alu_fp32_fma(f2, fb, fc);
                    hal::alu_fp32_fma(f3, fb, fc);
                })
            }
        }
    } else {
        if constexpr (RunMode == 1 || RunMode == 2) {
            #pragma unroll 1
            for (int i = 0; i < iters; ++i) {
                if constexpr (Pair == CoissuePair::kFp32Fma_Int32Add_1to1) {
                    CALIB_REP_64({
                        hal::alu_int32_add(r0, r2);
                        hal::alu_int32_add(r1, r3);
                        hal::alu_int32_add(r2, r1);
                        hal::alu_int32_add(r3, r0);
                    })
                } else if constexpr (Pair == CoissuePair::kFp32Fma_Int32Mad_1to1) {
                    CALIB_REP_64({
                        hal::alu_int32_mad(r0, rb, rc);
                        hal::alu_int32_mad(r1, rb, rc);
                        hal::alu_int32_mad(r2, rb, rc);
                        hal::alu_int32_mad(r3, rb, rc);
                    })
                } else if constexpr (Pair == CoissuePair::kFp32Fma_Lop3_1to1) {
                    CALIB_REP_64({
                        hal::alu_lop3(r0, rb, rc);
                        hal::alu_lop3(r1, rb, rc);
                        hal::alu_lop3(r2, rb, rc);
                        hal::alu_lop3(r3, rb, rc);
                    })
                } else if constexpr (Pair == CoissuePair::kFp32Fma_SfuEx2_4to1) {
                    CALIB_REP_16({
                        hal::sfu_ex2_neg_chain(f0);
                        hal::sfu_ex2_neg_chain(f1);
                        hal::sfu_ex2_neg_chain(f2);
                        hal::sfu_ex2_neg_chain(f3);
                    })
                } else if constexpr (Pair == CoissuePair::kFp32Fma_SharedLd_2to1) {
                    CALIB_REP_32({
                        const uint4 v0 = shared_traffic(smem_ptr);
                        const uint4 v1 = shared_traffic(smem_ptr + 2048u);
                        r0 ^= v0.x ^ v1.x; r1 ^= v0.y ^ v1.y;
                        r2 ^= v0.z ^ v1.z; r3 ^= v0.w ^ v1.w;
                    })
                } else if constexpr (Pair == CoissuePair::kFp32Fma_GlobalLdCg_2to1) {
                    CALIB_REP_16({
                        const uint4 v0 = hal::ld_global_cg_v4(gmem_l2_tile + g_cursor);
                        g_cursor = (g_cursor + 256u) & gmem_mask;
                        const uint4 v1 = hal::ld_global_cg_v4(gmem_l2_tile + g_cursor);
                        g_cursor = (g_cursor + 256u) & gmem_mask;
                        r0 ^= v0.x ^ v1.x; r1 ^= v0.y ^ v1.y;
                        r2 ^= v0.z ^ v1.z; r3 ^= v0.w ^ v1.w;
                    })
                }
            }
        }
    }

    hal::cta_barrier();
    const uint64_t end_clk = hal::read_clock64();

    hal::prevent_dce_u32(hal::bitcast_f32_to_u32(f0 + f1 + f2 + f3) ^ r0 ^ r1 ^ r2 ^ r3, sink);
    record_cta_span(start_clk, end_clk, out_cycles);
}

// Hopper sm_90a Async WGMMA x CUDA Core (SFU EX2 / FP32 FMA / CVT) Concurrency Probe
// WarpGroup 0 (threads 0..127) executes async WGMMA; WarpGroup 1 (threads 128..255) executes
// SFU EX2 (FlashAttention online softmax overlap) or FP32 FMA or FP8 CVT.
enum class WgmmaOverlapAux : int {
    kSfuEx2 = 0,
    kFp32Fma,
    kCvtFp8
};

template <WgmmaOverlapAux Aux, int RunMode>
__global__ void probe_wgmma_warpgroup_overlap_kernel(
    int iters, float seed_f, uint64_t* out_cycles, uint32_t* sink) {
    alignas(1024) __shared__ uint32_t smem_a[1024];
    alignas(1024) __shared__ uint32_t smem_b[2048];
    const uint32_t tid = threadIdx.x;
    for (uint32_t idx = tid; idx < 1024u; idx += blockDim.x) smem_a[idx] = 0x3c003c00u;
    for (uint32_t idx = tid; idx < 2048u; idx += blockDim.x) smem_b[idx] = 0x3c003c00u;
    hal::cta_barrier();

    const uint64_t desc_a = hal::make_wgmma_smem_desc(smem_a, 16, 128, hal::WgmmaSwizzle::k128B);
    const uint64_t desc_b = hal::make_wgmma_smem_desc(smem_b, 16, 128, hal::WgmmaSwizzle::k128B);

    float d[64];
    #pragma unroll
    for (int k = 0; k < 64; ++k) d[k] = 0.0f;

    float f0 = seed_f + static_cast<float>(tid) * 1e-6f, f1 = f0 + 0.1f, f2 = f0 + 0.2f, f3 = f0 + 0.3f;
    uint32_t r_acc = 0u;

    hal::cta_barrier();
    const uint64_t start_clk = hal::read_clock64();

    if (tid < 128u) {
        if constexpr (RunMode == 0 || RunMode == 2) {
            #pragma unroll 1
            for (int i = 0; i < iters; ++i) {
                CALIB_REP_4({
                    hal::wgmma_fence();
                    CALIB_REP_4(hal::wgmma_bf16_m64n128k16(d, desc_a, desc_b, 1);)
                    hal::wgmma_commit();
                    hal::wgmma_wait<1>();
                })
            }
            hal::wgmma_wait<0>();
        }
    } else {
        if constexpr (RunMode == 1 || RunMode == 2) {
            #pragma unroll 1
            for (int i = 0; i < iters; ++i) {
                if constexpr (Aux == WgmmaOverlapAux::kSfuEx2) {
                    CALIB_REP_16({
                        hal::sfu_ex2_neg_chain(f0);
                        hal::sfu_ex2_neg_chain(f1);
                        hal::sfu_ex2_neg_chain(f2);
                        hal::sfu_ex2_neg_chain(f3);
                    })
                } else if constexpr (Aux == WgmmaOverlapAux::kFp32Fma) {
                    CALIB_REP_64({
                        hal::alu_fp32_fma_imm(f0, seed_f);
                        hal::alu_fp32_fma_imm(f1, seed_f);
                        hal::alu_fp32_fma_imm(f2, seed_f);
                        hal::alu_fp32_fma_imm(f3, seed_f);
                    })
                } else if constexpr (Aux == WgmmaOverlapAux::kCvtFp8) {
                    CALIB_REP_32({
                        const uint16_t h0 = hal::cvt_e4m3x2_from_f32(f0, f1);
                        const uint16_t h1 = hal::cvt_e4m3x2_from_f32(f2, f3);
                        r_acc ^= static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                    })
                }
            }
        }
    }

    hal::cta_barrier();
    const uint64_t end_clk = hal::read_clock64();

    hal::prevent_dce_u32(hal::bitcast_f32_to_u32(d[0] + d[63] + f0 + f1 + f2 + f3) ^ r_acc, sink);
    record_cta_span(start_clk, end_clk, out_cycles);
}

enum class Tcgen05OverlapAux : int {
    kSfuEx2F32 = 0,
    kSfuEx2Bf16x2,
    kFp32Fma,
    kCvtFp4,
    kTmemLd
};

template <Tcgen05OverlapAux Aux, int RunMode>
__global__ __launch_bounds__(256, 1)
void probe_tcgen05_tmem_overlap_kernel(
    int iters, float seed_f, uint64_t* out_cycles, uint32_t* sink) {
    alignas(1024) __shared__ uint32_t smem_a[1024];  // 4 KB
    alignas(1024) __shared__ uint32_t smem_b[2048];  // 8 KB
    __shared__ uint32_t s_tmem_addr;
    alignas(8) __shared__ uint64_t s_mbar;

    const uint32_t tid = threadIdx.x;
    for (uint32_t idx = tid; idx < 1024u; idx += blockDim.x) smem_a[idx] = 0x3c003c00u;
    for (uint32_t idx = tid; idx < 2048u; idx += blockDim.x) smem_b[idx] = 0x3c003c00u;
    hal::fence_proxy_async_shared();
    if (tid == 0u) {
        s_tmem_addr = 0u;
        hal::mbarrier_init(hal::cvta_smem_u32(&s_mbar), 1u);
    }
    hal::cta_barrier();

    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(&s_tmem_addr), 256u);
        hal::tcgen05_relinquish_alloc_permit_1sm();
    }
    hal::cta_barrier();

    const uint32_t tmem_base = s_tmem_addr;
    const uint32_t tmem_epilogue =
        hal::tcgen05_tmem_warp_addr(tmem_base, hal::wave_id_in_cta(), 128u);  // Disjoint TMEM [128..256)
    const uint32_t s_mbar_u32 = hal::cvta_smem_u32(&s_mbar);
    const uint64_t desc_a = hal::make_tcgen05_smem_desc(smem_a, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint64_t desc_b = hal::make_tcgen05_smem_desc(smem_b, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint32_t idesc = hal::make_tcgen05_instr_desc(1u, 1u, 1u, 128u, 128u);

    float f0 = seed_f + static_cast<float>(tid) * 1e-6f, f1 = f0 + 0.1f, f2 = f0 + 0.2f, f3 = f0 + 0.3f;
    uint32_t b0 = 0x3f003f00u + (tid & 0x3fu), b1 = b0 + 1u, b2 = b0 + 2u, b3 = b0 + 3u;
    uint32_t r_acc = 0u;
    uint32_t mbar_phase = 0u;
    // Prime both disjoint TMEM regions identically across solo and mixed runs.
    if (tid == 0u) {
        hal::tcgen05_fence_after_thread_sync();
        hal::tcgen05_mma_f16_1sm(tmem_base, desc_a, desc_b, idesc, 0);
        hal::tcgen05_mma_f16_1sm(tmem_base + 128u, desc_a, desc_b, idesc, 0);
        hal::tcgen05_commit_mbar_1sm(s_mbar_u32);
        hal::mbarrier_wait_parity(s_mbar_u32, mbar_phase);
        hal::tcgen05_fence_before_thread_sync();
        mbar_phase ^= 1u;
    }

    hal::cta_barrier();
    const uint64_t start_clk = hal::read_clock64();

    if (tid < 128u) {
        if constexpr (RunMode == 0 || RunMode == 2) {
            if (tid == 0u) {
                hal::tcgen05_fence_after_thread_sync();
                #pragma unroll 1
                for (int i = 0; i < iters; ++i) {
                    CALIB_REP_16({
                        hal::tcgen05_mma_f16_1sm(tmem_base, desc_a, desc_b, idesc, 1);
                    })
                    hal::tcgen05_commit_mbar_1sm(s_mbar_u32);
                    hal::mbarrier_wait_parity(s_mbar_u32, mbar_phase);
                    mbar_phase ^= 1u;
                }
                hal::tcgen05_fence_before_thread_sync();
            }
        }
    } else {
        if constexpr (RunMode == 1 || RunMode == 2) {
            if constexpr (Aux == Tcgen05OverlapAux::kTmemLd)
                hal::tcgen05_fence_after_thread_sync();
            #pragma unroll 1
            for (int i = 0; i < iters; ++i) {
                if constexpr (Aux == Tcgen05OverlapAux::kSfuEx2F32) {
                    CALIB_REP_16({
                        hal::sfu_ex2_neg_chain(f0);
                        hal::sfu_ex2_neg_chain(f1);
                        hal::sfu_ex2_neg_chain(f2);
                        hal::sfu_ex2_neg_chain(f3);
                    })
                } else if constexpr (Aux == Tcgen05OverlapAux::kSfuEx2Bf16x2) {
                    CALIB_REP_16({
                        const uint32_t y0 = hal::sfu_ex2_bf16x2(b0);
                        const uint32_t y1 = hal::sfu_ex2_bf16x2(b1);
                        const uint32_t y2 = hal::sfu_ex2_bf16x2(b2);
                        const uint32_t y3 = hal::sfu_ex2_bf16x2(b3);
                        b0 ^= (y3 & 1u); b1 ^= (y0 & 1u); b2 ^= (y1 & 1u); b3 ^= (y2 & 1u);
                    })
                } else if constexpr (Aux == Tcgen05OverlapAux::kFp32Fma) {
                    CALIB_REP_64({
                        hal::alu_fp32_fma_imm(f0, seed_f);
                        hal::alu_fp32_fma_imm(f1, seed_f);
                        hal::alu_fp32_fma_imm(f2, seed_f);
                        hal::alu_fp32_fma_imm(f3, seed_f);
                    })
                } else if constexpr (Aux == Tcgen05OverlapAux::kCvtFp4) {
                    // Inputs must be perturbed per rep: constant f0..f3 lets ptxas
                    // CSE all 32 reps into 2 cvt ops and cancel the XOR accumulator,
                    // silently deleting the aux-op traffic. Perturb like kSfuEx2F32.
                    CALIB_REP_32({
                        const uint16_t p0 = hal::cvt_e2m1x4_from_f32(f0, f1, f2, f3);
                        const uint16_t p1 = hal::cvt_e2m1x4_from_f32(f1, f2, f3, f0);
                        r_acc ^= static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
                        f0 += 1e-7f * static_cast<float>(p0);
                        f1 += 1e-7f * static_cast<float>(p1);
                        f2 += 1e-7f * static_cast<float>(p0);
                        f3 += 1e-7f * static_cast<float>(p1);
                    })
                } else if constexpr (Aux == Tcgen05OverlapAux::kTmemLd) {
                    // Read distinct columns within the preinitialized tile.
                    uint32_t r_t[16][4];
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        const uint32_t addr_k = tmem_epilogue + 4u * k + 64u * (i & 1);
                        hal::tcgen05_ld_32x32b_x4(r_t[k], addr_k);
                    }
                    hal::tcgen05_wait_ld();
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        r_acc ^= r_t[k][0] ^ r_t[k][1] ^ r_t[k][2] ^ r_t[k][3];
                    }
                }
            }
        }
    }

    hal::cta_barrier();
    const uint64_t end_clk = hal::read_clock64();

    uint32_t d_drain = 0u;
    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_fence_after_thread_sync();
        d_drain = hal::tcgen05_ld_32x32b_x1(tmem_base);
        hal::tcgen05_wait_ld();
    }
    hal::prevent_dce_u32(
        hal::bitcast_f32_to_u32(f0 + f1 + f2 + f3) ^ b0 ^ b1 ^ b2 ^ b3 ^ r_acc ^ d_drain, sink);

    hal::cta_barrier();
    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_dealloc_1sm(tmem_base, 256u);
    }
    record_cta_span(start_clk, end_clk, out_cycles);
}

inline JsonValue compute_eta_json(double cyc_a, double cyc_b, double cyc_mix) {
    const double min_ab = std::min(cyc_a, cyc_b);
    double eta = 0.0;
    if (min_ab > 1e-6) {
        eta = (cyc_a + cyc_b - cyc_mix) / min_ab;
    }
    JsonValue j = JsonValue::object();
    j["timing"] = "CTA max(end) minus min(start) over wave leaders";
    j["has_positive_cycle_deltas"] = min_ab > 0.0 && cyc_mix > 0.0;
    j["pipe_a_solo_cycles"] = cyc_a;
    j["pipe_b_solo_cycles"] = cyc_b;
    j["combined_cycles"] = cyc_mix;
    j["concurrency_efficiency_eta"] = eta;
    j["speedup_over_serial"] = (cyc_mix > 1e-6) ? ((cyc_a + cyc_b) / cyc_mix) : 1.0;
    j["software_stack_tier"] = "S0_silicon_invariant";
    return j;
}

template <CoissuePair Pair>
JsonValue measure_same_warp_pair(
    const BenchmarkConfig& cfg, const DeviceBuffer<uint4>& d_l2_tile, size_t gmem_mask,
    DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
    constexpr int kThreads = 8 * static_cast<int>(hal::kWaveSize);
    constexpr int kLo = 8;
    constexpr int kHi = 40;

    auto run_mode = [&](auto mode_tag) -> double {
        constexpr int M = decltype(mode_tag)::value;
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_same_warp_coissue_kernel<Pair, M><<<1, kThreads>>>(
                kLo, 0.999999f, 0x12345678u, d_l2_tile.data(), gmem_mask, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_same_warp_coissue_kernel<Pair, M><<<1, kThreads>>>(
                kHi, 0.999999f, 0x12345678u, d_l2_tile.data(), gmem_mask, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) : 0.0;
        });
        return st.median;
    };

    const double ca = run_mode(std::integral_constant<int, 0>{});
    const double cb = run_mode(std::integral_constant<int, 1>{});
    const double cmix = run_mode(std::integral_constant<int, 2>{});
    return compute_eta_json(ca, cb, cmix);
}

template <CoissuePair Pair>
JsonValue measure_cross_warp_pair(
    const BenchmarkConfig& cfg, const DeviceBuffer<uint4>& d_l2_tile, size_t gmem_mask,
    DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
    // 16 waves balanced across all 4 SM/CU sub-partitions (512 threads on NVIDIA, 1024 on C550)
    constexpr int kThreads = 16 * static_cast<int>(hal::kWaveSize);
    constexpr int kLo = 8;
    constexpr int kHi = 40;

    auto run_mode = [&](auto mode_tag) -> double {
        constexpr int M = decltype(mode_tag)::value;
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_cross_warp_coissue_kernel<Pair, M><<<1, kThreads>>>(
                kLo, 0.999999f, 0x12345678u, d_l2_tile.data(), gmem_mask, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_cross_warp_coissue_kernel<Pair, M><<<1, kThreads>>>(
                kHi, 0.999999f, 0x12345678u, d_l2_tile.data(), gmem_mask, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) : 0.0;
        });
        return st.median;
    };

    const double ca = run_mode(std::integral_constant<int, 0>{});
    const double cb = run_mode(std::integral_constant<int, 1>{});
    const double cmix = run_mode(std::integral_constant<int, 2>{});
    return compute_eta_json(ca, cb, cmix);
}

template <WgmmaOverlapAux Aux>
JsonValue measure_wgmma_overlap_pair(
    const BenchmarkConfig& cfg, DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
    constexpr int kThreads = 256;  // 2 WarpGroups: WG0 = WGMMA, WG1 = Aux Pipe
    constexpr int kLo = 8;
    constexpr int kHi = 40;

    auto run_mode = [&](auto mode_tag) -> double {
        constexpr int M = decltype(mode_tag)::value;
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_wgmma_warpgroup_overlap_kernel<Aux, M><<<1, kThreads>>>(
                kLo, 0.5f, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_wgmma_warpgroup_overlap_kernel<Aux, M><<<1, kThreads>>>(
                kHi, 0.5f, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) : 0.0;
        });
        return st.median;
    };

    const double ca = run_mode(std::integral_constant<int, 0>{});
    const double cb = run_mode(std::integral_constant<int, 1>{});
    const double cmix = run_mode(std::integral_constant<int, 2>{});
    return compute_eta_json(ca, cb, cmix);
}

template <Tcgen05OverlapAux Aux>
JsonValue measure_tcgen05_overlap_pair(
    const BenchmarkConfig& cfg, DeviceBuffer<uint64_t>& d_clk, DeviceBuffer<uint32_t>& d_sink) {
    constexpr int kThreads = 256;
    constexpr int kLo = 4;
    constexpr int kHi = 20;

    auto run_mode = [&](auto mode_tag) -> double {
        constexpr int M = decltype(mode_tag)::value;
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            uint64_t c0 = 0, c1 = 0;
            probe_tcgen05_tmem_overlap_kernel<Aux, M><<<1, kThreads>>>(
                kLo, 0.5f, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            probe_tcgen05_tmem_overlap_kernel<Aux, M><<<1, kThreads>>>(
                kHi, 0.5f, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
            return (c1 > c0) ? static_cast<double>(c1 - c0) : 0.0;
        });
        return st.median;
    };

    const double ca = run_mode(std::integral_constant<int, 0>{});
    const double cb = run_mode(std::integral_constant<int, 1>{});
    const double cmix = run_mode(std::integral_constant<int, 2>{});
    return compute_eta_json(ca, cb, cmix);
}

inline JsonValue make_spec72_pair_summary(const JsonValue& same_w, const JsonValue& cross_w) {
    JsonValue j = JsonValue::object();
    j["same_warp_eta"] = same_w.find("concurrency_efficiency_eta")
                             ? same_w.find("concurrency_efficiency_eta")->as_double()
                             : 0.0;
    j["cross_warp_eta"] = cross_w.find("concurrency_efficiency_eta")
                              ? cross_w.find("concurrency_efficiency_eta")->as_double()
                              : 0.0;
    return j;
}

}  // namespace

JsonValue run_pipeline_concurrency_benchmarks(const DeviceContext& ctx, const BenchmarkConfig& cfg) {
    if (cfg.verbose) {
        std::printf("\n=== [4/5] Pipeline Concurrency & FP/INT/LSU Separation ===\n");
    }
    DeviceBuffer<uint64_t> d_clk(4);
    DeviceBuffer<uint32_t> d_sink(4);
    // 64 KB L2-resident tile (4096 x 16B) for LSU `.cg` global load pipe co-issue probe
    constexpr size_t kL2Vec4 = 4096;
    constexpr size_t kL2Mask = kL2Vec4 - 1;
    DeviceBuffer<uint4> d_l2_tile(kL2Vec4);
    d_clk.zero();
    d_sink.zero();
    d_l2_tile.zero();

    JsonValue out = JsonValue::object();

    // 1. Same-Wave Interleaved Co-issue
    if (cfg.verbose) {
        std::printf("  [Concurrency] Probing Same-Wave instruction interleaving (co-issue) ...\n");
    }
    JsonValue same_warp = JsonValue::object();
    same_warp["fp32_fma__int32_add_1to1"] =
        measure_same_warp_pair<CoissuePair::kFp32Fma_Int32Add_1to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);
    same_warp["fp32_fma__int32_add_2to1"] =
        measure_same_warp_pair<CoissuePair::kFp32Fma_Int32Add_2to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);
    same_warp["fp32_fma__int32_add_1to2"] =
        measure_same_warp_pair<CoissuePair::kFp32Fma_Int32Add_1to2>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);
    same_warp["fp32_fma__int32_mad_1to1"] =
        measure_same_warp_pair<CoissuePair::kFp32Fma_Int32Mad_1to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);
    same_warp["fp32_fma__bitwise_lop3_1to1"] =
        measure_same_warp_pair<CoissuePair::kFp32Fma_Lop3_1to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);
    same_warp["fp32_fma__sfu_ex2_4to1"] =
        measure_same_warp_pair<CoissuePair::kFp32Fma_SfuEx2_4to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);
    same_warp["fp32_fma__shared_ld_v4_2to1"] =
        measure_same_warp_pair<CoissuePair::kFp32Fma_SharedLd_2to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);
    same_warp["fp32_fma__global_ld_cg_v4_2to1"] =
        measure_same_warp_pair<CoissuePair::kFp32Fma_GlobalLdCg_2to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);

    // 2. Cross-Wave Sub-partition Balanced Concurrency
    if (cfg.verbose) {
        std::printf("  [Concurrency] Probing Cross-Wave sub-partition balanced concurrency ...\n");
    }
    JsonValue cross_warp = JsonValue::object();
    cross_warp["fp32_fma__int32_add"] =
        measure_cross_warp_pair<CoissuePair::kFp32Fma_Int32Add_1to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);
    cross_warp["fp32_fma__int32_mad"] =
        measure_cross_warp_pair<CoissuePair::kFp32Fma_Int32Mad_1to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);
    cross_warp["fp32_fma__bitwise_lop3"] =
        measure_cross_warp_pair<CoissuePair::kFp32Fma_Lop3_1to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);
    cross_warp["fp32_fma__sfu_ex2"] =
        measure_cross_warp_pair<CoissuePair::kFp32Fma_SfuEx2_4to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);
    cross_warp["fp32_fma__shared_ld_v4"] =
        measure_cross_warp_pair<CoissuePair::kFp32Fma_SharedLd_2to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);
    cross_warp["fp32_fma__global_ld_cg_v4"] =
        measure_cross_warp_pair<CoissuePair::kFp32Fma_GlobalLdCg_2to1>(cfg, d_l2_tile, kL2Mask, d_clk, d_sink);

    // Spec 7.2 canonical pair summary entries
    out["fp32_fma__int32_add"] = make_spec72_pair_summary(
        *same_warp.find("fp32_fma__int32_add_1to1"), *cross_warp.find("fp32_fma__int32_add"));
    out["fp32_fma__sfu_ex2"] = make_spec72_pair_summary(
        *same_warp.find("fp32_fma__sfu_ex2_4to1"), *cross_warp.find("fp32_fma__sfu_ex2"));
    out["fp32_fma__shared_ld_v4"] = make_spec72_pair_summary(
        *same_warp.find("fp32_fma__shared_ld_v4_2to1"), *cross_warp.find("fp32_fma__shared_ld_v4"));
    out["fp32_fma__global_ld_cg_v4"] = make_spec72_pair_summary(
        *same_warp.find("fp32_fma__global_ld_cg_v4_2to1"), *cross_warp.find("fp32_fma__global_ld_cg_v4"));

    out["same_warp_interleaved"] = std::move(same_warp);
    out["cross_warp_specialized"] = std::move(cross_warp);

    // 3. Hopper Async WGMMA x CUDA Core Overlap (WarpGroup Specialization)
    if (ctx.is_hopper_sm90()) {
        if (cfg.verbose) {
            std::printf("  [Concurrency] Probing Hopper WGMMA x (SFU EX2 / FP32 / CVT) overlap ...\n");
        }
        JsonValue wgmma_ovlp = JsonValue::object();
        JsonValue w_sfu = measure_wgmma_overlap_pair<WgmmaOverlapAux::kSfuEx2>(cfg, d_clk, d_sink);
        JsonValue w_fma = measure_wgmma_overlap_pair<WgmmaOverlapAux::kFp32Fma>(cfg, d_clk, d_sink);
        JsonValue w_cvt = measure_wgmma_overlap_pair<WgmmaOverlapAux::kCvtFp8>(cfg, d_clk, d_sink);

        JsonValue spec_w_sfu = JsonValue::object();
        spec_w_sfu["cross_warpgroup_eta"] =
            w_sfu.find("concurrency_efficiency_eta") ? w_sfu.find("concurrency_efficiency_eta")->as_double() : 0.0;
        out["wgmma_bf16__mufu_ex2"] = std::move(spec_w_sfu);

        wgmma_ovlp["wgmma_bf16__sfu_ex2"] = std::move(w_sfu);
        wgmma_ovlp["wgmma_bf16__fp32_fma"] = std::move(w_fma);
        wgmma_ovlp["wgmma_bf16__cvt_e4m3x2"] = std::move(w_cvt);
        out["hopper_wgmma_warpgroup_overlap"] = std::move(wgmma_ovlp);
    }

    // 4. Blackwell Async tcgen05 UMMA x (SFU EX2 / BF16x2 / FP32 / CVT FP4 / TMEM LD) Overlap
    if (ctx.supports_tcgen05()) {
        if (cfg.verbose) {
            std::printf("  [Concurrency] Probing Blackwell tcgen05 x (SFU EX2 / BF16x2 / FP32 / CVT FP4 / TMEM LD) overlap ...\n");
        }
        JsonValue tc5_ovlp = JsonValue::object();
        JsonValue t_sfu = measure_tcgen05_overlap_pair<Tcgen05OverlapAux::kSfuEx2F32>(cfg, d_clk, d_sink);
        JsonValue t_bf16 = measure_tcgen05_overlap_pair<Tcgen05OverlapAux::kSfuEx2Bf16x2>(cfg, d_clk, d_sink);
        JsonValue t_fma = measure_tcgen05_overlap_pair<Tcgen05OverlapAux::kFp32Fma>(cfg, d_clk, d_sink);
        JsonValue t_fp4 = measure_tcgen05_overlap_pair<Tcgen05OverlapAux::kCvtFp4>(cfg, d_clk, d_sink);
        JsonValue t_tmem = measure_tcgen05_overlap_pair<Tcgen05OverlapAux::kTmemLd>(cfg, d_clk, d_sink);

        JsonValue spec_t_sfu = JsonValue::object();
        spec_t_sfu["cross_warpgroup_eta"] =
            t_sfu.find("concurrency_efficiency_eta") ? t_sfu.find("concurrency_efficiency_eta")->as_double() : 0.0;
        out["tcgen05_bf16__mufu_ex2"] = std::move(spec_t_sfu);

        tc5_ovlp["tcgen05_bf16__sfu_ex2_f32"] = std::move(t_sfu);
        tc5_ovlp["tcgen05_bf16__sfu_ex2_bf16x2"] = std::move(t_bf16);
        tc5_ovlp["tcgen05_bf16__fp32_fma"] = std::move(t_fma);
        tc5_ovlp["tcgen05_bf16__cvt_e2m1x2"] = std::move(t_fp4);
        tc5_ovlp["tcgen05_bf16__tmem_ld"] = std::move(t_tmem);
        out["blackwell_tcgen05_overlap"] = std::move(tc5_ovlp);
    }

    return out;
}

}  // namespace compute
}  // namespace gpucalib
