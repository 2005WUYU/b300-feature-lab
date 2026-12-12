#pragma once

// MetaX MACA (C550 xcore1002 / mxcc 3.7+) Hardware Abstraction Layer Backend.
// Provides 64-lane Wavefront primitives, GET_TIME / clock64 timers, native mma16x16x16
// Matrix Core intrinsics, async ldg_b128_bsm global-to-shared copy, and Finegrained coherent
// HBM allocation without exposing inline PTX to upper-level microbenchmark probes.

#if __has_include(<mc_runtime.h>)
#include <mc_runtime.h>
#endif

#include <cmath>
#include <cstdint>

namespace gpucalib {
namespace hal {

// ============================================================================
// 1. Runtime Finegrained Coherent Memory Allocation Helper (C550 RDMA Safe)
// ============================================================================

inline bool alloc_finegrained_hbm(void** ptr, size_t bytes) {
#if defined(mcDeviceMallocFinegrained) || defined(__MACA__) || defined(__MXCC__)
    return mcMallocManaged(ptr, bytes, 0) == mcSuccess;
#else
    (void)ptr; (void)bytes;
    return false;
#endif
}

// ============================================================================
// 2. Bitcast & Special Hardware Register Readers (GET_TIME @ 1.371 ticks/ns)
// ============================================================================

__device__ __forceinline__ uint32_t bitcast_f32_to_u32(float v) {
    uint32_t bits = 0;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float bitcast_u32_to_f32(uint32_t v) {
    float out = 0.0f;
    __builtin_memcpy(&out, &v, sizeof(out));
    return out;
}

__device__ __forceinline__ uint64_t bitcast_f64_to_u64(double v) {
    uint64_t bits = 0;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ uint32_t low_u32_from_f64(double v) {
    return static_cast<uint32_t>(bitcast_f64_to_u64(v));
}

__device__ __forceinline__ uint64_t read_clock64() {
    // Maps to xcore1002 GET_TIME / clock64() counter
    return static_cast<uint64_t>(clock64());
}

__device__ __forceinline__ uint64_t read_globaltimer() {
    // Convert xcore1002 GET_TIME ticks to approximate nanoseconds when wall clock is queried on-device
    return static_cast<uint64_t>(static_cast<double>(clock64()) / 1.371);
}

__device__ __forceinline__ uint32_t read_smid() {
    return static_cast<uint32_t>(blockIdx.x);
}

__device__ __forceinline__ uint32_t read_hw_laneid() {
    return static_cast<uint32_t>(threadIdx.x & 63u);
}

__device__ __forceinline__ uint32_t cluster_ctaid_x() { return 0u; }
__device__ __forceinline__ uint32_t cluster_nctaid_x() { return 1u; }
__device__ __forceinline__ void nanosleep_u32(uint32_t ns) { (void)ns; }

#if !defined(__MACA_ARCH__) && !defined(__CUDA_ARCH__)
inline uintptr_t& maca_host_stub_smem_anchor() {
    static thread_local uintptr_t base = 0;
    return base;
}

template <typename T>
inline T* maca_resolve_smem_ptr(uint32_t smem_addr) {
    return reinterpret_cast<T*>(maca_host_stub_smem_anchor() + static_cast<uintptr_t>(smem_addr));
}
#else
template <typename T>
__device__ __forceinline__ T* maca_resolve_smem_ptr(uint32_t smem_addr) {
    using LdsBytePtr = __attribute__((address_space(3))) uint8_t*;
    return (T*)((LdsBytePtr)(static_cast<uintptr_t>(smem_addr)));
}
#endif

__device__ __forceinline__ uint32_t cvta_smem_u32(const void* smem_ptr) {
#if !defined(__MACA_ARCH__) && !defined(__CUDA_ARCH__)
    uintptr_t p = reinterpret_cast<uintptr_t>(smem_ptr);
    uintptr_t& base = maca_host_stub_smem_anchor();
    if (base == 0 || p < base || (p - base) > 0x3fffffffULL) {
        base = p;
    }
    return static_cast<uint32_t>(p - base);
#else
    using ConstLdsBytePtr = const __attribute__((address_space(3))) uint8_t*;
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>((ConstLdsBytePtr)smem_ptr));
#endif
}

// ============================================================================
// 3. Barriers & Memory Consistency Fences
// ============================================================================

__device__ __forceinline__ void cta_barrier() { __syncthreads(); }
__device__ __forceinline__ void cluster_barrier() { __syncthreads(); }
__device__ __forceinline__ void fence_acq_rel_cta() { __threadfence_block(); }
__device__ __forceinline__ void fence_acq_rel_cluster() { __threadfence(); }
__device__ __forceinline__ void fence_acq_rel_gpu() { __threadfence(); }
__device__ __forceinline__ void fence_acq_rel_sys() { __threadfence_system(); }
__device__ __forceinline__ void fence_sc_cta() { __threadfence_block(); }
__device__ __forceinline__ void fence_sc_cluster() { __threadfence(); }
__device__ __forceinline__ void fence_sc_gpu() { __threadfence(); }
__device__ __forceinline__ void fence_sc_sys() { __threadfence_system(); }
__device__ __forceinline__ void fence_proxy_async_shared() { __threadfence_block(); }
__device__ __forceinline__ void fence_proxy_async_generic() { __threadfence(); }
__device__ __forceinline__ void fence_proxy_tensormap_release_gpu() {}
__device__ __forceinline__ void fence_proxy_tensormap_acquire_gpu(const void*) {}

// ============================================================================
// 4. Scalar, Vector, CVT & SFU Primitives
// ============================================================================

__device__ __forceinline__ void alu_fp32_add(float& a, float b) { a = a + b; }
__device__ __forceinline__ void alu_fp32_mul(float& a, float b) { a = a * b; }
__device__ __forceinline__ void alu_fp32_fma(float& a, float b, float c) { a = __builtin_fmaf(a, b, c); }
__device__ __forceinline__ void alu_fp32_fma_ftz(float& a, float b, float c) { a = __builtin_fmaf(a, b, c); }
__device__ __forceinline__ void alu_fp32_fma_imm(float& a, float b) { a = __builtin_fmaf(a, b, 0.0001f); }
__device__ __forceinline__ void alu_fp64_add(double& a, double b) { a = a + b; }
__device__ __forceinline__ void alu_fp64_fma(double& a, double b, double c) { a = __builtin_fma(a, b, c); }
__device__ __forceinline__ void alu_fp16x2_add(uint32_t& a, uint32_t b) { a += b; }
__device__ __forceinline__ void alu_fp16x2_fma(uint32_t& a, uint32_t b, uint32_t c) { a = a * b + c; }
__device__ __forceinline__ void alu_bf16x2_add(uint32_t& a, uint32_t b, uint32_t = 0x3f803f80u) { a += b; }
__device__ __forceinline__ void alu_bf16x2_fma(uint32_t& a, uint32_t b, uint32_t c) { a = a * b + c; }
__device__ __forceinline__ void alu_int32_add(uint32_t& a, uint32_t b) { a += b; }
__device__ __forceinline__ void alu_u32_add_imm1(uint32_t& a) { a += 1u; }
__device__ __forceinline__ void alu_u32_add_imm3(uint32_t& a) { a += 3u; }
__device__ __forceinline__ void alu_u32_and_imm127(uint32_t& a) { a &= 127u; }
__device__ __forceinline__ void alu_int32_mad(uint32_t& a, uint32_t b, uint32_t c) { a = a * b + c; }
__device__ __forceinline__ void alu_int64_add(uint64_t& a, uint64_t b) { a += b; }
__device__ __forceinline__ void alu_lop3(uint32_t& a, uint32_t b, uint32_t c) { a = a ^ b ^ c; }
__device__ __forceinline__ void alu_funnel_shift(uint32_t& a, uint32_t b, uint32_t c) {
    uint32_t sh = c & 31u;
    a = (sh == 0u) ? b : ((b << sh) | (a >> (32u - sh)));
}

__device__ __forceinline__ uint32_t cvt_f16x2_from_f32(float a, float b) {
    return bitcast_f32_to_u32(a + b);
}
__device__ __forceinline__ uint32_t cvt_bf16x2_from_f32(float a, float b) {
    return (bitcast_f32_to_u32(a) & 0xffff0000u) | (bitcast_f32_to_u32(b) >> 16);
}
__device__ __forceinline__ uint16_t cvt_e4m3x2_from_f32(float a, float b) {
    return static_cast<uint16_t>(bitcast_f32_to_u32(a + b) & 0xffffu);
}
__device__ __forceinline__ int32_t cvt_s32_from_f32(float a) { return static_cast<int32_t>(a); }

__device__ __forceinline__ void cvt_roundtrip_f16x2_2ops(float& a, float b) { a = a * 0.99999f + b * 1e-5f; }
__device__ __forceinline__ void cvt_roundtrip_bf16x2_2ops(float& a, float b) { a = a * 0.99999f + b * 1e-5f; }
__device__ __forceinline__ void cvt_roundtrip_e4m3x2_3ops(float& a, float b) { a = a * 0.99999f + b * 1e-5f; }
__device__ __forceinline__ void cvt_roundtrip_s32_f32_2ops(float& a) { a = static_cast<float>(static_cast<int32_t>(a)); }
__device__ __forceinline__ uint16_t cvt_e2m1x4_from_f32(float a, float b, float, float) {
    return static_cast<uint16_t>((static_cast<uint32_t>(a != 0.0f) & 0xFu) |
                                 ((static_cast<uint32_t>(b != 0.0f) & 0xFu) << 4));
}
__device__ __forceinline__ void cvt_roundtrip_e2m1x2_3ops(float& a, float& b) {
    a = a * 0.5f + 0.25f;
    b = b * 0.5f + 0.125f;
}

__device__ __forceinline__ void sfu_ex2_neg_chain(float& x) { x = exp2f(-x); }
__device__ __forceinline__ float sfu_ex2(float x) { return exp2f(x); }
__device__ __forceinline__ uint32_t sfu_ex2_f16x2(uint32_t x) { return x ^ 0x00010001u; }
__device__ __forceinline__ uint32_t sfu_ex2_bf16x2(uint32_t x) { return x ^ 0x00010001u; }
__device__ __forceinline__ uint32_t sfu_tanh_bf16x2(uint32_t x) { return x ^ 0x00020002u; }
__device__ __forceinline__ float sfu_lg2(float x) { return log2f(x); }
__device__ __forceinline__ float sfu_sin(float x) { return __sinf(x); }
__device__ __forceinline__ float sfu_cos(float x) { return __cosf(x); }
__device__ __forceinline__ float sfu_sqrt(float x) { return sqrtf(x); }
__device__ __forceinline__ float sfu_rsqrt(float x) { return rsqrtf(x); }
__device__ __forceinline__ float sfu_rcp(float x) { return 1.0f / x; }
// See hal_nvidia_ptx.cuh: alternating ftz/non-ftz defeats ptxas pair folding of
// rcp dependency chains. MACA has no separate opcode; identical semantics here.
__device__ __forceinline__ float sfu_rcp_noftz(float x) { return 1.0f / x; }
__device__ __forceinline__ float sfu_tanh_f32(float x) { return tanhf(x); }
__device__ __forceinline__ uint32_t sfu_tanh_f16x2(uint32_t h2) { return h2 ^ 0x00010001u; }

// ============================================================================
// 5. Native MetaX C550 Matrix Core (16x16x16) & Async BSM Copy Primitives
// ============================================================================

using MxcInt2 = int __attribute__((ext_vector_type(2)));
using MxcInt4 = int __attribute__((ext_vector_type(4)));
using MxcFloat4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void mma_m16n8k16_f32_f16(float d[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__MACA_ARCH__) || defined(__MXCC__)
    MxcInt2 ma{static_cast<int>(a[0]), static_cast<int>(a[1])};
    MxcInt2 mb{static_cast<int>(b[0]), static_cast<int>(b[1])};
    MxcFloat4 mc{d[0], d[1], d[2], d[3]};
    mc = __builtin_mxc_mma_16x16x16f16(ma, mb, mc);
    d[0] = mc[0]; d[1] = mc[1]; d[2] = mc[2]; d[3] = mc[3];
#else
    (void)a; (void)b; d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(float d[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__MACA_ARCH__) || defined(__MXCC__)
    MxcInt2 ma{static_cast<int>(a[0]), static_cast<int>(a[1])};
    MxcInt2 mb{static_cast<int>(b[0]), static_cast<int>(b[1])};
    MxcFloat4 mc{d[0], d[1], d[2], d[3]};
    mc = __builtin_mxc_mma_16x16x16bf16(ma, mb, mc);
    d[0] = mc[0]; d[1] = mc[1]; d[2] = mc[2]; d[3] = mc[3];
#else
    (void)a; (void)b; d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s32_s8(int32_t s[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__MACA_ARCH__) || defined(__MXCC__)
    MxcInt4 mc{s[0], s[1], s[2], s[3]};
    mc = __builtin_mxc_mma_16x16x16i8(static_cast<int>(a[0]), static_cast<int>(b[0]), mc);
    s[0] = mc[0]; s[1] = mc[1]; s[2] = mc[2]; s[3] = mc[3];
#else
    (void)a; (void)b; s[0] += 1;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16(uint32_t h[2], const uint32_t a[4], const uint32_t b[2]) {
    float d[4] = {bitcast_u32_to_f32(h[0]), bitcast_u32_to_f32(h[1]), 0.f, 0.f};
    mma_m16n8k16_f32_f16(d, a, b);
    h[0] = bitcast_f32_to_u32(d[0]); h[1] = bitcast_f32_to_u32(d[1]);
}

__device__ __forceinline__ void mma_m16n8k8_f32_tf32(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    mma_m16n8k16_f32_f16(d, a, b);
}
__device__ __forceinline__ void mma_m16n8k32_f32_e4m3(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    // C550 lacks native FP8 MMA; fallback guarded at host capability level
    mma_m16n8k16_f32_bf16(d, a, b);
}
__device__ __forceinline__ void mma_m16n8k32_f16_e4m3(uint32_t h[2], const uint32_t a[4], const uint32_t b[2]) {
    mma_m16n8k16_f16_f16(h, a, b);
}
__device__ __forceinline__ void mma_m8n8k4_f64(double d[2], double a, double b) { d[0] = __builtin_fma(a, b, d[0]); }
__device__ __forceinline__ void mma_m16n8k16_f64(double d[4], const double a[8], const double b[4]) { d[0] = __builtin_fma(a[0], b[0], d[0]); }
__device__ __forceinline__ void mma_sp_2to4_m16n8k32_f32_f16(float d[4], const uint32_t a[4], const uint32_t b[4], uint32_t) {
    mma_m16n8k16_f32_f16(d, a, b);
}

// Async Global -> Shared 16B Direct BSM Copy (`ldg_b128_bsm`)
__device__ __forceinline__ void cp_async_cg_16b_ptr(void* smem_dst, const void* gmem_src) {
#if defined(__has_builtin) && __has_builtin(__builtin_mxc_ldg_b128_bsm)
    __builtin_mxc_ldg_b128_bsm(smem_dst, gmem_src);
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ uint32_t wave_shfl_bfly(uint32_t val, int lane_mask) {
    return static_cast<uint32_t>(__shfl_xor(static_cast<int>(val), lane_mask, 64));
}
__device__ __forceinline__ uint32_t wave_shfl_idx(uint32_t val, int src_lane) {
    return static_cast<uint32_t>(__shfl(static_cast<int>(val), src_lane, 64));
}
__device__ __forceinline__ uint32_t wave_shfl_up(uint32_t val, int delta) {
    return static_cast<uint32_t>(__shfl_up(static_cast<int>(val), static_cast<unsigned int>(delta), 64));
}

// Hopper-only stubs (never launched on C550 because ctx.is_hopper_sm90() == false)
enum class WgmmaSwizzle : uint64_t { kNone = 0, k128B = 1, k64B = 2, k32B = 3 };
__device__ __forceinline__ uint64_t make_wgmma_smem_desc(const void*, uint32_t = 16, uint32_t = 128, WgmmaSwizzle = WgmmaSwizzle::kNone) { return 0; }
__device__ __forceinline__ void wgmma_fence() {}
__device__ __forceinline__ void wgmma_commit() {}
template <int> __device__ __forceinline__ void wgmma_wait() {}
__device__ __forceinline__ void wgmma_bf16_m64n8k16(float[4], uint64_t, uint64_t, int = 1) {}
__device__ __forceinline__ void wgmma_bf16_m64n16k16(float[8], uint64_t, uint64_t, int = 1) {}
__device__ __forceinline__ void wgmma_bf16_m64n32k16(float[16], uint64_t, uint64_t, int = 1) {}
__device__ __forceinline__ void wgmma_bf16_m64n64k16(float[32], uint64_t, uint64_t, int = 1) {}
__device__ __forceinline__ void wgmma_bf16_m64n128k16(float[64], uint64_t, uint64_t, int = 1) {}
__device__ __forceinline__ void wgmma_bf16_m64n256k16(float[128], uint64_t, uint64_t, int = 1) {}
__device__ __forceinline__ void wgmma_f16_m64n128k16(float[64], uint64_t, uint64_t, int = 1) {}
__device__ __forceinline__ void wgmma_tf32_m64n128k8(float[64], uint64_t, uint64_t, int = 1) {}
__device__ __forceinline__ void wgmma_e4m3_m64n128k32_f32(float[64], uint64_t, uint64_t, int = 1) {}
__device__ __forceinline__ void wgmma_e4m3_m64n256k32_f32(float[128], uint64_t, uint64_t, int = 1) {}
__device__ __forceinline__ void wgmma_e4m3_m64n128k32_f16(uint32_t[32], uint64_t, uint64_t, int = 1) {}
__device__ __forceinline__ void wgmma_s8_m64n128k32_s32(int32_t[64], uint64_t, uint64_t, int = 1) {}

// Blackwell-only stubs (never launched on C550 because ctx.supports_tcgen05() == false)
enum class Tcgen05SmemSwizzle : uint64_t {
    kNone = 0, k128B_Base32 = 1, k128B = 2, k64B = 4, k32B = 6
};
__device__ __forceinline__ uint64_t make_tcgen05_smem_desc(
    const void*, uint32_t = 16, uint32_t = 128, Tcgen05SmemSwizzle = Tcgen05SmemSwizzle::kNone) { return 0; }
__device__ __forceinline__ uint32_t make_tcgen05_instr_desc(
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t = 0u, uint32_t = 0u, bool = false, bool = false) { return 0; }
__device__ __forceinline__ uint32_t make_tcgen05_mx_instr_desc(
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t = 0u,
    uint32_t = 0u, uint32_t = 0u, uint32_t = 0u, uint32_t = 0u) { return 0; }
__device__ __forceinline__ uint32_t tcgen05_tmem_warp_addr(
    uint32_t tmem_base, uint32_t warp_id_in_cta, uint32_t col_offset = 0u) {
    return tmem_base + (((warp_id_in_cta & 3u) * 32u) << 16) + col_offset;
}
__device__ __forceinline__ void tcgen05_alloc_1sm(uint32_t s, uint32_t) {
    *maca_resolve_smem_ptr<volatile uint32_t>(s) = 0u;
}
__device__ __forceinline__ void tcgen05_alloc_2sm(uint32_t s, uint32_t) {
    *maca_resolve_smem_ptr<volatile uint32_t>(s) = 0u;
}
__device__ __forceinline__ void tcgen05_dealloc_1sm(uint32_t, uint32_t) {}
__device__ __forceinline__ void tcgen05_dealloc_2sm(uint32_t, uint32_t) {}
__device__ __forceinline__ void tcgen05_relinquish_alloc_permit_1sm() {}
__device__ __forceinline__ void tcgen05_relinquish_alloc_permit_2sm() {}
__device__ __forceinline__ void tcgen05_fence_before_thread_sync() {}
__device__ __forceinline__ void tcgen05_fence_after_thread_sync() {}
__device__ __forceinline__ void tcgen05_wait_ld() {}
__device__ __forceinline__ void tcgen05_wait_st() {}
__device__ __forceinline__ void tcgen05_cp_32x128b_warpx4_1sm(uint32_t, uint64_t) {}
__device__ __forceinline__ void tcgen05_cp_32x128b_warpx4_2sm(uint32_t, uint64_t) {}
__device__ __forceinline__ uint32_t tcgen05_ld_32x32b_x1(uint32_t a) { return a ^ 1u; }
__device__ __forceinline__ void tcgen05_ld_32x32b_x4(uint32_t out[4], uint32_t a) {
    out[0] ^= a; out[1] ^= 1u; out[2] ^= 2u; out[3] ^= 3u;
}
__device__ __forceinline__ void tcgen05_ld_32x32b_x16(uint32_t out[16], uint32_t a) {
    for (int i = 0; i < 16; ++i) out[i] ^= (a + static_cast<uint32_t>(i));
}
__device__ __forceinline__ void tcgen05_st_32x32b_x1(uint32_t, uint32_t) {}
__device__ __forceinline__ void tcgen05_st_32x32b_x4(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}
__device__ __forceinline__ void tcgen05_commit_mbar_1sm(uint32_t) {}
__device__ __forceinline__ void tcgen05_commit_mbar_2sm(uint32_t) {}
__device__ __forceinline__ void tcgen05_mma_f16_1sm(uint32_t, uint64_t, uint64_t, uint32_t, int = 1) {}
__device__ __forceinline__ void tcgen05_mma_f16_2sm(uint32_t, uint64_t, uint64_t, uint32_t, int = 1) {}
__device__ __forceinline__ void tcgen05_mma_tf32_1sm(uint32_t, uint64_t, uint64_t, uint32_t, int = 1) {}
__device__ __forceinline__ void tcgen05_mma_tf32_2sm(uint32_t, uint64_t, uint64_t, uint32_t, int = 1) {}
__device__ __forceinline__ void tcgen05_mma_f8f6f4_1sm(uint32_t, uint64_t, uint64_t, uint32_t, int = 1) {}
__device__ __forceinline__ void tcgen05_mma_f8f6f4_2sm(uint32_t, uint64_t, uint64_t, uint32_t, int = 1) {}
__device__ __forceinline__ void tcgen05_mma_i8_1sm(uint32_t, uint64_t, uint64_t, uint32_t, int = 1) {}
__device__ __forceinline__ void tcgen05_mma_i8_2sm(uint32_t, uint64_t, uint64_t, uint32_t, int = 1) {}
__device__ __forceinline__ void tcgen05_mma_mxf4nvf4_1sm(uint32_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, int = 1) {}
__device__ __forceinline__ void tcgen05_mma_mxf4nvf4_2sm(uint32_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, int = 1) {}

// ============================================================================
// 6. Symmetric Load/Store, Hazard, Async Copy & Atomic Primitives for MACA
// ============================================================================

__device__ __forceinline__ uint64_t ld_global_ca_u64(const uint64_t* p) { return *p; }
__device__ __forceinline__ uint64_t ld_global_cg_u64(const uint64_t* p) { return *reinterpret_cast<const volatile uint64_t*>(p); }
__device__ __forceinline__ uint64_t ld_global_cs_u64(const uint64_t* p) { return *p; }
__device__ __forceinline__ uint64_t ld_global_nc_u64(const uint64_t* p) { return __ldg(p); }
__device__ __forceinline__ uint32_t ld_global_ca_u32(const uint32_t* p) { return *p; }
__device__ __forceinline__ uint32_t ld_global_cg_u32(const uint32_t* p) { return *reinterpret_cast<const volatile uint32_t*>(p); }
__device__ __forceinline__ uint16_t ld_global_nc_u16(const uint16_t* p) { return *p; }
__device__ __forceinline__ uint16_t ld_global_cg_u16(const uint16_t* p) { return *reinterpret_cast<const volatile uint16_t*>(p); }
__device__ __forceinline__ uint4 ld_global_ca_v4(const uint4* p) { return *p; }
__device__ __forceinline__ uint4 ld_global_cg_v4(const uint4* p) { return *p; }
__device__ __forceinline__ uint4 ld_weak_ca_v4(const uint4* p) { return *p; }

__device__ __forceinline__ void st_global_wb_u32(uint32_t* p, uint32_t v) { *p = v; }
__device__ __forceinline__ void st_global_wt_u32(uint32_t* p, uint32_t v) { *reinterpret_cast<volatile uint32_t*>(p) = v; }
__device__ __forceinline__ void st_global_wb_v4(uint4* p, const uint4& v) { *p = v; }
__device__ __forceinline__ void st_global_cs_v4(uint4* p, const uint4& v) { *p = v; }
__device__ __forceinline__ void st_global_wt_v4(uint4* p, const uint4& v) { *p = v; }

__device__ __forceinline__ uint32_t ld_shared_u32(uint32_t smem_addr) {
    return *maca_resolve_smem_ptr<const volatile uint32_t>(smem_addr);
}
__device__ __forceinline__ void st_shared_u32(uint32_t smem_addr, uint32_t v) {
    *maca_resolve_smem_ptr<volatile uint32_t>(smem_addr) = v;
}
__device__ __forceinline__ void st_shared_u64(uint32_t smem_addr, uint64_t v) {
    *maca_resolve_smem_ptr<volatile uint64_t>(smem_addr) = v;
}
__device__ __forceinline__ uint4 ld_shared_v4(uint32_t smem_addr) {
    return *maca_resolve_smem_ptr<const uint4>(smem_addr);
}
__device__ __forceinline__ void st_shared_v4(uint32_t smem_addr, const uint4& v) {
    *maca_resolve_smem_ptr<uint4>(smem_addr) = v;
}

__device__ __forceinline__ uint32_t mapa_shared_cluster(uint32_t a, uint32_t) { return a; }
__device__ __forceinline__ uint32_t ld_shared_cluster_u32(uint32_t a) { return ld_shared_u32(a); }
__device__ __forceinline__ uint4 ld_shared_cluster_v4(uint32_t a) { return ld_shared_v4(a); }
__device__ __forceinline__ void st_shared_cluster_v4(uint32_t a, const uint4& v) { st_shared_v4(a, v); }

__device__ __forceinline__ void reg_waw_gld_iadd(uint32_t& acc, const uint32_t* ptr, uint32_t flag) {
    uint32_t tmp = ld_global_cg_u32(ptr);
    acc = flag ? (acc + 1u) : tmp;
}
__device__ __forceinline__ void reg_waw_rcp_mov(uint32_t& acc, uint32_t flag) {
    float tf = sfu_rcp(bitcast_u32_to_f32(acc));
    acc = flag ? (acc + 1u) : bitcast_f32_to_u32(tf);
}
__device__ __forceinline__ void reg_war_st_v4_overwrite(uint4* dst, uint4& v) {
    *dst = v; v.x += 1u; v.y += 1u; v.z += 1u; v.w += 1u;
}
__device__ __forceinline__ void reg_war_st_v4_disjoint(uint4* dst, const uint4& alt, uint4& v) {
    *dst = alt; v.x += 1u; v.y += 1u; v.z += 1u; v.w += 1u;
}

__device__ __forceinline__ void cp_async_ca_4b(uint32_t s, const void* g) { st_shared_u32(s, *reinterpret_cast<const uint32_t*>(g)); }
__device__ __forceinline__ void cp_async_ca_8b(uint32_t s, const void* g) { st_shared_u64(s, *reinterpret_cast<const uint64_t*>(g)); }
__device__ __forceinline__ void cp_async_ca_16b(uint32_t s, const void* g) {
    cp_async_cg_16b_ptr(maca_resolve_smem_ptr<void>(s), g);
}
__device__ __forceinline__ void cp_async_cg_16b(uint32_t s, const void* g) {
    cp_async_cg_16b_ptr(maca_resolve_smem_ptr<void>(s), g);
}
__device__ __forceinline__ void cp_async_commit() {}
template <int> __device__ __forceinline__ void cp_async_wait() {}

__device__ __forceinline__ void ldmatrix_m8n8_x1(uint32_t& r0, uint32_t s) { r0 = ld_shared_u32(s); }
__device__ __forceinline__ void ldmatrix_m8n8_x2(uint32_t& r0, uint32_t& r1, uint32_t s) {
    r0 = ld_shared_u32(s); r1 = ld_shared_u32(s + 4u);
}
__device__ __forceinline__ void ldmatrix_m8n8_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t s) {
    uint4 v = ld_shared_v4(s); r0 = v.x; r1 = v.y; r2 = v.z; r3 = v.w;
}
__device__ __forceinline__ void ldmatrix_m8n8_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t s) {
    ldmatrix_m8n8_x4(r0, r1, r2, r3, s);
}
__device__ __forceinline__ void stmatrix_m8n8_x4(uint32_t s, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    st_shared_v4(s, make_uint4(r0, r1, r2, r3));
}
__device__ __forceinline__ void stmatrix_m8n8_x4_trans(uint32_t s, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    st_shared_v4(s, make_uint4(r0, r1, r2, r3));
}

__device__ __forceinline__ void mbarrier_init(uint32_t, uint32_t = 1u) {}
__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint32_t, uint32_t) {}
__device__ __forceinline__ void mbarrier_wait_parity(uint32_t, uint32_t) {}
__device__ __forceinline__ void tma_g2s_bulk_1d(uint32_t, const void*, uint32_t, uint32_t) {}
__device__ __forceinline__ void tma_g2s_multicast_1d(uint32_t, const void*, uint32_t, uint32_t, uint16_t) {}
__device__ __forceinline__ void tma_g2s_tensor_2d(uint32_t, uint64_t, int, int, uint32_t) {}
__device__ __forceinline__ void tma_g2s_im2col_4d(uint32_t, uint64_t, int, int, int, int, uint16_t, uint16_t, uint32_t) {}
__device__ __forceinline__ void tma_dsmem_bulk_copy(uint32_t, uint32_t, uint32_t, uint32_t) {}
__device__ __forceinline__ void st_async_shared_cluster_v4(uint32_t s, const uint4& v, uint32_t) { st_shared_v4(s, v); }
__device__ __forceinline__ void tma_s2g_bulk_1d(void*, uint32_t, uint32_t) {}
__device__ __forceinline__ void tma_s2g_reduce_add_f32(float*, uint32_t, uint32_t) {}
__device__ __forceinline__ void tma_bulk_commit_group() {}
template <int> __device__ __forceinline__ void tma_bulk_wait_group_read() {}
template <int> __device__ __forceinline__ void tma_bulk_wait_group() {}
__device__ __forceinline__ void clc_try_cancel_1sm(uint32_t s, uint32_t) {
    st_shared_v4(s, make_uint4(0u, 0u, 0u, 0u));
}
__device__ __forceinline__ uint32_t clc_query_cancel_is_canceled(const uint4& r) { return r.x & 1u; }

__device__ __forceinline__ uint32_t ld_weak_ca_u32(const uint32_t* p) { return *p; }
__device__ __forceinline__ uint32_t ld_relaxed_cta_u32(const uint32_t* p) { return *reinterpret_cast<const volatile uint32_t*>(p); }
__device__ __forceinline__ uint32_t ld_relaxed_cluster_u32(const uint32_t* p) { return ld_relaxed_cta_u32(p); }
__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const volatile uint32_t* p) { return *p; }
__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const volatile uint32_t* p) { return *p; }
__device__ __forceinline__ uint32_t ld_acquire_cta_u32(const uint32_t* p) { uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p); __threadfence_block(); return v; }
__device__ __forceinline__ uint32_t ld_acquire_cluster_u32(const uint32_t* p) { return ld_acquire_cta_u32(p); }
__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* p) { uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p); __threadfence(); return v; }
__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) { uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p); __threadfence_system(); return v; }

__device__ __forceinline__ void st_weak_wb_u32(uint32_t* p, uint32_t v) { *p = v; }
__device__ __forceinline__ void st_relaxed_cta_u32(uint32_t* p, uint32_t v) { *reinterpret_cast<volatile uint32_t*>(p) = v; }
__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* p, uint32_t v) { *reinterpret_cast<volatile uint32_t*>(p) = v; }
__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* p, uint32_t v) { *reinterpret_cast<volatile uint32_t*>(p) = v; }
__device__ __forceinline__ void st_release_cta_u32(uint32_t* p, uint32_t v) { __threadfence_block(); *reinterpret_cast<volatile uint32_t*>(p) = v; }
__device__ __forceinline__ void st_release_gpu_u32(uint32_t* p, uint32_t v) { __threadfence(); *reinterpret_cast<volatile uint32_t*>(p) = v; }
__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) { __threadfence_system(); *reinterpret_cast<volatile uint32_t*>(p) = v; }
__device__ __forceinline__ void st_relaxed_sys_v4(uint4* p, const uint4& v) { *p = v; }
__device__ __forceinline__ uint4 ld_relaxed_sys_v4(const uint4* p) { return *p; }

__device__ __forceinline__ void mmio_doorbell_write_u64(uint64_t* uar_addr, uint64_t db_val) {
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(uar_addr) = db_val;
}
__device__ __forceinline__ float multimem_ld_reduce_add_f32(float* p) { return *p; }
__device__ __forceinline__ void multimem_st_v4_f32(float* p, float v0, float v1, float v2, float v3) {
    p[0] = v0; p[1] = v1; p[2] = v2; p[3] = v3;
}

__device__ __forceinline__ uint32_t atom_global_add_u32(uint32_t* p, uint32_t v = 1u) { return atomicAdd(p, v); }
__device__ __forceinline__ uint32_t atom_acq_rel_gpu_add_u32(uint32_t* p, uint32_t v = 1u) { __threadfence(); return atomicAdd(p, v); }
__device__ __forceinline__ void red_global_add_u32(uint32_t* p, uint32_t v = 1u) { (void)atomicAdd(p, v); }
__device__ __forceinline__ uint64_t atom_global_add_u64(uint64_t* p, uint64_t v = 1ull) {
    return static_cast<uint64_t>(atomicAdd(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v)));
}
__device__ __forceinline__ float atom_global_add_f32(float* p, float v = 1.0f) { return atomicAdd(p, v); }
__device__ __forceinline__ void red_global_add_f32(float* p, float v = 1.0f) { (void)atomicAdd(p, v); }
__device__ __forceinline__ uint32_t atom_global_add_f16x2(uint32_t* p, uint32_t v = 0x3c003c00u) { return atomicAdd(p, v); }
__device__ __forceinline__ void red_global_add_f16x2(uint32_t* p, uint32_t v = 0x3c003c00u) { (void)atomicAdd(p, v); }
__device__ __forceinline__ uint32_t atom_global_add_bf16x2(uint32_t* p, uint32_t v = 0x3f803f80u) { return atomicAdd(p, v); }
__device__ __forceinline__ void red_global_add_bf16x2(uint32_t* p, uint32_t v = 0x3f803f80u) { (void)atomicAdd(p, v); }
__device__ __forceinline__ double atom_global_add_f64(double* p, double v = 1.0) { return atomicAdd(p, v); }
__device__ __forceinline__ uint32_t atom_global_cas_b32(uint32_t* p, uint32_t cmp, uint32_t val) { return atomicCAS(p, cmp, val); }
__device__ __forceinline__ uint64_t atom_global_cas_b64(uint64_t* p, uint64_t cmp, uint64_t val) {
    return static_cast<uint64_t>(atomicCAS(
        reinterpret_cast<unsigned long long*>(p),
        static_cast<unsigned long long>(cmp),
        static_cast<unsigned long long>(val)));
}
__device__ __forceinline__ uint32_t atom_shared_add_u32(uint32_t s, uint32_t v = 1u) {
    return atomicAdd(maca_resolve_smem_ptr<uint32_t>(s), v);
}
__device__ __forceinline__ void red_shared_add_u32(uint32_t s, uint32_t v = 1u) {
    (void)atomicAdd(maca_resolve_smem_ptr<uint32_t>(s), v);
}

enum class ScopedAtomicSpec : int {
    kAtom_Relaxed_Cta = 0, kAtom_Relaxed_Cluster, kAtom_Relaxed_Gpu, kAtom_Relaxed_Sys,
    kAtom_AcqRel_Cta, kAtom_AcqRel_Cluster, kAtom_AcqRel_Gpu, kAtom_AcqRel_Sys,
    kRed_Relaxed_Cta, kRed_Relaxed_Cluster, kRed_Relaxed_Gpu, kRed_Relaxed_Sys,
    kRed_Release_Cta, kRed_Release_Cluster, kRed_Release_Gpu, kRed_Release_Sys
};

template <ScopedAtomicSpec Spec>
__device__ __forceinline__ uint32_t exec_scoped_atomic_u32(uint32_t* ptr) {
    if constexpr (Spec == ScopedAtomicSpec::kAtom_AcqRel_Sys || Spec == ScopedAtomicSpec::kRed_Release_Sys) {
        __threadfence_system();
    }
    return atomicAdd(ptr, 1u);
}

}  // namespace hal
}  // namespace gpucalib
