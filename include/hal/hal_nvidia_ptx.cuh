#pragma once

// NVIDIA PTX Hardware Abstraction Layer Backend
// Supports Ampere (sm_80), Ada (sm_89), Hopper (sm_90a), and Blackwell / Blackwell Ultra (sm_100a / sm_103a).
// All inline PTX instructions across the entire calibration suite are centralized here so
// probe translation units remain 100% free of raw `asm volatile` and architecture bitmasks.

#include <cuda_runtime.h>
#include <cstdint>

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define HAL_NV_HAS_SM90_ONLY 1
#else
#define HAL_NV_HAS_SM90_ONLY 0
#endif

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
#define HAL_NV_HAS_SM100_ALL 1
#else
#define HAL_NV_HAS_SM100_ALL 0
#endif

#if defined(__CUDA_ARCH_FEAT_SM103_ALL)
#define HAL_NV_HAS_SM103_ALL 1
#else
#define HAL_NV_HAS_SM103_ALL 0
#endif

#if HAL_NV_HAS_SM90_ONLY || HAL_NV_HAS_SM100_ALL
#define HAL_NV_HAS_SM90_OR_SM100 1
#else
#define HAL_NV_HAS_SM90_OR_SM100 0
#endif

namespace gpucalib {
namespace hal {

// ============================================================================
// 1. Bitcast & Special Hardware Register Readers
// ============================================================================

__device__ __forceinline__ uint32_t bitcast_f32_to_u32(float v) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(v);
#else
    uint32_t bits = 0;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    return bits;
#endif
}

__device__ __forceinline__ float bitcast_u32_to_f32(uint32_t v) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(v);
#else
    float out = 0.0f;
    __builtin_memcpy(&out, &v, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ uint64_t bitcast_f64_to_u64(double v) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(__double_as_longlong(v));
#else
    uint64_t bits = 0;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    return bits;
#endif
}

__device__ __forceinline__ uint32_t low_u32_from_f64(double v) {
    return static_cast<uint32_t>(bitcast_f64_to_u64(v));
}

#if !defined(__CUDA_ARCH__)
inline uint64_t& host_stub_clock_counter() {
    static thread_local uint64_t clk = 10000ull;
    clk += 2048ull;
    return clk;
}

inline uintptr_t& host_stub_smem_anchor() {
    static thread_local uintptr_t base = 0;
    return base;
}

template <typename T>
inline T* host_stub_smem_ptr(uint32_t smem_addr) {
    return reinterpret_cast<T*>(host_stub_smem_anchor() + static_cast<uintptr_t>(smem_addr));
}
#endif

__device__ __forceinline__ uint64_t read_clock64() {
#if defined(__CUDA_ARCH__)
    uint64_t clk;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(clk) :: "memory");
    return clk;
#else
    return host_stub_clock_counter();
#endif
}

__device__ __forceinline__ uint64_t read_globaltimer() {
#if defined(__CUDA_ARCH__)
    uint64_t ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
#else
    return (host_stub_clock_counter() * 1000ull) / 1980ull;
#endif
}

__device__ __forceinline__ uint32_t read_smid() {
#if defined(__CUDA_ARCH__)
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    return smid;
#else
    return 0;
#endif
}

__device__ __forceinline__ uint32_t read_hw_laneid() {
#if defined(__CUDA_ARCH__)
    uint32_t lane;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
    return lane;
#else
    return 0;
#endif
}

__device__ __forceinline__ uint32_t cluster_ctaid_x() {
#if HAL_NV_HAS_SM90_OR_SM100
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctaid.x;" : "=r"(r));
    return r;
#else
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t cluster_nctaid_x() {
#if HAL_NV_HAS_SM90_OR_SM100
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_nctaid.x;" : "=r"(r));
    return r;
#else
    return 1u;
#endif
}

__device__ __forceinline__ uint32_t cvta_smem_u32(const void* smem_ptr) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#else
    uintptr_t p = reinterpret_cast<uintptr_t>(smem_ptr);
    uintptr_t& base = host_stub_smem_anchor();
    if (base == 0 || p < base || (p - base) > 0x3fffffffULL) {
        base = p;
    }
    return static_cast<uint32_t>(p - base);
#endif
}

// ============================================================================
// 2. Barriers & Memory Consistency Fences
// ============================================================================

__device__ __forceinline__ void cta_barrier() {
#if defined(__CUDA_ARCH__)
    asm volatile("bar.sync 0;" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void cluster_barrier() {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;\n" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void nanosleep_u32(uint32_t ns) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
#else
    (void)ns;
#endif
}

__device__ __forceinline__ void fence_acq_rel_cta() {
#if defined(__CUDA_ARCH__)
    asm volatile("fence.acq_rel.cta;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_acq_rel_cluster() {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("fence.acq_rel.cluster;" ::: "memory");
#elif defined(__CUDA_ARCH__)
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
#if defined(__CUDA_ARCH__)
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_acq_rel_sys() {
#if defined(__CUDA_ARCH__)
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_sc_cta() {
#if defined(__CUDA_ARCH__)
    asm volatile("fence.sc.cta;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_sc_cluster() {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("fence.sc.cluster;" ::: "memory");
#elif defined(__CUDA_ARCH__)
    asm volatile("fence.sc.gpu;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_sc_gpu() {
#if defined(__CUDA_ARCH__)
    asm volatile("fence.sc.gpu;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_sc_sys() {
#if defined(__CUDA_ARCH__)
    asm volatile("fence.sc.sys;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_proxy_async_shared() {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_proxy_async_generic() {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("fence.proxy.async;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_proxy_tensormap_release_gpu() {
#if HAL_NV_HAS_SM90_OR_SM100 && defined(CUDART_VERSION) && (CUDART_VERSION >= 12030)
    asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
#elif HAL_NV_HAS_SM90_OR_SM100
    asm volatile("fence.proxy.async;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_proxy_tensormap_acquire_gpu(const void* map_addr) {
#if HAL_NV_HAS_SM90_OR_SM100 && defined(CUDART_VERSION) && (CUDART_VERSION >= 12030)
    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;"
                 :: "l"(map_addr) : "memory");
#else
    (void)map_addr;
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("fence.proxy.async;" ::: "memory");
#endif
#endif
}

// ============================================================================
// 3. Scalar, SIMD2 Vector & CVT Conversion Primitives
// ============================================================================

__device__ __forceinline__ void alu_fp32_add(float& a, float b) {
#if defined(__CUDA_ARCH__)
    asm volatile("add.rn.f32 %0, %0, %1;" : "+f"(a) : "f"(b));
#else
    a += b;
#endif
}

__device__ __forceinline__ void alu_fp32_mul(float& a, float b) {
#if defined(__CUDA_ARCH__)
    asm volatile("mul.rn.f32 %0, %0, %1;" : "+f"(a) : "f"(b));
#else
    a *= b;
#endif
}

__device__ __forceinline__ void alu_fp32_fma(float& a, float b, float c) {
#if defined(__CUDA_ARCH__)
    asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(a) : "f"(b), "f"(c));
#else
    a = a * b + c;
#endif
}

__device__ __forceinline__ void alu_fp32_fma_ftz(float& a, float b, float c) {
#if defined(__CUDA_ARCH__)
    asm volatile("fma.rn.ftz.f32 %0, %0, %1, %2;" : "+f"(a) : "f"(b), "f"(c));
#else
    a = a * b + c;
#endif
}

__device__ __forceinline__ void alu_fp32_fma_imm(float& a, float b) {
#if defined(__CUDA_ARCH__)
    const float c = 0.0001f;
    asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(a) : "f"(b), "f"(c));
#else
    a = a * b + 0.0001f;
#endif
}

__device__ __forceinline__ void alu_fp64_add(double& a, double b) {
#if defined(__CUDA_ARCH__)
    asm volatile("add.rn.f64 %0, %0, %1;" : "+d"(a) : "d"(b));
#else
    a += b;
#endif
}

__device__ __forceinline__ void alu_fp64_fma(double& a, double b, double c) {
#if defined(__CUDA_ARCH__)
    asm volatile("fma.rn.f64 %0, %0, %1, %2;" : "+d"(a) : "d"(b), "d"(c));
#else
    a = a * b + c;
#endif
}

__device__ __forceinline__ void alu_fp16x2_add(uint32_t& a, uint32_t b) {
#if defined(__CUDA_ARCH__)
    asm volatile("add.rn.f16x2 %0, %0, %1;" : "+r"(a) : "r"(b));
#else
    a += b;
#endif
}

__device__ __forceinline__ void alu_fp16x2_fma(uint32_t& a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__)
    asm volatile("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(a) : "r"(b), "r"(c));
#else
    a = a * b + c;
#endif
}

__device__ __forceinline__ void alu_bf16x2_add(uint32_t& a, uint32_t b, uint32_t c_fallback = 0x3f803f80u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    (void)c_fallback;
    asm volatile("add.rn.bf16x2 %0, %0, %1;" : "+r"(a) : "r"(b));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // On sm_80, PTX lowers bf16x2 add via unit-multiplier fma.rn.bf16x2(a, 1.0, b)
    asm volatile("fma.rn.bf16x2 %0, %0, %2, %1;" : "+r"(a) : "r"(b), "r"(c_fallback));
#else
    (void)c_fallback;
    a += b;
#endif
}

__device__ __forceinline__ void alu_bf16x2_fma(uint32_t& a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("fma.rn.bf16x2 %0, %0, %1, %2;" : "+r"(a) : "r"(b), "r"(c));
#else
    a = a * b + c;
#endif
}

__device__ __forceinline__ void alu_int32_add(uint32_t& a, uint32_t b) {
#if defined(__CUDA_ARCH__)
    asm volatile("add.s32 %0, %0, %1;" : "+r"(a) : "r"(b));
#else
    a += b;
#endif
}

__device__ __forceinline__ void alu_u32_add_imm1(uint32_t& a) {
#if defined(__CUDA_ARCH__)
    asm volatile("add.u32 %0, %0, 1;" : "+r"(a));
#else
    a += 1u;
#endif
}

__device__ __forceinline__ void alu_u32_add_imm3(uint32_t& a) {
#if defined(__CUDA_ARCH__)
    asm volatile("add.u32 %0, %0, 3;" : "+r"(a));
#else
    a += 3u;
#endif
}

__device__ __forceinline__ void alu_u32_and_imm127(uint32_t& a) {
#if defined(__CUDA_ARCH__)
    asm volatile("and.b32 %0, %0, 127;" : "+r"(a));
#else
    a &= 127u;
#endif
}

__device__ __forceinline__ void alu_int32_mad(uint32_t& a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__)
    asm volatile("mad.lo.s32 %0, %0, %1, %2;" : "+r"(a) : "r"(b), "r"(c));
#else
    a = a * b + c;
#endif
}

__device__ __forceinline__ void alu_int64_add(uint64_t& a, uint64_t b) {
#if defined(__CUDA_ARCH__)
    asm volatile("add.s64 %0, %0, %1;" : "+l"(a) : "l"(b));
#else
    a += b;
#endif
}

__device__ __forceinline__ void alu_lop3(uint32_t& a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__)
    asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(a) : "r"(b), "r"(c));
#else
    a = a ^ b ^ c;
#endif
}

__device__ __forceinline__ void alu_funnel_shift(uint32_t& a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__)
    asm volatile("shf.l.wrap.b32 %0, %0, %1, %2;" : "+r"(a) : "r"(b), "r"(c));
#else
    uint32_t sh = c & 31u;
    a = (sh == 0u) ? b : ((b << sh) | (a >> (32u - sh)));
#endif
}

// CVT single-direction throughput primitives
__device__ __forceinline__ uint32_t cvt_f16x2_from_f32(float a, float b) {
#if defined(__CUDA_ARCH__)
    uint32_t out;
    asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    return bitcast_f32_to_u32(a + b);
#endif
}

__device__ __forceinline__ uint32_t cvt_bf16x2_from_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    return (bitcast_f32_to_u32(a) & 0xffff0000u) | (bitcast_f32_to_u32(b) >> 16);
#endif
}

__device__ __forceinline__ uint16_t cvt_e4m3x2_from_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    return static_cast<uint16_t>(bitcast_f32_to_u32(a + b) & 0xffffu);
#endif
}

__device__ __forceinline__ int32_t cvt_s32_from_f32(float a) {
#if defined(__CUDA_ARCH__)
    int32_t out;
    asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(out) : "f"(a));
    return out;
#else
    return static_cast<int32_t>(a);
#endif
}

// CVT dependent roundtrip chains with exact instruction counts:
// - cvt_roundtrip_f16x2_2ops: 2 dependent hardware cvt instructions
// - cvt_roundtrip_bf16x2_2ops: 2 dependent hardware cvt instructions
// - cvt_roundtrip_e4m3x2_3ops: 3 dependent hardware cvt instructions (f32->e4m3x2 -> f16x2 -> f32)
// - cvt_roundtrip_s32_f32_2ops: 2 dependent hardware cvt instructions
__device__ __forceinline__ void cvt_roundtrip_f16x2_2ops(float& a, float b) {
#if defined(__CUDA_ARCH__)
    uint32_t h2;
    asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h2) : "f"(a), "f"(b));
    asm volatile("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.f32.f16 %0, lo; }"
                 : "=f"(a) : "r"(h2));
#else
    a = a * 0.99999f + b * 1e-5f;
#endif
}

__device__ __forceinline__ void cvt_roundtrip_bf16x2_2ops(float& a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t bf2;
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bf2) : "f"(a), "f"(b));
    asm volatile("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.f32.bf16 %0, lo; }"
                 : "=f"(a) : "r"(bf2));
#else
    a = a * 0.99999f + b * 1e-5f;
#endif
}

__device__ __forceinline__ void cvt_roundtrip_e4m3x2_3ops(float& a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t fp8x2;
    uint32_t f16x2_tmp;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(fp8x2) : "f"(a), "f"(b));
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2_tmp) : "h"(fp8x2));
    asm volatile("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.f32.f16 %0, lo; }"
                 : "=f"(a) : "r"(f16x2_tmp));
#elif defined(__CUDA_ARCH__)
    // Fallback 3-cvt chain on pre-sm89 architectures so template instantiation stays non-empty
    uint32_t h2;
    asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h2) : "f"(a), "f"(b));
    asm volatile("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.f32.f16 %0, lo; }"
                 : "=f"(a) : "r"(h2));
    asm volatile("cvt.rn.f32.f32 %0, %0;" : "+f"(a));
#else
    a = a * 0.99999f + b * 1e-5f;
#endif
}

__device__ __forceinline__ void cvt_roundtrip_s32_f32_2ops(float& a) {
#if defined(__CUDA_ARCH__)
    int32_t si;
    asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(si) : "f"(a));
    asm volatile("cvt.rn.f32.s32 %0, %1;" : "=f"(a) : "r"(si));
#else
    a = static_cast<float>(static_cast<int32_t>(a));
#endif
}

__device__ __forceinline__ uint16_t cvt_e2m1x4_from_f32(float f0, float f1, float f2, float f3) {
#if HAL_NV_HAS_SM100_ALL
    uint16_t out;
    asm volatile(
        "{\n\t.reg .b8 b0, b1;\n\t.reg .u32 u0, u1, u_out;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %3, %4;\n\t"
        "cvt.u32.u8 u0, b0;\n\t"
        "cvt.u32.u8 u1, b1;\n\t"
        "shl.b32 u1, u1, 8;\n\t"
        "or.b32 u_out, u0, u1;\n\t"
        "cvt.u16.u32 %0, u_out;\n\t}"
        : "=h"(out) : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
    return out;
#else
    (void)f2; (void)f3;
    return static_cast<uint16_t>((static_cast<uint32_t>(f0 != 0.0f) & 0xFu) |
                                 ((static_cast<uint32_t>(f1 != 0.0f) & 0xFu) << 4));
#endif
}

__device__ __forceinline__ void cvt_roundtrip_e2m1x2_3ops(float& a, float& b) {
#if HAL_NV_HAS_SM100_ALL
    uint32_t f16x2_out;
    asm volatile(
        "{\n\t.reg .b8 b0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t}"
        : "=r"(f16x2_out) : "f"(a), "f"(b));
    asm volatile("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.f32.f16 %0, lo; }"
                 : "=f"(a) : "r"(f16x2_out));
#else
    a = a * 0.5f + 0.25f;
    b = b * 0.5f + 0.125f;
#endif
}

// ============================================================================
// 4. SFU Hardware .approx Primitives (SASS MUFU.*)
// ============================================================================

__device__ __forceinline__ void sfu_ex2_neg_chain(float& x) {
#if defined(__CUDA_ARCH__)
    asm volatile("{ .reg .f32 nx; neg.f32 nx, %0; ex2.approx.ftz.f32 %0, nx; }" : "+f"(x));
#else
    x = exp2f(-x);
#endif
}

__device__ __forceinline__ float sfu_ex2(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ uint32_t sfu_ex2_f16x2(uint32_t x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    uint32_t y;
    asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#else
    return x ^ 0x00010001u;
#endif
}

__device__ __forceinline__ uint32_t sfu_ex2_bf16x2(uint32_t x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t y;
    asm volatile("ex2.approx.ftz.bf16x2 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#else
    return x ^ 0x00010001u;
#endif
}

__device__ __forceinline__ uint32_t sfu_tanh_bf16x2(uint32_t x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t y;
    asm volatile("tanh.approx.bf16x2 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#else
    return x ^ 0x00020002u;
#endif
}

__device__ __forceinline__ float sfu_lg2(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return log2f(x);
#endif
}

__device__ __forceinline__ float sfu_sin(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm volatile("sin.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return sinf(x);
#endif
}

__device__ __forceinline__ float sfu_cos(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm volatile("cos.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return cosf(x);
#endif
}

__device__ __forceinline__ float sfu_sqrt(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm volatile("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return sqrtf(x);
#endif
}

__device__ __forceinline__ float sfu_rsqrt(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return 1.0f / sqrtf(x);
#endif
}

__device__ __forceinline__ float sfu_rcp(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return 1.0f / x;
#endif
}

// Non-ftz variant of rcp.approx. ptxas (CUDA 13, sm_100a/sm_103a) algebraically
// folds chains of identical rcp ops: rcp(rcp(x)) ≡ x, so an even-length dependent
// chain of MUFU.RCP collapses to nothing and the kernel silently measures ~0
// cycles. Alternating ftz / non-ftz opcodes defeats the pairwise fold while both
// still lower to the same MUFU.RCP SASS op.
__device__ __forceinline__ float sfu_rcp_noftz(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm volatile("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return 1.0f / x;
#endif
}

__device__ __forceinline__ float sfu_tanh_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

__device__ __forceinline__ uint32_t sfu_tanh_f16x2(uint32_t h2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm volatile("tanh.approx.f16x2 %0, %1;" : "=r"(out) : "r"(h2));
    return out;
#else
    return h2 ^ 0x00010001u;
#endif
}

// ============================================================================
// 5. Warp-Level Synchronous Tensor Core MMA & Hopper Async WGMMA Primitives
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_f32_f16(float d[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)a; (void)b;
    d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16(uint32_t h[2], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(h[0]), "+r"(h[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)a; (void)b;
    h[0] += 1u;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(float d[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)a; (void)b;
    d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void mma_m16n8k8_f32_tf32(float d[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)a; (void)b;
    d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_f32_e4m3(float d[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    mma_m16n8k16_f32_f16(d, a, b);
#endif
}

__device__ __forceinline__ void mma_m16n8k32_f16_e4m3(uint32_t h[2], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(h[0]), "+r"(h[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    mma_m16n8k16_f16_f16(h, a, b);
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s32_s8(int32_t s[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(s[0]), "+r"(s[1]), "+r"(s[2]), "+r"(s[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)a; (void)b;
    s[0] += 1;
#endif
}

__device__ __forceinline__ void mma_m8n8k4_f64(double d[2], double a, double b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+d"(d[0]), "+d"(d[1]) : "d"(a), "d"(b));
#else
    d[0] += a * b;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f64(double d[4], const double a[8], const double b[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3};"
        : "+d"(d[0]), "+d"(d[1]), "+d"(d[2]), "+d"(d[3])
        : "d"(a[0]), "d"(a[1]), "d"(a[2]), "d"(a[3]),
          "d"(a[4]), "d"(a[5]), "d"(a[6]), "d"(a[7]),
          "d"(b[0]), "d"(b[1]), "d"(b[2]), "d"(b[3]));
#else
    mma_m8n8k4_f64(d, a[0], b[0]);
#endif
}

__device__ __forceinline__ void mma_sp_2to4_m16n8k32_f32_f16(
    float d[4], const uint32_t a[4], const uint32_t b[4], uint32_t sp_meta) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(sp_meta));
#else
    (void)a; (void)b; (void)sp_meta;
    d[0] += 1.0f;
#endif
}

// Hopper sm_90a WGMMA Descriptors & Instructions
enum class WgmmaSwizzle : uint64_t {
    kNone = 0,
    k128B = 1,
    k64B  = 2,
    k32B  = 3
};

__device__ __forceinline__ uint64_t make_wgmma_smem_desc(
    const void* smem_ptr,
    uint32_t leading_byte_offset = 16,
    uint32_t stride_byte_offset = 128,
    WgmmaSwizzle swizzle = WgmmaSwizzle::kNone) {
    uint32_t smem_u32 = cvta_smem_u32(smem_ptr);
    uint64_t desc = 0;
    desc |= static_cast<uint64_t>((smem_u32 & 0x3FFFFu) >> 4);
    desc |= static_cast<uint64_t>((leading_byte_offset >> 4) & 0x3FFFu) << 16;
    desc |= static_cast<uint64_t>((stride_byte_offset >> 4) & 0x3FFFu) << 32;
    desc |= static_cast<uint64_t>(swizzle) << 62;
    return desc;
}

__device__ __forceinline__ void wgmma_fence() {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wgmma_commit() {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}

#if HAL_NV_HAS_SM90_ONLY

#define HAL_WGMMA_4_REGS "{%0,%1,%2,%3}"
#define HAL_WGMMA_4_F32(d) "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])

#define HAL_WGMMA_8_REGS "{%0,%1,%2,%3,%4,%5,%6,%7}"
#define HAL_WGMMA_8_F32(d) HAL_WGMMA_4_F32(d), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])

#define HAL_WGMMA_16_REGS "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define HAL_WGMMA_16_F32(d) \
    HAL_WGMMA_8_F32(d), \
    "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])

#define HAL_WGMMA_32_REGS \
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define HAL_WGMMA_32_F32(d) \
    HAL_WGMMA_16_F32(d), \
    "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), \
    "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])

#define HAL_WGMMA_32_U32(d) \
    "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), \
    "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), \
    "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), \
    "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])

#define HAL_WGMMA_64_REGS \
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31," \
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47," \
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"
#define HAL_WGMMA_64_F32(d) \
    HAL_WGMMA_32_F32(d), \
    "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), \
    "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), \
    "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), \
    "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])

#define HAL_WGMMA_64_S32(d) \
    "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), \
    "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), \
    "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), \
    "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]), \
    "+r"(d[32]), "+r"(d[33]), "+r"(d[34]), "+r"(d[35]), "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]), \
    "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]), "+r"(d[44]), "+r"(d[45]), "+r"(d[46]), "+r"(d[47]), \
    "+r"(d[48]), "+r"(d[49]), "+r"(d[50]), "+r"(d[51]), "+r"(d[52]), "+r"(d[53]), "+r"(d[54]), "+r"(d[55]), \
    "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]), "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63])

#define HAL_WGMMA_128_REGS \
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31," \
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47," \
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63," \
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79," \
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95," \
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111," \
    "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}"

#define HAL_WGMMA_128_F32(d) \
    HAL_WGMMA_64_F32(d), \
    "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), \
    "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), \
    "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), \
    "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), \
    "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), \
    "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), \
    "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), \
    "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])

#endif  // HAL_NV_HAS_SM90_ONLY

__device__ __forceinline__ void wgmma_bf16_m64n8k16(float d[4], uint64_t da, uint64_t db, int scale_d = 1) {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 " HAL_WGMMA_4_REGS ", %4, %5, p, 1, 1, 0, 0;\n\t}"
        : HAL_WGMMA_4_F32(d) : "l"(da), "l"(db), "r"(scale_d));
#else
    (void)da; (void)db; (void)scale_d; d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void wgmma_bf16_m64n16k16(float d[8], uint64_t da, uint64_t db, int scale_d = 1) {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %10, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 " HAL_WGMMA_8_REGS ", %8, %9, p, 1, 1, 0, 0;\n\t}"
        : HAL_WGMMA_8_F32(d) : "l"(da), "l"(db), "r"(scale_d));
#else
    (void)da; (void)db; (void)scale_d; d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void wgmma_bf16_m64n32k16(float d[16], uint64_t da, uint64_t db, int scale_d = 1) {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %18, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " HAL_WGMMA_16_REGS ", %16, %17, p, 1, 1, 0, 0;\n\t}"
        : HAL_WGMMA_16_F32(d) : "l"(da), "l"(db), "r"(scale_d));
#else
    (void)da; (void)db; (void)scale_d; d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void wgmma_bf16_m64n64k16(float d[32], uint64_t da, uint64_t db, int scale_d = 1) {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %34, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " HAL_WGMMA_32_REGS ", %32, %33, p, 1, 1, 0, 0;\n\t}"
        : HAL_WGMMA_32_F32(d) : "l"(da), "l"(db), "r"(scale_d));
#else
    (void)da; (void)db; (void)scale_d; d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void wgmma_bf16_m64n128k16(float d[64], uint64_t da, uint64_t db, int scale_d = 1) {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %66, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " HAL_WGMMA_64_REGS ", %64, %65, p, 1, 1, 0, 0;\n\t}"
        : HAL_WGMMA_64_F32(d) : "l"(da), "l"(db), "r"(scale_d));
#else
    (void)da; (void)db; (void)scale_d; d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void wgmma_bf16_m64n256k16(float d[128], uint64_t da, uint64_t db, int scale_d = 1) {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %130, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 " HAL_WGMMA_128_REGS ", %128, %129, p, 1, 1, 0, 0;\n\t}"
        : HAL_WGMMA_128_F32(d) : "l"(da), "l"(db), "r"(scale_d));
#else
    (void)da; (void)db; (void)scale_d; d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void wgmma_f16_m64n128k16(float d[64], uint64_t da, uint64_t db, int scale_d = 1) {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %66, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 " HAL_WGMMA_64_REGS ", %64, %65, p, 1, 1, 0, 0;\n\t}"
        : HAL_WGMMA_64_F32(d) : "l"(da), "l"(db), "r"(scale_d));
#else
    (void)da; (void)db; (void)scale_d; d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void wgmma_tf32_m64n128k8(float d[64], uint64_t da, uint64_t db, int scale_d = 1) {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %66, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k8.f32.tf32.tf32 " HAL_WGMMA_64_REGS ", %64, %65, p, 1, 1;\n\t}"
        : HAL_WGMMA_64_F32(d) : "l"(da), "l"(db), "r"(scale_d));
#else
    (void)da; (void)db; (void)scale_d; d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void wgmma_e4m3_m64n128k32_f32(float d[64], uint64_t da, uint64_t db, int scale_d = 1) {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %66, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " HAL_WGMMA_64_REGS ", %64, %65, p, 1, 1;\n\t}"
        : HAL_WGMMA_64_F32(d) : "l"(da), "l"(db), "r"(scale_d));
#else
    (void)da; (void)db; (void)scale_d; d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void wgmma_e4m3_m64n256k32_f32(float d[128], uint64_t da, uint64_t db, int scale_d = 1) {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %130, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 " HAL_WGMMA_128_REGS ", %128, %129, p, 1, 1;\n\t}"
        : HAL_WGMMA_128_F32(d) : "l"(da), "l"(db), "r"(scale_d));
#else
    (void)da; (void)db; (void)scale_d; d[0] += 1.0f;
#endif
}

__device__ __forceinline__ void wgmma_e4m3_m64n128k32_f16(uint32_t d[32], uint64_t da, uint64_t db, int scale_d = 1) {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %34, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 " HAL_WGMMA_32_REGS ", %32, %33, p, 1, 1;\n\t}"
        : HAL_WGMMA_32_U32(d) : "l"(da), "l"(db), "r"(scale_d));
#else
    (void)da; (void)db; (void)scale_d; d[0] += 1u;
#endif
}

__device__ __forceinline__ void wgmma_s8_m64n128k32_s32(int32_t d[64], uint64_t da, uint64_t db, int scale_d = 1) {
#if HAL_NV_HAS_SM90_ONLY
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %66, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 " HAL_WGMMA_64_REGS ", %64, %65, p;\n\t}"
        : HAL_WGMMA_64_S32(d) : "l"(da), "l"(db), "r"(scale_d));
#else
    (void)da; (void)db; (void)scale_d; d[0] += 1;
#endif
}

// ============================================================================
// 5b. Blackwell (sm_100a / sm_103a) 5th-Gen Tensor Core (tcgen05) & TMEM HAL
// ============================================================================

enum class Tcgen05SmemSwizzle : uint64_t {
    kNone        = 0,
    k128B_Base32 = 1,
    k128B        = 2,
    k64B         = 4,
    k32B         = 6
};

__device__ __forceinline__ uint64_t make_tcgen05_smem_desc(
    const void* smem_ptr,
    uint32_t leading_byte_offset = 16,
    uint32_t stride_byte_offset = 128,
    Tcgen05SmemSwizzle layout = Tcgen05SmemSwizzle::kNone) {
    uint32_t smem_u32 = cvta_smem_u32(smem_ptr);
    uint64_t desc = 0;
    desc |= static_cast<uint64_t>((smem_u32 & 0x3FFFFu) >> 4);
    desc |= static_cast<uint64_t>((leading_byte_offset >> 4) & 0x3FFFu) << 16;
    desc |= static_cast<uint64_t>((stride_byte_offset >> 4) & 0x3FFFu) << 32;
    desc |= (1ULL << 46);  // Version field = 1 required on Blackwell sm_100+
    desc |= (static_cast<uint64_t>(layout) & 0x7ULL) << 61;
    return desc;
}

__device__ __forceinline__ uint32_t make_tcgen05_instr_desc(
    uint32_t c_fmt, uint32_t a_fmt, uint32_t b_fmt,
    uint32_t m_dim, uint32_t n_dim,
    uint32_t a_major = 0u, uint32_t b_major = 0u,
    bool neg_a = false, bool neg_b = false) {
    uint32_t idesc = 0;
    idesc |= (c_fmt & 0x3u) << 4;
    idesc |= (a_fmt & 0x7u) << 7;
    idesc |= (b_fmt & 0x7u) << 10;
    if (neg_a) idesc |= (1u << 13);
    if (neg_b) idesc |= (1u << 14);
    idesc |= (a_major & 0x1u) << 15;
    idesc |= (b_major & 0x1u) << 16;
    idesc |= ((n_dim >> 3) & 0x3Fu) << 17;
    idesc |= ((m_dim >> 4) & 0x1Fu) << 24;
    return idesc;
}

__device__ __forceinline__ uint32_t make_tcgen05_mx_instr_desc(
    uint32_t a_fmt, uint32_t b_fmt,
    uint32_t m_dim, uint32_t n_dim,
    uint32_t scale_fmt = 0u,  // 0 = UE4M3 (NVFP4), 1 = UE8M0 (MXFP)
    uint32_t a_sf_id = 0u, uint32_t b_sf_id = 0u,
    uint32_t a_major = 0u, uint32_t b_major = 0u) {
    uint32_t idesc = 0;
    idesc |= (b_sf_id & 0x3u) << 4;
    idesc |= (a_fmt & 0x7u) << 7;
    idesc |= (b_fmt & 0x7u) << 10;
    idesc |= (a_major & 0x1u) << 15;
    idesc |= (b_major & 0x1u) << 16;
    idesc |= ((n_dim >> 3) & 0x3Fu) << 17;
    idesc |= (scale_fmt & 0x3u) << 23;
    idesc |= ((m_dim >> 7) & 0x3u) << 27;
    idesc |= (a_sf_id & 0x3u) << 29;
    return idesc;
}

__device__ __forceinline__ uint32_t tcgen05_tmem_warp_addr(
    uint32_t tmem_base, uint32_t warp_id_in_cta, uint32_t col_offset = 0u) {
    return tmem_base + (((warp_id_in_cta & 3u) * 32u) << 16) + col_offset;
}

__device__ __forceinline__ void tcgen05_alloc_1sm(uint32_t s_tmem_addr, uint32_t num_cols) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(s_tmem_addr), "r"(num_cols) : "memory");
#elif defined(__CUDA_ARCH__)
    // Unsupported device target. Never access host simulation memory or report a no-op.
    asm volatile("trap;" ::: "memory");
#else
    *host_stub_smem_ptr<uint32_t>(s_tmem_addr) = 0u;
    (void)num_cols;
#endif
}

__device__ __forceinline__ void tcgen05_alloc_2sm(uint32_t s_tmem_addr, uint32_t num_cols) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(s_tmem_addr), "r"(num_cols) : "memory");
#elif defined(__CUDA_ARCH__)
    // Unsupported device target. Never access host simulation memory or report a no-op.
    asm volatile("trap;" ::: "memory");
#else
    *host_stub_smem_ptr<uint32_t>(s_tmem_addr) = 0u;
    (void)num_cols;
#endif
}

__device__ __forceinline__ void tcgen05_dealloc_1sm(uint32_t tmem_base_col, uint32_t num_cols) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :: "r"(tmem_base_col), "r"(num_cols) : "memory");
#else
    (void)tmem_base_col; (void)num_cols;
#endif
}

__device__ __forceinline__ void tcgen05_dealloc_2sm(uint32_t tmem_base_col, uint32_t num_cols) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"
                 :: "r"(tmem_base_col), "r"(num_cols) : "memory");
#else
    (void)tmem_base_col; (void)num_cols;
#endif
}

__device__ __forceinline__ void tcgen05_relinquish_alloc_permit_1sm() {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_relinquish_alloc_permit_2sm() {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_fence_before_thread_sync() {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_fence_after_thread_sync() {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_wait_ld() {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_wait_st() {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_cp_32x128b_warpx4_1sm(uint32_t tmem_addr, uint64_t smem_desc) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                 :: "r"(tmem_addr), "l"(smem_desc) : "memory");
#else
    (void)tmem_addr; (void)smem_desc;
#endif
}

__device__ __forceinline__ void tcgen05_cp_32x128b_warpx4_2sm(uint32_t tmem_addr, uint64_t smem_desc) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;"
                 :: "r"(tmem_addr), "l"(smem_desc) : "memory");
#else
    (void)tmem_addr; (void)smem_desc;
#endif
}

__device__ __forceinline__ uint32_t tcgen05_ld_32x32b_x1(uint32_t tmem_addr) {
#if HAL_NV_HAS_SM100_ALL
    uint32_t r0;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                 : "=r"(r0) : "r"(tmem_addr) : "memory");
    return r0;
#else
    return tmem_addr ^ 0x1u;
#endif
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x4(uint32_t out[4], uint32_t tmem_addr) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
                 : "r"(tmem_addr) : "memory");
#else
    out[0] ^= tmem_addr; out[1] ^= 1u; out[2] ^= 2u; out[3] ^= 3u;
#endif
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x16(uint32_t out[16], uint32_t tmem_addr) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
          "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7]),
          "=r"(out[8]), "=r"(out[9]), "=r"(out[10]), "=r"(out[11]),
          "=r"(out[12]), "=r"(out[13]), "=r"(out[14]), "=r"(out[15])
        : "r"(tmem_addr) : "memory");
#else
    for (int i = 0; i < 16; ++i) out[i] ^= (tmem_addr + static_cast<uint32_t>(i));
#endif
}

__device__ __forceinline__ void tcgen05_st_32x32b_x1(uint32_t tmem_addr, uint32_t v0) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};"
                 :: "r"(tmem_addr), "r"(v0) : "memory");
#else
    (void)tmem_addr; (void)v0;
#endif
}

__device__ __forceinline__ void tcgen05_st_32x32b_x4(
    uint32_t tmem_addr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(tmem_addr), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
#else
    (void)tmem_addr; (void)v0; (void)v1; (void)v2; (void)v3;
#endif
}

__device__ __forceinline__ void tcgen05_commit_mbar_1sm(uint32_t s_mbar) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(s_mbar) : "memory");
#else
    (void)s_mbar;
#endif
}

__device__ __forceinline__ void tcgen05_commit_mbar_2sm(uint32_t s_mbar) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(s_mbar) : "memory");
#else
    (void)s_mbar;
#endif
}

__device__ __forceinline__ void tcgen05_mma_f16_1sm(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, int enable_d = 1) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_d) : "memory");
#else
    (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)enable_d;
#endif
}

__device__ __forceinline__ void tcgen05_mma_f16_2sm(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, int enable_d = 1) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_d) : "memory");
#else
    (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)enable_d;
#endif
}

__device__ __forceinline__ void tcgen05_mma_tf32_1sm(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, int enable_d = 1) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::tf32 [%0], %1, %2, %3, p;\n\t}"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_d) : "memory");
#else
    (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)enable_d;
#endif
}

__device__ __forceinline__ void tcgen05_mma_tf32_2sm(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, int enable_d = 1) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::tf32 [%0], %1, %2, %3, p;\n\t}"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_d) : "memory");
#else
    (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)enable_d;
#endif
}

__device__ __forceinline__ void tcgen05_mma_f8f6f4_1sm(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, int enable_d = 1) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_d) : "memory");
#else
    (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)enable_d;
#endif
}

__device__ __forceinline__ void tcgen05_mma_f8f6f4_2sm(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, int enable_d = 1) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_d) : "memory");
#else
    (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)enable_d;
#endif
}

__device__ __forceinline__ void tcgen05_mma_i8_1sm(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, int enable_d = 1) {
#if HAL_NV_HAS_SM100_ALL && !HAL_NV_HAS_SM103_ALL
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, p;\n\t}"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_d) : "memory");
#else
    (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)enable_d;
#endif
}

__device__ __forceinline__ void tcgen05_mma_i8_2sm(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, int enable_d = 1) {
#if HAL_NV_HAS_SM100_ALL && !HAL_NV_HAS_SM103_ALL
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::i8 [%0], %1, %2, %3, p;\n\t}"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_d) : "memory");
#else
    (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc; (void)enable_d;
#endif
}

__device__ __forceinline__ void tcgen05_mma_mxf4nvf4_1sm(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
    uint32_t tmem_sfa, uint32_t tmem_sfb, int enable_d = 1) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X "
        "[%0], %1, %2, %3, [%4], [%5], p;\n\t}"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc),
           "r"(tmem_sfa), "r"(tmem_sfb), "r"(enable_d) : "memory");
#else
    (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc;
    (void)tmem_sfa; (void)tmem_sfb; (void)enable_d;
#endif
}

__device__ __forceinline__ void tcgen05_mma_mxf4nvf4_2sm(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
    uint32_t tmem_sfa, uint32_t tmem_sfb, int enable_d = 1) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X "
        "[%0], %1, %2, %3, [%4], [%5], p;\n\t}"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc),
           "r"(tmem_sfa), "r"(tmem_sfb), "r"(enable_d) : "memory");
#else
    (void)tmem_d; (void)desc_a; (void)desc_b; (void)idesc;
    (void)tmem_sfa; (void)tmem_sfb; (void)enable_d;
#endif
}

// ============================================================================
// 6. Global, Shared & Cluster DSMEM Load/Store Primitives
// ============================================================================

__device__ __forceinline__ uint64_t ld_global_ca_u64(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__)
    uint64_t v;
    asm volatile("ld.global.ca.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t ld_global_cg_u64(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__)
    uint64_t v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t ld_global_cs_u64(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__)
    uint64_t v;
    asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t ld_global_nc_u64(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__)
    uint64_t v;
    asm volatile("ld.global.nc.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ld_global_ca_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ld_global_cg_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint16_t ld_global_nc_u16(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__)
    uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint16_t ld_global_cg_u16(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__)
    uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 ld_global_ca_v4(const uint4* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 ld_global_cg_v4(const uint4* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 ld_weak_ca_v4(const uint4* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm volatile("ld.weak.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void st_global_wb_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wb.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void st_global_wt_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void st_global_wb_v4(uint4* ptr, const uint4& val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void st_global_cs_v4(uint4* ptr, const uint4& val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void st_global_wt_v4(uint4* ptr, const uint4& val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ uint32_t ld_shared_u32(uint32_t smem_addr) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_addr) : "memory");
    return v;
#else
    return *host_stub_smem_ptr<const uint32_t>(smem_addr);
#endif
}

__device__ __forceinline__ void st_shared_u32(uint32_t smem_addr, uint32_t val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(smem_addr), "r"(val) : "memory");
#else
    *host_stub_smem_ptr<uint32_t>(smem_addr) = val;
#endif
}

__device__ __forceinline__ void st_shared_u64(uint32_t smem_addr, uint64_t val) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.shared.u64 [%0], %1;" :: "r"(smem_addr), "l"(val) : "memory");
#else
    *host_stub_smem_ptr<uint64_t>(smem_addr) = val;
#endif
}

__device__ __forceinline__ uint4 ld_shared_v4(uint32_t smem_addr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(smem_addr));
    return v;
#else
    return *host_stub_smem_ptr<const uint4>(smem_addr);
#endif
}

__device__ __forceinline__ void st_shared_v4(uint32_t smem_addr, const uint4& v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(smem_addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *host_stub_smem_ptr<uint4>(smem_addr) = v;
#endif
}

__device__ __forceinline__ uint32_t mapa_shared_cluster(uint32_t local_smem_u32, uint32_t target_cta_rank) {
#if HAL_NV_HAS_SM90_OR_SM100
    uint32_t out;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                 : "=r"(out) : "r"(local_smem_u32), "r"(target_cta_rank));
    return out;
#else
    (void)target_cta_rank;
    return local_smem_u32;
#endif
}

__device__ __forceinline__ uint32_t ld_shared_cluster_u32(uint32_t remote_smem_addr) {
#if HAL_NV_HAS_SM90_OR_SM100
    uint32_t v;
    asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v) : "r"(remote_smem_addr));
    return v;
#else
    return ld_shared_u32(remote_smem_addr);
#endif
}

__device__ __forceinline__ uint4 ld_shared_cluster_v4(uint32_t remote_smem_addr) {
#if HAL_NV_HAS_SM90_OR_SM100
    uint4 v;
    asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(remote_smem_addr));
    return v;
#else
    return ld_shared_v4(remote_smem_addr);
#endif
}

__device__ __forceinline__ void st_shared_cluster_v4(uint32_t remote_smem_addr, const uint4& v) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("st.shared::cluster.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(remote_smem_addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    st_shared_v4(remote_smem_addr, v);
#endif
}

// ============================================================================
// 7. Register Scoreboard Hazard Micro-Blocks (WAW & WAR)
// ============================================================================

__device__ __forceinline__ void reg_waw_gld_iadd(
    uint32_t& acc, const uint32_t* ptr, uint32_t runtime_true_flag) {
#if defined(__CUDA_ARCH__)
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .u32 r_waw;\n\t"
        "setp.ne.u32 p, %2, 0;\n\t"
        "ld.global.cg.u32 r_waw, [%1];\n\t"
        "@p add.u32 r_waw, %0, 1;\n\t"
        "mov.u32 %0, r_waw;\n\t"
        "}"
        : "+r"(acc) : "l"(ptr), "r"(runtime_true_flag));
#else
    (void)ptr;
    if (runtime_true_flag) acc += 1u;
#endif
}

__device__ __forceinline__ void reg_waw_rcp_mov(uint32_t& acc, uint32_t runtime_true_flag) {
#if defined(__CUDA_ARCH__)
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .f32 f_waw;\n\t"
        "setp.ne.u32 p, %1, 0;\n\t"
        "mov.b32 f_waw, %0;\n\t"
        "rcp.approx.ftz.f32 f_waw, f_waw;\n\t"
        "@p mov.b32 f_waw, %0;\n\t"
        "mov.b32 %0, f_waw;\n\t"
        "add.u32 %0, %0, 1;\n\t"
        "}"
        : "+r"(acc) : "r"(runtime_true_flag));
#else
    if (runtime_true_flag) acc += 1u;
#endif
}

__device__ __forceinline__ void reg_war_st_v4_overwrite(uint4* dst, uint4& v) {
#if defined(__CUDA_ARCH__)
    asm volatile(
        "st.global.wt.v4.u32 [%4], {%0,%1,%2,%3};\n\t"
        "add.u32 %0, %0, 1;\n\t"
        "add.u32 %1, %1, 1;\n\t"
        "add.u32 %2, %2, 1;\n\t"
        "add.u32 %3, %3, 1;\n\t"
        : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w)
        : "l"(dst) : "memory");
#else
    *dst = v;
    v.x += 1u; v.y += 1u; v.z += 1u; v.w += 1u;
#endif
}

__device__ __forceinline__ void reg_war_st_v4_disjoint(uint4* dst, const uint4& alt, uint4& v) {
#if defined(__CUDA_ARCH__)
    asm volatile(
        "st.global.wt.v4.u32 [%4], {%5,%6,%7,%8};\n\t"
        "add.u32 %0, %0, 1;\n\t"
        "add.u32 %1, %1, 1;\n\t"
        "add.u32 %2, %2, 1;\n\t"
        "add.u32 %3, %3, 1;\n\t"
        : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w)
        : "l"(dst), "r"(alt.x), "r"(alt.y), "r"(alt.z), "r"(alt.w) : "memory");
#else
    *dst = alt;
    v.x += 1u; v.y += 1u; v.z += 1u; v.w += 1u;
#endif
}

// ============================================================================
// 8. Intra-SM Async Copy, Matrix Movement & Warp Shuffle Primitives
// ============================================================================

__device__ __forceinline__ void cp_async_ca_4b(uint32_t smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(smem_dst), "l"(gmem_src) : "memory");
#else
    st_shared_u32(smem_dst, *reinterpret_cast<const uint32_t*>(gmem_src));
#endif
}

__device__ __forceinline__ void cp_async_ca_8b(uint32_t smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(smem_dst), "l"(gmem_src) : "memory");
#else
    st_shared_u64(smem_dst, *reinterpret_cast<const uint64_t*>(gmem_src));
#endif
}

__device__ __forceinline__ void cp_async_ca_16b(uint32_t smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem_dst), "l"(gmem_src) : "memory");
#else
    st_shared_v4(smem_dst, *reinterpret_cast<const uint4*>(gmem_src));
#endif
}

__device__ __forceinline__ void cp_async_cg_16b(uint32_t smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_dst), "l"(gmem_src) : "memory");
#else
    st_shared_v4(smem_dst, *reinterpret_cast<const uint4*>(gmem_src));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int KeepStages>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(KeepStages) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x1(uint32_t& r0, uint32_t s_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(r0) : "r"(s_addr));
#else
    r0 = ld_shared_u32(s_addr);
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x2(uint32_t& r0, uint32_t& r1, uint32_t s_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(s_addr));
#else
    r0 = ld_shared_u32(s_addr);
    r1 = r0 ^ 1u;
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t s_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s_addr));
#else
    uint4 v = ld_shared_v4(s_addr);
    r0 = v.x; r1 = v.y; r2 = v.z; r3 = v.w;
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t s_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s_addr));
#else
    ldmatrix_m8n8_x4(r0, r1, r2, r3, s_addr);
#endif
}

__device__ __forceinline__ void stmatrix_m8n8_x4(
    uint32_t s_addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(s_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
#else
    st_shared_v4(s_addr, make_uint4(r0, r1, r2, r3));
#endif
}

__device__ __forceinline__ void stmatrix_m8n8_x4_trans(
    uint32_t s_addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(s_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
#else
    st_shared_v4(s_addr, make_uint4(r0, r1, r2, r3));
#endif
}

__device__ __forceinline__ uint32_t wave_shfl_bfly(uint32_t val, int lane_mask) {
#if defined(__CUDA_ARCH__)
    uint32_t out;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=r"(out) : "r"(val), "r"(lane_mask));
    return out;
#else
    (void)lane_mask;
    return val;
#endif
}

__device__ __forceinline__ uint32_t wave_shfl_idx(uint32_t val, int src_lane) {
#if defined(__CUDA_ARCH__)
    uint32_t out;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=r"(out) : "r"(val), "r"(src_lane));
    return out;
#else
    (void)src_lane;
    return val;
#endif
}

__device__ __forceinline__ uint32_t wave_shfl_up(uint32_t val, int delta) {
#if defined(__CUDA_ARCH__)
    uint32_t out;
    asm volatile("shfl.sync.up.b32 %0, %1, %2, 0x0, 0xffffffff;"
                 : "=r"(out) : "r"(val), "r"(delta));
    return out;
#else
    (void)delta;
    return val;
#endif
}

// ============================================================================
// 9. Hopper / Blackwell TMA, MBarrier, Async Store & CLC Primitives
// ============================================================================

__device__ __forceinline__ void mbarrier_init(uint32_t s_mbar, uint32_t arrive_count = 1u) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(s_mbar), "r"(arrive_count) : "memory");
#else
    (void)s_mbar; (void)arrive_count;
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint32_t s_mbar, uint32_t tx_bytes) {
#if HAL_NV_HAS_SM90_OR_SM100
    uint64_t state_unused;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;"
                 : "=l"(state_unused) : "r"(s_mbar), "r"(tx_bytes) : "memory");
#else
    (void)s_mbar; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity(uint32_t s_mbar, uint32_t phase_parity) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "HAL_MBAR_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
        "@!P1 bra HAL_MBAR_WAIT_%=;\n\t"
        "}"
        :: "r"(s_mbar), "r"(phase_parity) : "memory");
#else
    (void)s_mbar; (void)phase_parity;
#endif
}

__device__ __forceinline__ void tma_g2s_bulk_1d(
    uint32_t s_dst, const void* g_src, uint32_t tile_bytes, uint32_t s_mbar) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(s_dst), "l"(g_src), "r"(tile_bytes), "r"(s_mbar) : "memory");
#else
    (void)s_dst; (void)g_src; (void)tile_bytes; (void)s_mbar;
#endif
}

__device__ __forceinline__ void tma_g2s_multicast_1d(
    uint32_t s_dst, const void* g_src, uint32_t slice_bytes, uint32_t s_mbar, uint16_t cta_mask) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
        "[%0], [%1], %2, [%3], %4;"
        :: "r"(s_dst), "l"(g_src), "r"(slice_bytes), "r"(s_mbar), "h"(cta_mask) : "memory");
#else
    (void)s_dst; (void)g_src; (void)slice_bytes; (void)s_mbar; (void)cta_mask;
#endif
}

__device__ __forceinline__ void tma_g2s_tensor_2d(
    uint32_t s_dst, uint64_t map_addr, int tx, int ty, uint32_t s_mbar) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(s_dst), "l"(map_addr), "r"(tx), "r"(ty), "r"(s_mbar) : "memory");
#else
    (void)s_dst; (void)map_addr; (void)tx; (void)ty; (void)s_mbar;
#endif
}

__device__ __forceinline__ void tma_g2s_im2col_4d(
    uint32_t s_dst, uint64_t map_addr, int c, int w, int h, int n,
    uint16_t off_w, uint16_t off_h, uint32_t s_mbar) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global.im2col.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4, %5}], [%6], {%7, %8};"
        :: "r"(s_dst), "l"(map_addr), "r"(c), "r"(w), "r"(h), "r"(n),
           "r"(s_mbar), "h"(off_w), "h"(off_h) : "memory");
#else
    (void)s_dst; (void)map_addr; (void)c; (void)w; (void)h; (void)n;
    (void)off_w; (void)off_h; (void)s_mbar;
#endif
}

__device__ __forceinline__ void tma_dsmem_bulk_copy(
    uint32_t remote_dst_smem, uint32_t local_src_smem, uint32_t bytes, uint32_t remote_mbar) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile(
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];"
        :: "r"(remote_dst_smem), "r"(local_src_smem), "r"(bytes), "r"(remote_mbar) : "memory");
#else
    (void)remote_dst_smem; (void)local_src_smem; (void)bytes; (void)remote_mbar;
#endif
}

__device__ __forceinline__ void st_async_shared_cluster_v4(
    uint32_t remote_smem_addr, const uint4& v, uint32_t remote_mbar) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile(
        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 "
        "[%0], {%1,%2,%3,%4}, [%5];"
        :: "r"(remote_smem_addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(remote_mbar)
        : "memory");
#else
    st_shared_v4(remote_smem_addr, v);
    (void)remote_mbar;
#endif
}

__device__ __forceinline__ void tma_s2g_bulk_1d(void* g_dst, uint32_t s_src, uint32_t tile_bytes) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                 :: "l"(g_dst), "r"(s_src), "r"(tile_bytes) : "memory");
#else
    (void)g_dst; (void)s_src; (void)tile_bytes;
#endif
}

__device__ __forceinline__ void tma_s2g_reduce_add_f32(float* g_dst, uint32_t s_src, uint32_t tile_bytes) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                 :: "l"(g_dst), "r"(s_src), "r"(tile_bytes) : "memory");
#else
    (void)g_dst; (void)s_src; (void)tile_bytes;
#endif
}

__device__ __forceinline__ void tma_bulk_commit_group() {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
#endif
}

template <int KeepGroups>
__device__ __forceinline__ void tma_bulk_wait_group_read() {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(KeepGroups) : "memory");
#endif
}

template <int KeepGroups>
__device__ __forceinline__ void tma_bulk_wait_group() {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("cp.async.bulk.wait_group %0;" :: "n"(KeepGroups) : "memory");
#endif
}

__device__ __forceinline__ void clc_try_cancel_1sm(uint32_t s_resp_b128, uint32_t s_mbar) {
#if HAL_NV_HAS_SM100_ALL
    asm volatile(
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 "
        "[%0], [%1];"
        :: "r"(s_resp_b128), "r"(s_mbar) : "memory");
#elif defined(__CUDA_ARCH__)
    // Unsupported device target. Never access host simulation memory or report a no-op.
    asm volatile("trap;" ::: "memory");
#else
    uint4* p = host_stub_smem_ptr<uint4>(s_resp_b128);
    *p = make_uint4(0u, 0u, 0u, 0u);
    (void)s_mbar;
#endif
}

__device__ __forceinline__ uint32_t clc_query_cancel_is_canceled(const uint4& resp) {
#if HAL_NV_HAS_SM100_ALL
    uint32_t pred_u32;
    asm volatile(
        "{\n\t.reg .b128 r128;\n\t.reg .pred p;\n\t"
        "mov.b128 r128, {%1, %2, %3, %4};\n\t"
        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r128;\n\t"
        "selp.u32 %0, 1, 0, p;\n\t}"
        : "=r"(pred_u32) : "r"(resp.x), "r"(resp.y), "r"(resp.z), "r"(resp.w));
    return pred_u32;
#else
    return resp.x & 1u;
#endif
}

// ============================================================================
// 10. Scoped Load/Store, NVLS Multimem & IBGDA MMIO Primitives
// ============================================================================

__device__ __forceinline__ uint32_t ld_weak_ca_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.weak.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t ld_relaxed_cta_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.relaxed.cta.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t ld_relaxed_cluster_u32(const uint32_t* p) {
#if HAL_NV_HAS_SM90_OR_SM100
    uint32_t v;
    asm volatile("ld.relaxed.cluster.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return ld_relaxed_cta_u32(p);
#endif
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const volatile uint32_t* p) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const volatile uint32_t* p) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_cta_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.acquire.cta.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_cluster_u32(const uint32_t* p) {
#if HAL_NV_HAS_SM90_OR_SM100
    uint32_t v;
    asm volatile("ld.acquire.cluster.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return ld_acquire_cta_u32(p);
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ void st_weak_wb_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.weak.global.wb.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_relaxed_cta_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.relaxed.cta.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_release_cta_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.release.cta.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_relaxed_sys_v4(uint4* p, const uint4& v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ uint4 ld_relaxed_sys_v4(const uint4* p) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ void mmio_doorbell_write_u64(uint64_t* uar_addr, uint64_t db_val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12030)
    asm volatile("st.mmio.relaxed.sys.global.u64 [%0], %1;"
                 :: "l"(uar_addr), "l"(db_val) : "memory");
#elif defined(__CUDA_ARCH__)
    asm volatile("fence.acq_rel.sys;\n\tst.volatile.global.u64 [%0], %1;"
                 :: "l"(uar_addr), "l"(db_val) : "memory");
#else
    *reinterpret_cast<volatile uint64_t*>(uar_addr) = db_val;
#endif
}

__device__ __forceinline__ float multimem_ld_reduce_add_f32(float* mc_va) {
#if HAL_NV_HAS_SM90_OR_SM100
    float out;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.f32 %0, [%1];"
                 : "=f"(out) : "l"(mc_va) : "memory");
    return out;
#else
    return *mc_va;
#endif
}

__device__ __forceinline__ void multimem_st_v4_f32(float* mc_va, float v0, float v1, float v2, float v3) {
#if HAL_NV_HAS_SM90_OR_SM100
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(mc_va), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
#else
    mc_va[0] = v0; mc_va[1] = v1; mc_va[2] = v2; mc_va[3] = v3;
#endif
}

// ============================================================================
// 11. Atomic & Reduction Primitives (Global, Shared & Scoped)
// ============================================================================

__device__ __forceinline__ uint32_t atom_global_add_u32(uint32_t* p, uint32_t v = 1u) {
#if defined(__CUDA_ARCH__)
    uint32_t ret;
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;" : "=r"(ret) : "l"(p), "r"(v) : "memory");
    return ret;
#else
    uint32_t old = *p; *p += v; return old;
#endif
}

__device__ __forceinline__ uint32_t atom_acq_rel_gpu_add_u32(uint32_t* p, uint32_t v = 1u) {
#if defined(__CUDA_ARCH__)
    uint32_t ret;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(ret) : "l"(p), "r"(v) : "memory");
    return ret;
#else
    uint32_t old = *p; *p += v; return old;
#endif
}

__device__ __forceinline__ void red_global_add_u32(uint32_t* p, uint32_t v = 1u) {
#if defined(__CUDA_ARCH__)
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *p += v;
#endif
}

__device__ __forceinline__ uint64_t atom_global_add_u64(uint64_t* p, uint64_t v = 1ull) {
#if defined(__CUDA_ARCH__)
    uint64_t ret;
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;" : "=l"(ret) : "l"(p), "l"(v) : "memory");
    return ret;
#else
    uint64_t old = *p; *p += v; return old;
#endif
}

__device__ __forceinline__ float atom_global_add_f32(float* p, float v = 1.0f) {
#if defined(__CUDA_ARCH__)
    float ret;
    asm volatile("atom.relaxed.gpu.global.add.f32 %0, [%1], %2;" : "=f"(ret) : "l"(p), "f"(v) : "memory");
    return ret;
#else
    float old = *p; *p += v; return old;
#endif
}

__device__ __forceinline__ void red_global_add_f32(float* p, float v = 1.0f) {
#if defined(__CUDA_ARCH__)
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#else
    *p += v;
#endif
}

__device__ __forceinline__ uint32_t atom_global_add_f16x2(uint32_t* p, uint32_t v = 0x3c003c00u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t ret;
    asm volatile("atom.relaxed.gpu.global.add.noftz.f16x2 %0, [%1], %2;"
                 : "=r"(ret) : "l"(p), "r"(v) : "memory");
    return ret;
#else
    return atom_global_add_u32(p, v);
#endif
}

__device__ __forceinline__ void red_global_add_f16x2(uint32_t* p, uint32_t v = 0x3c003c00u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("red.relaxed.gpu.global.add.noftz.f16x2 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    red_global_add_u32(p, v);
#endif
}

__device__ __forceinline__ uint32_t atom_global_add_bf16x2(uint32_t* p, uint32_t v = 0x3f803f80u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t ret;
    asm volatile("atom.relaxed.gpu.global.add.noftz.bf16x2 %0, [%1], %2;"
                 : "=r"(ret) : "l"(p), "r"(v) : "memory");
    return ret;
#else
    return atom_global_add_f16x2(p, v);
#endif
}

__device__ __forceinline__ void red_global_add_bf16x2(uint32_t* p, uint32_t v = 0x3f803f80u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    red_global_add_f16x2(p, v);
#endif
}

__device__ __forceinline__ double atom_global_add_f64(double* p, double v = 1.0) {
#if defined(__CUDA_ARCH__)
    double ret;
    asm volatile("atom.relaxed.gpu.global.add.f64 %0, [%1], %2;" : "=d"(ret) : "l"(p), "d"(v) : "memory");
    return ret;
#else
    double old = *p; *p += v; return old;
#endif
}

__device__ __forceinline__ uint32_t atom_global_cas_b32(uint32_t* p, uint32_t cmp, uint32_t val) {
#if defined(__CUDA_ARCH__)
    uint32_t ret;
    asm volatile("atom.relaxed.gpu.global.cas.b32 %0, [%1], %2, %3;"
                 : "=r"(ret) : "l"(p), "r"(cmp), "r"(val) : "memory");
    return ret;
#else
    uint32_t old = *p; if (old == cmp) *p = val; return old;
#endif
}

__device__ __forceinline__ uint64_t atom_global_cas_b64(uint64_t* p, uint64_t cmp, uint64_t val) {
#if defined(__CUDA_ARCH__)
    uint64_t ret;
    asm volatile("atom.relaxed.gpu.global.cas.b64 %0, [%1], %2, %3;"
                 : "=l"(ret) : "l"(p), "l"(cmp), "l"(val) : "memory");
    return ret;
#else
    uint64_t old = *p; if (old == cmp) *p = val; return old;
#endif
}

__device__ __forceinline__ uint32_t atom_shared_add_u32(uint32_t smem_addr, uint32_t v = 1u) {
#if defined(__CUDA_ARCH__)
    uint32_t ret;
    asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(ret) : "r"(smem_addr), "r"(v) : "memory");
    return ret;
#else
    uint32_t* p = host_stub_smem_ptr<uint32_t>(smem_addr);
    uint32_t old = *p; *p += v; return old;
#endif
}

__device__ __forceinline__ void red_shared_add_u32(uint32_t smem_addr, uint32_t v = 1u) {
#if defined(__CUDA_ARCH__)
    asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(smem_addr), "r"(v) : "memory");
#else
    uint32_t* p = host_stub_smem_ptr<uint32_t>(smem_addr);
    *p += v;
#endif
}

// Scoped u32 atomic add matrix (`{atom, red} x {relaxed, acq_rel/release} x {cta, cluster, gpu, sys}`)
enum class ScopedAtomicSpec : int {
    kAtom_Relaxed_Cta = 0,
    kAtom_Relaxed_Cluster,
    kAtom_Relaxed_Gpu,
    kAtom_Relaxed_Sys,
    kAtom_AcqRel_Cta,
    kAtom_AcqRel_Cluster,
    kAtom_AcqRel_Gpu,
    kAtom_AcqRel_Sys,
    kRed_Relaxed_Cta,
    kRed_Relaxed_Cluster,
    kRed_Relaxed_Gpu,
    kRed_Relaxed_Sys,
    kRed_Release_Cta,
    kRed_Release_Cluster,
    kRed_Release_Gpu,
    kRed_Release_Sys
};

template <ScopedAtomicSpec Spec>
__device__ __forceinline__ uint32_t exec_scoped_atomic_u32(uint32_t* ptr) {
#if defined(__CUDA_ARCH__)
    uint32_t ret = 0;
    if constexpr (Spec == ScopedAtomicSpec::kAtom_Relaxed_Cta) {
        asm volatile("atom.relaxed.cta.global.add.u32 %0, [%1], 1;" : "=r"(ret) : "l"(ptr) : "memory");
    } else if constexpr (Spec == ScopedAtomicSpec::kAtom_Relaxed_Cluster) {
#if HAL_NV_HAS_SM90_OR_SM100
        asm volatile("atom.relaxed.cluster.global.add.u32 %0, [%1], 1;" : "=r"(ret) : "l"(ptr) : "memory");
#else
        asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;" : "=r"(ret) : "l"(ptr) : "memory");
#endif
    } else if constexpr (Spec == ScopedAtomicSpec::kAtom_Relaxed_Gpu) {
        asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;" : "=r"(ret) : "l"(ptr) : "memory");
    } else if constexpr (Spec == ScopedAtomicSpec::kAtom_Relaxed_Sys) {
        asm volatile("atom.relaxed.sys.global.add.u32 %0, [%1], 1;" : "=r"(ret) : "l"(ptr) : "memory");
    } else if constexpr (Spec == ScopedAtomicSpec::kAtom_AcqRel_Cta) {
        asm volatile("atom.acq_rel.cta.global.add.u32 %0, [%1], 1;" : "=r"(ret) : "l"(ptr) : "memory");
    } else if constexpr (Spec == ScopedAtomicSpec::kAtom_AcqRel_Cluster) {
#if HAL_NV_HAS_SM90_OR_SM100
        asm volatile("atom.acq_rel.cluster.global.add.u32 %0, [%1], 1;" : "=r"(ret) : "l"(ptr) : "memory");
#else
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(ret) : "l"(ptr) : "memory");
#endif
    } else if constexpr (Spec == ScopedAtomicSpec::kAtom_AcqRel_Gpu) {
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(ret) : "l"(ptr) : "memory");
    } else if constexpr (Spec == ScopedAtomicSpec::kAtom_AcqRel_Sys) {
        asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], 1;" : "=r"(ret) : "l"(ptr) : "memory");
    } else if constexpr (Spec == ScopedAtomicSpec::kRed_Relaxed_Cta) {
        asm volatile("red.relaxed.cta.global.add.u32 [%0], 1;" :: "l"(ptr) : "memory");
    } else if constexpr (Spec == ScopedAtomicSpec::kRed_Relaxed_Cluster) {
#if HAL_NV_HAS_SM90_OR_SM100
        asm volatile("red.relaxed.cluster.global.add.u32 [%0], 1;" :: "l"(ptr) : "memory");
#else
        asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(ptr) : "memory");
#endif
    } else if constexpr (Spec == ScopedAtomicSpec::kRed_Relaxed_Gpu) {
        asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(ptr) : "memory");
    } else if constexpr (Spec == ScopedAtomicSpec::kRed_Relaxed_Sys) {
        asm volatile("red.relaxed.sys.global.add.u32 [%0], 1;" :: "l"(ptr) : "memory");
    } else if constexpr (Spec == ScopedAtomicSpec::kRed_Release_Cta) {
        asm volatile("red.release.cta.global.add.u32 [%0], 1;" :: "l"(ptr) : "memory");
    } else if constexpr (Spec == ScopedAtomicSpec::kRed_Release_Cluster) {
#if HAL_NV_HAS_SM90_OR_SM100
        asm volatile("red.release.cluster.global.add.u32 [%0], 1;" :: "l"(ptr) : "memory");
#else
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ptr) : "memory");
#endif
    } else if constexpr (Spec == ScopedAtomicSpec::kRed_Release_Gpu) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ptr) : "memory");
    } else if constexpr (Spec == ScopedAtomicSpec::kRed_Release_Sys) {
        asm volatile("red.release.sys.global.add.u32 [%0], 1;" :: "l"(ptr) : "memory");
    }
    return ret;
#else
    uint32_t old = *ptr;
    *ptr += 1u;
    return old;
#endif
}

}  // namespace hal
}  // namespace gpucalib
