#pragma once

// Cross-Architecture Hardware Abstraction Layer Common Header (hal_common.cuh).
// Eliminates hardcoded `warpSize = 32`, `& 31u`, `>> 5`, `0xffffffff` and scattered PTX
// across all 5 probe subsystems, supporting both NVIDIA CUDA (32-lane Warp) and
// MetaX MACA xcore1002 (64-lane Wavefront).

#if defined(CALIB_FORCE_METAX_MACA) || defined(__MACA__) || defined(__MXCC__) || defined(__METAX__)
#define CALIB_BACKEND_METAX_MACA 1
#define CALIB_BACKEND_NVIDIA_CUDA 0
#else
#define CALIB_BACKEND_METAX_MACA 0
#define CALIB_BACKEND_NVIDIA_CUDA 1
#endif

#if CALIB_BACKEND_METAX_MACA
#if __has_include(<mc_runtime.h>) && !defined(CUDART_VERSION)
#include <mc_runtime.h>
#ifndef CALIB_MC_CUDA_SHIM_DEFINED
#define CALIB_MC_CUDA_SHIM_DEFINED 1
#define cudaSuccess mcSuccess
#define cudaErrorPeerAccessAlreadyEnabled mcErrorPeerAccessAlreadyEnabled
#define cudaMemcpyHostToDevice mcMemcpyHostToDevice
#define cudaMemcpyDeviceToHost mcMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice mcMemcpyDeviceToDevice
#define cudaStreamNonBlocking mcStreamNonBlocking
#define cudaHostAllocMapped mcHostAllocMapped
#define cudaHostRegisterPortable mcHostRegisterPortable
using cudaError_t = mcError_t;
using cudaStream_t = mcStream_t;
using cudaEvent_t = mcEvent_t;
using cudaDeviceProp = mcDeviceProp_t;
using cudaMemcpyKind = mcMemcpyKind;
inline const char* cudaGetErrorString(cudaError_t e) { return mcGetErrorString(e); }
inline cudaError_t cudaGetLastError() { return mcGetLastError(); }
inline cudaError_t cudaSetDevice(int d) { return mcSetDevice(d); }
inline cudaError_t cudaGetDeviceCount(int* c) { return mcGetDeviceCount(c); }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) { return mcGetDeviceProperties(p, d); }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = 3070; return mcSuccess; }
inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = 3070; return mcSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) { return mcMalloc(p, n); }
inline cudaError_t cudaFree(void* p) { return mcFree(p); }
inline cudaError_t cudaMallocHost(void** p, size_t n) { return mcMallocHost(p, n); }
inline cudaError_t cudaFreeHost(void* p) { return mcFreeHost(p); }
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned int f) { return mcHostAlloc(p, n, f); }
inline cudaError_t cudaHostGetDevicePointer(void** pd, void* ph, unsigned int f) { return mcHostGetDevicePointer(pd, ph, f); }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { return mcMemset(p, v, n); }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t s) { return mcMemsetAsync(p, v, n, s); }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind k) { return mcMemcpy(d, s, n, k); }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st) { return mcMemcpyAsync(d, s, n, k, st); }
inline cudaError_t cudaDeviceSynchronize() { return mcDeviceSynchronize(); }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int f) { return mcStreamCreateWithFlags(s, f); }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { return mcStreamDestroy(s); }
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) { return mcStreamSynchronize(s); }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { return mcEventCreate(e); }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { return mcEventDestroy(e); }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = 0) { return mcEventRecord(e, s); }
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) { return mcEventSynchronize(e); }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) { return mcEventElapsedTime(ms, a, b); }
#endif
#else
#include <cuda_runtime.h>
#endif
#else
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "json_writer.hpp"

// Deterministic compile-time repetition macros to expand hardware instructions
// without loop-branch overhead or compiler unroll-heuristic interference.
#define CALIB_REP_1(...)   __VA_ARGS__
#define CALIB_REP_2(...)   CALIB_REP_1(__VA_ARGS__)   CALIB_REP_1(__VA_ARGS__)
#define CALIB_REP_4(...)   CALIB_REP_2(__VA_ARGS__)   CALIB_REP_2(__VA_ARGS__)
#define CALIB_REP_8(...)   CALIB_REP_4(__VA_ARGS__)   CALIB_REP_4(__VA_ARGS__)
#define CALIB_REP_16(...)  CALIB_REP_8(__VA_ARGS__)   CALIB_REP_8(__VA_ARGS__)
#define CALIB_REP_32(...)  CALIB_REP_16(__VA_ARGS__)  CALIB_REP_16(__VA_ARGS__)
#define CALIB_REP_64(...)  CALIB_REP_32(__VA_ARGS__)  CALIB_REP_32(__VA_ARGS__)
#define CALIB_REP_128(...) CALIB_REP_64(__VA_ARGS__)  CALIB_REP_64(__VA_ARGS__)
#define CALIB_REP_256(...) CALIB_REP_128(__VA_ARGS__) CALIB_REP_128(__VA_ARGS__)

#define CUDA_CHECK(expr)                                                                       \
    do {                                                                                       \
        cudaError_t err__ = (expr);                                                            \
        if (err__ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "[GPU ERROR] %s:%d in '%s': %s (%d)\n", __FILE__, __LINE__,   \
                         #expr, cudaGetErrorString(err__), static_cast<int>(err__));           \
            std::exit(EXIT_FAILURE);                                                           \
        }                                                                                      \
    } while (0)

#if CALIB_BACKEND_METAX_MACA
#include "hal/hal_metax_maca.cuh"
#else
#include "hal/hal_nvidia_ptx.cuh"
#endif

namespace gpucalib {
namespace hal {

// ============================================================================
// 1. Compile-Time Wavefront / Warp Geometry Constants
// ============================================================================

constexpr uint32_t kWaveSize = CALIB_BACKEND_METAX_MACA ? 64u : 32u;
constexpr uint32_t kWaveMask = kWaveSize - 1u;
constexpr uint32_t kWaveLog2 = (kWaveSize == 64u) ? 6u : 5u;
constexpr uint32_t kWarpGroupWaves = 4u;
constexpr uint32_t kWarpGroupThreads = kWarpGroupWaves * kWaveSize;
constexpr uint32_t kSubPartitionsPerSm = 4u;
constexpr uint64_t kFullWaveMask = (kWaveSize == 64u) ? ~0ull : 0xffffffffull;

__device__ __forceinline__ uint32_t lane_id() {
    return static_cast<uint32_t>(threadIdx.x) & kWaveMask;
}

__device__ __forceinline__ uint32_t wave_id_in_cta() {
    return static_cast<uint32_t>(threadIdx.x) >> kWaveLog2;
}

__device__ __forceinline__ uint32_t waves_in_cta() {
    return static_cast<uint32_t>(blockDim.x) >> kWaveLog2;
}

__device__ __forceinline__ size_t global_thread_id() {
    return static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ size_t total_grid_threads() {
    return static_cast<size_t>(gridDim.x) * blockDim.x;
}

__device__ __forceinline__ size_t global_wave_id() {
    return global_thread_id() >> kWaveLog2;
}

__device__ __forceinline__ size_t total_grid_waves() {
    return total_grid_threads() >> kWaveLog2;
}

// ============================================================================
// 2. Anti-Dead-Code-Elimination (Anti-DCE) Runtime-False Sinks
// ============================================================================

__device__ __forceinline__ void prevent_dce_u32(
    uint32_t val, uint32_t* sink, uint32_t impossible_magic = 0xdeadbeefu) {
    // Anti-silent-degradation: without this barrier, value-range analysis can prove
    // `val == 0xdeadbeef` is impossible (e.g. when val is an XOR-accumulation of u8/u16
    // loads), eliminate the store, and then DCE the entire measurement loop.
    asm volatile("" : "+r"(val));
    if (val == impossible_magic && sink != nullptr) {
        *sink = val;
    }
}

__device__ __forceinline__ void prevent_dce_u64(
    uint64_t val, uint64_t* sink, uint64_t impossible_magic = 0xdeadbeefcafebabeull) {
    asm volatile("" : "+l"(val));
    if (val == impossible_magic && sink != nullptr) {
        *sink = val;
    }
}

__device__ __forceinline__ void prevent_dce_f32(
    float val, uint32_t* sink, uint32_t impossible_magic = 0x7f800001u) {
    uint32_t bits = bitcast_f32_to_u32(val);
    asm volatile("" : "+r"(bits));
    if (bits == impossible_magic && sink != nullptr) {
        *sink = bits;
    }
}

__device__ __forceinline__ void prevent_dce_f64(
    double val, uint64_t* sink, uint64_t impossible_magic = 0x7ff8000000000001ull) {
    uint64_t bits = bitcast_f64_to_u64(val);
    asm volatile("" : "+l"(bits));
    if (bits == impossible_magic && sink != nullptr) {
        *sink = bits;
    }
}

// ---------------------------------------------------------------------------
// Opaque-value helpers to defeat ptxas compile-time alias analysis.
//
// ptxas aggressively performs (a) load CSE for repeated loads from the same
// address, (b) dead-store elimination for consecutive same-address stores, and
// (c) compile-time store->load forwarding. All three silently destroy memory
// microbenchmark patterns (same-address dependency chains) even when the ops
// sit inside `asm volatile` blocks, because ptxas only sees the final
// instruction stream. Feeding addresses through expressions whose value ptxas
// cannot prove (derived from a memory read of a zeroed buffer) gives each
// address a distinct, unprovable provenance while remaining identical at
// runtime, so every load/store survives and the true pattern is measured.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t opaque_u32(uint32_t v) {
    asm volatile("" : "+r"(v));
    return v;
}

// Read an opaque zero from a host-zeroed buffer: provably unknown to ptxas
// (memory load), but exactly 0 at runtime.
__device__ __forceinline__ uint32_t opaque_zero_u32(const uint32_t* zeroed_buf) {
    return opaque_u32(*reinterpret_cast<const volatile uint32_t*>(zeroed_buf));
}

// Returns (base ^ (opaque_zero & literal_mask)): at runtime equal to `base`,
// but ptxas cannot prove the provenance, so it cannot CSE/DSE/forward through
// the resulting address.
__device__ __forceinline__ uint32_t opaque_alias_addr(uint32_t base, uint32_t opaque_zero, uint32_t literal_mask) {
    return base ^ (opaque_zero & literal_mask);
}

}  // namespace hal

// Re-export core HAL symbols into `gpucalib` namespace for seamless readability
using hal::WgmmaSwizzle;
using hal::make_wgmma_smem_desc;
using hal::prevent_dce_f32;
using hal::prevent_dce_f64;
using hal::prevent_dce_u32;
using hal::prevent_dce_u64;
using hal::read_clock64;
using hal::read_globaltimer;
using hal::read_smid;

__device__ __forceinline__ uint32_t read_laneid() { return hal::read_hw_laneid(); }

// ============================================================================
// 3. RAII Device Buffer & Device Context
// ============================================================================

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) : count_(count) {
        if (count_ > 0) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T)));
        }
    }
    ~DeviceBuffer() {
        if (ptr_) {
            cudaFree(ptr_);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr_) cudaFree(ptr_);
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t size() const { return count_; }
    size_t bytes() const { return count_ * sizeof(T); }

    void zero() {
        if (ptr_ && count_ > 0) {
            CUDA_CHECK(cudaMemset(ptr_, 0, bytes()));
        }
    }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

struct DeviceContext {
    int device_id = 0;
    cudaDeviceProp prop{};
    int driver_version = 0;
    int runtime_version = 0;

    explicit DeviceContext(int dev = 0) : device_id(dev) {
        CUDA_CHECK(cudaSetDevice(device_id));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
        CUDA_CHECK(cudaDriverGetVersion(&driver_version));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
    }

    int sm_count() const { return prop.multiProcessorCount; }
    int warp_size() const { return prop.warpSize > 0 ? prop.warpSize : static_cast<int>(hal::kWaveSize); }
    int wave_size() const { return warp_size(); }
    int max_threads_per_sm() const { return prop.maxThreadsPerMultiProcessor; }
    int max_warps_per_sm() const { return prop.maxThreadsPerMultiProcessor / warp_size(); }
    size_t max_smem_per_sm() const { return prop.sharedMemPerMultiprocessor; }
    size_t max_smem_per_block_optin() const {
#if CALIB_BACKEND_METAX_MACA
        return prop.sharedMemPerBlock;
#else
        return prop.sharedMemPerBlockOptin > 0 ? prop.sharedMemPerBlockOptin : prop.sharedMemPerBlock;
#endif
    }
    size_t reported_l2_bytes() const { return static_cast<size_t>(prop.l2CacheSize); }

    // CUDA 13 removed cudaDeviceProp.clockRate / memoryClockRate / memoryBusWidth.
    // Query them via cudaDeviceGetAttribute instead (works on CUDA 12.x and 13.x).
    int device_attr(cudaDeviceAttr attr) const {
        int v = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&v, attr, device_id));
        return v;
    }
    double prop_sm_clock_mhz() const { return static_cast<double>(device_attr(cudaDevAttrClockRate)) / 1000.0; }

    bool is_hopper_sm90() const {
#if CALIB_BACKEND_METAX_MACA
        return false;
#else
        return prop.major == 9 && prop.minor == 0;
#endif
    }

    bool is_blackwell_sm100_plus() const {
#if CALIB_BACKEND_METAX_MACA
        return false;
#else
        return prop.major == 10;
#endif
    }

    bool is_blackwell_sm100() const {
#if CALIB_BACKEND_METAX_MACA
        return false;
#else
        return prop.major == 10 && prop.minor == 0;
#endif
    }

    bool is_blackwell_ultra_sm103() const {
#if CALIB_BACKEND_METAX_MACA
        return false;
#else
        return prop.major == 10 && prop.minor == 3;
#endif
    }

    bool supports_tma() const { return is_hopper_sm90() || is_blackwell_sm100_plus(); }
    bool supports_cluster_dsmem() const { return is_hopper_sm90() || is_blackwell_sm100_plus(); }
    bool supports_nvls_multimem() const { return is_hopper_sm90() || is_blackwell_sm100_plus(); }
    bool supports_wgmma() const { return is_hopper_sm90(); }
    bool supports_tcgen05() const { return is_blackwell_sm100_plus(); }
    bool supports_tcgen05_i8() const {
        return is_blackwell_sm100_plus() && !is_blackwell_ultra_sm103();
    }
    size_t tmem_per_sm_bytes() const { return supports_tcgen05() ? (256ull * 1024ull) : 0ull; }

    std::string arch_string() const {
#if CALIB_BACKEND_METAX_MACA
        return "xcore1002";
#else
        std::string cc = std::to_string(prop.major) + "." + std::to_string(prop.minor);
        if (is_hopper_sm90() || is_blackwell_sm100_plus()) cc += "a";
        return cc;
#endif
    }

    JsonValue to_json(double calibrated_sm_clock_mhz = 0.0,
                      double calibrated_mem_clock_mhz = 0.0) const {
        JsonValue j = JsonValue::object();
        j["software_stack_tier"] = "S0";
        j["backend_hal"] = CALIB_BACKEND_METAX_MACA ? "metax_maca" : "nvidia_ptx";
        j["device_id"] = device_id;
        j["name"] = std::string(prop.name);
        j["compute_capability"] = arch_string();
        j["sm_count"] = prop.multiProcessorCount;
        j["warp_size"] = warp_size();
        j["hal_compile_time_wave_size"] = hal::kWaveSize;
        j["calibrated_sm_clock_mhz"] =
            (calibrated_sm_clock_mhz > 0.0) ? calibrated_sm_clock_mhz : prop_sm_clock_mhz();
        if (calibrated_mem_clock_mhz > 0.0) {
            j["calibrated_mem_clock_mhz"] = calibrated_mem_clock_mhz;
        } else {
            j["calibrated_mem_clock_mhz"] = JsonValue(nullptr);
        }
        j["max_threads_per_sm"] = prop.maxThreadsPerMultiProcessor;
        j["max_warps_per_sm"] = max_warps_per_sm();
        j["max_threads_per_block"] = prop.maxThreadsPerBlock;
        j["regs_per_sm"] = prop.regsPerMultiprocessor;
        j["shared_mem_per_sm_bytes"] = static_cast<uint64_t>(prop.sharedMemPerMultiprocessor);
        j["shared_mem_per_block_optin_bytes"] = static_cast<uint64_t>(max_smem_per_block_optin());
        j["tmem_per_sm_bytes"] = static_cast<uint64_t>(tmem_per_sm_bytes());
        j["supports_tma"] = supports_tma();
        j["supports_cluster_dsmem"] = supports_cluster_dsmem();
        j["supports_nvls_multimem"] = supports_nvls_multimem();
        j["supports_wgmma"] = supports_wgmma();
        j["supports_tcgen05"] = supports_tcgen05();
        j["supports_tcgen05_i8"] = supports_tcgen05_i8();
        j["driver_reported_l2_bytes"] = static_cast<uint64_t>(prop.l2CacheSize);
        j["total_global_mem_bytes"] = static_cast<uint64_t>(prop.totalGlobalMem);
        j["memory_bus_width_bits"] = device_attr(cudaDevAttrGlobalMemoryBusWidth);
        j["cuda_driver_version"] = driver_version;
        j["cuda_runtime_version"] = runtime_version;
        return j;
    }
};

namespace detail {
template <typename VecT = uint4>
__global__ void l2_flush_stream_kernel(VecT* buf, size_t n_vec4, uint32_t seed) {
    size_t idx = hal::global_thread_id();
    size_t stride = hal::total_grid_threads();
    uint4 val = make_uint4(seed, seed ^ 0x9e3779b9u, seed + 1u, seed ^ 0x55555555u);
    for (size_t i = idx; i < n_vec4; i += stride) {
        buf[i] = val;
    }
}

template <typename WordT>
__global__ void scatter_sattolo_ring_kernel(
    WordT* __restrict__ ring, const uint32_t* __restrict__ next_node,
    size_t num_nodes, size_t stride_words) {
    size_t idx = hal::global_thread_id();
    size_t step = hal::total_grid_threads();
    for (size_t i = idx; i < num_nodes; i += step) {
        ring[i * stride_words] =
             static_cast<WordT>(next_node[i]) * static_cast<WordT>(stride_words);
    }
}
}  // namespace detail

// Deterministic L2 Cache Flush controller for Cold-Cache HBM measurements.
class L2FlushController {
public:
    explicit L2FlushController(const DeviceContext& ctx) {
        const size_t min_bytes = 256ull * 1024ull * 1024ull;
        const size_t target_bytes =
            std::max<size_t>(min_bytes, static_cast<size_t>(4) * ctx.reported_l2_bytes());
        n_vec4_ = target_bytes / sizeof(uint4);
        flush_buf_ = DeviceBuffer<uint4>(n_vec4_);
        blocks_ = std::min(ctx.sm_count() * 4, 1024);
    }

    void flush(cudaStream_t stream = 0) {
        ++step_;
        detail::l2_flush_stream_kernel<uint4><<<blocks_, 256, 0, stream>>>(
            flush_buf_.data(), n_vec4_, step_);
        CUDA_CHECK(cudaGetLastError());
    }

private:
    size_t n_vec4_ = 0;
    int blocks_ = 256;
    uint32_t step_ = 1;
    DeviceBuffer<uint4> flush_buf_;
};

// ============================================================================
// 4. Sattolo Random Single-Cycle Ring Permutation Builder
// ============================================================================
// Generates a uniformly distributed single-cycle permutation of length `num_nodes`
// (every node 0..num_nodes-1 is visited once before returning to 0). Defeats
// hardware linear stream prefetchers and eliminates stride/working-set GCD wrap-around.

inline std::vector<uint32_t> generate_sattolo_single_cycle(
    size_t num_nodes, uint64_t seed = 0x9e3779b97f4a7c15ull) {
    std::vector<uint32_t> perm(num_nodes);
    if (num_nodes == 0) return perm;
    std::iota(perm.begin(), perm.end(), 0u);
    if (num_nodes == 1) {
        perm[0] = 0u;
        return perm;
    }
    std::mt19937_64 rng(seed ^ (static_cast<uint64_t>(num_nodes) * 0xbf58476d1ce4e5b9ull));
    for (size_t i = num_nodes - 1; i > 0; --i) {
        std::uniform_int_distribution<size_t> dist(0, i - 1);
        const size_t j = dist(rng);
        std::swap(perm[i], perm[j]);
    }
    return perm;
}

inline void build_sattolo_u64_ring_on_device(
    uint64_t* d_ring, size_t num_nodes, size_t stride_u64,
    uint64_t seed = 0x9e3779b97f4a7c15ull) {
    if (num_nodes == 0) return;
    const std::vector<uint32_t> h_perm = generate_sattolo_single_cycle(num_nodes, seed);
    DeviceBuffer<uint32_t> d_perm(num_nodes);
    CUDA_CHECK(cudaMemcpy(
        d_perm.data(), h_perm.data(), num_nodes * sizeof(uint32_t), cudaMemcpyHostToDevice));
    const int blocks = static_cast<int>(std::min<size_t>((num_nodes + 255) / 256, 1024));
    detail::scatter_sattolo_ring_kernel<uint64_t><<<blocks, 256>>>(
        d_ring, d_perm.data(), num_nodes, std::max<size_t>(1, stride_u64));
    CUDA_CHECK(cudaDeviceSynchronize());
}

inline void build_sattolo_u32_ring_on_device(
    uint32_t* d_ring, size_t num_nodes, size_t stride_u32,
    uint64_t seed = 0x9e3779b97f4a7c15ull) {
    if (num_nodes == 0) return;
    const std::vector<uint32_t> h_perm = generate_sattolo_single_cycle(num_nodes, seed);
    DeviceBuffer<uint32_t> d_perm(num_nodes);
    CUDA_CHECK(cudaMemcpy(
        d_perm.data(), h_perm.data(), num_nodes * sizeof(uint32_t), cudaMemcpyHostToDevice));
    const int blocks = static_cast<int>(std::min<size_t>((num_nodes + 255) / 256, 1024));
    detail::scatter_sattolo_ring_kernel<uint32_t><<<blocks, 256>>>(
        d_ring, d_perm.data(), num_nodes, std::max<size_t>(1, stride_u32));
    CUDA_CHECK(cudaDeviceSynchronize());
}

}  // namespace gpucalib
