#pragma once

// Persistent Atomic-Stop-Flag Background Traffic & Compute Stress Generator.
// Guarantees 100% temporal overlap between background load and foreground micro-probes
// for Loaded Latency (Spec 3.2.4) and Compute-Movement Interference (Spec 4.3.2).

#include <atomic>
#include <stdexcept>
#include <chrono>
#include <cstdint>
#include <cstring>

#include "hal/hal_common.cuh"

namespace gpucalib {

struct alignas(64) StressControlBlock {
    uint32_t ready_blocks;
    uint32_t stop_flag;
    unsigned long long completed_bytes;
    unsigned long long completed_flops;
    unsigned long long earliest_ns;
    unsigned long long latest_ns;
};

struct BackgroundStressMetrics {
    double achieved_hbm_bw_gbps = 0.0;
    double achieved_compute_tflops = 0.0;
    double active_duration_ms = 0.0;
};

namespace detail {

#if defined(CALIB_HOST_STUB_MODE)
constexpr uint64_t kDefaultMaxStressIters = 2ull;
#else
constexpr uint64_t kDefaultMaxStressIters = 20000000ull;
#endif

// 1. Persistent Cold-HBM 1R1W Vector Streaming Stress Kernel (for Loaded Latency & Bus Contention)
template <int Tag = 0>
__global__ void persistent_hbm_rw_stress_kernel(
    const uint4* __restrict__ src_buf,
    uint4* __restrict__ dst_buf,
    size_t step_mask,
    StressControlBlock* __restrict__ ctrl,
    uint64_t max_iters,
    uint32_t* __restrict__ sink) {
    __shared__ uint32_t s_stop;
    if (threadIdx.x == 0) {
        s_stop = 0u;
        (void)hal::atom_acq_rel_gpu_add_u32(&ctrl->ready_blocks, 1u);
    }
    hal::cta_barrier();

    const uint64_t t_start = (threadIdx.x == 0) ? hal::read_globaltimer() : 0ull;
    const size_t gid = hal::global_thread_id();
    const size_t grid_stride = hal::total_grid_threads();

    constexpr int kChunkPerCheck = 64;
    uint64_t local_chunks = 0;
    uint32_t acc = 0u;
    size_t cursor = 0;

    for (uint64_t iter = 0; iter < max_iters; ++iter) {
        if (threadIdx.x == 0) {
            s_stop = hal::ld_relaxed_sys_u32(&ctrl->stop_flag);
        }
        hal::cta_barrier();
        if (s_stop != 0u) break;

        // Round down to whole grid strides. Each thread owns disjoint slots,
        // even across wraps. Four loads precede stores, no integer division.
        #pragma unroll 2
        for (int c = 0; c < kChunkPerCheck; c += 4) {
            uint4 v[4];
            size_t index[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                index[j] = gid + ((cursor + j) & step_mask) * grid_stride;
                v[j] = hal::ld_global_cg_v4(src_buf + index[j]);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j].x ^= 1u;
                hal::st_global_cs_v4(dst_buf + index[j], v[j]);
                acc ^= v[j].y;
            }
            cursor = (cursor + 4) & step_mask;
        }
        ++local_chunks;
        hal::cta_barrier();
    }

    const uint64_t t_end = (threadIdx.x == 0) ? hal::read_globaltimer() : 0ull;
    if (threadIdx.x == 0) {
        // Each thread in CTA read 16B + wrote 16B = 32B per step across `kChunkPerCheck` steps
        const uint64_t cta_bytes =
            local_chunks * static_cast<uint64_t>(kChunkPerCheck) * blockDim.x * 32ull;
        (void)hal::atom_global_add_u64(
            reinterpret_cast<uint64_t*>(&ctrl->completed_bytes), cta_bytes);
        atomicMin(&ctrl->earliest_ns, static_cast<unsigned long long>(t_start));
        atomicMax(&ctrl->latest_ns, static_cast<unsigned long long>(t_end));
    }
    hal::prevent_dce_u32(acc, sink);
}

// 2. Persistent Streaming-Tile Tensor Core GEMM Stress Kernel (Real HBM Tile Stream + WGMMA/MMA)
template <int Tag = 0>
__global__ void persistent_streaming_tc_gemm_stress_kernel(
    const uint4* __restrict__ hbm_tiles,
    size_t mask_vec4,
    StressControlBlock* __restrict__ ctrl,
    uint64_t max_iters,
    uint32_t* __restrict__ sink) {
    alignas(1024) __shared__ uint4 smem_a[256];  // 4 KB
    alignas(1024) __shared__ uint4 smem_b[512];  // 8 KB
    __shared__ uint32_t s_stop;
    __shared__ uint32_t s_tmem_addr;
    alignas(8) __shared__ uint64_t s_mbar;

    const uint32_t tid = threadIdx.x;
    if (tid == 0) {
        s_stop = 0u;
        s_tmem_addr = 0u;
        (void)hal::atom_acq_rel_gpu_add_u32(&ctrl->ready_blocks, 1u);
    }
    hal::cta_barrier();

    float d64[64];
    #pragma unroll
    for (int k = 0; k < 64; ++k) d64[k] = 0.0f;

    uint32_t mma_b[2] = {0x3f803f80u, 0x3f803f80u};
    const uint64_t da = hal::make_wgmma_smem_desc(smem_a, 16, 128, hal::WgmmaSwizzle::k128B);
    const uint64_t db = hal::make_wgmma_smem_desc(smem_b, 16, 128, hal::WgmmaSwizzle::k128B);
    const uint64_t tc_da = hal::make_tcgen05_smem_desc(smem_a, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint64_t tc_db = hal::make_tcgen05_smem_desc(smem_b, 16, 128, hal::Tcgen05SmemSwizzle::k128B);
    const uint32_t tc_idesc = hal::make_tcgen05_instr_desc(1u, 1u, 1u, 128u, 128u);
    const uint32_t s_mbar_u32 = hal::cvta_smem_u32(&s_mbar);
    (void)mma_b; (void)da; (void)db; (void)tc_da; (void)tc_db; (void)tc_idesc; (void)s_mbar_u32; (void)s_tmem_addr;

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    if (tid == 0) hal::mbarrier_init(s_mbar_u32, 1u);
    if (tid < 32u) hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(&s_tmem_addr), 128u);
    hal::cta_barrier();
    const uint32_t tmem_base = s_tmem_addr;
    uint32_t mbar_phase = 0u;
#endif

    const uint64_t t_start = (tid == 0) ? hal::read_globaltimer() : 0ull;
    uint64_t tiles_done = 0;

    for (uint64_t iter = 0; iter < max_iters; ++iter) {
        if (tid == 0) {
            s_stop = hal::ld_relaxed_sys_u32(&ctrl->stop_flag);
        }
        hal::cta_barrier();
        if (s_stop != 0u) break;

        // Stream 12 KB (768 x 16B) per CTA from Cold HBM into Shared Memory via bypass-L1 loads
        const size_t base = ((static_cast<size_t>(blockIdx.x) + iter * gridDim.x) * 768ull) & mask_vec4;
        for (uint32_t idx = tid; idx < 256u; idx += blockDim.x) {
            smem_a[idx] = hal::ld_global_cg_v4(hbm_tiles + ((base + idx) & mask_vec4));
        }
        for (uint32_t idx = tid; idx < 512u; idx += blockDim.x) {
            smem_b[idx] = hal::ld_global_cg_v4(hbm_tiles + ((base + 256u + idx) & mask_vec4));
        }
        hal::cta_barrier();

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
        if (tid == 0) {
            hal::tcgen05_fence_after_thread_sync();
            CALIB_REP_8(hal::tcgen05_mma_f16_1sm(tmem_base, tc_da, tc_db, tc_idesc, 1);)
            hal::tcgen05_commit_mbar_1sm(s_mbar_u32);
        }
        hal::mbarrier_wait_parity(s_mbar_u32, mbar_phase);
        mbar_phase ^= 1u;
#elif defined(__CUDA_ARCH_FEAT_SM90_ALL)
        hal::wgmma_fence();
        CALIB_REP_8(hal::wgmma_bf16_m64n128k16(d64, da, db, 1);)
        hal::wgmma_commit();
        hal::wgmma_wait<0>();
#else
        uint4 va = smem_a[tid & 255u];
        uint32_t frag_a[4] = {va.x, va.y, va.z, va.w};
        CALIB_REP_16(hal::mma_m16n8k16_f32_bf16(d64, frag_a, mma_b);)
#endif
        hal::cta_barrier();
        ++tiles_done;
    }

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    if (tid == 0) hal::tcgen05_fence_before_thread_sync();
    hal::cta_barrier();
    if (hal::wave_id_in_cta() == 0u) {
        hal::tcgen05_fence_after_thread_sync();
        const uint32_t ld_val = hal::tcgen05_ld_32x32b_x1(tmem_base);
        hal::tcgen05_wait_ld();
        if (tid == 0u) d64[0] += hal::bitcast_u32_to_f32(ld_val);
    }
    hal::cta_barrier();
    if (hal::wave_id_in_cta() == 0u) hal::tcgen05_dealloc_1sm(tmem_base, 128u);
#endif

    const uint64_t t_end = (tid == 0) ? hal::read_globaltimer() : 0ull;
    if (tid == 0) {
        const uint64_t cta_bytes = tiles_done * 12288ull;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
        // 8 tcgen05 UMMA * (2 * 128 * 128 * 16) = 4,194,304 FLOPs per tile
        const uint64_t flops_per_tile = 8ull * (2ull * 128ull * 128ull * 16ull);
#elif defined(__CUDA_ARCH_FEAT_SM90_ALL)
        // 2 WarpGroups (256 threads) * 8 WGMMAs * (2 * 64 * 128 * 16) = 4,194,304 FLOPs per tile
        const uint64_t flops_per_tile = (blockDim.x / 128u) * 8ull * (2ull * 64ull * 128ull * 16ull);
#else
        const uint64_t waves = blockDim.x / hal::kWaveSize;
        const uint64_t flops_per_tile = waves * 16ull * (2ull * 16ull * 8ull * 16ull);
#endif
        (void)hal::atom_global_add_u64(
            reinterpret_cast<uint64_t*>(&ctrl->completed_bytes), cta_bytes);
        (void)hal::atom_global_add_u64(
            reinterpret_cast<uint64_t*>(&ctrl->completed_flops), tiles_done * flops_per_tile);
        atomicMin(&ctrl->earliest_ns, static_cast<unsigned long long>(t_start));
        atomicMax(&ctrl->latest_ns, static_cast<unsigned long long>(t_end));
    }
    hal::prevent_dce_f32(d64[0] + d64[63], sink);
}

}  // namespace detail

class BackgroundStressController {
public:
    BackgroundStressController() {
        // Keep polling and atomic counters in GPU memory. A separate nonblocking
        // stream transfers readiness before the measurement and stop after it.
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&ctrl_host_), sizeof(StressControlBlock)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ctrl_dev_), sizeof(StressControlBlock)));
        CUDA_CHECK(cudaStreamCreateWithFlags(&control_stream_, cudaStreamNonBlocking));
#if CALIB_BACKEND_METAX_MACA
        CUDA_CHECK(cudaStreamCreateWithFlags(&bg_stream_, cudaStreamNonBlocking));
#else
        // NOTE: must NOT use a high-priority stream here. On B300 (sm_103a) a
        // persistent saturating grid on a high-priority stream can starve
        // default-priority foreground kernels from ever being distributed
        // (empirically racy: 146-block persistent HIGH grid starved a 1-block
        // default chase kernel indefinitely; equal priorities always co-schedule).
        // The wedge manifested as host stuck in cudaStreamSynchronize with
        // SM=100%/mem~4%. Default priority keeps fg/bg co-scheduling reliable.
        CUDA_CHECK(cudaStreamCreateWithFlags(&bg_stream_, cudaStreamNonBlocking));
#endif
#if CALIB_BACKEND_NVIDIA_CUDA
        // A lazy module load after launching the waiting foreground CTA
        // can synchronize the device before the host can open the gate.
        cudaFuncAttributes attrs{};
        CUDA_CHECK(cudaFuncGetAttributes(&attrs, detail::persistent_hbm_rw_stress_kernel<0>));
        CUDA_CHECK(cudaFuncGetAttributes(&attrs, detail::persistent_streaming_tc_gemm_stress_kernel<0>));
#endif
        d_sink_ = DeviceBuffer<uint32_t>(4);
        d_sink_.zero();
    }

    ~BackgroundStressController() {
        if (running_) {
            (void)stop();
        }
        if (bg_stream_) {
            cudaStreamDestroy(bg_stream_);
        }
        cudaStreamDestroy(control_stream_);
        cudaFree(ctrl_dev_);
        if (ctrl_host_) {
            cudaFreeHost(ctrl_host_);
        }
    }

    BackgroundStressController(const BackgroundStressController&) = delete;
    BackgroundStressController& operator=(const BackgroundStressController&) = delete;

    void start_hbm_rw_stream(
        const uint4* d_src, uint4* d_dst, size_t n_vec4, int blocks, int threads = 256) {
        reset_control();
        host_t0_ = std::chrono::steady_clock::now();
        const size_t steps = n_vec4 / (static_cast<size_t>(blocks) * threads);
        if (steps < 4) throw std::invalid_argument("HBM stress requires four full grid strides");
        size_t stride_count = 4;
        while (stride_count <= steps / 2) stride_count *= 2;
        detail::persistent_hbm_rw_stress_kernel<0><<<blocks, threads, 0, bg_stream_>>>(
            d_src, d_dst, stride_count - 1, ctrl_dev_, detail::kDefaultMaxStressIters, d_sink_.data());
        CUDA_CHECK(cudaGetLastError());
        running_ = true;
        wait_until_ready(static_cast<uint32_t>(blocks));
    }

    void start_streaming_tc_gemm(
        const uint4* d_tiles, size_t mask_vec4, int blocks, int threads = 256) {
        reset_control();
        host_t0_ = std::chrono::steady_clock::now();
        detail::persistent_streaming_tc_gemm_stress_kernel<0><<<blocks, threads, 0, bg_stream_>>>(
            d_tiles, mask_vec4, ctrl_dev_, detail::kDefaultMaxStressIters, d_sink_.data());
        CUDA_CHECK(cudaGetLastError());
        running_ = true;
        wait_until_ready(static_cast<uint32_t>(blocks));
    }

    BackgroundStressMetrics stop() {
        BackgroundStressMetrics m{};
        if (!running_) return m;

        ctrl_host_->stop_flag = 1u;
        CUDA_CHECK(cudaMemcpyAsync(&ctrl_dev_->stop_flag, &ctrl_host_->stop_flag, sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, control_stream_));
        CUDA_CHECK(cudaStreamSynchronize(control_stream_));
        CUDA_CHECK(cudaStreamSynchronize(bg_stream_));
        CUDA_CHECK(cudaMemcpy(ctrl_host_, ctrl_dev_, sizeof(*ctrl_host_), cudaMemcpyDeviceToHost));
        const auto host_t1 = std::chrono::steady_clock::now();
        running_ = false;

        double dur_sec = static_cast<double>(ctrl_host_->latest_ns - ctrl_host_->earliest_ns) * 1e-9;
        if (dur_sec <= 1e-9) {
            dur_sec = std::max(1e-9, std::chrono::duration<double>(host_t1 - host_t0_).count());
        }
        m.active_duration_ms = dur_sec * 1e3;
        m.achieved_hbm_bw_gbps =
            (static_cast<double>(ctrl_host_->completed_bytes) / dur_sec) * 1e-9;
        m.achieved_compute_tflops =
            (static_cast<double>(ctrl_host_->completed_flops) / dur_sec) * 1e-12;
        return m;
    }

private:
    void reset_control() {
        if (running_) (void)stop();
        std::memset(ctrl_host_, 0, sizeof(StressControlBlock));
        ctrl_host_->earliest_ns = ~0ull;
        CUDA_CHECK(cudaMemcpyAsync(ctrl_dev_, ctrl_host_, sizeof(*ctrl_host_),
                                   cudaMemcpyHostToDevice, bg_stream_));
        CUDA_CHECK(cudaStreamSynchronize(bg_stream_));
    }

    void wait_until_ready(uint32_t target_blocks) {

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(40);
        do {
            CUDA_CHECK(cudaMemcpyAsync(&ctrl_host_->ready_blocks, &ctrl_dev_->ready_blocks,
                                       sizeof(uint32_t), cudaMemcpyDeviceToHost, control_stream_));
            CUDA_CHECK(cudaStreamSynchronize(control_stream_));
            if (ctrl_host_->ready_blocks >= target_blocks) return;
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("stress grid did not reach requested residency");
        } while (true);
    }

    cudaStream_t control_stream_ = 0;
    StressControlBlock* ctrl_host_ = nullptr;
    StressControlBlock* ctrl_dev_ = nullptr;
    cudaStream_t bg_stream_ = 0;
    bool running_ = false;
    std::chrono::steady_clock::time_point host_t0_{};
    DeviceBuffer<uint32_t> d_sink_;
};

}  // namespace gpucalib
