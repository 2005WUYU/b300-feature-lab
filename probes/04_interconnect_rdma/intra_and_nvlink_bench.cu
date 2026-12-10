#include "04_interconnect_rdma/interconnect_rdma_bench.cuh"

#if !CALIB_BACKEND_METAX_MACA && __has_include(<cuda.h>)
#include <cuda.h>
#define CALIB_HAS_CUDA_DRV 1
#else
#define CALIB_HAS_CUDA_DRV 0
#endif

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstdio>
#include <vector>

namespace gpucalib {
namespace interconnect {

namespace {

// ============================================================================
// Tier 0: Hopper GPC Cluster DSMEM Ring Bandwidth Kernels (SM-to-SM via HAL)
// ============================================================================

enum class DsmemRingMode : int {
    kPullLoadV4 = 0,       // ld.shared::cluster.v4.u32
    kPushStoreV4,          // st.shared::cluster.v4.u32
    kBulkAsyncCopy8KB      // cp.async.bulk.shared::cluster.shared::cta (double-buffered)
};

template <DsmemRingMode Mode>
__global__ void probe_cluster_dsmem_ring_bw_kernel(int rounds, uint32_t* sink) {
    alignas(128) __shared__ uint4 smem_src[512];     // 8 KB
    alignas(128) __shared__ uint4 smem_dst[2][512];  // 2 x 8 KB double buffer
    alignas(8) __shared__ uint64_t mbar[2];

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 512u; i += blockDim.x) {
        smem_src[i] = make_uint4(tid + 1u, i, 3u, 4u);
        smem_dst[0][i] = make_uint4(0u, 0u, 0u, 0u);
        smem_dst[1][i] = make_uint4(0u, 0u, 0u, 0u);
    }

    const uint32_t cta_rank = hal::cluster_ctaid_x();
    const uint32_t cluster_dim = hal::cluster_nctaid_x();
    const uint32_t peer_rank = (cta_rank + 1u) % cluster_dim;

    const uint32_t local_src_u32 = hal::cvta_smem_u32(smem_src);
    const uint32_t local_dst_u32[2] = {
        hal::cvta_smem_u32(smem_dst[0]),
        hal::cvta_smem_u32(smem_dst[1])
    };
    const uint32_t local_mbar_u32[2] = {
        hal::cvta_smem_u32(&mbar[0]),
        hal::cvta_smem_u32(&mbar[1])
    };

    if (tid == 0u) {
        hal::mbarrier_init(local_mbar_u32[0], 1u);
        hal::mbarrier_init(local_mbar_u32[1], 1u);
    }
    hal::cluster_barrier();

    const uint32_t remote_src_u32 = hal::mapa_shared_cluster(local_src_u32, peer_rank);
    const uint32_t remote_dst_u32[2] = {
        hal::mapa_shared_cluster(local_dst_u32[0], peer_rank),
        hal::mapa_shared_cluster(local_dst_u32[1], peer_rank)
    };
    const uint32_t remote_mbar_u32[2] = {
        hal::mapa_shared_cluster(local_mbar_u32[0], peer_rank),
        hal::mapa_shared_cluster(local_mbar_u32[1], peer_rank)
    };

    uint32_t acc = 0u;
    uint32_t phase[2] = {0u, 0u};

    for (int r = 0; r < rounds; ++r) {
        const uint32_t slot = static_cast<uint32_t>(r & 1);
        if constexpr (Mode == DsmemRingMode::kPullLoadV4) {
            for (uint32_t i = tid; i < 512u; i += blockDim.x) {
                const uint4 v = hal::ld_shared_cluster_v4(remote_src_u32 + i * 16u);
                acc ^= v.x ^ v.y;
            }
            hal::cluster_barrier();
        } else if constexpr (Mode == DsmemRingMode::kPushStoreV4) {
            for (uint32_t i = tid; i < 512u; i += blockDim.x) {
                const uint4 v = smem_src[i];
                hal::st_shared_cluster_v4(remote_dst_u32[slot] + i * 16u, v);
            }
            hal::cluster_barrier();
            acc ^= smem_dst[slot][tid & 511u].x;
        } else {
            constexpr uint32_t kBulkBytes = 8192u;
            if (tid == 0u) {
                hal::mbarrier_arrive_expect_tx(local_mbar_u32[slot], kBulkBytes);
            }
            hal::cluster_barrier();

            if (tid == 0u) {
                hal::tma_dsmem_bulk_copy(
                    remote_dst_u32[slot], local_src_u32, kBulkBytes, remote_mbar_u32[slot]);
            }
            hal::mbarrier_wait_parity(local_mbar_u32[slot], phase[slot]);
            phase[slot] ^= 1u;
            acc ^= smem_dst[slot][0].x;
            hal::cluster_barrier();
        }
    }

    if (tid == 0u) hal::prevent_dce_u32(acc, sink);
}

// ============================================================================
// Tier 1: Peer NVLink Push Write vs Pull Read & Hopper NVLS `multimem`
// ============================================================================

template <bool IsPushWrite>
__global__ void probe_ptx_peer_nvlink_bw_kernel(
    const uint4* __restrict__ local_or_peer_src,
    uint4* __restrict__ peer_or_local_dst,
    size_t n_vec4, uint32_t* sink) {
    const size_t idx = hal::global_thread_id();
    const size_t step = hal::total_grid_threads();
    uint32_t acc = 0u;

    for (size_t i = idx; i < n_vec4; i += step) {
        if constexpr (IsPushWrite) {
            const uint4 v = local_or_peer_src[i];
            hal::st_relaxed_sys_v4(peer_or_local_dst + i, v);
        } else {
            const uint4 v = hal::ld_relaxed_sys_v4(local_or_peer_src + i);
            peer_or_local_dst[i] = v;
            acc ^= v.x;
        }
    }
    if constexpr (!IsPushWrite) {
        hal::prevent_dce_u32(acc, sink);
    }
}

template <bool IsLdReduceAddF32>
__global__ void probe_nvls_multimem_kernel(
    float* __restrict__ mc_va, float* __restrict__ local_out, size_t n_floats, uint32_t* sink) {
    const size_t idx = hal::global_thread_id();
    const size_t step = hal::total_grid_threads();
    float acc = 0.0f;

    if constexpr (IsLdReduceAddF32) {
        for (size_t i = idx; i < n_floats; i += step) {
            const float reduced_val = hal::multimem_ld_reduce_add_f32(mc_va + i);
            local_out[i] = reduced_val;
            acc += reduced_val;
        }
    } else {
        const size_t n_vec4 = n_floats / 4;
        for (size_t i = idx; i < n_vec4; i += step) {
            hal::multimem_st_v4_f32(mc_va + i * 4, 1.0f, 2.0f, 3.0f, 4.0f);
        }
    }
    hal::prevent_dce_f32(acc, sink);
}

}  // namespace

JsonValue run_intra_and_nvlink_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher) {
    (void)l2_flusher;
    if (cfg.verbose) {
        std::printf("\n=== [Interconnect 1/2] Cluster DSMEM & Multi-GPU NVLink / NVLS Topology ===\n");
    }

    DeviceBuffer<uint32_t> d_sink(4);
    d_sink.zero();

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    JsonValue out = JsonValue::object();

    // ------------------------------------------------------------------------
    // 1. Tier 0: Hopper / Blackwell GPC Cluster DSMEM SM-to-SM Bandwidth Sweep
    // ------------------------------------------------------------------------
#if !CALIB_BACKEND_METAX_MACA && defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
    if (ctx.supports_cluster_dsmem()) {
        if (cfg.verbose) {
            std::printf("  [Interconnect] Sweeping Cluster DSMEM Ring BW (Cluster = 2..16) ...\n");
        }
        JsonValue dsmem_lut = JsonValue::array();
        const int rounds = cfg.quick_mode ? 256 : 1024;

        if (ctx.supports_tcgen05()) {
#if defined(__CUDACC__)
            CUDA_CHECK(cudaFuncSetAttribute(
                probe_cluster_dsmem_ring_bw_kernel<DsmemRingMode::kPullLoadV4>,
                cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
            CUDA_CHECK(cudaFuncSetAttribute(
                probe_cluster_dsmem_ring_bw_kernel<DsmemRingMode::kPushStoreV4>,
                cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
            CUDA_CHECK(cudaFuncSetAttribute(
                probe_cluster_dsmem_ring_bw_kernel<DsmemRingMode::kBulkAsyncCopy8KB>,
                cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
#else
            CUDA_CHECK(cudaFuncSetAttribute(
                probe_cluster_dsmem_ring_bw_kernel<DsmemRingMode::kPullLoadV4>,
                static_cast<cudaFuncAttribute>(9), 1));
            CUDA_CHECK(cudaFuncSetAttribute(
                probe_cluster_dsmem_ring_bw_kernel<DsmemRingMode::kPushStoreV4>,
                static_cast<cudaFuncAttribute>(9), 1));
            CUDA_CHECK(cudaFuncSetAttribute(
                probe_cluster_dsmem_ring_bw_kernel<DsmemRingMode::kBulkAsyncCopy8KB>,
                static_cast<cudaFuncAttribute>(9), 1));
#endif
        }

        for (unsigned int c_sz : {2u, 4u, 8u, 16u}) {
            if (c_sz > 8u && !ctx.supports_tcgen05()) continue;
            const unsigned int grid_ctas = (static_cast<unsigned int>(ctx.sm_count()) / c_sz) * c_sz;
            if (grid_ctas == 0u) continue;

            cudaLaunchConfig_t lcfg{};
            lcfg.gridDim = dim3(grid_ctas, 1, 1);
            lcfg.blockDim = dim3(256, 1, 1);
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeClusterDimension;
            attr.val.clusterDim = {c_sz, 1u, 1u};
            lcfg.attrs = &attr;
            lcfg.numAttrs = 1;

            const double total_bytes = static_cast<double>(grid_ctas) * rounds * 8192.0;

            if (c_sz > 8u) {
                cudaError_t probe_err = cudaLaunchKernelEx(
                    &lcfg, probe_cluster_dsmem_ring_bw_kernel<DsmemRingMode::kPullLoadV4>,
                    1, d_sink.data());
                if (probe_err != cudaSuccess) {
                    if (cfg.verbose) {
                        std::printf("  [Interconnect] Skipping Cluster=%u DSMEM (%s)\n",
                                    c_sz, cudaGetErrorString(probe_err));
                    }
                    cudaGetLastError();
                    continue;
                }
                CUDA_CHECK(cudaDeviceSynchronize());
            }

            auto run_dsmem_mode = [&](auto mode_tag) -> double {
                constexpr DsmemRingMode M = decltype(mode_tag)::value;
                auto st = run_calibrated_metric(cfg, [&]() -> double {
                    CUDA_CHECK(cudaEventRecord(ev0));
                    CUDA_CHECK(cudaLaunchKernelEx(
                        &lcfg, probe_cluster_dsmem_ring_bw_kernel<M>, rounds, d_sink.data()));
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    return (ms > 0.0f) ? (total_bytes / (ms * 1e-3)) * 1e-9 : 0.0;
                });
                return st.median;
            };

            JsonValue row = JsonValue::object();
            row["cluster_size"] = c_sz;
            row["pull_ld_shared_cluster_gbps"] =
                run_dsmem_mode(std::integral_constant<DsmemRingMode, DsmemRingMode::kPullLoadV4>{});
            row["push_st_shared_cluster_gbps"] =
                run_dsmem_mode(std::integral_constant<DsmemRingMode, DsmemRingMode::kPushStoreV4>{});
            row["bulk_async_smem_to_dsmem_gbps"] =
                run_dsmem_mode(std::integral_constant<DsmemRingMode, DsmemRingMode::kBulkAsyncCopy8KB>{});
            dsmem_lut.push_back(std::move(row));
        }
        out["tier0_hopper_cluster_dsmem_ring"] = std::move(dsmem_lut);
    }
#endif

    // ------------------------------------------------------------------------
    // 2. Tier 1: Multi-GPU NVLink / PCIe Peer Matrix & PTX Direct RDMA Scaling
    // ------------------------------------------------------------------------
    int num_gpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&num_gpus));
    out["detected_gpu_count"] = num_gpus;

    if (num_gpus >= 2) {
        const int peer_dev = (ctx.device_id == 0) ? 1 : 0;
        int can_p2p = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_p2p, ctx.device_id, peer_dev));

        JsonValue nvlink = JsonValue::object();
        nvlink["primary_device"] = ctx.device_id;
        nvlink["peer_device"] = peer_dev;
        nvlink["p2p_capable"] = (can_p2p != 0);

        if (can_p2p) {
            if (cfg.verbose) {
                std::printf("  [Interconnect] Probing Multi-GPU P2P (GPU %d <-> GPU %d) CE & PTX Push/Pull ...\n",
                            ctx.device_id, peer_dev);
            }
            cudaError_t p_err0 = cudaDeviceEnablePeerAccess(peer_dev, 0);
            if (p_err0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            CUDA_CHECK(cudaSetDevice(peer_dev));
            cudaError_t p_err1 = cudaDeviceEnablePeerAccess(ctx.device_id, 0);
            if (p_err1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();

            const size_t p2p_bytes = ctx.supports_tcgen05()
                ? (cfg.quick_mode ? (128ull << 20) : (512ull << 20))
                : (cfg.quick_mode ? (64ull << 20) : (128ull << 20));
            uint4* d_peer_buf = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_peer_buf), p2p_bytes));
            CUDA_CHECK(cudaMemset(d_peer_buf, 0, p2p_bytes));

            cudaStream_t s_peer_rev;
            CUDA_CHECK(cudaStreamCreateWithFlags(&s_peer_rev, cudaStreamNonBlocking));

            CUDA_CHECK(cudaSetDevice(ctx.device_id));
            DeviceBuffer<uint4> d_local_buf(p2p_bytes / sizeof(uint4));
            d_local_buf.zero();

            cudaStream_t s_fwd;
            CUDA_CHECK(cudaStreamCreateWithFlags(&s_fwd, cudaStreamNonBlocking));

            auto ce_uni_st = run_calibrated_metric(cfg, [&]() -> double {
                CUDA_CHECK(cudaEventRecord(ev0, s_fwd));
                CUDA_CHECK(cudaMemcpyPeerAsync(
                    d_peer_buf, peer_dev, d_local_buf.data(), ctx.device_id, p2p_bytes, s_fwd));
                CUDA_CHECK(cudaEventRecord(ev1, s_fwd));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (ms > 0.0f) ? (static_cast<double>(p2p_bytes) / (ms * 1e-3)) * 1e-9 : 0.0;
            });

            auto ce_bi_st = run_calibrated_metric(cfg, [&]() -> double {
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0, 0));
                CUDA_CHECK(cudaMemcpyPeerAsync(
                    d_peer_buf, peer_dev, d_local_buf.data(), ctx.device_id, p2p_bytes, s_fwd));
                CUDA_CHECK(cudaSetDevice(peer_dev));
                CUDA_CHECK(cudaMemcpyPeerAsync(
                    d_local_buf.data(), ctx.device_id, d_peer_buf, peer_dev, p2p_bytes, s_peer_rev));
                CUDA_CHECK(cudaStreamSynchronize(s_peer_rev));
                CUDA_CHECK(cudaSetDevice(ctx.device_id));
                CUDA_CHECK(cudaStreamSynchronize(s_fwd));
                CUDA_CHECK(cudaEventRecord(ev1, 0));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (ms > 0.0f) ? (2.0 * static_cast<double>(p2p_bytes) / (ms * 1e-3)) * 1e-9 : 0.0;
            });

            nvlink["ce_p2p_unidirectional_gbps"] = ce_uni_st.median;
            nvlink["ce_p2p_bidirectional_total_gbps"] = ce_bi_st.median;

            JsonValue sm_scale_lut = JsonValue::array();
            const size_t n_vec4 = p2p_bytes / sizeof(uint4);
            for (int sms : {1, 2, 4, 8, 16, 32, 64, 128, ctx.sm_count()}) {
                if (sms > ctx.sm_count()) continue;
                auto run_ptx_p2p = [&](auto push_tag) -> double {
                    constexpr bool Push = decltype(push_tag)::value;
                    auto st = run_calibrated_metric(cfg, [&]() -> double {
                        CUDA_CHECK(cudaEventRecord(ev0, s_fwd));
                        if constexpr (Push) {
                            probe_ptx_peer_nvlink_bw_kernel<true><<<sms, 256, 0, s_fwd>>>(
                                d_local_buf.data(), d_peer_buf, n_vec4, d_sink.data());
                        } else {
                            probe_ptx_peer_nvlink_bw_kernel<false><<<sms, 256, 0, s_fwd>>>(
                                d_peer_buf, d_local_buf.data(), n_vec4, d_sink.data());
                        }
                        CUDA_CHECK(cudaEventRecord(ev1, s_fwd));
                        CUDA_CHECK(cudaEventSynchronize(ev1));
                        float ms = 0.0f;
                        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                        return (ms > 0.0f) ? (static_cast<double>(p2p_bytes) / (ms * 1e-3)) * 1e-9 : 0.0;
                    });
                    return st.median;
                };

                JsonValue row = JsonValue::object();
                row["active_sms"] = sms;
                row["ptx_push_st_sys_gbps"] = run_ptx_p2p(std::true_type{});
                row["ptx_pull_ld_sys_gbps"] = run_ptx_p2p(std::false_type{});
                sm_scale_lut.push_back(std::move(row));
            }
            nvlink["ptx_peer_sm_scaling_sweep"] = std::move(sm_scale_lut);

            CUDA_CHECK(cudaStreamDestroy(s_fwd));
            CUDA_CHECK(cudaSetDevice(peer_dev));
            CUDA_CHECK(cudaStreamDestroy(s_peer_rev));
            CUDA_CHECK(cudaFree(d_peer_buf));
            CUDA_CHECK(cudaSetDevice(ctx.device_id));
        }

        // Hopper / Blackwell NVLS `multimem` In-Switch Reduction & Multicast Probe (via dynamic libcuda.so.1)
#if CALIB_HAS_CUDA_DRV && defined(CUDA_VERSION) && (CUDA_VERSION >= 12010)
        if (ctx.supports_nvls_multimem()) {
            void* drv = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (drv) {
                using CuMulticastCreateFn = decltype(&cuMulticastCreate);
                using CuMulticastAddDeviceFn = decltype(&cuMulticastAddDevice);
                using CuMulticastBindMemFn = decltype(&cuMulticastBindMem);
                using CuMemCreateFn = decltype(&cuMemCreate);
                using CuMemAddressReserveFn = decltype(&cuMemAddressReserve);
                using CuMemMapFn = decltype(&cuMemMap);
                using CuMemSetAccessFn = decltype(&cuMemSetAccess);
                using CuMemUnmapFn = decltype(&cuMemUnmap);
                using CuMemReleaseFn = decltype(&cuMemRelease);
                using CuMemAddressFreeFn = decltype(&cuMemAddressFree);

                auto fn_mc_create = reinterpret_cast<CuMulticastCreateFn>(dlsym(drv, "cuMulticastCreate"));
                auto fn_mc_add_dev = reinterpret_cast<CuMulticastAddDeviceFn>(dlsym(drv, "cuMulticastAddDevice"));
                auto fn_mc_bind = reinterpret_cast<CuMulticastBindMemFn>(dlsym(drv, "cuMulticastBindMem"));
                auto fn_mem_create = reinterpret_cast<CuMemCreateFn>(dlsym(drv, "cuMemCreate"));
                auto fn_va_reserve = reinterpret_cast<CuMemAddressReserveFn>(dlsym(drv, "cuMemAddressReserve"));
                auto fn_mem_map = reinterpret_cast<CuMemMapFn>(dlsym(drv, "cuMemMap"));
                auto fn_set_access = reinterpret_cast<CuMemSetAccessFn>(dlsym(drv, "cuMemSetAccess"));
                auto fn_mem_unmap = reinterpret_cast<CuMemUnmapFn>(dlsym(drv, "cuMemUnmap"));
                auto fn_mem_release = reinterpret_cast<CuMemReleaseFn>(dlsym(drv, "cuMemRelease"));
                auto fn_va_free = reinterpret_cast<CuMemAddressFreeFn>(dlsym(drv, "cuMemAddressFree"));

                if (fn_mc_create && fn_mc_add_dev && fn_mc_bind && fn_mem_create &&
                    fn_va_reserve && fn_mem_map && fn_set_access && fn_mem_unmap &&
                    fn_mem_release && fn_va_free) {
                    const size_t mc_bytes = 64ull << 20;
                    CUmulticastObjectProp mc_prop{};
                    mc_prop.numDevices = 2;
                    mc_prop.size = mc_bytes;
                    mc_prop.handleTypes = CU_MEM_HANDLE_TYPE_NONE;

                    CUmemGenericAllocationHandle mc_handle = 0;
                    if (fn_mc_create(&mc_handle, &mc_prop) == CUDA_SUCCESS) {
                        int devs[2] = {ctx.device_id, peer_dev};
                        CUmemGenericAllocationHandle phys_handles[2] = {0, 0};
                        bool bind_ok = true;

                        for (int idx = 0; idx < 2; ++idx) {
                            if (fn_mc_add_dev(mc_handle, devs[idx]) != CUDA_SUCCESS) {
                                bind_ok = false;
                                break;
                            }
                        }
                        for (int idx = 0; idx < 2 && bind_ok; ++idx) {
                            CUmemAllocationProp aprop{};
                            aprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
                            aprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                            aprop.location.id = devs[idx];
                            if (fn_mem_create(&phys_handles[idx], mc_bytes, &aprop, 0) != CUDA_SUCCESS ||
                                fn_mc_bind(mc_handle, 0, phys_handles[idx], 0, mc_bytes, 0) != CUDA_SUCCESS) {
                                bind_ok = false;
                            }
                        }

                        CUdeviceptr mc_va = 0;
                        if (bind_ok &&
                            fn_va_reserve(&mc_va, mc_bytes, 2ull << 20, 0, 0) == CUDA_SUCCESS &&
                            fn_mem_map(mc_va, mc_bytes, 0, mc_handle, 0) == CUDA_SUCCESS) {
                            CUmemAccessDesc adesc{};
                            adesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                            adesc.location.id = ctx.device_id;
                            adesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                            if (fn_set_access(mc_va, mc_bytes, &adesc, 1) == CUDA_SUCCESS) {
                                if (cfg.verbose) {
                                    std::printf("  [Interconnect] Probing Hopper NVLS PTX multimem.ld_reduce & multimem.st ...\n");
                                }
                                DeviceBuffer<float> d_mc_out(mc_bytes / sizeof(float));
                                const size_t n_fl = mc_bytes / sizeof(float);

                                auto measure_mc = [&](auto ld_red_tag) -> double {
                                    constexpr bool LR = decltype(ld_red_tag)::value;
                                    auto st = run_calibrated_metric(cfg, [&]() -> double {
                                        CUDA_CHECK(cudaEventRecord(ev0));
                                        probe_nvls_multimem_kernel<LR><<<ctx.sm_count(), 256>>>(
                                            reinterpret_cast<float*>(mc_va), d_mc_out.data(), n_fl, d_sink.data());
                                        CUDA_CHECK(cudaEventRecord(ev1));
                                        CUDA_CHECK(cudaEventSynchronize(ev1));
                                        float ms = 0.0f;
                                        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                                        return (ms > 0.0f) ? (static_cast<double>(mc_bytes) / (ms * 1e-3)) * 1e-9 : 0.0;
                                    });
                                    return st.median;
                                };

                                JsonValue nvls = JsonValue::object();
                                nvls["nvls_supported"] = true;
                                nvls["multimem_ld_reduce_add_f32_algbw_gbps"] = measure_mc(std::true_type{});
                                nvls["multimem_st_broadcast_v4_f32_algbw_gbps"] = measure_mc(std::false_type{});
                                nvlink["hopper_nvls_multimem"] = std::move(nvls);
                            }
                            fn_mem_unmap(mc_va, mc_bytes);
                            fn_va_free(mc_va, mc_bytes);
                        }
                        for (int idx = 0; idx < 2; ++idx) {
                            if (phys_handles[idx]) fn_mem_release(phys_handles[idx]);
                        }
                        fn_mem_release(mc_handle);
                    }
                }
                dlclose(drv);
            }
        }
#endif
        out["tier1_nvlink_p2p_and_nvls"] = std::move(nvlink);
    } else {
        // Ensure template instantiation of PTX peer & NVLS kernels for static ISA verification
        if (ctx.sm_count() < 0) {
            probe_ptx_peer_nvlink_bw_kernel<true><<<1, hal::kWaveSize>>>(nullptr, nullptr, 0, nullptr);
            probe_ptx_peer_nvlink_bw_kernel<false><<<1, hal::kWaveSize>>>(nullptr, nullptr, 0, nullptr);
            probe_nvls_multimem_kernel<true><<<1, hal::kWaveSize>>>(nullptr, nullptr, 0, nullptr);
            probe_nvls_multimem_kernel<false><<<1, hal::kWaveSize>>>(nullptr, nullptr, 0, nullptr);
            probe_cluster_dsmem_ring_bw_kernel<DsmemRingMode::kPullLoadV4><<<1, hal::kWaveSize>>>(0, nullptr);
            probe_cluster_dsmem_ring_bw_kernel<DsmemRingMode::kPushStoreV4><<<1, hal::kWaveSize>>>(0, nullptr);
            probe_cluster_dsmem_ring_bw_kernel<DsmemRingMode::kBulkAsyncCopy8KB><<<1, hal::kWaveSize>>>(0, nullptr);
        }
        out["tier1_nvlink_note"] = "Single GPU detected; run on multi-GPU node to populate NVLink P2P & NVLS matrices.";
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return out;
}

}  // namespace interconnect
}  // namespace gpucalib
