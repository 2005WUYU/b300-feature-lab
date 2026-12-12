#pragma once
#include "hal/hal_common.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>
#include <cstring>
#include <type_traits>
using namespace gpucalib;
using u32 = uint32_t;
using u64 = uint64_t;
#define DEV __device__ __forceinline__
template <int G> DEV void sync_teams() {
    if constexpr (G == 1)
        __syncthreads();
    else
        hal::cluster_barrier();
}
template <int G> DEV bool primary() { return G == 1 || hal::cluster_ctaid_x() == 0; }
template <int G> DEV void get_tile(u32 *p, u32 cols = 512, bool permit = true) {
    if (threadIdx.x < 32) {
        if constexpr (G == 1) {
            hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(p), cols);
            if (permit)
                hal::tcgen05_relinquish_alloc_permit_1sm();
        } else {
            hal::tcgen05_alloc_2sm(hal::cvta_smem_u32(p), cols);
            if (permit)
                hal::tcgen05_relinquish_alloc_permit_2sm();
        }
    }
    sync_teams<G>();
}
template <int G> DEV void free_tile(u32 base, u32 cols = 512) {
    sync_teams<G>();
    if (threadIdx.x < 32) {
        if constexpr (G == 1)
            hal::tcgen05_dealloc_1sm(base, cols);
        else
            hal::tcgen05_dealloc_2sm(base, cols);
    }
}
template <int G> DEV void flush_mma(u32 bar, u32 &phase) {
    if constexpr (G == 1)
        hal::tcgen05_commit_mbar_1sm(bar);
    else
        hal::tcgen05_commit_mbar_2sm(hal::mapa_shared_cluster(bar, 0));
    hal::mbarrier_wait_parity(bar, phase);
    phase ^= 1;
}
DEV u64 descriptor(u32 *p, bool k96 = false) {
    return hal::make_tcgen05_smem_desc(p, k96 ? hal::cvta_smem_u32(p + 8) : 16, 1024,
                                       hal::Tcgen05SmemSwizzle::k128B) |
           (k96 ? (1ull << 52) : 0);
}
template <int G, class F, class... A> void launch(F f, int blocks, int threads, A... a) {
    cudaLaunchConfig_t cfg{};
    cfg.blockDim = dim3(threads);
    cfg.gridDim = dim3(blocks);
    cudaLaunchAttribute attr{};
    if constexpr (G == 2) {
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {2, 1, 1};
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, f, a...));
}
inline int device() {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    std::fprintf(stderr, "gpu=%s pci=%04x:%02x:%02x sms=%d\n", p.name, p.pciDomainID, p.pciBusID,
                 p.pciDeviceID, p.multiProcessorCount);
    if (p.major != 10 || p.minor != 3 || p.multiProcessorCount != 148)
        std::exit(2);
    return p.multiProcessorCount;
}
struct Timer {
    cudaEvent_t a, b;
    Timer() {
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
    }
    ~Timer() {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    template <class F> double measure(F f) {
        CUDA_CHECK(cudaEventRecord(a));
        f();
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float x;
        CUDA_CHECK(cudaEventElapsedTime(&x, a, b));
        return x;
    }
};
DEV bool elected() {
    u32 x;
    asm volatile("{.reg .pred p; elect.sync _|p, 0xffffffff; selp.b32 %0,1,0,p;}" : "=r"(x));
    return x != 0;
}
template <int G> DEV void notify_group(u32 bar) {
    if constexpr (G == 1)
        hal::tcgen05_commit_mbar_1sm(bar);
    else
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::"
                     "cluster.b64 [%0],%1;" ::"r"(bar),
                     "h"(uint16_t(3))
                     : "memory");
}
