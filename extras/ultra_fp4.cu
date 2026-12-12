// nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -Iinclude extras/ultra_fp4.cu -o ultra_fp4
// Register/TMEM and shared-memory microbenchmark only. No global operand streaming.
#include "hal/hal_common.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <type_traits>

using namespace gpucalib;

template<int K>
__device__ __forceinline__ uint64_t smem_desc(const uint32_t* base) {
    // SM103 K96 uses absolute address mode for the trailing 32 K elements.
    // Match CuTe SM103 MMA_Traits/mma_unpack in mma_traits_sm100.hpp.
    const uint32_t leading = K == 96 ? hal::cvta_smem_u32(base + 8) : 16;
    return hal::make_tcgen05_smem_desc(base, leading, 1024, hal::Tcgen05SmemSwizzle::k128B)
           | (K == 96 ? 1ull << 52 : 0ull);
}

struct Result { uint64_t cycles; float first; unsigned errors; };

template<int K, int N, bool Drain, bool Verify, int Group>
__global__ void mma_kernel(int iters, Result* out) {
    alignas(1024) __shared__ uint32_t a[128 * 32];
    alignas(1024) __shared__ uint32_t b[N * 32];
    __shared__ uint32_t base;
    alignas(8) __shared__ uint64_t barrier;
    const unsigned t = threadIdx.x;
    const bool issuer = Group == 1 || hal::cluster_ctaid_x() == 0;
    auto sync = []() {
        if constexpr (Group == 2) hal::cluster_barrier();
        else __syncthreads();
    };
    const unsigned bar = hal::cvta_smem_u32(&barrier);
    for (unsigned j=t; j<128*32; j+=128) a[j] = 0x22222222u;
    for (unsigned j=t; j<N*32; j+=128) b[j] = 0x22222222u;
    hal::fence_proxy_async_shared();
    if (!t) hal::mbarrier_init(bar, 1);
    if (t < 32) {
        if constexpr (Group == 1) {
            hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(&base), 512);
            hal::tcgen05_relinquish_alloc_permit_1sm();
        } else {
            hal::tcgen05_alloc_2sm(hal::cvta_smem_u32(&base), 512);
            hal::tcgen05_relinquish_alloc_permit_2sm();
        }
    }
    sync();
    const unsigned tile = base;
    const unsigned lane_tile = hal::tcgen05_tmem_warp_addr(tile, t / 32);
    // UE4M3 unity in all scale factor lanes for both K sizes, no uninitialized TMEM.
    constexpr unsigned sf = 0x38383838u;
    hal::tcgen05_fence_after_thread_sync();
    for (int j=0; j<16; j+=4) {
        hal::tcgen05_st_32x32b_x4(lane_tile + 256 + j, sf, sf, sf, sf);
        hal::tcgen05_st_32x32b_x4(lane_tile + 320 + j, sf, sf, sf, sf);
    }
    hal::tcgen05_wait_st();
    hal::tcgen05_fence_before_thread_sync();
    sync();
    if (issuer && t==0) {
        unsigned phase=0;
        const auto da = smem_desc<K>(a), db = smem_desc<K>(b);
        const auto idesc = hal::make_tcgen05_mx_instr_desc(1,1,128 * Group,N) | (K==96 ? 1u<<31 : 0u);
        hal::tcgen05_fence_after_thread_sync();
        auto issue = [&](int accumulate) {
            if constexpr (Group == 1)
                hal::tcgen05_mma_mxf4nvf4_1sm(tile,da,db,idesc,tile+256,tile+320,accumulate);
            else
                hal::tcgen05_mma_mxf4nvf4_2sm(tile,da,db,idesc,tile+256,tile+320,accumulate);
        };
        auto drain = [&]() {
            if constexpr (Group == 1) hal::tcgen05_commit_mbar_1sm(bar);
            else hal::tcgen05_commit_mbar_2sm(hal::mapa_shared_cluster(bar,0));
            hal::mbarrier_wait_parity(bar,phase);
            phase ^= 1u;
        };
        issue(0);
        drain();
        const uint64_t start = hal::read_clock64();
        if constexpr (!Verify) {
            #pragma unroll 1
            for (int i=0; i<iters; ++i) {
                #pragma unroll
                for (int j=0; j<32; ++j) {
                    issue(1);
                    if constexpr (Drain) drain();
                }
            }
            if constexpr (!Drain) drain();
        }
        const uint64_t finish = hal::read_clock64();
        hal::tcgen05_fence_before_thread_sync();
        out[blockIdx.x].cycles = finish - start;
    }
    sync();
    if constexpr (Verify) {
        hal::tcgen05_fence_after_thread_sync();
        unsigned bad = 0;
        #pragma unroll 1
        for (int col=0; col<N; col+=4) {
            uint32_t v[4];
            hal::tcgen05_ld_32x32b_x4(v, lane_tile + col);
            hal::tcgen05_wait_ld();
            for (int j=0; j<4; ++j) bad += __uint_as_float(v[j]) != float(K);
            if (!t && !col) out[blockIdx.x].first = __uint_as_float(v[0]);
        }
        if (bad) atomicAdd(&out[blockIdx.x].errors,bad);
        hal::tcgen05_fence_before_thread_sync();
    }
    sync();
    if (t<32) {
        if constexpr (Group == 1) hal::tcgen05_dealloc_1sm(tile,512);
        else hal::tcgen05_dealloc_2sm(tile,512);
    }
}

template<int K, int N, int Group = 1>
bool measure(int sms, int reps) {
    DeviceBuffer<Result> d(sms);
    d.zero();
    Result r{};
    auto fetch = [&]() {
        CUDA_CHECK(cudaMemcpy(&r,d.data(),sizeof(r),cudaMemcpyDeviceToHost));
        return double(r.cycles);
    };
    auto launch = [&](auto mode, auto check, int blocks, int iters) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim=dim3(blocks);
        cfg.blockDim=dim3(128);
        cudaLaunchAttribute attr{};
        if constexpr (Group==2) {
            attr.id = cudaLaunchAttributeClusterDimension;
            attr.val.clusterDim={2,1,1};
            cfg.attrs=&attr;
            cfg.numAttrs=1;
        }
        CUDA_CHECK(cudaLaunchKernelEx(&cfg,
              mma_kernel<K,N,decltype(mode)::value,decltype(check)::value,Group>,iters,d.data()));
    };
    constexpr std::true_type yes{};
    constexpr std::false_type no{};
    launch(no,yes,sms,0);
    std::vector<Result> results(sms);
    CUDA_CHECK(cudaMemcpy(results.data(),d.data(),sms*sizeof(Result),cudaMemcpyDeviceToHost));
    unsigned errors=0;
    for (const auto& sample : results) errors+=sample.errors;
    std::fprintf(stderr,"M=%d K=%d N=%d sample=%g expected=%d errors=%u/%d\n",128*Group,K,N,results[0].first,K,errors,128*N*sms);
    if (errors) return false;
    cudaEvent_t start, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    auto run = [&](int iters,int mode) -> double {
        if (mode==0) {
            launch(no,no,Group,iters);
            return fetch();
        }
        if (mode==1) {
            launch(yes,no,Group,iters);
            return fetch();
        }
        CUDA_CHECK(cudaEventRecord(start));
        launch(no,no,sms,iters);
        CUDA_CHECK(cudaEventRecord(end));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));
        return ms;
    };
    for (int mode=0; mode<3; ++mode) {
        const int lo = mode==2 ? 512 : 16, hi = mode==2 ? 4096 : 128;
        const double count = 32.0*(hi-lo);
        const double ops = 2.0*128*N*K;
        for(int i=-2; i<reps; ++i) {
            const double x=run(lo,mode);
            const double y=run(hi,mode);
            if(i<0) continue;
            const char* label = mode==0 ? "ops_per_cycle_sm" : mode==1 ? "cycles_per_mma_commit_wait" : "chip_tflops";
            const double value = mode==0 ? ops*count/(y-x) : mode==1 ? (y-x)/count : ops*count*sms*1e-9/(y-x);
            if(y<=x) return false;
            std::printf("%d,%d,%d,%d,%d,%s,%d,%d,%s,%.9g,%.9g,%.9g\n",
                        i,sms,Group*128,N,K,label,lo,hi,mode==2?"ms":"cycles",x,y,value);
        }
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
    return true;
}

int main(int argc,char** argv) {
    const int reps=argc==2?std::atoi(argv[1]):15;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    if(prop.major!=10 || prop.minor!=3 || reps<1) return 2;
    std::fprintf(stderr,"%s pci=%04x:%02x:%02x sms=%d\n",prop.name,prop.pciDomainID,prop.pciBusID,prop.pciDeviceID,prop.multiProcessorCount);
    std::puts("sample,sms,m,n,k,metric,iters_lo,iters_hi,time_unit,t_lo,t_hi,value");
    bool ok=measure<64,128>(prop.multiProcessorCount,reps);
    ok &= measure<96,128>(prop.multiProcessorCount,reps);
    ok &= measure<64,256>(prop.multiProcessorCount,reps);
    ok &= measure<96,256>(prop.multiProcessorCount,reps);
    ok &= measure<64,256,2>(prop.multiProcessorCount,reps);
    ok &= measure<96,256,2>(prop.multiProcessorCount,reps);
    ok &= measure<64,64>(prop.multiProcessorCount,reps);
    ok &= measure<96,64>(prop.multiProcessorCount,reps);
    ok &= measure<64,32>(prop.multiProcessorCount,reps);
    ok &= measure<96,32>(prop.multiProcessorCount,reps);
    ok &= measure<64,16>(prop.multiProcessorCount,reps);
    ok &= measure<96,16>(prop.multiProcessorCount,reps);
    return ok?0:1;
}
