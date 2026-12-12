// nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -Iinclude extras/round_fp4.cu -o round_fp4
// The PTX .rs x4 operation lowers to a pair of F2FP.*.RS on CUDA 13.0.
// Timing includes the dependency from the packed result into the next entropy operand.
#include "hal/hal_common.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
using namespace gpucalib;

__device__ __forceinline__ unsigned short round4(float a, float b, float c, float d, unsigned rnd) {
    unsigned short out;
    asm volatile("cvt.rs.satfinite.e2m1x4.f32 %0, {%1,%2,%3,%4}, %5;"
                 : "=h"(out) : "f"(a), "f"(b), "f"(c), "f"(d), "r"(rnd));
    return out;
}

__global__ void midpoint(unsigned short* out,float x) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    // 65536 distinct seeds: odd-multiply permutation modulo 2^32.
    out[t] = round4(x,x,x,x,t*0x9e3779b9u + 0x31415926u);
}

template<int ILP>
__global__ void rs_kernel(int iters, float x, unsigned seed, unsigned *sink, uint64_t *cycles) {
    const unsigned t=threadIdx.x;
    unsigned r[ILP];
    #pragma unroll
    for(int j=0; j<ILP; ++j) r[j]=seed+0x9e3779b9u*(t*ILP+j);
    const float a=x+t*1e-5f, b=x+0.12f,c=x-0.29f,d=x+1.3f;
    __syncthreads();
    auto start = hal::read_clock64();
    #pragma unroll 1
    for (int i=0; i<iters; ++i) {
        #pragma unroll
        for (int k=0;k<128/ILP;k++) {
            #pragma unroll
            for (int j=0; j<ILP; j++) r[j]=round4(a,b,c,d,r[j]);
        }
    }
    auto end = hal::read_clock64();
    if (!(t%32)) {
        cycles[t/32*2]=start;
        cycles[t/32*2+1]=end;
    }
    #pragma unroll
    for(int j=0;j<ILP;j++) sink[t*ILP+j]=r[j];
}

template<int ILP>
void measure(int warps, int reps) {
    DeviceBuffer<unsigned> sink(warps*32*ILP);
    DeviceBuffer<uint64_t> clk(warps*2);
    auto run=[&](int n) {
        rs_kernel<ILP><<<1,warps*32>>>(n,1.25f,0x12345678u,sink.data(),clk.data());
        uint64_t c[64];
        CUDA_CHECK(cudaMemcpy(c,clk.data(),warps*2*sizeof(uint64_t),cudaMemcpyDeviceToHost));
        uint64_t lo=c[0], hi=c[1];
        for (int w=1;w<warps;w++) {
            lo=std::min(lo,c[2*w]);
            hi=std::max(hi,c[2*w+1]);
        }
        return double(hi-lo);
    };
    for(int i=-2;i<reps;i++){
        const double a=run(16),b=run(128);
        if (i<0) continue;
        if (b<=a) std::exit(3);
        const double n=(128-16)*128.0;
        const double metric=ILP==1?(b-a)/n:warps*32.0*n/(b-a);
        std::printf("%d,%d,%d,%s,16,128,%.9g,%.9g,%.9g\n",i,warps,ILP,
                    ILP==1?"cycles_per_ptx_rs_x4_feedback":"ptx_rs_x4_per_cycle_sm",a,b,metric);
    }
}

int main(int argc,char** argv) {
    const int reps=argc==2?std::atoi(argv[1]):15;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    if(prop.major!=10 || prop.minor!=3 || reps<1) return 2;
    std::fprintf(stderr,"%s pci=%04x:%02x:%02x sms=%d\n",prop.name,prop.pciDomainID,prop.pciBusID,prop.pciDeviceID,prop.multiProcessorCount);
    const int n=65536;
    DeviceBuffer<unsigned short> d(n);
    midpoint<<<n/256,256>>>(d.data(),1.25f);
    std::vector<unsigned short> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(),d.data(),n*sizeof(unsigned short),cudaMemcpyDeviceToHost));
    for(int j=0;j<4;j++) {
        int lo=0,hi=0;
        for(auto v:h){ unsigned bin=(v>>(j*4))&15u; lo+=bin==2; hi+=bin==3; }
        std::fprintf(stderr,"1.25 midpoint, nibble=%d lower_1=%d upper_1.5=%d invalid=%d\n",j,lo,hi,n-lo-hi);
        if(lo+hi!=n || lo<n*0.48 || hi<n*0.48) return 1;
    }
    std::puts("sample,warps,ilp,metric,iters_lo,iters_hi,cycles_lo,cycles_hi,value");
    measure<1>(1,reps);
    measure<8>(4,reps);
    measure<8>(8,reps);
    measure<8>(16,reps);
    measure<8>(32,reps);
}
