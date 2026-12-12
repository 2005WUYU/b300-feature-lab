// nvcc -arch=sm_103a -O3 extras/cas128.cu -o cas128
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
#define RT(x) do { auto e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"%d %s: %s\n",__LINE__,#x,cudaGetErrorString(e_)); exit(1);} }while(0)
struct alignas(16) Pair { unsigned long long lo, hi; };
__device__ __forceinline__ bool equal(Pair a,Pair b){ return a.lo==b.lo && a.hi==b.hi; }
__global__ void chain(Pair* p,int steps,unsigned long long* elapsed){
    Pair q{0,0};unsigned bad=0;
    auto begin=clock64();
    #pragma unroll 1
    for(int i=0;i<steps;i++){
        Pair next{q.lo+1,q.hi+3};
        auto old=atomicCAS(p,q,next);
        bad+=!equal(old,q);
        q=Pair{old.lo+1,old.hi+3};
    }
    if(bad||q.lo!=steps||q.hi!=3*steps) asm volatile("trap;");
    elapsed[0]=clock64()-begin;
}
__global__ void independent(Pair *p,int rounds){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int bad=0;
    for(int j=0;j<rounds;j++) {
        auto t=static_cast<unsigned long long>(j);
        Pair q{t,3*t};
        Pair v=atomicCAS(p+i,q,Pair{t+1,3*t+3});
        bad+=!equal(q,v);
    }
    if(bad) asm volatile("trap;");
}
int main(int argc,char**argv){
    int gpu=argc>1?atoi(argv[1]):0;RT(cudaSetDevice(gpu));
    cudaDeviceProp prop; RT(cudaGetDeviceProperties(&prop,gpu));
    const int blocks=prop.multiProcessorCount*8,n=blocks*256,rounds=128;
    Pair *p;unsigned long long *d;
    RT(cudaMalloc(&p,n*sizeof(Pair)));RT(cudaMalloc(&d,8));
    cudaEvent_t b,e;RT(cudaEventCreate(&b));RT(cudaEventCreate(&e));
    puts("device,trial,low_cycles_512,high_cycles_4096,cycles_per_dep_step,independent_gops,errors");
    for(int r=-3;r<21;r++) {
        auto test=[&](int k){ RT(cudaMemset(p,0,sizeof(Pair)));chain<<<1,1>>>(p,k,d);
            unsigned long long v;RT(cudaMemcpy(&v,d,8,cudaMemcpyDeviceToHost));return v;};
        auto low=test(512),high=test(4096); if(high<=low)return 3;
        RT(cudaMemset(p,0,n*sizeof(Pair)));RT(cudaEventRecord(b));
        independent<<<blocks,256>>>(p,rounds);RT(cudaEventRecord(e));RT(cudaEventSynchronize(e));
        float ms;RT(cudaEventElapsedTime(&ms,b,e));
        std::vector<Pair> check(n);RT(cudaMemcpy(check.data(),p,n*sizeof(Pair),cudaMemcpyDeviceToHost));
        int bad=0;for(auto x:check)bad+=(x.lo!=rounds||x.hi!=3*rounds);
        if(r>=0)printf("%d,%d,%llu,%llu,%.6f,%.6f,%d\n",gpu,r,low,high,(high-low)/3584.,double(n)*rounds/1e6/ms,bad);
        if(bad)return 4;
    }
}
