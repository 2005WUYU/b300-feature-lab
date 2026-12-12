// nvcc -O3 -arch=sm_103a extras/hbm.cu -o hbm
// Batched cold-streaming useful throughput, separate from single-launch probes.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#define RT(x) do { auto e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"%d %s: %s\n",__LINE__,#x,cudaGetErrorString(e_)); exit(1);} }while(0)
__global__ void populate(uint4 *x,int n){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
        x[i]=make_uint4(i,1234567u+3u*i,111u+7u*i,0x9e3779b9u*i);
}
template<int Lanes, bool Copy>
__global__ void bench(const uint4* __restrict__ src, uint4* __restrict__ dst,int n,unsigned *digest){
    unsigned acc=0;
    int gid=blockIdx.x*blockDim.x+threadIdx.x;
    int step=blockDim.x*gridDim.x;
    for(int i=gid;i<n;i+=step*Lanes) {
        uint4 reg[Lanes];
        #pragma unroll
        for(int j=0;j<Lanes;j++){
            if(i+j*step<n)reg[j]=src[i+j*step];
        }
        #pragma unroll
        for(int j=0;j<Lanes;j++){
            if(i+j*step<n){
                uint4 v=reg[j];
                if(Copy)dst[i+j*step]=v;
                else acc+=v.x+v.y+v.z+v.w;
            }
        }
    }
    if(!Copy)digest[gid]=acc;
}
int main(int argc,char**argv){
    if(argc!=2)return 1;
    int gpu=atoi(argv[1]);RT(cudaSetDevice(gpu));cudaDeviceProp p;RT(cudaGetDeviceProperties(&p,gpu));
    int blocks=p.multiProcessorCount*8,threads=256,nt=blocks*threads;
    constexpr int bytes=384<<20,n=bytes/16;
    uint4 *a,*b; unsigned* d; RT(cudaMalloc(&a,bytes)); RT(cudaMalloc(&b,bytes)); RT(cudaMalloc(&d,nt*4));
    populate<<<blocks,threads>>>(a,n);RT(cudaMemset(b,0,bytes));RT(cudaDeviceSynchronize());
    cudaEvent_t t0,t1; RT(cudaEventCreate(&t0));RT(cudaEventCreate(&t1));
    puts("gpu,operation,unroll,bytes_per_buffer,round,repetitions,ms,GBps,errors");
    for(int copy=0;copy<2;copy++)for(int unroll:{1,4,8}){
        if(copy)RT(cudaMemset(b,0,bytes));
        auto once=[&](){
#define RUN(L) if(unroll==L){if(copy)bench<L,true><<<blocks,threads>>>(a,b,n,d);else bench<L,false><<<blocks,threads>>>(a,b,n,d);}
            RUN(1) RUN(4) RUN(8)
#undef RUN
        };
        for(int j=0;j<6;++j)once();
        std::vector<float> times;
        int reps=32;
        for(int r=0;r<15;r++){
            RT(cudaEventRecord(t0)); for(int k=0;k<reps;k++)once(); RT(cudaEventRecord(t1));
            RT(cudaEventSynchronize(t1)); float ms;RT(cudaEventElapsedTime(&ms,t0,t1));times.push_back(ms);
        }
        int errors=0;
        if(copy){
            std::vector<uint4> check(n); RT(cudaMemcpy(check.data(),b,bytes,cudaMemcpyDeviceToHost));
            for(int i=0;i<n;++i){const auto& v=check[i];errors+=v.x!=i||v.y!=1234567u+3u*i||v.z!=111u+7u*i||v.w!=0x9e3779b9u*i;}
        }else{
            std::vector<unsigned> actual(nt),expected(nt);
            RT(cudaMemcpy(actual.data(),d,nt*4,cudaMemcpyDeviceToHost));
            for(int i=0;i<n;++i)expected[i%nt]+=i+1234567u+3u*i+111u+7u*i+0x9e3779b9u*i;
            for(int i=0;i<nt;++i)errors+=actual[i]!=expected[i];
        }
        for(int r=0;r<15;++r)printf("%d,%s,%d,%d,%d,%d,%.8f,%.6f,%d\n",gpu,copy?"copy_RW":"read",unroll,bytes,r,reps,times[r],double(bytes)*reps*(copy+1)/1e6/times[r],errors);
        if(errors)return 3;
    }
}
