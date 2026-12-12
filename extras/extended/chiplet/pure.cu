// CUDA_VISIBLE_DEVICES=<one card> ./pure 30 [96|32|16]
// The same tc<K,false> kernel can be launched on a caller's stream.
#include "tensor_ops.cuh"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <set>
#include <nvml.h>
using namespace b300_power;
#define OK(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(rc));exit(1);}}while(0)
#define NVOK(x) do{nvmlReturn_t rc=(x);if(rc!=NVML_SUCCESS){fprintf(stderr,"%d %s\n",__LINE__,nvmlErrorString(rc));exit(1);}}while(0)
static tick_t walltime(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();}
template<int K> int run(double seconds){
    constexpr int iters=2048, batch=16;
    cudaDeviceProp prop;OK(cudaGetDeviceProperties(&prop,0));int n=prop.multiProcessorCount;
    fprintf(stderr,"SMs %d bus %02x K %d\n",n,prop.pciBusID,K);
    char bus[32];OK(cudaDeviceGetPCIBusId(bus,sizeof bus,0));
    NVOK(nvmlInit_v2());nvmlDevice_t meter;NVOK(nvmlDeviceGetHandleByPciBusId_v2(bus,&meter));
    Sample*d;OK(cudaMalloc(&d,batch*n*sizeof(Sample)));std::vector<Sample> h(batch*n);
    cudaEvent_t a,b;OK(cudaEventCreate(&a));OK(cudaEventCreate(&b));
    OK(cudaFuncSetAttribute(tc<K,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,128<<10));
    auto emit=[&](int count,bool ones){
        OK(cudaEventRecord(a));
        for(int i=0;i<count;i++)tc<K,false><<<n,128,128<<10>>>(iters,d+i*n,Map{},ones);
        OK(cudaGetLastError());OK(cudaEventRecord(b));OK(cudaEventSynchronize(b));
        float ms;OK(cudaEventElapsedTime(&ms,a,b));
        OK(cudaMemcpy(h.data(),d,n*count*sizeof(Sample),cudaMemcpyDeviceToHost));
        for(int i=0;i<n*count;i++)if(h[i].errors||h[i].math_end<=h[i].math_begin){
            fprintf(stderr,"K=%d SM=%d errors=%u ref=%.0f actual=%.0f\n",K,h[i].smid,h[i].errors,h[i].ref,h[i].actual);exit(5);
        }
        return ms;
    };
    emit(1,true);emit(2,false);
    unsigned long long e0,e1;NVOK(nvmlDeviceGetTotalEnergyConsumption(meter,&e0));
    auto start=walltime(),end=start;double sum=0.;int launches=0;
    do{sum+=emit(batch,false);launches+=batch;end=walltime();}while(double(end-start)<seconds*1e9);
    NVOK(nvmlDeviceGetTotalEnergyConsumption(meter,&e1));NVOK(nvmlShutdown());
    puts("bus,K,start_unix_ns,end_unix_ns,start_mj,end_mj,watts,kernels,ms,PF_per_s,errors");
    printf("%s,%d,%llu,%llu,%llu,%llu,%.5f,%d,%.5f,%.6f,0\n",bus,K,start,end,e0,e1,(e1-e0)*1.e6/(end-start),
        launches,sum,double(launches)*n*2*128*256*K*(iters*32+1)/sum/1.e12);
    return 0;
}
int main(int argc,char**argv){
    double seconds=argc>=2?atof(argv[1]):30;int k=argc>=3?atoi(argv[2]):96;
    if(k==96)return run<96>(seconds);
    if(k==32)return run<32>(seconds);
    if(k==16)return run<16>(seconds);
    return 2;
}
