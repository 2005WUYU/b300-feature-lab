// nvcc -O3 -std=c++17 -lineinfo -arch=sm_103a extras/fp64.cu -o fp64
// CUDA_VISIBLE_DEVICES=6 ./fp64 > samples.csv 2> run.log
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstring>
#include <algorithm>
#define CALL(x) do { auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(2);} }while(0)

enum Op { Fma, Div, Sqrt };
constexpr double A=1.000003, B=0.03125, RESET=0.5625;
constexpr int Seeds=17, LatEpochs=128, GridEpochs=8, Lo=8, Hi=24;
__host__ __device__ inline double seed(int i) { return 1.125 + (i % Seeds)*0.015625; }

template<Op op>
__device__ __forceinline__ double step(double v, double a, double b) {
    double y;
    if constexpr(op==Fma) asm volatile("fma.rn.f64 %0,%1,%2,%3;" : "=d"(y) : "d"(v),"d"(a),"d"(b));
    if constexpr(op==Div) asm volatile("div.rn.f64 %0,%1,%2;" : "=d"(y) : "d"(a),"d"(v));
    if constexpr(op==Sqrt) asm volatile("sqrt.rn.f64 %0,%1;" : "=d"(y) : "d"(v));
    return y;
}

template<Op op, int ilp>
__global__ void probe(int n, int epochs, double a, double b, double* out, unsigned long long* ticks) {
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    double x[ilp];
    #pragma unroll
    for(int j=0;j<ilp;j++) x[j]=seed(tid*ilp+j);
    unsigned long long start=0;
    if constexpr(ilp==1) start=clock64();
    // Re-inject a positive offset before SQRT can converge to exactly 1.0.
    // Both step counts use the same code and same number of reinjections.
    #pragma unroll 1
    for(int e=0;e<epochs;e++) {
        #pragma unroll 1
        for(int k=0;k<n;k++){
            #pragma unroll
            for(int j=0;j<ilp;j++) x[j]=step<op>(x[j],a,b);
        }
        #pragma unroll
        for(int j=0;j<ilp;j++) x[j]=__dadd_rn(x[j],RESET);
    }
    if constexpr(ilp==1) {
        if(!(x[0]>0.0)) asm volatile("trap;");
        ticks[0]=clock64()-start;
    }
    #pragma unroll
    for(int j=0;j<ilp;j++) out[tid*ilp+j]=x[j];
}

template<Op op, int ilp>
void run(const char* name, int sms) {
    constexpr int epochs=ilp==1?LatEpochs:GridEpochs;
    const int blocks=ilp==1?1:8*sms, threads=ilp==1?1:128, count=blocks*threads*ilp;
    double *out=nullptr; unsigned long long *ticks=nullptr;
    CALL(cudaMalloc(&out,count*sizeof(double))); CALL(cudaMalloc(&ticks,sizeof(*ticks)));
    cudaEvent_t start,end;
    CALL(cudaEventCreate(&start));CALL(cudaEventCreate(&end));
    std::vector<double> h(count);
    auto sample=[&](int n, bool validate) {
        CALL(cudaEventRecord(start));
        probe<op,ilp><<<blocks,threads>>>(n,epochs,A,B,out,ticks);
        CALL(cudaGetLastError());CALL(cudaEventRecord(end));CALL(cudaEventSynchronize(end));
        float ms=0;CALL(cudaEventElapsedTime(&ms,start,end));
        unsigned long long cyc=0;
        if constexpr(ilp==1) CALL(cudaMemcpy(&cyc,ticks,sizeof(cyc),cudaMemcpyDeviceToHost));
        if(validate) {
            CALL(cudaMemcpy(h.data(),out,count*sizeof(double),cudaMemcpyDeviceToHost));
            double ref[Seeds];
            for(int s=0;s<Seeds;s++) {
                double x=seed(s);
                for(int e=0;e<epochs;e++){
                    for(int k=0;k<n;k++){
                        if constexpr(op==Fma) x=std::fma(x,A,B);
                        if constexpr(op==Div) x=A/x;
                        if constexpr(op==Sqrt) x=std::sqrt(x);
                    }
                    x+=RESET;
                }
                ref[s]=x;
            }
            int errors=0;
            for(int i=0;i<count;i++) errors+=(h[i]!=ref[i%Seeds]);
            fprintf(stderr,"%s ilp=%d n=%d errors=%d/%d\n",name,ilp,n,errors,count);
            if(errors) exit(3);
        }
        return ilp==1?double(cyc):double(ms);
    };
    for(int r=-5;r<31;r++){
        double lo,hi;
        if(r%2){hi=sample(Hi,r==-1);lo=sample(Lo,r==-1);}
        else {lo=sample(Lo,false);hi=sample(Hi,false);}
        if(r<0)continue;
        const double steps=double(count)*epochs*(Hi-Lo);
        if(hi<=lo) exit(4);
        double value=ilp==1?(hi-lo)/steps:steps/(hi-lo)/1e6;
        printf("%s,%d,%d,%d,%d,%d,%d,%d,%s,%.9f,%.9f,%s,%.9f\n",name,r,blocks,threads,ilp,epochs,Lo,Hi,
               ilp==1?"cycles":"ms",lo,hi,ilp==1?"cycles_per_step":"Gops_per_sec",value);
    }
    CALL(cudaFree(out));CALL(cudaFree(ticks));CALL(cudaEventDestroy(start));CALL(cudaEventDestroy(end));
}

int main(){
    CALL(cudaSetDevice(0));cudaDeviceProp p{};CALL(cudaGetDeviceProperties(&p,0));
    fprintf(stderr,"gpu=%s PCI=%04x:%02x:%02x SMs=%d\n",p.name,p.pciDomainID,p.pciBusID,p.pciDeviceID,p.multiProcessorCount);
    puts("ptx,sample,blocks,threads,ilp,epochs,n_lo,n_hi,time_unit,t_lo,t_hi,metric,value");
    run<Fma,1>("fma.rn.f64",p.multiProcessorCount);run<Fma,4>("fma.rn.f64",p.multiProcessorCount);
    run<Div,1>("div.rn.f64",p.multiProcessorCount);run<Div,4>("div.rn.f64",p.multiProcessorCount);
    run<Sqrt,1>("sqrt.rn.f64",p.multiProcessorCount);run<Sqrt,4>("sqrt.rn.f64",p.multiProcessorCount);
}
