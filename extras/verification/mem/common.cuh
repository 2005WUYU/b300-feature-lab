#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <nvml.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <set>
#include <chrono>
#include <cmath>
using std::vector;
using ull=unsigned long long;
constexpr int NSM=148,M=1<<20,SS=128<<10;
#define NEED(x) do{if(!(x)){fprintf(stderr,"line %d failed %s\n",__LINE__,#x);exit(2);}}while(0)
#define CU(x) do{auto e_=(x);if(e_!=cudaSuccess){fprintf(stderr,"CUDA %d %s %s\n",__LINE__,#x,cudaGetErrorString(e_));exit(3);}}while(0)
#define DRV(x) do{auto e_=(x);if(e_!=CUDA_SUCCESS){fprintf(stderr,"Driver %d %s %d\n",__LINE__,#x,e_);exit(4);}}while(0)
template<class T>T* alloc(size_t n){T*p;CU(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T>vector<T> get(T*d,size_t n){vector<T>h(n);CU(cudaMemcpy(h.data(),d,n*sizeof(T),cudaMemcpyDeviceToHost));return h;}
template<class T>void put(T*d,const vector<T>&v){CU(cudaMemcpy(d,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));}
FILE* csv(const char*name,const char*head){FILE*f=fopen(name,"wx");NEED(f);fprintf(f,"%s\n",head);return f;}
template<class K>void allow(K k,int threads){CU(cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,SS));int a;CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a,k,threads,SS));NEED(a==1);}
template<class K,class...A>void run(K k,int t,A...args){void* p[]={(void*)&args...};CU(cudaLaunchCooperativeKernel((void*)k,dim3(NSM),dim3(t),p,SS));}
__device__ inline unsigned sm(){unsigned x;asm volatile("mov.u32 %0,%%smid;":"=r"(x));return x;}
__device__ inline ull stamp(){ull x;asm volatile("mov.u64 %0,%%globaltimer;":"=l"(x)::"memory");return x;}
__device__ inline ull tick(){ull x;asm volatile("mov.u64 %0,%%clock64;":"=l"(x)::"memory");return x;}
__device__ inline void sink(unsigned v){asm volatile("{.reg .pred p;setp.eq.u32 p,%0,0xffffffff;@p trap;}"::"r"(v):"memory");}
__host__ __device__ inline unsigned scramble(unsigned v){v+=373;v^=v>>16;v*=0x7feb352d;v^=v>>15;v*=0x846ca68b;v^=v>>16;return v;}
static int gpu;
static char pci[64];
void device(int ordinal){
    int n;CU(cudaGetDeviceCount(&n));NEED(n==1);
    gpu=ordinal;CU(cudaSetDevice(0));cudaDeviceProp p;CU(cudaGetDeviceProperties(&p,0));NEED(p.multiProcessorCount==NSM&&p.cooperativeLaunch);
    CU(cudaDeviceGetPCIBusId(pci,sizeof(pci),0));
    fprintf(stderr,"gpu=%d pci=%s name=%s\n",gpu,pci,p.name);
}
struct Sample{unsigned smid,t,last;};
// Find groups by each SM's relative ordering across a random training set.
__global__ void fit(unsigned*buf,const int*index,Sample*out,unsigned mask){
    auto grid=cooperative_groups::this_grid();
    for(int i=0;i<256;i++){
        int j=(blockIdx.x+113*i)&255;
        if(!threadIdx.x){
            unsigned*p=buf+1024*index[j]+23;
            unsigned x=0;
            #pragma unroll 1
            for(int s=0;s<6;s++)x=atomicAdd(p+(x&mask),1u);
            sink(x);ull t=tick();
            #pragma unroll 1
            for(int s=0;s<32;s++)x=atomicAdd(p+(x&mask),1u);
            sink(x);ull end=tick();out[blockIdx.x*256+j]={sm(),unsigned(end-t),x};
        }
        grid.sync();
    }
}
// No chain mask. Each next comparison and desired data uses previous return.
// Starts zero and must finish at 38. Only one writer per location.
__global__ void heldout(unsigned*p,Sample*out,int count,int offset,int reader,int n,const int*ranks,int phase){
    int k=ranks[sm()]-256*reader;
    if(k<0||k>=n||threadIdx.x)return;
    for(int x=(k+phase)%n;x<count;x+=n){
        unsigned*ptr=p+x*1024+offset;
        unsigned prior=~0u;
        #pragma unroll 1
        for(int i=0;i<6;i++)prior=atomicCAS(ptr,prior+1,prior+2);
        sink(prior);ull t=tick();
        #pragma unroll 1
        for(int i=0;i<32;i++)prior=atomicCAS(ptr,prior+1,prior+2);
        sink(prior);ull e=tick();out[x]={sm(),unsigned(e-t),prior};
    }
}
struct Schedule{
    vector<int> rank;
    int *dev=nullptr,n[2]={0,0}; int minimum=0;
    void train(unsigned*p,int count,int stage,FILE*f){
        n[0]=n[1]=0;rank.assign(256,-1);if(!dev)dev=alloc<int>(256);
        vector<int> idx(count);std::iota(idx.begin(),idx.end(),0);std::shuffle(idx.begin(),idx.end(),std::mt19937(gpu*1000+stage+1322));idx.resize(256);
        int*ids=alloc<int>(256);put(ids,idx);
        auto d=alloc<Sample>(NSM*256);
        CU(cudaMemset(p,0,size_t(count)*4096));allow(fit,32);run(fit,32,p,ids,d,0u);auto v=get(d,NSM*256);
        vector<int> sorted(NSM);std::iota(sorted.begin(),sorted.end(),0);
        std::sort(sorted.begin(),sorted.end(),[&](int a,int b){return v[a*256].smid<v[b*256].smid;});
        vector<double> ref;
        for(int k:sorted){
            int smid=v[k*256].smid;NEED(smid<256&&rank[smid]<0);
            vector<double> y;for(int j=0;j<256;j++){auto r=v[k*256+j];NEED(r.smid==smid&&(r.last+1)%38==0);y.push_back(r.t/32.);}
            double avg=std::accumulate(y.begin(),y.end(),0.)/256;
            for(auto&z:y)z-=avg;
            if(ref.empty())ref=y;
            double c=std::inner_product(y.begin(),y.end(),ref.begin(),0.)/sqrt(std::inner_product(y.begin(),y.end(),y.begin(),0.)*std::inner_product(ref.begin(),ref.end(),ref.begin(),0.));
            int g=c<0;NEED(fabs(c)>.75);
            rank[smid]=g*256+n[g]++;
            for(int j=0;j<256;j++)fprintf(f,"%d,%d,%d,%.6f,%d,%u,%u\n",stage,smid,g,c,idx[j],v[k*256+j].t,v[k*256+j].last);
        }
        minimum=std::min(n[0],n[1]);NEED(minimum>60);put(dev,rank);
        CU(cudaFree(d));CU(cudaFree(ids));
        fprintf(stderr,"stage %d classes %d/%d\n",stage,n[0],n[1]);
    }
    vector<Sample> probe(unsigned*p,int count,int offset,int g,int phase,Sample*d){
        CU(cudaMemset(p,0,size_t(count)*4096));allow(heldout,32);run(heldout,32,p,d,count,offset,g,n[g],dev,phase);
        auto h=get(d,count);
        for(auto r:h)NEED(r.last==37&&rank[r.smid]/256==g);
        return h;
    }
};
