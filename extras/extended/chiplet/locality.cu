// B300 on-allocation locality tests. See README.md for interpretation.
#include <cuda_runtime.h>
#include <cuda.h>
#include <cooperative_groups.h>
#include <nvml.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>
#define RT(x) do{ auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA line %d %s %s\n",__LINE__,#x,cudaGetErrorString(e));exit(2);} }while(0)
#define DR(x) do{ auto e=(x); if(e!=CUDA_SUCCESS){const char*m;cuGetErrorString(e,&m); fprintf(stderr,"Driver line %d %s %s\n",__LINE__,#x,m);exit(3);} }while(0)
#define NV(x) do{auto e=(x);if(e!=NVML_SUCCESS){fprintf(stderr,"NVML line %d %s %s\n",__LINE__,#x,nvmlErrorString(e));exit(4);}}while(0)
#define REQUIRE(x) do{if(!(x)){fprintf(stderr,"Check failed line %d %s\n",__LINE__,#x);exit(5);}}while(0)
using std::vector;
using u64=unsigned long long;
constexpr int MiB=1<<20, page_bytes=2*MiB, pages=2048, page_words=page_bytes/4;
constexpr int smem=128<<10, capacity=256, steps=20;
constexpr size_t pool_bytes=size_t(pages)*page_bytes;
constexpr int atom_warm=6, atom_count=48, cold_count=32;
static int gpu,ns,ng[2],m;
static std::mt19937 rng;
static unsigned *pool, *scrub, *sink;
static int smclass[capacity], pagerole[pages], *dev_rank;
static vector<int> groups[2], lists[2];
static nvmlDevice_t meter;
static cudaEvent_t t0,t1;
template<class T> T* gpualloc(size_t n){ T*p=nullptr;RT(cudaMalloc(&p,n*sizeof(T)));return p; }
template<class T> void put(T*d,const vector<T>&h){RT(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));}
template<class T> vector<T> get(T*d,size_t n){vector<T> h(n);RT(cudaMemcpy(h.data(),d,n*sizeof(T),cudaMemcpyDeviceToHost));return h;}
template<class K> void allow(K k,int threads){
    RT(cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
    int a=0; RT(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a,k,threads,smem)); REQUIRE(a==1);
}
template<class K,class...A> void coop(K k,int threads,A...args){
    void* params[]={ (void*)&args... };
    RT(cudaLaunchCooperativeKernel((const void*)k,dim3(ns),dim3(threads),params,smem));
}
static FILE* output(const char*name,const char*head){FILE*f=fopen(name,"wx");REQUIRE(f);fprintf(f,"%s\n",head);return f;}
static u64 unix_ns(){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
}
static float elapsed(){RT(cudaEventRecord(t1));RT(cudaEventSynchronize(t1));float ms;RT(cudaEventElapsedTime(&ms,t0,t1));return ms;}
__device__ __forceinline__ unsigned sid(){unsigned s;asm volatile("mov.u32 %0, %%smid;":"=r"(s));return s;}
__device__ __forceinline__ u64 tick(){u64 t;asm volatile("mov.u64 %0, %%clock64;":"=l"(t)::"memory");return t;}
__device__ __forceinline__ u64 ns_now(){u64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;}
__device__ __forceinline__ unsigned cg(const unsigned*p){unsigned x;asm volatile("ld.global.cg.u32 %0,[%1];":"=r"(x):"l"(p):"memory");return x;}
__device__ __forceinline__ void consume(unsigned x){asm volatile("{.reg .pred p; setp.eq.u32 p,%0,0xffffffff; @p trap;} " :: "r"(x):"memory");}
__device__ __forceinline__ uint4 read4(const uint4*p){
    uint4 x;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w):"l"(p):"memory");
    return x;
}
__device__ __forceinline__ void write4(uint4*p,uint4 x){
    asm volatile("st.global.cg.v4.u32 [%0],{%1,%2,%3,%4};"::"l"(p),"r"(x.x),"r"(x.y),"r"(x.z),"r"(x.w):"memory");
}
__device__ __forceinline__ unsigned mix(unsigned x){
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return x;
}
__global__ void fill(unsigned*p,size_t n){
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)p[i]=mix(i);
}
__global__ void evict(const uint4 *p,unsigned*out){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;unsigned x=0;
    for(int i=tid;i<512*MiB/16;i+=gridDim.x*blockDim.x){uint4 v=read4(p+i);x^=v.x^v.y^v.z^v.w;}
    out[tid]=x;
}
void flush(){evict<<<512,256>>>((uint4*)scrub,sink);RT(cudaGetLastError());}

struct Row{unsigned sm,dt,last;};
__global__ void atom(unsigned*p,Row*out,unsigned mask,int round,int word){
    auto all=cooperative_groups::this_grid();unsigned sm=sid();
    for(int i=0;i<pages;i++){
        int j=(blockIdx.x+(i+round)*53)&(pages-1);
        if(!threadIdx.x){
            unsigned dep=0;unsigned*q=p+j*page_words+word;
            #pragma unroll 1
            for(int k=0;k<atom_warm;k++)dep=atomicAdd(q+(dep&mask),1u);
            consume(dep);u64 t=tick();
            #pragma unroll 1
            for(int k=0;k<atom_count;k++)dep=atomicAdd(q+(dep&mask),1u);
            consume(dep);u64 e=tick();
            out[blockIdx.x*pages+j]={sm,unsigned(e-t),dep};
        }
        all.sync();
    }
}
__global__ void cold(unsigned*p,Row*out,const int*rank,int group,int num,int round,unsigned mask,const int*bases,int target){
    unsigned sm=sid(); int k=rank[sm]-group*capacity;
    if(k<0||k>=num||threadIdx.x)return;
    for(int j=k;j<pages;j+=num){
        unsigned dep=0;unsigned*q=p+j*page_words;
        unsigned start=(round*1873+j*1531)&16383u;
        u64 t=tick();
        #pragma unroll 1
        for(int r=0;r<cold_count;r++){
            unsigned v=(r*101+start)&255u;
            unsigned stripe=2*v+((__popc((2*v)&0x1ef)&1)^bases[j]^target);
            unsigned off=stripe*1024+((start+r*53)&31)*32;
            dep=cg(q+off+(dep&mask));
        }
        consume(dep);u64 e=tick();
        out[j]={sm,unsigned(e-t),dep};
    }
}

#include "sectors.cuh"
static void map_pages(const vector<int>&order){
    allow(atom,32);allow(cold,32);
    auto result=gpualloc<Row>(ns*pages);
    FILE*f=output("atom.csv","offset,smid,page,cycles_total,return_value");
    FILE*pagesfile=output("pages.csv","page,allocation_index,group");
    FILE*smfile=output("sm.csv","smid,group,rank,agreement");
    constexpr int offsets[]={0,1024,1048576,2097024};
    vector<int> active;
    double threshold=0;
    for(int round=0;round<4;round++){
        RT(cudaMemset(pool,0,pool_bytes));
        coop(atom,32,pool,result,0u,round,offsets[round]/4);
        auto h=get(result,ns*pages);
        vector<vector<unsigned>> lat(capacity);
        for(int b=0;b<ns;b++){
            int sm=h[b*pages].sm; REQUIRE(sm<capacity&&lat[sm].empty());
            lat[sm].resize(pages); if(!round)active.push_back(sm);
            for(int j=0;j<pages;j++){
                auto z=h[b*pages+j];REQUIRE(z.sm==sm&&z.dt>0);
                lat[sm][j]=z.dt;
                fprintf(f,"%d,%d,%d,%u,%u\n",offsets[round],sm,j,z.dt,z.last);
            }
        }
        for(int j=0;j<pages;j++){
            vector<bool> seen(ns);
            for(int b=0;b<ns;b++){
                auto z=h[b*pages+j];int v=z.last/(atom_warm+atom_count);
                REQUIRE((z.last+1)%(atom_warm+atom_count)==0&&v<ns&&!seen[v]);seen[v]=true;
            }
        }
        if(!round){
            std::sort(active.begin(),active.end());
            auto x=lat[active[0]];std::sort(x.begin(),x.end());
            threshold=(x[pages/4]+x[3*pages/4])/2.;
            REQUIRE(x[3*pages/4]>1.4*x[pages/4]);
            vector<int> ranks(capacity,-1000);
            for(int sm:active){
                int match=0;for(int j=0;j<pages;j++)match+=(lat[sm][j]<threshold)==(lat[active[0]][j]<threshold);
                int g=match<pages/2;double conf=double(std::max(match,pages-match))/pages;
                REQUIRE(conf>0.95);smclass[sm]=g;int k=groups[g].size();groups[g].push_back(sm);
                ranks[sm]=g*capacity+k;fprintf(smfile,"%d,%d,%d,%.8f\n",sm,g,k,conf);
            }
            put(dev_rank,ranks);
            for(int g=0;g<2;g++)ng[g]=groups[g].size();
            m=std::min(ng[0],ng[1]);REQUIRE(m>=60&&m<=80);
        }
        size_t correct=0;
        for(int j=0;j<pages;j++){
            int votes=0;
            for(int sm:active){REQUIRE(lat[sm].size()==pages);votes+=smclass[sm]^(lat[sm][j]>=threshold);}
            int g=votes>ns/2;REQUIRE(std::max(votes,ns-votes)>ns*.9);
            if(!round){
                pagerole[j]=g;lists[g].push_back(j);fprintf(pagesfile,"%d,%d,%d\n",j,order[j],g);
            }else REQUIRE((pagerole[j]^flip(offsets[round]>>12))==g);
            correct+=std::max(votes,ns-votes);
        }
        fprintf(stderr,"atom offset %d, SM %d+%d pages %zu+%zu threshold %.2f accuracy %.6f\n",offsets[round],
          ng[0],ng[1],lists[0].size(),lists[1].size(),threshold/atom_count,double(correct)/ns/pages);
    }
    fclose(f);fclose(smfile);fclose(pagesfile);
    probe_sector();verify_stripes();
    auto bases=gpualloc<int>(pages);put(bases,vector<int>(pagerole,pagerole+pages));
    FILE*c=output("cold.csv","round,reader,smid,page,home,cycles_total,last");
    for(int r=0;r<6;r++)for(int target=0;target<2;target++)for(int z=0;z<2;z++){
        int g=z^(r&1);flush();coop(cold,32,pool,result,dev_rank,g,ng[g],r,0u,bases,target);
        auto h=get(result,pages);
        for(int j=0;j<pages;j++){
            auto v=h[j];REQUIRE(v.sm==groups[g][j%ng[g]]&&v.last==0);
            fprintf(c,"%d,%d,%u,%d,%d,%u,%u\n",r,g,v.sm,j,target,v.dt,v.last);
        }
    }
    fclose(c);RT(cudaFree(result));RT(cudaFree(bases));
    for(auto&l:lists)std::shuffle(l.begin(),l.end(),rng);
}
#include "stream.cuh"
#include "cache.cuh"

int main(int argc,char**argv){
    REQUIRE(argc==3);gpu=atoi(argv[1]);REQUIRE(gpu==2||gpu==3);rng.seed(948513+gpu);
    int visible=0;RT(cudaGetDeviceCount(&visible));REQUIRE(visible==1);RT(cudaSetDevice(0));
    char bus[32];RT(cudaDeviceGetPCIBusId(bus,sizeof bus,0));
    REQUIRE(!strcmp(bus,gpu==2?"0000:62:00.0":"0000:73:00.0"));
    NV(nvmlInit_v2());NV(nvmlDeviceGetHandleByPciBusId_v2(bus,&meter));
    cudaDeviceProp prop;RT(cudaGetDeviceProperties(&prop,0));ns=prop.multiProcessorCount;
    REQUIRE(ns==148&&prop.cooperativeLaunch);
    RT(cudaEventCreate(&t0));RT(cudaEventCreate(&t1));
    CUmemAllocationProp desc{};desc.type=CU_MEM_ALLOCATION_TYPE_PINNED;desc.location={CU_MEM_LOCATION_TYPE_DEVICE,0};
    size_t gran;DR(cuMemGetAllocationGranularity(&gran,&desc,CU_MEM_ALLOC_GRANULARITY_MINIMUM));REQUIRE(gran==page_bytes);
    CUdeviceptr va;DR(cuMemAddressReserve(&va,pool_bytes,page_bytes,0,0));
    vector<CUmemGenericAllocationHandle> handles(pages);
    vector<int> order(pages);std::iota(order.begin(),order.end(),0);std::shuffle(order.begin(),order.end(),rng);
    for(auto&h:handles)DR(cuMemCreate(&h,page_bytes,&desc,0));
    for(int j=0;j<pages;j++)DR(cuMemMap(va+size_t(j)*page_bytes,page_bytes,0,handles[order[j]],0));
    CUmemAccessDesc access{};access.location=desc.location;access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    DR(cuMemSetAccess(va,pool_bytes,&access,1));pool=(unsigned*)va;
    fprintf(stderr,"GPU %d %s VA %llx pages %d granularity %zu L2 %d reserved_shared %zu\n",gpu,bus,
      (u64)va,pages,gran,prop.l2CacheSize,prop.reservedSharedMemPerBlock);
    scrub=gpualloc<unsigned>(512*MiB/4);sink=gpualloc<unsigned>(ns*1024);dev_rank=gpualloc<int>(capacity);
    fill<<<2048,256>>>(scrub,512*size_t(MiB)/4);
    map_pages(order);std::string mode=argv[2];
    if(mode=="stream"||mode=="power"||mode=="both"||mode=="mixed")run_stream(mode);
    if(mode=="cache"||mode=="both")run_cache(32);
    if(mode=="focused")run_cache(128);
    if(mode=="line64")run_cache(64);
    RT(cudaDeviceSynchronize());
    for(int j=0;j<pages;j++){DR(cuMemUnmap(va+size_t(j)*page_bytes,page_bytes));DR(cuMemRelease(handles[j]));}
    DR(cuMemAddressFree(va,pool_bytes));NV(nvmlShutdown());fprintf(stderr,"DONE\n");
}
