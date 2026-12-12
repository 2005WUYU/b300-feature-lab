#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>
#include <stdexcept>
#include <string>
using namespace std;

template<int T>
__device__ __forceinline__ uint4 read_vec(const uint4* p){
    uint4 v;
#define REDUCE(OP) asm volatile("multimem.ld_reduce.relaxed.sys.global.add." OP " {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) : "memory")
    if constexpr(T==0) REDUCE("v4.f32");
    if constexpr(T==1) REDUCE("acc::f32.v4.bf16x2");
    if constexpr(T==2) REDUCE("v4.e4m3x4");
#undef REDUCE
    return v;
}
template<int T>
__global__ void nvls8(const uint4* p,uint4* out,int n,int reps){
    int step=gridDim.x*blockDim.x;
    #pragma unroll 1
    for(int r=0;r<reps;r++){
        #pragma unroll 1
        for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=4*step){
            uint4 v[4];
            #pragma unroll
            for(int j=0;j<4;j++)v[j]=read_vec<T>(p+i+j*step);
            #pragma unroll
            for(int j=0;j<4;j++)out[i+j*step]=v[j];
        }
    }
}
template __global__ void nvls8<0>(const uint4*,uint4*,int,int);
template __global__ void nvls8<1>(const uint4*,uint4*,int,int);
template __global__ void nvls8<2>(const uint4*,uint4*,int,int);

constexpr int N=8;
constexpr size_t BYTES=256ull<<20;
void ck(CUresult x,const char* expr){
    if(x==CUDA_SUCCESS)return;
    const char *why=nullptr;cuGetErrorString(x,&why);
    throw runtime_error(string(expr)+" "+(why?why:"driver error"));
}
void ck(cudaError_t x,const char* expr){
    if(x!=cudaSuccess)throw runtime_error(string(expr)+" "+cudaGetErrorString(x));
}
#define CK(e) ck((e),#e)
static int clean_errors=0;
#define CLEAN(e) do{try{CK(e);}catch(const exception& ex){fprintf(stderr,"cleanup %s\n",ex.what());clean_errors++;}}while(0)
struct Map{
    CUdeviceptr addr=0;
    bool mapped=false;
    void init(size_t sz,CUmemGenericAllocationHandle h,CUmemAccessDesc *acc,int count){
        CK(cuMemAddressReserve(&addr,sz,0,0,0));
        CK(cuMemMap(addr,sz,0,h,0));mapped=true;
        CK(cuMemSetAccess(addr,sz,acc,count));
    }
    void close(size_t sz){
        if(mapped)CLEAN(cuMemUnmap(addr,sz));
        if(addr)CLEAN(cuMemAddressFree(addr,sz));
    }
};
struct Resources{
    size_t sz=0;
    CUmemGenericAllocationHandle mc=0,mem[N]={};
    CUdevice dev[N]={};
    bool bound[N]={};
    Map all,local[N];
    uint4* out[N]={};
    unsigned* errors[N]={};
    cudaEvent_t start[N]={},stop[N]={};
    int active=0;
    void init(){
        CK(cuInit(0));
        CUmemAccessDesc ad[N]={};CUmemAllocationProp ap[N]={};
        CUmulticastObjectProp prop{};prop.numDevices=N;prop.size=BYTES;
        size_t align=0;
        for(int i=0;i<N;i++){
            CK(cudaSetDevice(i));active=i+1;
            CK(cuDeviceGet(&dev[i],i));
            int supported;
            CK(cuDeviceGetAttribute(&supported,CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,dev[i]));
            if(!supported)throw runtime_error("multicast unsupported");
            ad[i].location={CU_MEM_LOCATION_TYPE_DEVICE,dev[i]};
            ad[i].flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            ap[i].type=CU_MEM_ALLOCATION_TYPE_PINNED; ap[i].location=ad[i].location;
            size_t local_align;CK(cuMemGetAllocationGranularity(&local_align,&ap[i],CU_MEM_ALLOC_GRANULARITY_MINIMUM));
            align=max(align,local_align);
            CK(cudaEventCreate(&start[i]));CK(cudaEventCreate(&stop[i]));
            CK(cudaMalloc(&out[i],i?BYTES/N:BYTES));CK(cudaMalloc(&errors[i],4));
        }
        CK(cudaSetDevice(0));
        size_t gran;CK(cuMulticastGetGranularity(&gran,&prop,CU_MULTICAST_GRANULARITY_MINIMUM));
        align=max(align,gran);sz=(BYTES+align-1)/align*align;prop.size=sz;
        fprintf(stderr,"multicast size=%zu alignment=%zu\n",sz,align);
        CK(cuMulticastCreate(&mc,&prop));
        for(int i=0;i<N;i++) CK(cuMulticastAddDevice(mc,dev[i]));
        for(int i=0;i<N;i++){
            CK(cuMemCreate(&mem[i],sz,&ap[i],0));
            local[i].init(sz,mem[i],&ad[i],1);
            CK(cuMulticastBindMem(mc,0,mem[i],0,sz,0));bound[i]=true;
        }
        all.init(sz,mc,ad,N);
    }
    ~Resources(){
        for(int i=active-1;i>=0;i--){
            CLEAN(cudaSetDevice(i));CLEAN(cudaDeviceSynchronize());
            if(out[i])CLEAN(cudaFree(out[i]));
            if(errors[i])CLEAN(cudaFree(errors[i]));
            if(start[i])CLEAN(cudaEventDestroy(start[i]));
            if(stop[i])CLEAN(cudaEventDestroy(stop[i]));
        }
        all.close(sz);
        for(int i=0;i<N;i++){
            if(bound[i])CLEAN(cuMulticastUnbind(mc,dev[i],0,sz));
            local[i].close(sz);
            if(mem[i])CLEAN(cuMemRelease(mem[i]));
        }
        if(mc)CLEAN(cuMemRelease(mc));
    }
};

template<int T> __global__ void pattern(unsigned *p,int n,int off,int rank,unsigned *err){
    unsigned count=0;
    for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=gridDim.x*blockDim.x){
        unsigned k=j+off;
        // +1 or +2 per rank. Each word has four of each across the eight ranks.
        unsigned h=k*2654435761u+(k>>11);
        bool two=((h>>(rank&3))^(rank>>2))&1;
        bool neg=h>>31;
        unsigned v;
        if(T==0)v=(err?0x41400000u:(two?0x40000000u:0x3f800000u))^(neg?0x80000000u:0);
        else if(T==1)v=((err?0x4140u:(two?0x4000u:0x3f80u))^(neg?0x8000u:0))*0x10001u;
        else v=((err?0x54u:(two?0x40u:0x38u))^(neg?0x80u:0))*0x01010101u;
        if(err)count+=(p[j]!=v);else p[j]=v;
    }
    if(count)atomicAdd(err,count);
    asm volatile("fence.proxy.alias;":::"memory");
}
template<int T> void run(Resources& s,int trials,int reps){
    const char* name=T==0?"fp32":T==1?"bf16_acc_fp32":"e4m3";
    for(int i=0;i<N;i++){
        CK(cudaSetDevice(i));
        pattern<T><<<512,256>>>((unsigned*)s.local[i].addr,BYTES/4,0,i,nullptr);
        CK(cudaGetLastError());CK(cudaDeviceSynchronize());
    }
    for(int ranks:{1,8}){
        const int bytes=BYTES/ranks;
        for(int trial=-2;trial<trials;trial++){
            atomic<int> ready{0};atomic<bool> go{false},failed{false};
            vector<thread> threads;
            float ms[N]={};
            for(int i=0;i<ranks;i++) threads.emplace_back([&,i]{
                try{
                    CK(cudaSetDevice(i));++ready;
                    while(!go.load())this_thread::yield();
                    CK(cudaEventRecord(s.start[i]));
                    nvls8<T><<<256,256>>>((uint4*)(s.all.addr+i*bytes),s.out[i],bytes/16,reps);
                    CK(cudaGetLastError());CK(cudaEventRecord(s.stop[i]));
                    CK(cudaEventSynchronize(s.stop[i]));
                    CK(cudaEventElapsedTime(&ms[i],s.start[i],s.stop[i]));
                }catch(const exception& e){fprintf(stderr,"rank %d %s\n",i,e.what());failed=true;}
            });
            while(ready<ranks && !failed)this_thread::yield();
            auto t=chrono::steady_clock::now();go=true;
            for(auto &th:threads)th.join();
            double wall=chrono::duration<double,milli>(chrono::steady_clock::now()-t).count();
            if(failed)throw runtime_error("peer launch failed");
            unsigned total=0;
            for(int i=0;i<ranks;i++){
                CK(cudaSetDevice(i));CK(cudaMemset(s.errors[i],0,4));
                pattern<T><<<512,256>>>((unsigned*)s.out[i],bytes/4,i*bytes/4,i,s.errors[i]);
                CK(cudaGetLastError());
                unsigned e;CK(cudaMemcpy(&e,s.errors[i],4,cudaMemcpyDeviceToHost));total+=e;
            }
            if(trial>=0){
                double worst=*max_element(ms,ms+ranks);
                printf("%s,8,%d,%d,%d,%d,%.7f,%.7f,%.7f,%.7f,%u",name,ranks,bytes,reps,trial,worst,wall,BYTES*reps/1e6/worst,BYTES*reps/1e6/wall,total);
                for(int i=0;i<N;i++){if(i<ranks)printf(",%.7f",ms[i]);else printf(",");}
                puts("");fflush(stdout);
            }
            if(total)throw runtime_error("wrong output words="+to_string(total));
        }
    }
}
int main(int argc,char**argv){
    int trials=argc>1?atoi(argv[1]):15,reps=argc>2?atoi(argv[2]):16;
    if(trials<1||reps<1)return 2;
    try{
        Resources s;s.init();
        puts("dtype,participants,issuers,bytes_per_issuer,reps,trial,max_rank_ms,wall_ms,alg_GBps,wall_GBps,word_errors,ms0,ms1,ms2,ms3,ms4,ms5,ms6,ms7");
        run<0>(s,trials,reps);run<1>(s,trials,reps);run<2>(s,trials,reps);
    }catch(const exception& e){fprintf(stderr,"failure %s\n",e.what());return 1;}
    return clean_errors!=0;
}
