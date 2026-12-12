// nvcc -std=c++17 -O3 -lineinfo -arch=sm_103a extras/smid_remap.cu -lcuda -o smid_remap
// Cooperative grid. Every round uses an injective (CTA -> virtual offset)
// mapping and exactly one resident CTA per SM. Each read-modify-write
// depends on the previous return value. This measures latency classes,
// not an architectural mapping from virtual addresses to physical dies.
#include <cuda_runtime.h>
#include <cuda.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <random>
#define RT(x) do { auto e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"%d %s: %s\n",__LINE__,#x,cudaGetErrorString(e_)); exit(1);} }while(0)
#define DRV(x) do { auto e_=(x); if(e_!=CUDA_SUCCESS){const char* why=nullptr; cuGetErrorString(e_,&why);fprintf(stderr,"%d %s: %s\n",__LINE__,#x,why); exit(2);} }while(0)
constexpr int pages=256, step=(2<<20)/4, hops=128, warm=8;
struct Row {unsigned sm,dt,last;};
__global__ void page_latency(unsigned *pool, Row *result,unsigned mask,int round,int offset){
    const auto grid=cooperative_groups::this_grid();
    unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));
    for(int t=0;t<pages;++t) {
        int page=(blockIdx.x+(t+round)*53)&(pages-1);
        if(threadIdx.x==0){
            unsigned dep=0;unsigned *addr=pool+page*step+offset;
            #pragma unroll 1
            for(int i=0;i<warm;i++)dep=atomicAdd(addr+(dep&mask),1u);
            auto begin=clock64();
            #pragma unroll 1
            for(int i=0;i<hops;i++)dep=atomicAdd(addr+(dep&mask),1u);
            asm volatile("{ .reg .pred p; setp.eq.u32 p,%0,0xffffffff; @p trap; }"::"r"(dep):"memory");
            auto end=clock64();
            result[blockIdx.x*pages+page]={sm,(unsigned)(end-begin),dep};
        }
        grid.sync();
    }
}
int main(int argc,char**argv){
    if(argc!=2)return 2;
    const int g=atoi(argv[1]);RT(cudaSetDevice(g));
    cudaDeviceProp prop;RT(cudaGetDeviceProperties(&prop,g));
    const int n=prop.multiProcessorCount;
    CUmemAllocationProp desc{};desc.type=CU_MEM_ALLOCATION_TYPE_PINNED;desc.location={CU_MEM_LOCATION_TYPE_DEVICE,g};
    const size_t bytes=pages*size_t(step)*4;size_t gran;
    DRV(cuMemGetAllocationGranularity(&gran,&desc,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CUdeviceptr va; DRV(cuMemAddressReserve(&va,bytes,2<<20,0,0));
    CUmemGenericAllocationHandle handles[pages];
    if(gran!=(2<<20))return 9;
    std::vector<int> order(pages);
    for(int p=0;p<pages;p++){
        DRV(cuMemCreate(&handles[p],gran,&desc,0));
        order[p]=p;
    }

    CUmemAccessDesc access{};access.location=desc.location;access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    unsigned *pool=(unsigned*)va;
    Row *results;RT(cudaMalloc(&results,n*pages*sizeof(Row)));
    constexpr int smem=128<<10;
    RT(cudaFuncSetAttribute(page_latency,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
    int active=0; RT(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,page_latency,32,smem));
    fprintf(stderr,"gpu=%d sm_count=%d active_blocks_per_sm=%d granularity=%zu reserved_shared_bytes=%zu\n",g,n,active,gran,prop.reservedSharedMemPerBlock);
    if(active!=1 || n>pages || !prop.cooperativeLaunch)return 3;
    puts("gpu,rep,offset_bytes,smid,page_2MiB,atomic_cycles,pass,allocation_handle_index");
    for(int phase=0;phase<2;phase++){
        if(phase) std::shuffle(order.begin(),order.end(),std::mt19937(20875));
        for(int p=0;p<pages;p++){
            DRV(cuMemMap(va+p*gran,gran,0,handles[order[p]],0));
        }
        DRV(cuMemSetAccess(va,bytes,&access,1));
    for(int r=0;r<6;r++){
        int offset=r%2?256:0;unsigned mask=0;
        RT(cudaMemset(pool,0,bytes));
        void *args[]={&pool,&results,&mask,&r,&offset};
        RT(cudaLaunchCooperativeKernel((const void*)page_latency,dim3(n),dim3(32),args,smem));
        std::vector<Row> host(n*pages); RT(cudaMemcpy(host.data(),results,host.size()*sizeof(Row),cudaMemcpyDeviceToHost));
        for(int p=0;p<pages;p++){
            std::vector<int> seen(n);
            for(int b=0;b<n;b++){
                const auto v=host[b*pages+p];
                if((v.last+1)%(hops+warm)!=0||(v.last+1)/(hops+warm)>n||seen[v.last/(hops+warm)]++)return 4;
                printf("%d,%d,%d,%u,%d,%.5f,%d,%d\n",g,r,4*offset,v.sm,p,double(v.dt)/hops,phase,order[p]);
            }
        }
    }
        for(int p=0;p<pages;p++){DRV(cuMemUnmap(va+p*gran,gran));}
    }
    for(int p=0;p<pages;p++){DRV(cuMemRelease(handles[p]));}
    DRV(cuMemAddressFree(va,bytes));
}
