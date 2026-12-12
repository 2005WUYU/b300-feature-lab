// CUDA VMM allows targeting remote physical memory without a resident
// compute context on the target. Every row is issued on the named local GPU.
// nvcc -O3 -arch=sm_103a extras/peer_matrix.cu -lcuda -o peer_matrix
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define DRV(x) do { auto e_=(x); if(e_!=CUDA_SUCCESS){const char* why=nullptr; cuGetErrorString(e_,&why); fprintf(stderr,"%s:%d %s: %s\n",__FILE__,__LINE__,#x,why); exit(1);} }while(0)
#define RT(x) do { auto e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"%d %s: %s\n",__LINE__,#x,cudaGetErrorString(e_)); exit(1);} }while(0)
__global__ void stream_copy(uint4* __restrict__ dst, const uint4* __restrict__ src, int n) {
    const int idx=blockIdx.x*blockDim.x+threadIdx.x;
    int step=gridDim.x*blockDim.x;
    #pragma unroll 4
    for(int i=idx; i<n; i+=step) dst[i]=src[i];
}
__global__ void verify(const unsigned* input,int n,unsigned pattern, int* errors){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
        if(input[i]!=pattern) atomicAdd(errors,1);
}
int main(int argc,char** argv) {
    if(argc!=4){fprintf(stderr,"usage: peer_matrix issuer target_id_or_-1 MiB\n");return 2;}
    int issuer=atoi(argv[1]),target=atoi(argv[2]),mib=atoi(argv[3]);
    int n=0; RT(cudaGetDeviceCount(&n)); RT(cudaSetDevice(issuer));
    size_t bytes=size_t(mib)<<20;
    uint4* local; int *errors;
    RT(cudaMalloc(&local,bytes)); RT(cudaMalloc(&errors,4));
    cudaEvent_t start,end; RT(cudaEventCreate(&start));RT(cudaEventCreate(&end));
    puts("issuer,src,dst,operation,bytes,repeats,trial,elapsed_ms,payload_GBps,word_errors");
    for(int j=0;j<n;++j) {
        if (j==issuer || (target>=0 && target!=j)) continue;
        int peer=0;RT(cudaDeviceCanAccessPeer(&peer,issuer,j)); if(!peer)return 3;
        CUmemAllocationProp prop{};
        prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location={CU_MEM_LOCATION_TYPE_DEVICE,j};
        size_t gran; DRV(cuMemGetAllocationGranularity(&gran,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        if(bytes%gran) return 4;
        CUmemGenericAllocationHandle handle;
        DRV(cuMemCreate(&handle,bytes,&prop,0));
        CUdeviceptr va; DRV(cuMemAddressReserve(&va,bytes,0,0,0));
        DRV(cuMemMap(va,bytes,0,handle,0));
        CUmemAccessDesc access{};
        access.location={CU_MEM_LOCATION_TYPE_DEVICE,issuer}; access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        DRV(cuMemSetAccess(va,bytes,&access,1));
        auto remote=reinterpret_cast<uint4*>(va);
        for(int pull=0;pull<2;pull++) {
            uint4 *src=pull?remote:local,*dst=pull?local:remote;
            int pattern=1+issuer*16+j+pull*128;
            RT(cudaMemset(src,pattern,bytes)); RT(cudaMemset(dst,0,bytes));
            auto launch=[&](){stream_copy<<<148*12,256>>>(dst,src,bytes/16);};
            for(int i=0;i<4;++i) launch();
            int repeats=2048/mib;
            for(int r=0;r<9;r++){
                RT(cudaEventRecord(start));
                for(int k=0;k<repeats;++k) launch();
                RT(cudaEventRecord(end));RT(cudaEventSynchronize(end));
                float ms;RT(cudaEventElapsedTime(&ms,start,end));
                RT(cudaMemset(errors,0,4));
                verify<<<148*8,256>>>((const unsigned*)dst,bytes/4,pattern*0x01010101u,errors);
                int bad;RT(cudaMemcpy(&bad,errors,4,cudaMemcpyDeviceToHost));
                printf("%d,%d,%d,%s,%zu,%d,%d,%.7f,%.6f,%d\n",issuer,pull?j:issuer,pull?issuer:j,pull?"pull":"push",bytes,repeats,r,ms,bytes*repeats/1e6/ms,bad);
                if(bad) return 5;
            }
        }
        fflush(stdout);
        DRV(cuMemUnmap(va,bytes));DRV(cuMemRelease(handle));DRV(cuMemAddressFree(va,bytes));
    }
}
