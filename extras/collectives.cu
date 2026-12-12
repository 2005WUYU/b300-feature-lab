// Single-process NCCL, device-time batches. Communicators over visible GPUs [0,n).
#include <nccl.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#define RT(x) do { auto e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"%d %s: %s\n",__LINE__,#x,cudaGetErrorString(e_)); exit(1);} }while(0)
#define NC(x) do { auto e_=(x); if(e_!=ncclSuccess){fprintf(stderr,"%d %s: %s\n",__LINE__,#x,ncclGetErrorString(e_)); exit(2);} }while(0)
__global__ void init(float *a,size_t n,int i) {
    for(size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=blockDim.x*gridDim.x) a[j]=float(i+1);
}
__global__ void check(const float *b,size_t n,int op,int ranks,int* errors) {
    for(size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=blockDim.x*gridDim.x) {
        float expected=op==1?float(j/(n/ranks)+1):float(ranks*(ranks+1)/2);
        if(b[j]!=expected)atomicAdd(errors,1);
    }
}
int main(int argc,char** argv) {
    if(argc!=2)return 1;
    int ranks=atoi(argv[1]),visible,version;
    RT(cudaGetDeviceCount(&visible));
    if(ranks>visible||ranks>8||ranks<2)return 1;
    NC(ncclGetVersion(&version));fprintf(stderr,"nccl version %d, ranks %d\n",version,ranks);
    float *a[8],*b[8];int *errors[8];cudaStream_t s[8];cudaEvent_t ev0[8],ev1[8];ncclComm_t comms[8];
    constexpr size_t bytes=128ull<<20;
    for(int i=0;i<ranks;i++) {
        RT(cudaSetDevice(i)); RT(cudaMalloc(&a[i],bytes));RT(cudaMalloc(&b[i],bytes));
        RT(cudaMalloc(&errors[i],sizeof(int)));RT(cudaStreamCreateWithFlags(&s[i],cudaStreamNonBlocking));
        RT(cudaEventCreate(&ev0[i]));RT(cudaEventCreate(&ev1[i]));
        init<<<1024,256,0,s[i]>>>(a[i],bytes/4,i);RT(cudaStreamSynchronize(s[i]));
    }
    NC(ncclCommInitAll(comms,ranks,nullptr));
    puts("ranks,op,total_data_bytes,repeats,trial,max_rank_us,alg_GBps,bus_GBps,word_errors");
    const char* op_name[]={"AllReduce","AllGather","ReduceScatter"};
    for(int op=0;op<3;op++) for(size_t sz: {4096u,65536u,1048576u,8388608u,33554432u,134217728u}) {
        const size_t count=sz/(4*ranks)*ranks;
        int reps=sz<(8<<20)?50:12;
        for(int r=-1;r<9;r++){
            for(int i=0;i<ranks;i++) {RT(cudaSetDevice(i));RT(cudaEventRecord(ev0[i],s[i]));}
            for(int step=0;step<reps;step++){
                NC(ncclGroupStart());
                for(int i=0;i<ranks;i++) {
                    RT(cudaSetDevice(i));
                    if(op==0) { NC(ncclAllReduce(a[i],b[i],count,ncclFloat,ncclSum,comms[i],s[i])); }
                    if(op==1) { NC(ncclAllGather(a[i],b[i],count/ranks,ncclFloat,comms[i],s[i])); }
                    if(op==2) { NC(ncclReduceScatter(a[i],b[i],count/ranks,ncclFloat,ncclSum,comms[i],s[i])); }
                }
                NC(ncclGroupEnd());
            }
            for(int i=0;i<ranks;i++){RT(cudaSetDevice(i));RT(cudaEventRecord(ev1[i],s[i]));}
            double us=0; int bad=0;
            for(int i=0;i<ranks;i++){
                RT(cudaSetDevice(i));RT(cudaEventSynchronize(ev1[i]));
                float ms=0;RT(cudaEventElapsedTime(&ms,ev0[i],ev1[i]));
                us=std::max(us,ms*1000./reps);
            }
            for(int i=0;i<ranks;i++){
                RT(cudaSetDevice(i));RT(cudaMemsetAsync(errors[i],0,4,s[i]));
                check<<<1024,256,0,s[i]>>>(b[i],op==2?count/ranks:count,op,ranks,errors[i]);
                int e;RT(cudaMemcpyAsync(&e,errors[i],4,cudaMemcpyDeviceToHost,s[i]));RT(cudaStreamSynchronize(s[i])); bad+=e;
            }
            const double alg=count*4/1e3/us;
            if(r>=0)printf("%d,%s,%zu,%d,%d,%.6f,%.6f,%.6f,%d\n",ranks,op_name[op],count*4,reps,r,us,alg,alg*(op==0?2:1)*(ranks-1)/ranks,bad);
            if(bad)return 3;
        }
        fflush(stdout);
    }
    for(int i=0;i<ranks;i++){RT(cudaSetDevice(i));NC(ncclCommDestroy(comms[i]));}
}
