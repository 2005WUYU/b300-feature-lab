// nvcc -O3 -arch=sm_103a extras/peer_concurrent.cu -o peer_concurrent
// Eight simultaneous CE initiators, distinct source and destination buffers.
// Wall time includes CPU submissions and all device completions.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#define RT(x) do { auto e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"%d %s: %s\n",__LINE__,#x,cudaGetErrorString(e_)); exit(1);} }while(0)
constexpr int n=8;
constexpr size_t bytes=64u<<20;
__global__ void check_words(const unsigned *p, size_t words,int value,int* bad){
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<words;i+=blockDim.x*gridDim.x)
        if(p[i]!=0x01010101u*value) atomicAdd(bad,1);
}
int main(){
    int count=0; RT(cudaGetDeviceCount(&count)); if(count!=n)return 1;
    char *src[n],*dst[n];int *bad[n];cudaStream_t s[n][n];
    for(int i=0;i<n;i++){
        RT(cudaSetDevice(i));
        RT(cudaMalloc(&src[i],bytes*n)); RT(cudaMalloc(&dst[i],bytes*n)); RT(cudaMalloc(&bad[i],4));
        for(int j=0;j<n;j++)if(i!=j){
            int enabled;RT(cudaDeviceCanAccessPeer(&enabled,i,j)); if(!enabled)return 2;
            RT(cudaDeviceEnablePeerAccess(j,0));RT(cudaStreamCreateWithFlags(&s[i][j],cudaStreamNonBlocking));
            RT(cudaMemset(src[i]+j*bytes,1+i*n+j,bytes));
        }
        RT(cudaDeviceSynchronize());
    }
    puts("mode,ranks,links,trial,bytes_per_link,repeats,wall_ms,sum_payload_GBps,per_rank_GBps,word_errors");
    for(int all=0;all<2;all++){
        const int peers=all?n-1:1, links=peers*n, repeats=all?12:64;
        for(int r=-2;r<15;r++){
            for(int i=0;i<n;i++){
                RT(cudaSetDevice(i)); RT(cudaMemset(dst[i],0,bytes*n)); RT(cudaMemset(bad[i],0,4));
                RT(cudaDeviceSynchronize());
            }
            auto t=std::chrono::steady_clock::now();
            for(int k=0;k<repeats;k++)for(int i=0;i<n;i++){
                RT(cudaSetDevice(i));
                for(int p=1;p<=peers;p++){
                    int j=(i+p)%n;
                    RT(cudaMemcpyPeerAsync(dst[j]+i*bytes,j,src[i]+j*bytes,i,bytes,s[i][j]));
                }
            }
            for(int i=0;i<n;i++){RT(cudaSetDevice(i));RT(cudaDeviceSynchronize());}
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
            long long errors=0;
            for(int i=0;i<n;i++){
                RT(cudaSetDevice(i));
                for(int p=1;p<=peers;p++){
                    int j=(i+n-p)%n;
                    check_words<<<1024,256>>>((unsigned*)(dst[i]+j*bytes),bytes/4,1+j*n+i,bad[i]);
                }
                int tmp; RT(cudaMemcpy(&tmp,bad[i],4,cudaMemcpyDeviceToHost));errors+=tmp;
            }
            double speed=links*repeats*double(bytes)/ms/1e6;
            if(r>=0)printf("%s,%d,%d,%d,%zu,%d,%.7f,%.5f,%.5f,%lld\n",all?"all_to_all":"ring",n,links,r,bytes,repeats,ms,speed,speed/n,errors);
            if(errors)return 3;
        }
        fflush(stdout);
    }
}
