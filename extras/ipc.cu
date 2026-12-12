// Two processes. Fork before CUDA initialization. Export a live producer
// allocation and an interprocess event over an anonymous pipe.
#include <cuda_runtime.h>
#include <unistd.h>
#include <sys/wait.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#define RT(x) do { auto e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"%d %s: %s\n",__LINE__,#x,cudaGetErrorString(e_)); exit(1);} }while(0)
using namespace std::chrono;
struct Handles { cudaIpcMemHandle_t mem;cudaIpcEventHandle_t event; };
constexpr int bytes=256<<20;
__global__ void verify(const unsigned *data,int *bad){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<bytes/4;i+=blockDim.x*gridDim.x)if(data[i]!=0x55555555u)atomicAdd(bad,1);
}
int main(){
    puts("producer,consumer,open_mem_us,trial,repeats,bytes,copy_us,payload_GBps,word_errors");fflush(stdout);
    int fds[2]; if(pipe(fds))return 1;
    auto pid=fork();if(pid<0)return 1;
    Handles h;
    if(!pid){
        close(fds[1]); if(read(fds[0],&h,sizeof(h))!=sizeof(h))return 2;
        for(int g:{3,4}){
            RT(cudaSetDevice(g));void *dst,*src;int *bad;
            RT(cudaMalloc(&dst,bytes));RT(cudaMalloc(&bad,4));
            auto start=steady_clock::now();
            RT(cudaIpcOpenMemHandle(&src,h.mem,cudaIpcMemLazyEnablePeerAccess));
            double opened=duration<double,std::micro>(steady_clock::now()-start).count();
            cudaEvent_t ready,t0,t1;RT(cudaIpcOpenEventHandle(&ready,h.event));
            RT(cudaStreamWaitEvent(0,ready,0));RT(cudaEventCreate(&t0));RT(cudaEventCreate(&t1));
            for(int r=-2;r<15;r++){
                RT(cudaMemset(dst,0,bytes));RT(cudaEventRecord(t0));
                for(int i=0;i<20;i++)RT(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDefault));
                RT(cudaEventRecord(t1));RT(cudaEventSynchronize(t1));float ms;RT(cudaEventElapsedTime(&ms,t0,t1));
                RT(cudaMemset(bad,0,4));verify<<<1024,256>>>((unsigned*)dst,bad);
                int e;RT(cudaMemcpy(&e,bad,4,cudaMemcpyDeviceToHost));
                if(r>=0)printf("3,%d,%.4f,%d,20,%d,%.6f,%.6f,%d\n",g,opened,r,bytes,ms*50.,bytes*20./1e6/ms,e);
                if(e)return 3;
            }
            RT(cudaIpcCloseMemHandle(src));RT(cudaEventDestroy(ready));RT(cudaFree(dst));RT(cudaFree(bad));
        }
        return 0;
    }
    close(fds[0]);RT(cudaSetDevice(3));void *p;RT(cudaMalloc(&p,bytes));RT(cudaIpcGetMemHandle(&h.mem,p));
    cudaEvent_t ready;RT(cudaEventCreateWithFlags(&ready,cudaEventInterprocess|cudaEventDisableTiming));
    RT(cudaIpcGetEventHandle(&h.event,ready));RT(cudaMemsetAsync(p,0x55,bytes));RT(cudaEventRecord(ready));
    if(write(fds[1],&h,sizeof(h))!=sizeof(h))return 4;
    int status=0; if(waitpid(pid,&status,0)!=pid)return 5;RT(cudaFree(p));RT(cudaEventDestroy(ready));
    return WIFEXITED(status)?WEXITSTATUS(status):6;
}
