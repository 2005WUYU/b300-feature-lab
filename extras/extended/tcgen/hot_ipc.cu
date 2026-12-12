// Fork before CUDA initialization, one CUDA device per process.
#include <cuda_runtime.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
using namespace std;
using H=chrono::steady_clock;
double us(H::time_point x){return chrono::duration<double,micro>(H::now()-x).count();}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"%d %s %s\n",__LINE__,#x,cudaGetErrorString(e));exit(3);}}while(0)
constexpr unsigned cap=256<<20;
template<class T>void pass(int fd,const T& msg){
    if(send(fd,&msg,sizeof(msg),MSG_NOSIGNAL)!=ssize_t(sizeof(msg)))exit(4);
}
template<class T>void take(int fd,T& msg){
    if(recv(fd,&msg,sizeof(msg),0)!=ssize_t(sizeof(msg)))exit(5);
}
struct Request {int mode,n;unsigned key;};
struct Reply {double wait_us;unsigned bad;};
__device__ __forceinline__ unsigned word(int i,unsigned key){return i*0x9e3779b9u+key;}
__global__ void write_remote(unsigned* p,int n,unsigned key){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(n==1){if(i==0)p[0]=word(0,key);return;}
    for(;i<n/4;i+=blockDim.x*gridDim.x){
        reinterpret_cast<uint4*>(p)[i]=make_uint4(word(i*4,key),word(i*4+1,key),word(i*4+2,key),word(i*4+3,key));
    }
}
__global__ void verify(const unsigned* p,int n,unsigned key,unsigned* bad){
    unsigned errors=0;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)errors+=p[i]!=word(i,key);
    if(errors)atomicAdd(bad,errors);
}
int main(int argc,char**argv){
    const int writer=argc>1?atoi(argv[1]):0,owner=1-writer;
    const int trials=argc>2?atoi(argv[2]):21;
    int sockets[2];if(socketpair(AF_UNIX,SOCK_SEQPACKET,0,sockets))return 1;
    auto pid=fork();if(pid<0)return 2;
    int fd=sockets[pid?0:1];close(sockets[pid?1:0]);
    CK(cudaSetDevice(pid?writer:owner));
    char bus[32];CK(cudaDeviceGetPCIBusId(bus,sizeof(bus),pid?writer:owner));
    fprintf(stderr,"process=%s pid=%d PCI=%s\n",pid?"writer":"owner",getpid(),bus);
    cudaIpcMemHandle_t mh;cudaIpcEventHandle_t eh;
    cudaEvent_t signal;
    if(pid==0){
        unsigned *dst,*bad;
        CK(cudaMalloc(&dst,cap));CK(cudaMalloc(&bad,4));CK(cudaMemset(dst,0,cap));CK(cudaDeviceSynchronize());
        auto a=H::now();CK(cudaIpcGetMemHandle(&mh,dst));fprintf(stderr,"export_mem_us=%.6f\n",us(a));pass(fd,mh);
        take(fd,eh);a=H::now();CK(cudaIpcOpenEventHandle(&signal,eh));fprintf(stderr,"open_event_us=%.6f\n",us(a));
        pass(fd,1);
        while(true){
            Request r;take(fd,r);if(r.mode==-1)break;
            auto s=H::now();
            if(r.mode){CK(cudaStreamWaitEvent(0,signal,0));CK(cudaStreamSynchronize(0));}
            double dt=us(s);pass(fd,dt);
            if(r.mode>=2){
                CK(cudaMemset(bad,0,4));verify<<<512,256>>>(dst,r.n/4,r.key,bad);
                unsigned wrong;CK(cudaMemcpy(&wrong,bad,4,cudaMemcpyDeviceToHost));pass(fd,wrong);
                if(wrong)return 6;
            }
        }
        CK(cudaEventDestroy(signal));CK(cudaFree(bad));CK(cudaFree(dst));return 0;
    }
    unsigned *src,*dest;
    CK(cudaMalloc(&src,cap));take(fd,mh);
    for(int j=0;j<12;j++){
        auto a=H::now();
        CK(cudaIpcOpenMemHandle((void**)&dest,mh,cudaIpcMemLazyEnablePeerAccess));
        auto opened=us(a);double closed=-1;
        if(j<11){a=H::now();CK(cudaIpcCloseMemHandle(dest));closed=us(a);}
        fprintf(stderr,"map=%d open_us=%.6f close_us=%.6f\n",j,opened,closed);
    }
    CK(cudaEventCreateWithFlags(&signal,cudaEventInterprocess|cudaEventDisableTiming));
    CK(cudaIpcGetEventHandle(&eh,signal));pass(fd,eh);int go;take(fd,go);
    cudaEvent_t lo,hi;CK(cudaEventCreate(&lo));CK(cudaEventCreate(&hi));
    const char* labels[]={"pipe_only","event_only_no_copy","direct_write","memcpy"};
    puts("writer,owner,mode,trial,bytes,reps,gpu_us_per_transfer,gpu_GBps,host_batch_roundtrip_us,owner_wait_us,word_errors");
    unsigned nonce=0;
    for(int m=0;m<4;m++){
        for(int bytes:{0,4,4096,65536,1048576,16777216,268435456}){
            if((bytes==0)!=(m<2))continue;
            for(int repeats:{1,8}){
                if(m<2&&repeats>1)continue;
                for(int t=-3;t<trials;t++){
                    unsigned key=++nonce*0x1234du;
                    int grid=max(1,min(1024,(bytes+4095)/4096));
                    if(m==3){write_remote<<<grid,256>>>(src,bytes/4,key);CK(cudaDeviceSynchronize());}
                    auto a=H::now();
                    if(m>=2){
                        CK(cudaEventRecord(lo));
                        for(int j=0;j<repeats;j++){
                            if(m==2)write_remote<<<grid,256>>>(dest,bytes/4,key);
                            else CK(cudaMemcpyAsync(dest,src,bytes,cudaMemcpyDefault));
                        }
                        CK(cudaGetLastError());CK(cudaEventRecord(hi));
                    }
                    if(m)CK(cudaEventRecord(signal));
                    pass(fd,Request{m,bytes,key});
                    double owner_wait;take(fd,owner_wait);
                    double wall=us(a);
                    unsigned errors=0;float ms=0;
                    if(m>=2){take(fd,errors);CK(cudaEventElapsedTime(&ms,lo,hi));}
                    if(t>=0)printf("%d,%d,%s,%d,%d,%d,%.8f,%.8f,%.8f,%.8f,%u\n",writer,owner,labels[m],t,bytes,repeats,ms*1e3/repeats,ms>0?bytes*double(repeats)/1e6/ms:0.,wall,owner_wait,errors);
                    if(errors)return 7;
                }
                fflush(stdout);
            }
        }
    }
    CK(cudaIpcCloseMemHandle(dest));
    pass(fd,Request{-1,0,0});
    int code;if(waitpid(pid,&code,0)!=pid||!WIFEXITED(code)||WEXITSTATUS(code))return 8;
    CK(cudaEventDestroy(hi));CK(cudaEventDestroy(lo));CK(cudaEventDestroy(signal));CK(cudaFree(src));return 0;
}
