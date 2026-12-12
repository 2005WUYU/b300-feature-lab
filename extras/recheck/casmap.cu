#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <array>
#include <random>
#include <algorithm>
using namespace std;
using U=unsigned long long;
struct alignas(16) P{U a,b;};
struct T{unsigned sm,i,r,error;U t0,t1;};
#define RT(a) do{auto e=(a);if(e!=cudaSuccess){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
__device__ __forceinline__ U measure(P *addr,int count,unsigned &err){
    P q{0,0};
    U t=clock64();
    #pragma unroll 1
    for(int i=0;i<count;i++){
        P v=atomicCAS(addr,q,P{q.a+1,q.b+3});
        err+=(v.a!=q.a||v.b!=q.b);
        q=P{v.a+1,v.b+3};
    }
    U elapsed=clock64()-t;
    err+=(q.a!=count||q.b!=3*count);
    P old=atomicCAS(addr,q,P{0,0});
    err+=(old.a!=q.a||old.b!=q.b);
    return elapsed;
}
__global__ void sweep(P *a,unsigned *order,int r,T *out){
    unsigned sm;
    asm volatile("mov.u32 %0,%%smid;":"=r"(sm));
    for(int k=0;k<512;k++){
        unsigned i=order[k];
        P *x=a+256*i;
        unsigned err=0;
        U t[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            int m=j^((r+i)&1);
            t[m]=measure(x,256+1024*m,err);
        }
        out[k]=T{sm,i,(unsigned)r,err,t[0],t[1]};
    }
}
int main(int argc,char**argv){
    if(argc!=2)return 2;
    int gpu=atoi(argv[1]);RT(cudaSetDevice(gpu));
    char pci[48];RT(cudaDeviceGetPCIBusId(pci,sizeof pci,gpu));fprintf(stderr,"pci=%s\n",pci);
    constexpr size_t page=2ul<<20;
    P *pool[2];unsigned *idx;T *out;
    for(int i=0;i<2;i++){RT(cudaMalloc(&pool[i],3*page));RT(cudaMemset(pool[i],0,3*page));}
    RT(cudaMalloc(&idx,512*sizeof(unsigned)));RT(cudaMalloc(&out,512*sizeof(T)));
    mt19937 gen(3304+gpu);vector<unsigned> ids(512);for(unsigned i=0;i<512;i++)ids[i]=i;
    puts("gpu,allocation,page,aligned_address,trial,position,stripe,smid,t256,t1280,errors");
    for(int r=-1;r<5;r++){
      array<int,4> pages{0,1,2,3};shuffle(pages.begin(),pages.end(),gen);
      for(int p:pages){
         auto base=((size_t(pool[p/2])+page-1)&~(page-1))+(p%2)*page;
         shuffle(ids.begin(),ids.end(),gen);
         RT(cudaMemcpy(idx,ids.data(),512*sizeof(unsigned),cudaMemcpyHostToDevice));
         sweep<<<1,1>>>((P*)base,idx,r+1,out);
         vector<T> data(512);RT(cudaMemcpy(data.data(),out,512*sizeof(T),cudaMemcpyDeviceToHost));
         for(int k=0;k<512;k++){
           T v=data[k];
           if(v.i!=ids[k]||v.r!=r+1||v.error||v.t1<=v.t0)return 4;
           printf("%d,%d,%d,%zx,%d,%d,%u,%u,%llu,%llu,%u\n",gpu,p/2,p%2,base,r,k,v.i,v.sm,v.t0,v.t1,v.error);
         }
      }
    }
    for(int i=0;i<2;i++){
       vector<P> data(3*page/16);
       RT(cudaMemcpy(data.data(),pool[i],3*page,cudaMemcpyDeviceToHost));
       for(auto x:data)if(x.a||x.b)return 5;
    }
    fprintf(stderr,"all payloads restored\n");
}
