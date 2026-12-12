#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <algorithm>
#include <vector>
#include <utility>
using namespace std;
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"line %d %s: %s\n",__LINE__,#x,cudaGetErrorString(e));exit(2);}}while(0)
struct Result{unsigned long long ticks;int errors;unsigned final_seq;};
struct State {unsigned *flag;uint4 *vector;Result *result;};
using U64=unsigned long long;
__device__ __forceinline__ U64 now(){U64 t;asm volatile("mov.u64 %0,%%globaltimer;":"=l"(t)::"memory");return t;}
__device__ __forceinline__ void put(State tgt,unsigned seq,uint4 a){
 asm volatile("st.relaxed.sys.global.v4.u32 [%0],{%1,%2,%3,%4};"::"l"(tgt.vector),"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w):"memory");
 asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(tgt.flag),"r"(seq):"memory");
}
__device__ __forceinline__ bool get(State here,unsigned seq,uint4 &a){
 unsigned f;int left=10000000;
 do{asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(f):"l"(here.flag):"memory");}while(f!=seq&&--left);
 if(!left)return false;
 asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(here.vector):"memory");
 return true;
}
template<bool init>__global__ void run(State h,State p,unsigned seed){
 if(threadIdx.x)return;
 unsigned seen=0;int bad=0;U64 t=0;
 #pragma unroll 1
 for(unsigned i=1;i<=544;i++){
    if(i==33)t=now();
    unsigned q=seed+i;
    uint4 v;
    if(init)put(p,i,make_uint4(q,q+1,q+2,q+3));
    if(!get(h,i,v)){bad++;break;}
    bad+=v.x!=(q+init)||v.y!=q+1||v.z!=q+2||v.w!=q+3;
    if(!init)put(p,i,make_uint4(v.x+1,v.y,v.z,v.w));
    seen=i;
 }
 U64 end=now();
 *h.result=Result{end-t,bad,seen};
}
int main(){
 constexpr int n=8;
 State h[n];
 for(int i=0;i<n;i++){
   CK(cudaSetDevice(i));char pci[64];CK(cudaDeviceGetPCIBusId(pci,sizeof pci,i));fprintf(stderr,"rank %d %s\n",i,pci);
   CK(cudaMalloc(&h[i].flag,256));CK(cudaMalloc(&h[i].vector,1024));CK(cudaMalloc(&h[i].result,sizeof(Result)));
 }
 vector<pair<int,int>> v;
 for(int i=0;i<n;i++){
   CK(cudaSetDevice(i));
   for(int j=0;j<n;j++)if(i!=j){
      CK(cudaDeviceEnablePeerAccess(j,0));v.emplace_back(i,j);
   }
 }
 mt19937 rand(400);
 puts("trial,issuer,peer,rounds,total_ns,peer_ns,error_count,request_count,response_count");
 for(int rep=-1;rep<11;rep++){
    shuffle(v.begin(),v.end(),rand);
    for(auto [i,j]:v){
       unsigned seed=rand();
       for(int k:{i,j}){CK(cudaSetDevice(k));CK(cudaMemset(h[k].flag,0,256));CK(cudaDeviceSynchronize());}
       CK(cudaSetDevice(j));run<false><<<1,32>>>(h[j],h[i],seed);CK(cudaGetLastError());
       CK(cudaSetDevice(i));run<true><<<1,32>>>(h[i],h[j],seed);CK(cudaGetLastError());
       Result a,b;
       CK(cudaMemcpy(&a,h[i].result,sizeof(a),cudaMemcpyDeviceToHost));
       CK(cudaSetDevice(j));CK(cudaMemcpy(&b,h[j].result,sizeof(b),cudaMemcpyDeviceToHost));
       printf("%d,%d,%d,512,%llu,%llu,%d,%u,%u\n",rep,i,j,a.ticks,b.ticks,a.errors+b.errors,a.final_seq,b.final_seq);
       if(a.errors||b.errors||a.final_seq!=544||b.final_seq!=544)return 8;
    }
    fflush(stdout);
 }
}
