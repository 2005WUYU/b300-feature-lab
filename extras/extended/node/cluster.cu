// Cluster DSMEM, returns dependent on preceding atomic. Warpgroup budget roundtrip.
#include "base.cuh"
#include <cooperative_groups.h>
#include <string>
namespace cg=cooperative_groups;
using U=unsigned long long;
struct Row{U start,stop;unsigned last,seen;};
__global__ void atom(Row* result,int peer,int n,unsigned mask){
 auto cl=cg::this_cluster();
 __shared__ unsigned count; if(!threadIdx.x)count=0;
 cl.sync();
 unsigned rank=cl.block_rank(),target=(rank+peer)%cl.num_blocks();
 unsigned *ptr=cl.map_shared_rank(&count,target);
 unsigned addr=__cvta_generic_to_shared(ptr);unsigned d=0;
 if(threadIdx.x==0){
  U begin=clock64();
  #pragma unroll 1
  for(int k=0;k<n;k++){
   unsigned p=addr+(d&mask);
   asm volatile("atom.relaxed.cluster.shared::cluster.add.u32 %0,[%1],1;":"=r"(d):"r"(p):"memory");
  }
  asm volatile("{.reg .pred p;setp.eq.u32 p,%0,0xffffffff;@p trap;}"::"r"(d):"memory");
  U end=clock64();
  result[blockIdx.x]={begin,end,d,0};
 }
 cl.sync();
 if(!threadIdx.x)result[blockIdx.x].seen=count;
}
template<int N> __device__ __forceinline__ void increase(){asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;"::"n"(N):"memory");}
template<int N> __device__ __forceinline__ void decrease(){asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;"::"n"(N):"memory");}
template<int L,int H>
__global__ __launch_bounds__(256,1) void exchange(Row*r,int n,bool enabled,unsigned* data){
 // Keep register demand material via a runtime input and register-only permutation.
 unsigned t=threadIdx.x;unsigned x[128];
 #pragma unroll
 for(int i=0;i<128;i++)x[i]=data[i*256+t];
 asm volatile("":::"memory");
 unsigned s=0;
 #pragma unroll
 for(int i=0;i<128;i++)s+=x[i];
 data[t]=s;__syncthreads();
 U a=clock64();
 #pragma unroll 1
 for(int i=0;i<n;i++){
  if(enabled){if(t<128)decrease<L>();else increase<H>();}
  __syncthreads();
  if(enabled){if(t>=128)decrease<L>();else increase<H>();}
  __syncthreads();
 }
 U b=clock64();if(!(t%32))r[t/32]={a,b,s,0};
}
template<int L,int H>
void reg(FILE*f,Row*r,unsigned *z){
 cudaFuncAttributes attr;RT(cudaFuncGetAttributes(&attr,exchange<L,H>));
 fprintf(stderr,"regs=%d local=%zu\n",attr.numRegs,attr.localSizeBytes);
 if(attr.numRegs*2<L+H||attr.localSizeBytes)return;
 for(int rep=-2;rep<25;rep++)for(int mode=0;mode<=1;mode++){
  auto run=[&](int n){
   RT(cudaMemset(z,1,128*256*4));exchange<L,H><<<1,256>>>(r,n,mode,z);
   Row h[8];RT(cudaMemcpy(h,r,sizeof h,cudaMemcpyDeviceToHost));
   U start=~0ull,end=0;for(auto &v:h){if(v.last!=128u*0x01010101u)exit(5);start=min(start,v.start);end=max(end,v.stop);}
   return end-start;
  };
  U a=run(32),b=run(512);
  if(rep>=0)fprintf(f,"%d,%d,%d,%d,%d,%llu,%llu,%.5f\n",L,H,attr.numRegs,mode,rep,a,b,(double(b)-a)/480.);
 }
}
template<int N> __global__ void pressure(unsigned*p){
 unsigned v[N];int t=threadIdx.x;
 #pragma unroll
 for(int i=0;i<N;i++)v[i]=p[t+i*256];
 asm volatile("":::"memory");
 #pragma unroll
 for(int i=0;i<N;i++)p[t+(N-1-i)*256]=v[i]*37+927;
}
template<int N> void query(FILE*f){
 cudaFuncAttributes attr;RT(cudaFuncGetAttributes(&attr,pressure<N>));
 for(int threads:{64,128,256}){int k;
  RT(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&k,pressure<N>,threads,0));
  fprintf(f,"%d,%d,%d,%zu,%d\n",N,threads,attr.numRegs,attr.localSizeBytes,k);
 }
 if constexpr(N<80)query<N+1>(f);else if constexpr(N<224)query<N+8>(f);
}
int main(int argc,char** argv){
 string dir=argv[1];auto r=alloc<Row>(32);
 FILE*f=fopen((dir+"/occupancy.csv").c_str(),"w");fprintf(f,"demand,threads,registers,local_B,blocks_per_sm\n");
 query<16>(f);fclose(f);
 f=fopen((dir+"/cluster_atom.csv").c_str(),"w");fprintf(f,"size,distance,rank,trial,cycles512,cycles4096,cycles_per_add\n");
 RT(cudaFuncSetAttribute(atom,cudaFuncAttributeNonPortableClusterSizeAllowed,1));
 for(int size:{2,4,8,16}){
  cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(size);cfg.blockDim=dim3(32);cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={unsigned(size),1,1};cfg.attrs=&attr;cfg.numAttrs=1;
  for(int distance=0;distance<size;distance++)for(int i=-2;i<21;i++){
   auto run=[&](int n){
    RT(cudaLaunchKernelEx(&cfg,atom,r,distance,n,0u));vector<Row> h(size);RT(cudaMemcpy(h.data(),r,size*sizeof(Row),cudaMemcpyDeviceToHost));
    for(auto &v:h)if(v.last!=n-1||v.seen!=n){fprintf(stderr,"wrong %d %d %u %u\n",n,distance,v.last,v.seen);exit(6);}
    return h;
   };
   auto a=run(512),b=run(4096);
   for(int j=0;j<size&&i>=0;j++){U x=a[j].stop-a[j].start,y=b[j].stop-b[j].start;
    fprintf(f,"%d,%d,%d,%d,%llu,%llu,%.5f\n",size,distance,j,i,x,y,(double(y)-x)/3584.);
   }
  }
 }
 fclose(f);
 auto z=alloc<unsigned>(128*256);f=fopen((dir+"/exchange.csv").c_str(),"w");fprintf(f,"low,high,static_regs,enabled,trial,cycles32,cycles512,cycles_per_round\n");
 reg<48,176>(f,r,z);reg<64,192>(f,r,z);reg<96,160>(f,r,z);fclose(f);
}
