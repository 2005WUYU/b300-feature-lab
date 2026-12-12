#include "base.cuh"
#include "hal/hal_common.cuh"
using namespace gpucalib;
constexpr int tile=16384;
__global__ void stream_rd(uint4 *buf,int count,unsigned *sum){
 unsigned v=0;
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x){auto z=buf[i];v+=z.x+z.y+z.z+z.w;}
 sum[blockIdx.x*blockDim.x+threadIdx.x]=v;
}
template<int H>__global__ void hot(unsigned *a,int n,unsigned*result){
 alignas(128) __shared__ unsigned smem[tile/4];__shared__ uint64_t bar;
 unsigned t=threadIdx.x,b=hal::cvta_smem_u32(&bar);int bid=blockIdx.x;
 if(!t){hal::mbarrier_init(b,1);hal::fence_proxy_async_shared();}
 __syncthreads();
 if(!t){
  hal::mbarrier_arrive_expect_tx(b,tile);
  auto dest=hal::cvta_smem_u32(smem);auto src=a+bid*tile/4;
  if constexpr(H==0)hal::tma_g2s_bulk_1d(dest,src,tile,b);
  else{
   uint64_t hint;
   if constexpr(H==1)asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hint));
   if constexpr(H==2)asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(hint));
   asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;"::"r"(dest),"l"(src),"r"(tile),"r"(b),"l"(hint):"memory");
  }
  hal::mbarrier_wait_parity(b,0);
 }
 __syncthreads();unsigned val=0;
 #pragma unroll
 for(int i=t;i<tile/4;i+=128)val+=smem[i];
 result[bid*128+t]=val;
}
int main(){
 Timer tm;auto buf=alloc<unsigned>(128<<18);auto other=alloc<uint4>(512<<16);auto state=alloc<unsigned>(2<<20);auto sums=alloc<unsigned>(2048*256);
 RT(cudaMemset(buf,1,128<<20));RT(cudaMemset(other,2,512<<20));RT(cudaDeviceSynchronize());
 cudaDeviceProp prop;RT(cudaGetDeviceProperties(&prop,0));size_t old,cur;
 RT(cudaDeviceGetLimit(&old,cudaLimitPersistingL2CacheSize));RT(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,prop.persistingL2CacheMaxSize));RT(cudaDeviceGetLimit(&cur,cudaLimitPersistingL2CacheSize));
 fprintf(stderr,"old_limit=%zu granted=%zu\n",old,cur);
 puts("hot_MiB,hint,trial,cold_us,hot_us,after_512MiB_us,ratio,errors");
 for(int mb:{8,16,32,48,60,80,112,128})for(int r=-2;r<15;r++)for(int k=0;k<3;k++){
  int h=(r+k+3)%3;int n=(mb<<20)/tile;
  auto evict=[&](){stream_rd<<<2048,256,0,tm.s>>>(other,512<<16,sums);};
  auto timed=[&](){
   tm.start();
   if(h==0)hot<0><<<n,128,0,tm.s>>>(buf,n,state);
   if(h==1)hot<1><<<n,128,0,tm.s>>>(buf,n,state);
   if(h==2)hot<2><<<n,128,0,tm.s>>>(buf,n,state);
   tm.stop();return tm.us();
  };
  RT(cudaCtxResetPersistingL2Cache());evict();double cold=timed();timed();double warm=timed();evict();double after=timed();
  vector<unsigned> v(n*128);RT(cudaMemcpy(v.data(),state,v.size()*4,cudaMemcpyDeviceToHost));for(auto z:v)if(z!=0x20202020u)return 6;
  if(r>=0)printf("%d,%s,%d,%.5f,%.5f,%.5f,%.6f,0\n",mb,h==0?"no_hint":h==1?"evict_last":"evict_first",r,cold,warm,after,warm/after);
 }
 RT(cudaCtxResetPersistingL2Cache());RT(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,old));
}
