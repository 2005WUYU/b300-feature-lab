// The first variant reads the original shared tile repeatedly. The other uses distinct values
// per word and iteration, rotating source blocks with explicit completion before reuse.
#define main old_peer
#include "../../extended/node/peer.cu"
#undef main
#include "meter.h"
#include <random>
__host__ __device__ unsigned fingerprint(unsigned i,unsigned epoch){
 unsigned v=(i+epoch*0x9e3779b9u)*0x45d9f3bu; v^=v>>16;
 return v*0x9f42ae35u;
}
__global__ void variable(unsigned* p,int tile,int tiles,int reps,unsigned salt){
 extern __shared__ __align__(128) unsigned sh[];
 for(int r=0;r<reps;r++)for(int t=blockIdx.x;t<tiles;t+=gridDim.x){
   unsigned j=t*(tile/4);
   for(int k=threadIdx.x;k<tile/4;k+=blockDim.x)sh[k]=fingerprint(j+k,salt+r);
   hal::fence_proxy_async_shared();__syncthreads();
   if(!threadIdx.x){
     hal::tma_s2g_bulk_1d(p+j,hal::cvta_smem_u32(sh),tile);
     asm volatile("cp.async.bulk.commit_group;cp.async.bulk.wait_group 0;":::"memory");
   }
   __syncthreads();
 }
}
__global__ void inspect(unsigned* p,int n,int tile,unsigned epoch,int*bad,bool fresh){
 int b=0;
 for(unsigned j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=gridDim.x*blockDim.x)
    b+=p[j]!=(fresh?fingerprint(j,epoch):sig(j%(tile/4)));
 if(b)atomicAdd(bad,b);
}
int main(){
 RT(cudaSetDevice(0));if(nvmlInit_v2())return 9;
 RT(cudaFuncSetAttribute(write_tma,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
 RT(cudaFuncSetAttribute(variable,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
 int *errors[2];
 for(int i=0;i<2;i++){RT(cudaSetDevice(i)); errors[i]=alloc<int>(1);}
 RT(cudaSetDevice(0));Timer timer; auto elapsed=alloc<unsigned long long>(2048);
 Payload m[2];for(int i=0;i<2;i++)m[i].init(i);
 Vmm a(0,0),b(0,1);
 constexpr int loops=12;
 puts("owner,tile_B,unique,trial,bytes,us,GBps,tx0_B,rx0_B,tx1_B,rx1_B,dt0_us,dt1_us,errors");
 std::mt19937 engine(547);vector<int> ord;
 for(int i=0;i<12;i++)ord.push_back(i);
 for(int tr=-1;tr<11;tr++){
   shuffle(ord.begin(),ord.end(),engine);
   for(int key:ord){
    int peer=key%2,fresh=(key/2)%2, tile=key/4==0?2048:key/4==1?16384:65536;
    unsigned salt=4096+tr*64+key*373;
    auto p=(unsigned*)(peer?b.va:a.va);
    RT(cudaSetDevice(peer));RT(cudaMemset(p,0xaa,bytes));RT(cudaMemset(errors[peer],0,4));RT(cudaDeviceSynchronize());
    RT(cudaSetDevice(0));
    for(auto& c:m)c.get();
    timer.start();
    if(fresh)variable<<<1184,128,tile,timer.s>>>(p,tile,bytes/tile,loops,salt);
    else write_tma<<<1184,128,tile,timer.s>>>(p,tile,bytes/tile,loops,elapsed);
    RT(cudaGetLastError()); timer.stop();double us=timer.us();
    usleep(6000); Payload after[2]={m[0],m[1]};for(auto& c:after)c.get();
    RT(cudaSetDevice(peer));
    inspect<<<2048,256>>>(p,bytes/4,tile,salt+loops-1,errors[peer],fresh);int e;
    RT(cudaMemcpy(&e,errors[peer],4,cudaMemcpyDeviceToHost));
    if(tr>=0)printf("%d,%d,%d,%d,%lld,%.8f,%.8f,%lld,%lld,%lld,%lld,%lld,%lld,%d\n",peer,tile,fresh,tr,1LL*bytes*loops,us,1.*bytes*loops/1e3/us,
      after[0].tx-m[0].tx,after[0].rx-m[0].rx,after[1].tx-m[1].tx,after[1].rx-m[1].rx,after[0].stamp-m[0].stamp,after[1].stamp-m[1].stamp,e);
    fflush(stdout);if(e)return 2;
   }
 }
 RT(cudaSetDevice(0));nvmlShutdown();return 0;
}
