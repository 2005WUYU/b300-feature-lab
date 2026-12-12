#include "base.cuh"
#include "hal/hal_common.cuh"
using namespace gpucalib;
constexpr int bytes=256<<20;
__device__ unsigned sig(unsigned i){return i*0x9e3779b9u+41;}
__global__ void write_tma(unsigned*p,int tile,int tiles,int reps,unsigned long long *duration){
 extern __shared__ __align__(128) unsigned buf[];
 for(int i=threadIdx.x;i<tile/4;i+=blockDim.x)buf[i]=sig(i);
 hal::fence_proxy_async_shared();__syncthreads();
 auto sm=hal::cvta_smem_u32(buf);
 if(!threadIdx.x){
  auto begin=clock64();
  for(int r=0;r<reps;r++)for(int i=blockIdx.x;i<tiles;i+=gridDim.x){
   hal::tma_s2g_bulk_1d(p+size_t(i)*(tile/4),sm,tile);
   asm volatile("cp.async.bulk.commit_group;cp.async.bulk.wait_group 0;":::"memory");
  }
  auto end=clock64();duration[blockIdx.x]=end-begin;
 }
}
__global__ void verify(unsigned*p,int n,int mask,int*bad){
 int e=0;for(int i=threadIdx.x+blockIdx.x*blockDim.x;i<n;i+=gridDim.x*blockDim.x)e+=p[i]!=sig(i&mask);if(e)atomicAdd(bad,e);
}
__global__ void hot(const unsigned *p,unsigned long long *out,unsigned n){
 if(threadIdx.x)return;unsigned pos=0;
 auto one=[&](){asm volatile("ld.global.cg.u32 %0,[%1];":"=r"(pos):"l"(p+pos):"memory");};
 for(int k=0;k<256;k++)one();
 auto x=clock64();auto a=hal::read_globaltimer();
 #pragma unroll 1
 for(unsigned k=0;k<n;k++)one();
 asm volatile("{.reg .pred p;setp.eq.u32 p,%0,0xffffffff;@p trap;}"::"r"(pos):"memory");
 auto b=hal::read_globaltimer();auto y=clock64();out[0]=y-x;out[1]=b-a;out[2]=pos;
}
struct Vmm {
 CUdeviceptr va;CUmemGenericAllocationHandle handle;
 Vmm(int issuer,int target){
  CUmemAllocationProp ap{};ap.location={CU_MEM_LOCATION_TYPE_DEVICE,target};ap.type=CU_MEM_ALLOCATION_TYPE_PINNED;
  DR(cuMemCreate(&handle,bytes,&ap,0));DR(cuMemAddressReserve(&va,bytes,0,0,0));DR(cuMemMap(va,bytes,0,handle,0));
  CUmemAccessDesc ac{};ac.location={CU_MEM_LOCATION_TYPE_DEVICE,issuer};ac.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  DR(cuMemSetAccess(va,bytes,&ac,1));if(issuer!=target){ac.location.id=target;DR(cuMemSetAccess(va,bytes,&ac,1));}
 }
 ~Vmm(){DR(cuMemUnmap(va,bytes));DR(cuMemAddressFree(va,bytes));DR(cuMemRelease(handle));}
};
int main(int argc,char**argv){
 int issuer=argc>1?atoi(argv[1]):0;RT(cudaSetDevice(issuer));int count;RT(cudaGetDeviceCount(&count));
 Timer t;auto duration=alloc<unsigned long long>(65536);auto bad=alloc<int>(1);
 if(argc>1){
  if(!issuer)puts("issuer,owner,trial,steps,cycles,ns,final_index");
  vector<unsigned>chain(8192);for(int k=0;k<256;k++)chain[k*32]=((k+137)&255)*32;
  for(int dest=0;dest<count;dest++){
   Vmm m(issuer,dest);auto p=(unsigned*)m.va;RT(cudaMemcpy(p,chain.data(),32768,cudaMemcpyHostToDevice));
   RT(cudaDeviceSynchronize());
   for(int j=-2;j<15;j++){
    hot<<<1,32>>>(p,duration,1031);unsigned long long h[3];RT(cudaMemcpy(h,duration,24,cudaMemcpyDeviceToHost));
    if(h[2]!=((1031*137)%256)*32)return 8;
    if(j>=0)printf("%d,%d,%d,1031,%.6f,%.6f,%llu\n",issuer,dest,j,h[0]/1031.,h[1]/1031.,h[2]);
   }
   fflush(stdout);
  }
  return 0;
 }
 Gemm g;g.t.start();g.run(48);g.t.stop();auto each=g.t.us()/48;
 RT(cudaFuncSetAttribute(write_tma,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
 puts("target,tile_B,active_ctas,mode,trial,repeats,us,payload_GBps,single_step_cycles,gemms,gemm_us,gemm_TF,errors");
 for(int owner:{0,1}){
  Vmm m(0,owner);auto p=(unsigned*)m.va;
  for(int tile:{128,512,2048,8192,16384,32768,65536})for(int grid:{1,1184}){
   int tiles=grid==1?1:bytes/tile;
   auto submit=[&](int n){write_tma<<<grid,128,tile,t.s>>>(p,tile,tiles,n,duration);RT(cudaGetLastError());};
   RT(cudaMemset(p,0,tiles*tile));RT(cudaDeviceSynchronize());
   t.start();submit(1);t.stop();double solo=t.us();
   int reps=grid==1?256:max(1,min(12,int(5000./solo)));
   const bool mix=grid!=1 && tile>=2048;
   int mm=max(2,int(solo*reps/each));
   for(int j=-1;j<11;j++)for(int k=0;k<(mix?3:1);k++){
    int mode=(mix?(j+k+3)%3:0);
    if(mode){g.t.start();g.run(mm);g.t.stop();}
    if(mode!=1){t.start();submit(reps);t.stop();}
    double us=mode!=1?t.us():0,gu=mode?g.t.us():0;
    unsigned long long cycles=0;
    if(mode!=1&&grid==1)RT(cudaMemcpy(&cycles,duration,8,cudaMemcpyDeviceToHost));
    int err=0;
    if(mode!=1){
     RT(cudaSetDevice(owner));int*errp=alloc<int>(1);RT(cudaMemset(errp,0,4));
     verify<<<1024,256>>>(p,tile*tiles/4,tile/4-1,errp);RT(cudaMemcpy(&err,errp,4,cudaMemcpyDeviceToHost));RT(cudaFree(errp));RT(cudaSetDevice(0));
     if(err){fprintf(stderr,"bad words=%d\n",err);return 6;}
    }
    if(j>=0)printf("%s,%d,%d,%s,%d,%d,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%d\n",owner?"peer":"local",tile,grid,mode==0?"TMA":mode==1?"gemm":"both",j,mode==1?0:reps,us,us?double(tiles)*tile*reps/1.e3/us:0,double(cycles)/reps,mode?mm:0,gu,gu?2.*g.n*g.n*g.n*mm/1e6/gu:0,err);
   }
   g.check();fflush(stdout);
  }
 }
 return 0;
}
