// nvcc -std=c++17 -Iinclude -gencode arch=compute_103a,code=sm_103a -O3 tma4.cu -lcuda
#include "base.cuh"
#include "hal/hal_common.cuh"
#include <cooperative_groups.h>
using namespace gpucalib;
using Map=CUtensorMap;
constexpr int n=1<<26, cols=32,rows=n/cols;
__host__ __device__ unsigned hashval(unsigned i){return i*0x9e3779b9u+127;}
__device__ unsigned ind(unsigned r,unsigned s){return (r/(4*s))*(4*s)+r/4%s+r%4*s;}
__global__ void init(unsigned *a){for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)a[i]=hashval(i);}
__global__ void check(const unsigned*out,int stride,int scatter,int *errors){
 int e=0;for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){int q=ind(i/cols,stride)*cols+i%cols;e+=scatter?out[q]!=hashval(i):out[i]!=hashval(q);}
 if(e)atomicAdd(errors,e);
}
template<int mode> __global__ void copy4(const __grid_constant__ Map map,const unsigned* in,unsigned*out,int stride){
 alignas(128) __shared__ unsigned x[1024];
 __shared__ uint64_t bar;
 int t=threadIdx.x,base=blockIdx.x*1024;
 unsigned b=hal::cvta_smem_u32(&bar);
 if(mode==0){
  if(!t){hal::mbarrier_init(b,1);hal::fence_proxy_async_shared();hal::mbarrier_arrive_expect_tx(b,4096);}
  __syncthreads();
 }
 if(mode==1){
  for(int j=t;j<1024;j+=128)x[j]=in[base+j];
  hal::fence_proxy_async_shared();__syncthreads();
 }
 if(mode<2 && !t){
  #pragma unroll
  for(int i=0;i<8;i++){
   int r=ind(base/32+i*4,stride);unsigned p=hal::cvta_smem_u32(x+128*i);
   if constexpr(mode==0)
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [%0],[%1,{0,%2,%3,%4,%5}],[%6];"::"r"(p),"l"(&map),"r"(r),"r"(r+stride),"r"(r+2*stride),"r"(r+3*stride),"r"(b):"memory");
   else asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile::scatter4.bulk_group [%1,{0,%2,%3,%4,%5}],[%0];"::"r"(p),"l"(&map),"r"(r),"r"(r+stride),"r"(r+2*stride),"r"(r+3*stride):"memory");
  }
  if(mode==0)hal::mbarrier_wait_parity(b,0);else asm volatile("cp.async.bulk.commit_group;cp.async.bulk.wait_group 0;":::"memory");
 }
 if(mode==0){
  __syncthreads();
  for(int j=t;j<1024;j+=128)out[base+j]=x[j];
 }else if(mode>=2){
  for(int j=t;j<1024;j+=128){
   int r=ind((base+j)/32,stride)*32+j%32;
   if(mode==2)out[base+j]=in[r];else out[r]=in[base+j];
  }
 }
}
template<int G> __global__ void pairload(const __grid_constant__ Map map,unsigned*out){
 alignas(128) __shared__ unsigned x[4096];__shared__ uint64_t bar;
 unsigned t=threadIdx.x,b=hal::cvta_smem_u32(&bar),p=hal::cvta_smem_u32(x);
 bool lead=(G==1)||!(blockIdx.x&1);
 if(!t&&lead){hal::mbarrier_init(b,1);hal::fence_proxy_async_shared();hal::mbarrier_arrive_expect_tx(b,G*16384);}
 if(G==2)hal::cluster_barrier();else __syncthreads();
 if(!t){
  int y=blockIdx.x*128;
  if constexpr(G==1)hal::tma_g2s_tensor_2d(p,(uint64_t)&map,0,y,b);
  else{
    b=hal::mapa_shared_cluster(b,0);
    asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,%2}],[%3];"::"r"(p),"l"(&map),"r"(y),"r"(b):"memory");
  }
  if(lead)hal::mbarrier_wait_parity(b,0);
 }
 if(G==2)hal::cluster_barrier();else __syncthreads();
 for(int j=t;j<4096;j+=128)out[blockIdx.x*4096+j]=x[j];
}
Map encode(unsigned*p,int h){
 Map map{};uint64_t sz[2]={cols,rows},st[1]={cols*4};uint32_t box[2]={cols,unsigned(h)},step[2]={1,1};
 DR(cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT32,2,p,sz,st,box,step,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));return map;
}
int main(int argc,char **argv){
 unsigned *a=alloc<unsigned>(n),*d=alloc<unsigned>(n);auto e=alloc<int>(1);
 init<<<1024,256>>>(a);RT(cudaDeviceSynchronize());Timer t;
 puts("mode,stride_rows,trial,elapsed_us,payload_GBps,errors");
 for(int mode=0;mode<6;mode++)for(int stride:{1,8,64,512,4096,65536}){
  if(mode>=4&&stride!=1)continue;
  if(argc>1&&atoi(argv[1])!=mode)continue;
  fprintf(stderr,"mode %d stride %d\n",mode,stride);
  Map map=encode(mode==1?d:a,mode>=4?128:1);
  const int g=n/1024;
  cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(n/4096);cfg.blockDim=dim3(128);cfg.stream=t.s;
  cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={2,1,1};cfg.attrs=&attr;cfg.numAttrs=1;
  for(int j=-2;j<13;j++){
   RT(cudaMemsetAsync(d,0,n*4,t.s));
   t.start();
   switch(mode){
    case 0:copy4<0><<<g,128,0,t.s>>>(map,a,d,stride);break;
    case 1:copy4<1><<<g,128,0,t.s>>>(map,a,d,stride);break;
    case 2:copy4<2><<<g,128,0,t.s>>>(map,a,d,stride);break;
    case 3:copy4<3><<<g,128,0,t.s>>>(map,a,d,stride);break;
    case 4:pairload<1><<<n/4096,128,0,t.s>>>(map,d);break;
    case 5:RT(cudaLaunchKernelEx(&cfg,pairload<2>,map,d));break;
   }
   RT(cudaGetLastError());t.stop();double us=t.us();
   RT(cudaMemset(e,0,4));check<<<2048,256>>>(d,stride,mode==1||mode==3,e);int bad;RT(cudaMemcpy(&bad,e,4,cudaMemcpyDeviceToHost));if(bad){fprintf(stderr,"errors=%d\n",bad);return 6;}
   const char* names[]={"gather4","scatter4","sm_gather","sm_scatter","cta1","cta2"};
   if(j>=0)printf("%s,%d,%d,%.7f,%.7f,%d\n",names[mode],stride,j,us,n*4/1e3/us,bad);
  }
  fflush(stdout);
 }
}
