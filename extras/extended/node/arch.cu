// Same legacy warp BF16 MMA and packed E4M3 conversions in every target. No JIT.
#include "base.cuh"
__global__ void same(unsigned input,int iters,float *out,unsigned *dst){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 float d[4][4]={};unsigned r[4]={input,input,input,input};
 for(int i=0;i<iters;i++){
  #pragma unroll
  for(int k=0;k<32;k++){
#ifdef QUANT
   auto &v=r[k%4];unsigned short a;
   asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;":"=h"(a):"f"(__uint_as_float(v)),"f"(1.f));
   v=(unsigned(a)<<16)|a;
#else
   auto &v=d[k%4];
   asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%4,%4,%4},{%4,%4},{%0,%1,%2,%3};"
            :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]):"r"(input));
#endif
  }
 }
 #pragma unroll
 for(int l=0;l<4;l++){
#ifdef QUANT
  dst[4*j+l]=r[l];
#else
  for(int h=0;h<4;h++)out[j*16+l*4+h]=d[l][h];
#endif
 }
}
int main(){
 constexpr int t=148*8*128,n=256;
 auto a=alloc<float>(t*16);auto b=alloc<unsigned>(t*4);
 Timer tm;
 for(int i=-3;i<15;i++){
  tm.start();same<<<t/128,128,0,tm.s>>>(0x3f803f80,n,a,b);RT(cudaGetLastError());tm.stop();double us=tm.us();
  if(i>=0)printf("%d,%.7f,%.7f\n",i,us,
#ifdef QUANT
   double(t)*32*n*2/us/1e6
#else
   double(t)/32*32*n*2*16*8*16/us/1e6
#endif
  );
 }
#ifdef QUANT
 vector<unsigned> h(t*4);RT(cudaMemcpy(h.data(),b,h.size()*4,cudaMemcpyDeviceToHost));
 fprintf(stderr,"sample=%08x\n",h[0]);for(auto q:h)if(q!=0x00380038u)return 5;
#else
 vector<float> h(t*16);RT(cudaMemcpy(h.data(),a,h.size()*4,cudaMemcpyDeviceToHost));
 for(auto q:h)if(q!=float(n*8*16))return 6;
#endif
 fprintf(stderr,"validated=%zu\n",h.size());
}
