// nvcc -std=c++17 -arch=sm_103a -O3 de.cu -lcuda -lcublas -lz -l:liblz4.so.1 -l:libsnappy.so.1 -o de
#include "base.cuh"
#include <zlib.h>
#include <cstring>
extern "C" int LZ4_compress_default(const char*,char*,int,int);
extern "C" int snappy_compress(const char*,size_t,char*,size_t*);
struct Mem{
 CUdeviceptr ptr;CUmemGenericAllocationHandle h;
 Mem(size_t bytes){
  CUmemAllocationProp ap{};ap.type=CU_MEM_ALLOCATION_TYPE_PINNED;ap.location={CU_MEM_LOCATION_TYPE_DEVICE,0};ap.allocFlags.usage=CU_MEM_CREATE_USAGE_HW_DECOMPRESS;
  size_t gran;DR(cuMemGetAllocationGranularity(&gran,&ap,CU_MEM_ALLOC_GRANULARITY_MINIMUM));bytes=(bytes+gran-1)/gran*gran;
  DR(cuMemCreate(&h,bytes,&ap,0));DR(cuMemAddressReserve(&ptr,bytes,0,0,0));DR(cuMemMap(ptr,bytes,0,h,0));
  CUmemAccessDesc acc{};acc.location=ap.location;acc.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;DR(cuMemSetAccess(ptr,bytes,&acc,1));unsigned ok=0;DR(cuPointerGetAttribute(&ok,CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE,ptr));if(!ok)exit(7);
 }
};
__global__ void verify(const uint32_t *out,const uint32_t *ref,size_t n,int mask,int *bad){
 int v=0;for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)v+=out[i]!=ref[i&mask];if(v)atomicAdd(bad,v);
}
int main(int argc,char**argv){
 RT(cudaSetDevice(0));int mask,maxB;DR(cuDeviceGetAttribute(&mask,CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK,0));DR(cuDeviceGetAttribute(&maxB,CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_MAXIMUM_LENGTH,0));fprintf(stderr,"algorithm_mask=%d max_B=%d\n",mask,maxB);
 constexpr size_t MAX=4ull<<30;Mem src(MAX),dst(MAX),actual(4096);auto ref=alloc<char>(maxB);auto bad=alloc<int>(1);Timer t;Gemm g;
 vector<char> data(maxB),comp(maxB*2);
 unsigned u=123;for(int i=0;i<maxB;i++){u=u*1664525u+1013904223u;data[i]=(i%256<128)?(u>>24):data[i-128];}
 RT(cudaMemcpy(ref,data.data(),maxB,cudaMemcpyHostToDevice));
 puts("algorithm,block_B,batch,compressed_block_B,mode,trial,submits,device_us,host_us,output_GBps,gemms,gemm_us,gemm_TF,errors");
 for(int a:{1,2,4})for(int n=4096;n<=min(4<<20,maxB);n*=4){
  if(!(a&mask)||(argc>1&&a!=atoi(argv[1])))continue;
  size_t sz=comp.size();
  if(a==1){z_stream z{};if(deflateInit2(&z,1,Z_DEFLATED,-15,8,Z_DEFAULT_STRATEGY)!=Z_OK)return 6;z.next_in=(Bytef*)data.data();z.avail_in=n;z.next_out=(Bytef*)comp.data();z.avail_out=sz;if(deflate(&z,Z_FINISH)!=Z_STREAM_END)return 7;sz=z.total_out;deflateEnd(&z);}
  if(a==2 && snappy_compress(data.data(),n,comp.data(),&sz))return 8;
  if(a==2){ // libsnappy prepends the varint size. DE expects the raw token stream.
    size_t skip=0;unsigned int expected=0;
    for(;;){unsigned x=(unsigned char)comp[skip];expected|=(x&127)<<(7*skip);skip++;if(!(x&128))break;}
    if(expected!=n)return 8;
    sz-=skip;memmove(comp.data(),comp.data()+skip,sz);
  }
  if(a==4)sz=LZ4_compress_default(data.data(),comp.data(),n,sz);
  if(!sz||sz>n)return 9;
  RT(cudaMemcpy((void*)src.ptr,comp.data(),sz,cudaMemcpyHostToDevice));
  for(size_t m=1;m<1024;m*=2)RT(cudaMemcpy((void*)(src.ptr+n*m),(void*)src.ptr,n*m,cudaMemcpyDeviceToDevice));
  RT(cudaDeviceSynchronize());
  for(int count:{1,4,16,64,256,1024}){
   size_t bytes=size_t(count)*n;
   vector<CUmemDecompressParams> p(count);
   for(size_t i=0;i<count;i++){auto &q=p[i];q.srcNumBytes=sz;q.dstNumBytes=n;q.src=(void*)(src.ptr+i*n);q.dst=(void*)(dst.ptr+i*n);q.dstActBytes=(unsigned*)(actual.ptr+i*4);q.algo=(CUmemDecompressAlgorithm)a;}
   auto submit=[&](int num){for(int j=0;j<num;j++){size_t idx=0;DR(cuMemBatchDecompressAsync(p.data(),count,0,&idx,t.s));}};
   auto validate=[&](){
     vector<unsigned>lens(count);RT(cudaMemcpy(lens.data(),(void*)actual.ptr,4*count,cudaMemcpyDeviceToHost));for(auto x:lens)if(x!=n){fprintf(stderr,"length %u != %d\n",x,n);exit(10);}
     RT(cudaMemset(bad,0,4));verify<<<2048,256>>>((unsigned*)dst.ptr,(unsigned*)ref,bytes/4,n/4-1,bad);int e;RT(cudaMemcpy(&e,bad,4,cudaMemcpyDeviceToHost));if(e)exit(12);
   };
   const int reps=(count==256&&n==1048576)?8:min(16,max(1,int((256<<20)/bytes)));
   RT(cudaMemset((void*)dst.ptr,0xa5,bytes));RT(cudaDeviceSynchronize());t.start();submit(reps);t.stop();double us=t.us();validate();
   const bool overlap=bytes==(256<<20) && count==256;
   int gemms=0;
   if(overlap){g.t.start();g.run(24);g.t.stop();gemms=max(1,int(24*us/g.t.us()+.5));}
   for(int r=0;r<11;r++){
    int modes=overlap?3:1;
    for(int k=0;k<modes;k++){
     int mode=(k+r)%modes;double begin=wall();
     if(mode){g.t.start();g.run(gemms);g.t.stop();}
     if(mode!=1){t.start();submit(reps);t.stop();}
     double dur=mode!=1?t.us():0,gu=mode?g.t.us():0,host=(wall()-begin)*1e6;
     printf("%s,%d,%d,%zu,%s,%d,%d,%.6f,%.6f,%.6f,%d,%.6f,%.6f,0\n",a==1?"deflate":a==2?"snappy":"lz4",n,count,sz,mode==0?"DE":mode==1?"gemm":"both",r,mode==1?0:reps,dur,host,dur?bytes*reps/1000./dur:0,mode?gemms:0,gu,gu?2.*g.n*g.n*g.n*gemms/1e6/gu:0);
    }
   }
   validate();if(overlap)g.check();fflush(stdout);
  }
  fprintf(stderr,"PASS algo=%d n=%d sz=%zu\n",a,n,sz);
 }
}
