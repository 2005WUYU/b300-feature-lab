// Validate the saved outputs with an independent single-load kernel, a reversed
// vector permutation, different allocation offsets, and rotated input owners.
#define main old_main
#include "../../nvls8.cu"
#undef main
#include <fstream>
#include <cstring>
__global__ void fresh(){asm volatile("fence.proxy.alias;":::"memory");}
template<int t> __global__ void single(const uint4* p,uint4* output,unsigned n){
 unsigned i=threadIdx.x+blockDim.x*blockIdx.x;
 if(i>=n)return;
 const uint4* addr=p+n-1-i;
 uint4 x;
 asm volatile("fence.proxy.alias;":::"memory");
 #define GET(s) asm volatile("multimem.ld_reduce.relaxed.sys.global.add." s " {%0,%1,%2,%3},[%4];":"=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w):"l"(addr):"memory")
 if constexpr(t==1) GET("acc::f32.v4.bf16x2");
 if constexpr(t==2) GET("v4.e4m3x4");
 if constexpr(t==0) GET("v4.f32");
 #undef GET
 output[i]=x;
}
template<int t> void verify(Resources &s,string dir,bool pack){
 string fmt=t==2?"e4m3":t==1?"bf16":"f32";
 string a=dir+(pack?"/packed/":"/")+fmt;
 size_t b=(1u<<18)*(4>>t);
 vector<unsigned char> host(8*b),want(b),res(b),back(b);
 if(!ifstream(a+(pack?".test":".inputs.bin"),ios::binary).read((char*)host.data(),host.size()))throw runtime_error("input");
 if(!ifstream(a+(pack?".res":".outputs.bin"),ios::binary).read((char*)want.data(),b))throw runtime_error("reference");
 for(int pass=0;pass<3;pass++){
   size_t off=16+pass*(2u<<20);
   for(int g=7;g>=0;g--){
     CK(cudaSetDevice(g));
     auto ptr=(void*)(s.local[g].addr+off);
     auto in=host.data()+(((7-g)+pass*3)%8)*b;
     CK(cudaMemcpy(ptr,in,b,cudaMemcpyHostToDevice));
     fresh<<<1,1>>>();CK(cudaDeviceSynchronize());
     CK(cudaMemcpy(back.data(),ptr,b,cudaMemcpyDeviceToHost));
     if(memcmp(in,back.data(),b))throw runtime_error("local data");
   }
   for(int g:{1,4,6}){
      CK(cudaSetDevice(g));CK(cudaMemset(s.out[g],0xa5,b));
      single<t><<<b/(16*64),64>>>((uint4*)(s.all.addr+off),s.out[g],b/16);
      CK(cudaMemcpy(res.data(),s.out[g],b,cudaMemcpyDeviceToHost));
      size_t bad=0;
      for(size_t k=0;k<b;k++)bad+=res[k]!=want[b-16-(k/16)*16+k%16];
      printf("%s,%d,%d,%zu,%d,%zu,%zu\n",fmt.c_str(),pack,pass,off,g,b,bad);
      if(bad)ofstream(dir+"/single/"+fmt+"_"+to_string(pack)+"_"+to_string(pass)+"_"+to_string(g)+".bin",ios::binary).write((char*)res.data(),b);
   }
 }
}
int main(int argc,char**argv){
 if(argc!=2)return 5;
 puts("format,packed,pass,offset,issuer,bytes,different_bytes");
 {Resources s;s.init();verify<2>(s,argv[1],true);verify<1>(s,argv[1],true);
 verify<2>(s,argv[1],false);verify<1>(s,argv[1],false);verify<0>(s,argv[1],false);}
 return clean_errors!=0;
}
