// Reuse the original multicast binding and reduction kernel; change numerical tests,
// add full address validation for multicast stores and measure payload counters.
#define main original_main
#include "../../nvls8.cu"
#undef main
#include "meter.h"
#include <array>
#include <random>
#include <fstream>
#include <numeric>
constexpr unsigned L=1u<<18;
__global__ void aliasFence(){asm volatile("fence.proxy.alias;":::"memory");}
__global__ void broadcast(uint4* p,int n,int repeats,unsigned key){
 for(int r=0;r<repeats;r++) for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=blockDim.x*gridDim.x){
    unsigned x=(j*4+key+r)*0x1bef437bu;
    unsigned y=x+0x1bef437bu, z=y+0x1bef437bu, w=z+0x1bef437bu;
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0],{%1,%2,%3,%4};"::"l"(p+j),"r"(x),"r"(y),"r"(z),"r"(w):"memory");
 }
 asm volatile("fence.proxy.alias;":::"memory");
}
__global__ void checkBC(unsigned* p,int n,unsigned key,unsigned *err){
 asm volatile("fence.proxy.alias;":::"memory");
 int bad=0;
 for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=blockDim.x*gridDim.x)
    bad+=p[j]!=(j+key)*0x1bef437bu;
 if(bad)atomicAdd(err,bad);
}
template<int T>
void challenge(Resources &s, string dir){
 const string fmt=T==2?"e4m3":T==1?"bf16":"f32";
 const int bytes=L*(4>>T);
 std::vector<unsigned char> values(bytes*8);
 mt19937 rng(1041+T);
 for(int r=0;r<N;r++){
   for(int j=0;j<L;j++){
     unsigned a=rng();
     // First L/4: one-hot origin by element, remaining signed, normal numbers,
     // with exponents chosen so that the E4M3 sum cannot exceed 448.
     if(T==2)values[r*bytes+j]=j<L/4?((j%8==r)?0x28+((j*7+j/8)%48):0):(((a>>24)&128)|(1+a%103));
     if(T==1){uint16_t v=j<L/4?((j%8==r)?0x3880+((j*7+j/8)%3072):0):(((a>>16)&32768)|(0x3900+a%0xe00));
       memcpy(values.data()+r*bytes+j*2,&v,2);}
     if(!T){uint32_t v=j<L/4?((j%8==r)?0x3b800000u+((j*189739u)%0x6800000):0):((a&0x80000000u)|(0x39000000+(a%0xe000000u)));
       memcpy(values.data()+r*bytes+j*4,&v,4);}
   }
 }
 ofstream(dir+"/"+fmt+".inputs.bin",ios::binary).write((char*)values.data(),values.size());
 ofstream f(dir+"/"+fmt+".outputs.bin",ios::binary);
 auto result=vector<char>(bytes);
 // Deliberately change both device order and issuer. Each permutation repeats twice.
 for(int offset:{0,1,3,7}){
  for(int g=0;g<8;g++){
    CK(cudaSetDevice(g));CK(cudaMemcpy((void*)s.local[g].addr,&values[bytes*((g+offset)%8)],bytes,cudaMemcpyHostToDevice));
    aliasFence<<<1,32>>>();CK(cudaDeviceSynchronize());
  }
  for(int owner:{0,3,7})for(int repeat=0;repeat<2;repeat++){
    CK(cudaSetDevice(owner));CK(cudaMemset(s.out[owner],0xff,bytes));
    nvls8<T><<<16,128>>>((uint4*)s.all.addr,s.out[owner],bytes/16,1);
    CK(cudaMemcpy(result.data(),s.out[owner],bytes,cudaMemcpyDeviceToHost));
    f.write(result.data(),bytes);
  }
 }
}
using Ends=array<Payload,N>;
void printMeter(string op,int trial,int initiators,int reps,Ends &a,Ends &b,double ms,unsigned long long errors) {
 long long tx=0,rx=0;
 for(int g=0;g<8;g++){tx+=b[g].tx-a[g].tx;rx+=b[g].rx-a[g].rx;}
 printf("%s,%d,%d,%d,%zu,%.7f,%.6f,%lld,%lld,%llu",op.c_str(),trial,initiators,reps,BYTES*reps,ms,ms?double(BYTES)*reps/(ms*1e6):0.,tx,rx,errors);
 for(int g=0;g<8;g++)printf(",%lld,%lld",b[g].tx-a[g].tx,b[g].rx-a[g].rx);
 puts("");fflush(stdout);if(errors)throw runtime_error("output mismatch");
}
int main(int argc,char**argv){
 if(argc!=2||nvmlInit_v2()!=NVML_SUCCESS)return 7;
 try{
  Resources s;s.init();
  Ends m;for(int g=0;g<8;g++)m[g].init(g);
  auto snapshot=[&](){usleep(10000);for(auto &h:m)h.get();return m;};
  challenge<2>(s,argv[1]);challenge<1>(s,argv[1]);challenge<0>(s,argv[1]);
  printf("op,trial,issuers,reps,logical_B,max_ms,logical_GBps,tx_B,rx_B,bad");
  for(int i=0;i<8;i++)printf(",tx%d_B,rx%d_B",i,i);
  puts("");
  auto a=snapshot(),b=snapshot();printMeter("idle",-1,0,0,a,b,0,0);
  constexpr int reps=8;
  for(int r=-1;r<8;r++){
    const unsigned key=10000u+63u*r;
    int g=(r+8)%8;
    CK(cudaSetDevice(g));a=snapshot();
    CK(cudaEventRecord(s.start[g]));
    broadcast<<<1024,256>>>((uint4*)s.all.addr,BYTES/16,reps,key);
    CK(cudaEventRecord(s.stop[g]));CK(cudaEventSynchronize(s.stop[g]));
    float ms;CK(cudaEventElapsedTime(&ms,s.start[g],s.stop[g]));b=snapshot();
    unsigned long long bad=0;
    for(int j=0;j<8;j++){
      CK(cudaSetDevice(j));CK(cudaMemset(s.errors[j],0,4));
      checkBC<<<1024,256>>>((unsigned*)s.local[j].addr,BYTES/4,key+reps-1,s.errors[j]);unsigned fail;
      CK(cudaMemcpy(&fail,s.errors[j],4,cudaMemcpyDeviceToHost));bad+=fail;
    }
    printMeter("broadcast",r,1,reps,a,b,ms,bad);
  }
  for(int i=0;i<N;i++){
    CK(cudaSetDevice(i));pattern<2><<<512,256>>>((unsigned*)s.local[i].addr,BYTES/4,0,i,nullptr);
    CK(cudaDeviceSynchronize());
  }
  for(int r=-1;r<9;r++)for(int count:{1,8}){
   // A host launch per issuer, event duration excludes synchronization and meter queries.
   const int span=BYTES/count; array<float,N> duration{};
   for(int g=0;g<count;g++){
     CK(cudaSetDevice(g));CK(cudaMemset(s.out[g],0xff,span));CK(cudaDeviceSynchronize());
   }
   a=snapshot();
   for(int g=0;g<count;g++){
     CK(cudaSetDevice(g));CK(cudaEventRecord(s.start[g]));
     nvls8<2><<<256,256>>>((uint4*)(s.all.addr+span*g),s.out[g],span/16,reps);
     CK(cudaEventRecord(s.stop[g]));
   }
   for(int g=0;g<count;g++){
     CK(cudaSetDevice(g));CK(cudaEventSynchronize(s.stop[g]));CK(cudaEventElapsedTime(&duration[g],s.start[g],s.stop[g]));
   }
   b=snapshot();unsigned long long bad=0;
   for(int g=0;g<count;g++){
     CK(cudaSetDevice(g));CK(cudaMemset(s.errors[g],0,4));
     pattern<2><<<512,256>>>((unsigned*)s.out[g],span/4,g*span/4,g,s.errors[g]);unsigned fail;
     CK(cudaMemcpy(&fail,s.errors[g],4,cudaMemcpyDeviceToHost));bad+=fail;
   }
   printMeter("load_reduce",r,count,reps,a,b,*max_element(duration.begin(),duration.end()),bad);
  }
 }catch(exception &e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
 nvmlShutdown();return clean_errors!=0;
}
