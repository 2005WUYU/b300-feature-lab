#define main original_nvls
#include "../../nvls8.cu"
#undef main
#include <fstream>
constexpr int L=1<<18;
__global__ void sync_alias(){asm volatile("fence.proxy.alias;":::"memory");}
template<int T> void round_trip(Resources &s,const string& path){
  int bytes=L*(4>>T);
  string prefix=path+(T==1?"/bf16":"/e4m3");
  vector<unsigned char> in(bytes*8),out(bytes);
  if(!ifstream(prefix+".test",ios::binary).read((char*)in.data(),8*bytes))throw runtime_error("input");
  ofstream dst(prefix+".res",ios::binary);
  for(int rank=0;rank<8;rank++){
    CK(cudaSetDevice(rank));
    CK(cudaMemcpy((void*)s.local[rank].addr,&in[rank*bytes],bytes,cudaMemcpyHostToDevice));
    sync_alias<<<1,32>>>();CK(cudaDeviceSynchronize());
  }
  for(int rank=0;rank<8;rank++){
    CK(cudaSetDevice(rank));CK(cudaMemset(s.out[rank],0xff,bytes));
    nvls8<T><<<16,128>>>((uint4*)s.all.addr,s.out[rank],bytes/16,1);
    CK(cudaMemcpy(out.data(),s.out[rank],bytes,cudaMemcpyDeviceToHost));dst.write((char*)out.data(),bytes);
  }
}
int main(int argc,char**argv){
 if(argc!=2)return 7;
 {Resources s;s.init();round_trip<1>(s,argv[1]);round_trip<2>(s,argv[1]);}
 return clean_errors!=0;
}
