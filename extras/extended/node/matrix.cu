#define main bench_peer
#include "peer.cu"
#undef main
int main(){
 int n;RT(cudaGetDeviceCount(&n));if(n!=8)return 2;
 for(int rank=0;rank<8;rank++){
  char v[2]={char('0'+rank),0};char *argv[]={nullptr,v};
  if(bench_peer(2,argv))return 1;
 }
}
