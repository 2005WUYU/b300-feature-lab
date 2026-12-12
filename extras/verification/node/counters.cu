// This loads the original kernel exactly as used, shortening only its runtime iteration count.
#define main unused_orig
#include "../../ultra_fp4.cu"
#undef main
template<int K,int G> void collect(){
  DeviceBuffer<Result> d(148);d.zero();
  cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(148);cfg.blockDim=dim3(128);
  cudaLaunchAttribute a{};
  if constexpr(G==2){a.id=cudaLaunchAttributeClusterDimension;a.val.clusterDim={2,1,1};cfg.attrs=&a;cfg.numAttrs=1;}
  for(int i:{1,9}){
    CUDA_CHECK(cudaLaunchKernelEx(&cfg,mma_kernel<K,256,false,false,G>,i,d.data()));
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("%d,%d,%d,%d,%lld\n",K,G,i,(1+i*32)*148/G,2LL*128*256*K*(1+i*32)*148);
  }
}
int main(){puts("K,group,iters,expected_mma,logical_ops");collect<64,1>();collect<96,1>();collect<64,2>();collect<96,2>();}
