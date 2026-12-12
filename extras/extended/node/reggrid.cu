// Keep the input live across a CTA barrier. Query actual registers, not source-level demand.
#include "base.cuh"
template<int N> __global__ void pressure(unsigned *p){
 unsigned v[N]; int t=threadIdx.x;
 #pragma unroll
 for(int i=0;i<N;i++)v[i]=p[t+i*256];
 __syncthreads();
 #pragma unroll
 for(int i=0;i<N;i++)p[t+(N-1-i)*256]=v[i]*37+927;
}
template<int N> void query(unsigned*p){
 cudaFuncAttributes a; RT(cudaFuncGetAttributes(&a,pressure<N>));
 for(int t:{32,64,96,128,160,192,256,320,512}){
  int k; RT(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&k,pressure<N>,t,0));
  if(t==256){
   vector<unsigned> src(N*256),v(N*256);
   for(int j=0;j<256*N;j++)src[j]=j*73837u+N;
   RT(cudaMemcpy(p,src.data(),src.size()*4,cudaMemcpyHostToDevice));
   pressure<N><<<1,256>>>(p);
   RT(cudaMemcpy(v.data(),p,v.size()*4,cudaMemcpyDeviceToHost));
   for(int i=0;i<N*256;i++)if(v[i]!=src[(N-1-i/256)*256+i%256]*37u+927u)exit(8);
  }
  printf("%d,%d,%d,%zu,%d\n",N,t,a.numRegs,a.localSizeBytes,k);
 }
 if constexpr(N<128)query<N+1>(p);else if constexpr(N<220)query<N+4>(p);
}
int main(){puts("demand,threads,registers,local_B,blocks_per_sm");query<16>(alloc<unsigned>(224*256));}
