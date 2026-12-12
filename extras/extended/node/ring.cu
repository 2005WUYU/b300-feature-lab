// Every rank sends to its successor via the copy engine. Timed steady intervals are per rank.
#include "base.cuh"
#include "../chiplet/tensor_ops.cuh"
#include <pthread.h>
#include <thread>
#include <nvml.h>
using namespace b300_power;
constexpr int ranks=8, B=256<<20;
unsigned* dst[ranks];unsigned* src[ranks];pthread_barrier_t bar;
void group(){pthread_barrier_wait(&bar);}
__global__ void verify_ring(unsigned*p,int n,unsigned v,int*bad){
 int e=0;for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)e+=p[i]!=v;
 if(e)atomicAdd(bad,e);
}
void worker(int rank,int seconds){
 const int target=(rank+1)%ranks;
 RT(cudaSetDevice(rank));
 nvmlDevice_t dev;char id[32];RT(cudaDeviceGetPCIBusId(id,sizeof id,rank));if(nvmlDeviceGetHandleByPciBusId_v2(id,&dev))exit(11);
 Timer tm,ce;int *err=alloc<int>(1);
 RT(cudaFuncSetAttribute(tc<96,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,128<<10));
 constexpr int count=8,loops=2048;
 Sample* s=alloc<Sample>(148*count);vector<Sample> saved(148*count);
 auto fire=[&](int i,bool init){tc<96,false><<<148,128,128<<10,tm.s>>>(loops,s+i*148,Map{},init);RT(cudaGetLastError());};
 fire(0,true);RT(cudaStreamSynchronize(tm.s));RT(cudaMemcpy(saved.data(),s,148*sizeof(Sample),cudaMemcpyDeviceToHost));
 for(int j=0;j<148;j++)if(saved[j].errors)exit(5);
 for(int mode:{0,1,2,3}){
  bool math=mode!=0,copy=mode==2||mode==0;
  RT(cudaMemset(dst[rank],0,B));RT(cudaDeviceSynchronize());group();
  unsigned long long e0,e1;int kernels=0,transfers=0,errors=0;double sumc=0,summ=0;
  if(nvmlDeviceGetTotalEnergyConsumption(dev,&e0))exit(8);
  long long start=epoch(),end;
  do {
   if(math){tm.start();for(int i=0;i<count;i++)fire(i,false);tm.stop();}
   if(copy){ce.start();for(int i=0;i<104;i++)RT(cudaMemcpyPeerAsync(dst[target],target,src[rank],rank,B,ce.s));ce.stop();transfers+=104;}
   if(math){summ+=tm.us();kernels+=count;}
   if(copy)sumc+=ce.us();
   if(math){
    RT(cudaMemcpy(saved.data(),s,148*count*sizeof(Sample),cudaMemcpyDeviceToHost));
    for(auto &x:saved){errors+=x.errors;if(x.math_end<=x.math_begin)errors++;}
   }
   end=epoch();
  }while(end-start<1000000000LL*(math?seconds:5));
  if(nvmlDeviceGetTotalEnergyConsumption(dev,&e1))exit(9);
  group();
  if(copy){
   RT(cudaMemset(err,0,4));verify_ring<<<2048,256>>>(dst[rank],B/4,0x01010101u*((rank+7)%8+1),err);int e;
   RT(cudaMemcpy(&e,err,4,cudaMemcpyDeviceToHost));errors+=e;
  }
  double ops=2.*128*256*96*148*(loops*32+1)*kernels;
  printf("%d,%s,%d,%lld,%lld,%llu,%llu,%.6f,%d,%d,%.4f,%.4f,%.6f,%.6f,%.6f,%d\n",rank,id,mode,start,end,e0,e1,double(e1-e0)*1e6/(end-start),kernels,transfers,summ,sumc,
    summ?ops/1e9/summ:0,ops/1e6/(end-start),double(B)*transfers/(end-start),errors);fflush(stdout);
  if(errors)exit(6);
  group();
 }
}
int main(int argc,char**argv){
 int seconds=argc>1?atoi(argv[1]):30;
 if(nvmlInit_v2())return 2;
 pthread_barrier_init(&bar,nullptr,ranks);
 for(int i=0;i<ranks;i++){RT(cudaSetDevice(i));src[i]=alloc<unsigned>(B/4);dst[i]=alloc<unsigned>(B/4);RT(cudaMemset(src[i],i+1,B));RT(cudaDeviceSynchronize());}
 for(int i=0;i<ranks;i++){RT(cudaSetDevice(i));RT(cudaDeviceEnablePeerAccess((i+1)%8,0));}
 puts("gpu,pci,mode,start_ns,end_ns,start_mj,end_mj,watts,launches,copies,event_tc_us,event_ce_us,kernel_PF,wall_PF,wall_tx_GBps,errors");
 vector<thread> th;for(int i=0;i<8;i++)th.emplace_back(worker,i,seconds);for(auto&t:th)t.join();
 nvmlShutdown();
}
