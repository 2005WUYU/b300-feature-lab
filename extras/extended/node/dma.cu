// nvcc -O3 -std=c++17 -arch=sm_103a dma.cu -Xcompiler=-pthread -o dma
#include "base.cuh"
#include <cstring>
#include <thread>
#include <atomic>
#include <sched.h>
#include <pthread.h>
constexpr size_t limit=2ull<<30;
__global__ void check(const unsigned*p,size_t n,int*bad){
 int e=0;for(size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=blockDim.x*gridDim.x)e+=p[j]!=unsigned(j*123456789+777);
 if(e)atomicAdd(bad,e);
}
int main(){
 RT(cudaSetDevice(0));auto dev=alloc<unsigned>(limit/4),scratch=alloc<unsigned>(limit/4);auto bad=alloc<int>(1);
 cpu_set_t cpuset;CPU_ZERO(&cpuset);for(int i=90;i<91;i++)CPU_SET(i,&cpuset);
 if(sched_setaffinity(0,sizeof(cpuset),&cpuset))return 8;
 puts("host,direction,bytes,threads,trial,reps,wall_us_per_copy,GBps,errors");
 for(int pinned=0;pinned<=1;pinned++){
  unsigned *host;
  if(pinned)RT(cudaMallocHost(&host,limit));else host=(unsigned*)malloc(limit);
  if(!host)return 9;
  for(size_t i=0;i<limit/4;i++)host[i]=unsigned(i*123456789+777);
  RT(cudaMemcpy(scratch,host,limit,cudaMemcpyHostToDevice));
  for(int threads:{1,2,4,8,16}){
   if(!pinned&&threads>1)continue;
   for(size_t bytes=4096;bytes<=limit;bytes*=2){
    if(threads>1&&(bytes<(1<<20)||(__builtin_ctzll(bytes)%2&&bytes!=limit)))continue;
    for(int dir=0;dir<2;dir++){
     int reps=max(1,min(int((64<<20)/bytes),128));
     if(dir)memset(host,0,bytes);else RT(cudaMemset(dev,0,bytes));RT(cudaDeviceSynchronize());
     atomic<int> ready{0},done{0},trigger{0};vector<thread> workers;
     for(int tid=0;tid<threads;tid++)workers.emplace_back([&,tid](){
       RT(cudaSetDevice(0));cpu_set_t pc;CPU_ZERO(&pc);CPU_SET(72+tid,&pc);if(pthread_setaffinity_np(pthread_self(),sizeof(pc),&pc))exit(11);
       cudaStream_t ss[2];for(auto&s:ss)RT(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
       const size_t part=bytes/threads,chunk=min(size_t(8<<20),part/2);
       const size_t rounds=part/chunk;
       ready++;
       for(int trial=1;trial<=11;trial++){
         while(trigger.load()<trial)std::this_thread::yield();
         for(int r=0;r<reps;r++)for(size_t j=0;j<rounds;j++){
           size_t off=(tid*part+j*chunk)/4;
           // disjoint chunks, same stream orders each chunk across reuses
           if(dir)RT(cudaMemcpyAsync(host+off,scratch+off,chunk,cudaMemcpyDeviceToHost,ss[j&1]));
           else RT(cudaMemcpyAsync(dev+off,host+off,chunk,cudaMemcpyHostToDevice,ss[j&1]));
         }
         for(auto s:ss)RT(cudaStreamSynchronize(s));
         done++;
       }
       for(auto s:ss)RT(cudaStreamDestroy(s));
     });
     while(ready<threads)this_thread::yield();
     double results[11];
     for(int j=0;j<11;j++){
      double start=wall();trigger=j+1;while(done<(j+1)*threads)this_thread::yield();
      results[j]=(wall()-start)*1e6/reps;
     }
     for(auto &w:workers)w.join();
     if(dir)RT(cudaMemcpy(dev,host,bytes,cudaMemcpyHostToDevice));
     RT(cudaMemset(bad,0,4));check<<<2048,256>>>(dev,bytes/4,bad);int e;RT(cudaMemcpy(&e,bad,4,cudaMemcpyDeviceToHost));if(e)return 10;
     for(int j=2;j<11;j++)printf("%s,%s,%zu,%d,%d,%d,%.6f,%.6f,%d\n",pinned?"pinned":"pageable",dir?"D2H":"H2D",bytes,threads,j-2,reps,results[j],bytes/1.e3/results[j],e);
     if(dir)for(size_t i=0;i<bytes/4;i++)if(host[i]!=unsigned(i*123456789+777))return 12;
    }
    fflush(stdout);
   }
  }
  if(pinned)RT(cudaFreeHost(host));else free(host);
 }
}
