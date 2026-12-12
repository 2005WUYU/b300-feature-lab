// Per-rank CPU threads and streams. Disjoint communication and GEMM allocations.
#include "base.cuh"
#include <nccl.h>
#include <thread>
#include <pthread.h>
#define NC(x) do{auto rr=(x);if(rr!=ncclSuccess){fprintf(stderr,"%d %s\n",__LINE__,ncclGetErrorString(rr));exit(3);}}while(0)
__device__ float val(int rank,int i){return rank*64+((unsigned(i)*17u+(unsigned(i)>>8)+(unsigned(i)>>16)+(unsigned(i)>>24))&63);}
__global__ void init(float *a,int rank,int n){for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)a[i]=val(rank,i);}
__global__ void verify(float*b,int n,int op,int rank,int size,int*bad){
 int e=0,width=n/size;
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<(op==2?width:n);i+=gridDim.x*blockDim.x){
  float v=0;
  if(op==0||op==2){int j=i+(op==2?rank*width:0);v=size*val(0,j)+32*size*(size-1);}
  if(op==1)v=val(i/width,i%width);
  if(op==3)v=val(i/width,(rank*width)+(i%width));
  e+=b[i]!=v;
 }
 if(e)atomicAdd(bad,e);
}
pthread_barrier_t group;
void syncall(){pthread_barrier_wait(&group);}
double mt[8],gt[8],wt[8],per[8];int jobs;ncclComm_t comm[8];
void rankloop(int r,int sz){
 RT(cudaSetDevice(r));Timer t;Gemm g;
 const int cap=1<<28;auto a=alloc<float>(cap);auto b=alloc<float>(cap);auto errors=alloc<int>(1);
 init<<<4096,256>>>(a,r,cap);RT(cudaDeviceSynchronize());
 g.t.start();g.run(32);g.t.stop();per[r]=g.t.us()/32;
 const char *names[]={"AllReduce","AllGather","ReduceScatter","AllToAll"};
 auto slow=[&](double*v){return *max_element(v,v+sz);};
 for(int op=0;op<4;op++)for(int B:{4,16,32,64,256,4096,65536,1<<20,8<<20,32<<20,128<<20,512<<20,1<<30}){
  // Minimal 1 float per rank for collectives that require an equal split.
  if(op&&B<4*sz)continue;
  int n=B/4,reps=B<65536?64:(B<(32<<20)?20:B<(512<<20)?8:3);
  auto call=[&](){
   if(op==0)NC(ncclAllReduce(a,b,n,ncclFloat,ncclSum,comm[r],t.s));
   if(op==1)NC(ncclAllGather(a,b,n/sz,ncclFloat,comm[r],t.s));
   if(op==2)NC(ncclReduceScatter(a,b,n/sz,ncclFloat,ncclSum,comm[r],t.s));
   if(op==3)NC(ncclAlltoAll(a,b,n/sz,ncclFloat,comm[r],t.s));
  };
  syncall();call();call();RT(cudaStreamSynchronize(t.s));syncall();
  t.start();for(int j=0;j<reps;j++)call();t.stop();mt[r]=t.us();syncall();
  if(!r)jobs=clamp(int(round(slow(mt)/slow(per))),1,320);
  syncall();
  bool mixed=B==(128<<20)||B==(1<<30);
  for(int trial=0;trial<11;trial++)for(int k=0;k<(mixed?3:1);k++){
   int mode=mixed?(trial+k)%3:0;
   if(mode!=1)RT(cudaMemsetAsync(b,255,op==2?B/sz:B,t.s));
   RT(cudaStreamSynchronize(t.s));syncall();
   auto start=wall();
   if(mode==2){
    // match initial point with events, independent subsequent work
    t.start();RT(cudaStreamWaitEvent(g.t.s,t.x));g.t.start();g.run(jobs);g.t.stop();
    for(int i=0;i<reps;i++)call();t.stop();
   }else if(!mode){t.start();for(int i=0;i<reps;i++)call();t.stop();}
   else{g.t.start();g.run(jobs);g.t.stop();}
   mt[r]=mode!=1?t.us():0;gt[r]=mode?g.t.us():0;wt[r]=(wall()-start)*1.e6;
   syncall();
   if(mode!=1){
    RT(cudaMemset(errors,0,4));verify<<<4096,256>>>(b,n,op,r,sz,errors);int e;RT(cudaMemcpy(&e,errors,4,cudaMemcpyDeviceToHost));
    if(e){fprintf(stderr,"rank=%d op=%d B=%d errors=%d\n",r,op,B,e);exit(7);}
   }
   if(mode)g.check();
   syncall();
   if(!r){
    auto tm=slow(mt);auto tg=slow(gt);
    printf("%d,%s,%d,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,0\n",sz,names[op],B,mode==0?"comm":mode==1?"gemm":"both",trial,mode==1?0:reps,mode?jobs:0,tm,tg,slow(wt),tm?(double(B)*reps/1.e3/tm):0,tg?(2.*g.n*g.n*g.n*jobs/1.e6/tg):0);
    fflush(stdout);
   }
   syncall();
  }
 }
}
int main(int argc,char**argv){
 int n=atoi(argv[1]),v;if(n!=2&&n!=4&&n!=8)return 1;NC(ncclGetVersion(&v));fprintf(stderr,"NCCL=%d\n",v);
 NC(ncclCommInitAll(comm,n,nullptr));pthread_barrier_init(&group,nullptr,n);
 puts("ranks,op,total_B,mode,trial,repeats,gemms,max_comm_us,max_gemm_us,max_wall_us,alg_GBps,per_rank_TF,errors");
 vector<thread>threads;for(int i=0;i<n;i++)threads.emplace_back(rankloop,i,n);for(auto &t:threads)t.join();
 for(int i=0;i<n;i++){RT(cudaSetDevice(i));NC(ncclCommDestroy(comm[i]));}
}
