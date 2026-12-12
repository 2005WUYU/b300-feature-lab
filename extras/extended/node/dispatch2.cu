// nvcc -O3 -arch=sm_103a -std=c++17 dispatch2.cu -o dispatch2
#include <string>
#include "base.cuh"
using U=unsigned long long;
__device__ __forceinline__ U ns(){U x;asm volatile("mov.u64 %0,%%globaltimer;":"=l"(x)::"memory");return x;}
__global__ void stamp(U *t){if(!threadIdx.x)t[blockIdx.x]=ns();}
template<bool P>
__global__ void producer(unsigned* p,U *tm,int n,unsigned seed){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(P)asm volatile("griddepcontrol.launch_dependents;":::"memory");
 unsigned v=seed+i;
 #pragma unroll 1
 for(int r=0;r<n;r++)asm volatile("mad.lo.u32 %0,%0,1664525,1013904223;":"+r"(v));
 p[i]=v;if(!i)tm[0]=ns();
}
template<bool P> __global__ void consumer(unsigned *p,unsigned*out,U*tm,int n,unsigned seed){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(!i)tm[1]=ns();unsigned v=(seed+i)^123u;
 #pragma unroll 1
 for(int r=0;r<n;r++)asm volatile("mad.lo.u32 %0,%0,1664525,1013904223;":"+r"(v));
 asm volatile(""::"r"(v):"memory");
 if(P)asm volatile("griddepcontrol.wait;":::"memory");
 out[i]=v^p[i];if(!i)tm[2]=ns();
}
template<bool P>void pair_run(FILE*f,Timer&t,int count,int n,unsigned *p,unsigned*out,U*tm){
 cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(count);cfg.blockDim=dim3(128);cfg.stream=t.s;
 cudaLaunchAttribute at{};at.id=cudaLaunchAttributeProgrammaticStreamSerialization;at.val.programmaticStreamSerializationAllowed=P;
 cfg.attrs=&at;cfg.numAttrs=1;
 int reps=32;
 for(int trial=-2;trial<15;trial++){
  unsigned k=trial+413;
  t.start();
  for(int j=0;j<reps;j++){
   producer<P><<<count,128,0,t.s>>>(p,tm,n,k+j);
   RT(cudaLaunchKernelEx(&cfg,consumer<P>,p,out,tm,n,k+j));
  }t.stop();auto us=t.us()/reps;U q[3];RT(cudaMemcpy(q,tm,sizeof(q),cudaMemcpyDeviceToHost));
  if(trial==0||trial==14){
   vector<unsigned>h(count*128);RT(cudaMemcpy(h.data(),out,h.size()*4,cudaMemcpyDeviceToHost));
   unsigned multiplier=1,bias=0;
   for(int r=0;r<n;r++){multiplier*=1664525u;bias=bias*1664525u+1013904223u;}
   for(int j=0;j<count*128;j++){unsigned seed=j+k+reps-1;
    if(h[j]!=((seed*multiplier+bias)^((seed^123u)*multiplier+bias))){fprintf(stderr,"pdl validation failed %d %d %u\n",P,trial,j);exit(9);}
   }
  }
  if(trial>=0)fprintf(f,"%d,%d,%d,%d,%d,%.6f,%lld,%llu\n",P,count,n,trial,reps,us,(long long)(q[0]-q[1]),q[2]-q[1]);
 }
}
int main(int argc,char**argv){
 if(argc!=2)return 1;
 string dir=argv[1];Timer t;
 auto tm=alloc<U>(1024*1024);
 auto p=alloc<unsigned>(592*128);auto out=alloc<unsigned>(592*128);
 FILE*f=fopen((dir+"/pdl.csv").c_str(),"w");
 fprintf(f,"pdl,ctas,lcg_steps,trial,repeats,pair_us,last_pair_cta0_overlap_ns,last_pair_consumer_ns\n");
 for(int count:{1,74,148,296,592})for(int n:{0,256,2048,8192}){
  pair_run<false>(f,t,count,n,p,out,tm);pair_run<true>(f,t,count,n,p,out,tm);
 }
 fclose(f);
 f=fopen((dir+"/dispatch.csv").c_str(),"w");
 fprintf(f,"kind,ctas,cluster,nodes,batches,trial,host_submit_us,device_span_us,first_to_last_cta0_us,wall_us\n");
 vector<U>h(1024*1024);
 for(int grid:{1,2,4,8,16,32,64,128,148,256,296,444,592}){
  for(int cluster:{1,2,4,8,16}){
   if(cluster!=1&&grid!=592)continue;
   if(cluster==16)RT(cudaFuncSetAttribute(stamp,cudaFuncAttributeNonPortableClusterSizeAllowed,1));
   auto run=[&](int j,int c){
    cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(128);cfg.stream=t.s;
    cudaLaunchAttribute at{};at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={unsigned(c),1,1};
    if(c>1){cfg.attrs=&at;cfg.numAttrs=1;}
    RT(cudaLaunchKernelEx(&cfg,stamp,tm+j*grid));
   };
   for(int graph=0;graph<=(grid==148||grid==592);graph++){
    cudaGraphExec_t exe;cudaGraph_t g;int nodes=graph?100:1000,batches=graph?10:1;
    if(graph){
     RT(cudaStreamBeginCapture(t.s,cudaStreamCaptureModeThreadLocal));
     for(int j=0;j<nodes;j++)run(j,j%2?cluster:1);
     RT(cudaStreamEndCapture(t.s,&g));RT(cudaGraphInstantiate(&exe,g,0));
    }
    for(int r=-2;r<15;r++){
     t.start();double s=wall();
     if(graph){for(int j=0;j<batches;j++)RT(cudaGraphLaunch(exe,t.s));}
     else for(int j=0;j<nodes;j++)run(j,cluster);
     double sub=wall()-s;t.stop();auto us=t.us();double end=wall();
     RT(cudaMemcpy(h.data(),tm,nodes*grid*8,cudaMemcpyDeviceToHost));
     for(int j=1;j<nodes;j++)if(h[j*grid]<h[(j-1)*grid])return 7;
     if(r>=0)fprintf(f,"%s,%d,%d,%d,%d,%d,%.8f,%.8f,%.8f,%.8f\n",graph?"graph":"direct",grid,cluster,nodes,batches,r,sub*1e6/(graph?batches:nodes),us/(nodes*batches),double(h[(nodes-1)*grid]-h[0])/1000/(nodes-1),(end-s)*1e6/(nodes*batches));
    }
    if(graph){RT(cudaGraphExecDestroy(exe));RT(cudaGraphDestroy(g));}
   }
  }
 }
 fclose(f);
}
