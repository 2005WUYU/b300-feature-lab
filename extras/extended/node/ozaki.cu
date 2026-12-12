// nvcc -arch=sm_103a -std=c++17 -O3 ozaki.cu -lcublas -o ozaki
#include "base.cuh"
#include <random>
#include <cfloat>
__host__ __device__ double term(uint64_t j){
 j+=0x9e3779b97f4a7c15ull;j=(j^(j>>30))*0xbf58476d1ce4e5b9ull;j=(j^(j>>27))*0x94d049bb133111ebull;
 return double((j^(j>>31))>>11)*0x1p-52-1.;
}
__global__ void inputs(double*a,double*b,int len){for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<len;i+=gridDim.x*blockDim.x){a[i]=term(i);b[i]=term(i+0x100000000ull);}}
__global__ void errors(const double* x,const double*y,double*r,int m){
 double mx=0, rel=0,s=0,z=0,nonfinite=0;
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<m;i+=gridDim.x*blockDim.x){
  double e=fabs(x[i]-y[i]);mx=fmax(mx,e);rel=fmax(rel,e/fmax(1.e-15,fabs(y[i])));s+=e*e;z+=y[i]*y[i];nonfinite+=!isfinite(x[i]);
 }
 int i=(blockIdx.x*blockDim.x+threadIdx.x)*5;
 r[i]=mx;r[i+1]=rel;r[i+2]=s;r[i+3]=z;r[i+4]=nonfinite;
}
int main(int argc,char**argv){
 RT(cudaSetDevice(0));Timer t;
 cublasHandle_t h;BL(cublasCreate(&h));BL(cublasSetStream(h,t.s));
 int ver;BL(cublasGetVersion(h,&ver));fprintf(stderr,"cublas=%d LDBL_MANT_DIG=%d\n",ver,LDBL_MANT_DIG);
 constexpr int high=8192*8192,R=32768;
 auto a=alloc<double>(high),b=alloc<double>(high),c=alloc<double>(high),ref=alloc<double>(high),r=alloc<double>(R*5);
 auto ptr=alloc<int>(1);auto work=alloc<char>(1ul<<30);BL(cublasSetWorkspace(h,work,1ul<<30));
 puts("n,mode,bits,trial,reps,us,tflops,max_abs_vs_native,max_rel_vs_native,frobenius_rel,nonfinite,sample32_max_abs_vs_longdouble");
 for(int n:{512,1024,2048,4096,8192}){
  if(argc>1&&atoi(argv[1])!=n)continue;
  inputs<<<1024,256,0,t.s>>>(a,b,n*n);RT(cudaStreamSynchronize(t.s));
  for(int bits:{0,42,49,56,63,-1}){
   bool emu=bits!=0;
   if(emu){
    BL(cublasSetEmulationStrategy(h,CUBLAS_EMULATION_STRATEGY_EAGER));
    BL(cublasSetFixedPointEmulationMantissaControl(h,bits<0?CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC:CUDA_EMULATION_MANTISSA_CONTROL_FIXED));
    if(bits>0){RT(cudaMemcpy(ptr,&bits,4,cudaMemcpyHostToDevice));BL(cublasSetFixedPointEmulationMaxMantissaBitCount(h,bits));BL(cublasSetFixedPointEmulationMantissaBitCountPointer(h,ptr));}
    else {BL(cublasSetFixedPointEmulationMantissaBitCountPointer(h,nullptr));BL(cublasSetFixedPointEmulationMaxMantissaBitCount(h,0));}
   }
   double one=1,zero=0;auto o=emu?c:ref;
   auto step=[&](){return cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,a,CUDA_R_64F,n,b,CUDA_R_64F,n,&zero,o,CUDA_R_64F,n,emu?CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT:CUBLAS_COMPUTE_64F,CUBLAS_GEMM_DEFAULT);};
   auto status=step();if(status!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"n=%d bits=%d failed %s\n",n,bits,cublasGetStatusName(status));if(!emu)return 4;continue;}
   BL(step());RT(cudaStreamSynchronize(t.s));double ma=0,mr=0,s=0,z=0,bad=0,ld=0;
   errors<<<R/256,256>>>(o,ref,r,n*n);vector<double>v(R*5);RT(cudaMemcpy(v.data(),r,v.size()*8,cudaMemcpyDeviceToHost));
   for(int i=0;i<R*5;i+=5){ma=max(ma,v[i]);mr=max(mr,v[i+1]);s+=v[i+2];z+=v[i+3];bad+=v[i+4];}
   for(int j=0;j<32;j++){
    int idx=(j*7919+j*j*1381+2351)%(n*n);double obs;RT(cudaMemcpy(&obs,o+idx,8,cudaMemcpyDeviceToHost));
    long double sum=0;for(int k=0;k<n;k++)sum+=(long double)term((idx%n)*n+k)*(long double)term(0x100000000ull+(idx/n)*n+k);ld=max(ld,(double)fabsl(obs-sum));
   }
   if(bad||!(z>0)||ld>0.1)return 9;
   int reps=n<=1024?8:(n<=2048?3:1);
   for(int i=-1;i<(argc>1?2:11);i++){
    t.start();for(int k=0;k<reps;k++)BL(step());t.stop();double us=t.us()/reps;
    if(i>=0)printf("%d,%s,%d,%d,%d,%.7f,%.7f,%.9g,%.9g,%.9g,%.0f,%.9g\n",n,bits<0?"dynamic":bits?"fixed":"native",bits,i,reps,us,2.*n*n*n/1e6/us,ma,mr,sqrt(s/z),bad,ld);
   }
   fprintf(stderr,"n=%d bits=%d pass\n",n,bits);fflush(stdout);
  }
 }
}
