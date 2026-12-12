// Explicit uniform radix-128 signed chunks (inputs in [-1,1)). Triangular truncation.
// Each digit product has absolute sum <=8192*127^2, exact in signed INT32.
#define main cu_api_experiment
#include "ozaki.cu"
#undef main
__global__ void split(const double *x,signed char*q,int n,int s){
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
  double v=x[i];for(int j=0;j<s;j++){v*=128.; int u=__double2int_rz(v); q[j*n+i]=u;v-=u;}
 }
}
__global__ void combine(double*x,const int *p,int n,int d){
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){
  double z=ldexp(double(p[i]),-7*(d+2));x[i]=d?x[i]+z:z;
 }
}
int main(){
 Timer t; cublasHandle_t h;BL(cublasCreate(&h));BL(cublasSetStream(h,t.s));
 const int N=8192*8192,R=32768;
 auto a=alloc<double>(N),b=alloc<double>(N),ref=alloc<double>(N),c=alloc<double>(N),r=alloc<double>(R*5);
 auto q=alloc<signed char>(9*N),w=alloc<signed char>(9*N);auto z=alloc<int>(N);
 puts("n,slices,gemms,trial,ms,tflops,max_abs_vs_native,max_rel_vs_native,frob_rel,bad");
 for(int n:{512,1024,2048,4096,8192}){
  int len=n*n;inputs<<<1024,256,0,t.s>>>(a,b,len);double one=1,zero=0;
  BL(cublasDgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,a,n,b,n,&zero,ref,n));RT(cudaStreamSynchronize(t.s));
  for(int s:{6,7,8,9}){
   int nops=s*(s+1)/2;
   auto run=[&](){
    split<<<2048,256,0,t.s>>>(a,q,len,s);split<<<2048,256,0,t.s>>>(b,w,len,s);
    const int alpha=1,beta=0;
    for(int d=0;d<s;d++){
     for(int i=0;i<=d;i++)
       BL(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&alpha,q+i*len,CUDA_R_8I,n,w+(d-i)*len,CUDA_R_8I,n,i?&alpha:&beta,z,CUDA_R_32I,n,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT));
     combine<<<4096,256,0,t.s>>>(c,z,len,d);
    }
   };
   run();RT(cudaStreamSynchronize(t.s));
   errors<<<R/256,256>>>(c,ref,r,len);vector<double>v(R*5);RT(cudaMemcpy(v.data(),r,v.size()*8,cudaMemcpyDeviceToHost));
   double ma=0,mr=0,total=0,l2=0,bad=0;for(int i=0;i<R*5;i+=5){ma=max(ma,v[i]);mr=max(mr,v[i+1]);total+=v[i+2];l2+=v[i+3];bad+=v[i+4];}
   if(bad||ma>1e-4||!(l2>0)){fprintf(stderr,"invalid n=%d s=%d maxabs=%g\n",n,s,ma);return 8;}
   for(int i=-1;i<9;i++){
    t.start();run();t.stop();double ms=t.us()/1000;
    if(i>=0)printf("%d,%d,%d,%d,%.7f,%.8f,%.8g,%.8g,%.8g,%.0f\n",n,s,nops,i,ms,2.*n*n*n/1e9/ms,ma,mr,sqrt(total/l2),bad);
   }
   fflush(stdout);fprintf(stderr,"PASS n=%d s=%d\n",n,s);
  }
 }
}
