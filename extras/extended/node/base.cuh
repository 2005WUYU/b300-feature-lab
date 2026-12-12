#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <chrono>
using namespace std;
#define RT(x) do{cudaError_t ee_=(x);if(ee_!=cudaSuccess){fprintf(stderr,"%d %s: %s\n",__LINE__,#x,cudaGetErrorString(ee_));exit(2);}}while(0)
#define DR(x) do{CUresult ee_=(x);if(ee_!=CUDA_SUCCESS){const char *s_=nullptr;cuGetErrorString(ee_,&s_);fprintf(stderr,"%d %s: %s\n",__LINE__,#x,s_);exit(3);}}while(0)
#define BL(x) do{auto ee_=(x);if(ee_!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"%d %s: %d\n",__LINE__,#x,int(ee_));exit(4);}}while(0)
inline double wall(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
inline long long epoch(){return chrono::duration_cast<chrono::nanoseconds>(chrono::system_clock::now().time_since_epoch()).count();}
template<typename T> T* alloc(size_t n){T *p;RT(cudaMalloc(&p,n*sizeof(T)));return p;}
struct Timer{
 cudaEvent_t x,y;cudaStream_t s;
 Timer(){RT(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));RT(cudaEventCreate(&x));RT(cudaEventCreate(&y));}
 void start(){RT(cudaEventRecord(x,s));}
 void stop(){RT(cudaEventRecord(y,s));}
 double us(){RT(cudaEventSynchronize(y));float z;RT(cudaEventElapsedTime(&z,x,y));return double(z)*1000;}
};
__global__ void onesbf(__nv_bfloat16* p,int n){for(int i=threadIdx.x+blockIdx.x*blockDim.x;i<n;i+=blockDim.x*gridDim.x)p[i]=1.f;}
struct Gemm {
 int n; cublasHandle_t h; __nv_bfloat16 *a,*b,*c; Timer t;
 Gemm(int n_=4096):n(n_){BL(cublasCreate(&h));BL(cublasSetStream(h,t.s));a=alloc<__nv_bfloat16>(n*n);b=alloc<__nv_bfloat16>(n*n);c=alloc<__nv_bfloat16>(n*n);
 onesbf<<<1024,256,0,t.s>>>(a,n*n);onesbf<<<1024,256,0,t.s>>>(b,n*n);run(4);RT(cudaStreamSynchronize(t.s));check();}
 void run(int times){float one=1,zero=0;for(int i=0;i<times;i++)BL(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,a,CUDA_R_16BF,n,b,CUDA_R_16BF,n,&zero,c,CUDA_R_16BF,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));}
 void check(){__nv_bfloat16 v;RT(cudaMemcpy(&v,c+123,sizeof(v),cudaMemcpyDeviceToHost));if(float(v)!=float(n))exit(11);}
};
