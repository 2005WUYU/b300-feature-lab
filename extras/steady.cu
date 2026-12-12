// nvcc -O3 -arch=sm_103a extras/steady.cu -lcublas -o steady
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <cmath>
#define RT(x) do { auto e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"%d %s: %s\n",__LINE__,#x,cudaGetErrorString(e_)); exit(1);} }while(0)
#define BL(x) do { auto e_=(x); if(e_!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"%d %s: %d\n",__LINE__,#x,int(e_)); exit(2);} }while(0)
using namespace std::chrono;
long long ns(){return duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();}
template<typename T> __global__ void fill(T *buf,size_t n, unsigned seed){
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){
        unsigned v=i^seed; v^=v>>16; v*=0x7feb352d; v^=v>>15; v*=0x846ca68b; v^=v>>16;
        buf[i]=T(int(v&31)-16);
    }
}
int main(int argc, char** argv){
    if(argc!=3)return 1;
    const int device=atoi(argv[1]),seconds_per_case=atoi(argv[2]);
    RT(cudaSetDevice(device));
    cublasHandle_t h;BL(cublasCreate(&h));
    constexpr int N=8192; constexpr size_t n=size_t(N)*N;
    __nv_bfloat16 *a,*b,*c; float *x,*y,*z;
    RT(cudaMalloc(&a,n*2)); RT(cudaMalloc(&b,n*2)); RT(cudaMalloc(&c,n*2));
    RT(cudaMalloc(&x,n*4)); RT(cudaMalloc(&y,n*4)); RT(cudaMalloc(&z,n*4));
    fill<<<2048,256>>>(a,n,77);fill<<<2048,256>>>(b,n,123);
    fill<<<2048,256>>>(x,n,77);fill<<<2048,256>>>(y,n,123);RT(cudaDeviceSynchronize());
    float alpha=1,beta=0;
    cudaStream_t stream; RT(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto mm=[&](bool bf16,bool tf32){
        BL(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,N,N,N,&alpha,
            bf16?(void*)a:(void*)x,bf16?CUDA_R_16BF:CUDA_R_32F,N,
            bf16?(void*)b:(void*)y,bf16?CUDA_R_16BF:CUDA_R_32F,N,&beta,
            bf16?(void*)c:(void*)z,bf16?CUDA_R_16BF:CUDA_R_32F,N,
            tf32?CUBLAS_COMPUTE_32F_FAST_TF32:CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    };
    auto copy=[&](){RT(cudaMemcpyAsync(z,x,4*n,cudaMemcpyDeviceToDevice,stream));};
    float va[N],vb[N];RT(cudaMemcpy(va,x,4*N,cudaMemcpyDeviceToHost));RT(cudaMemcpy(vb,y,4*N,cudaMemcpyDeviceToHost));
    float expected=0; for(int k=0;k<N;k++) expected+=va[k]*vb[k];
    const char* labels[]={"idle","D2D","FP32","TF32","BF16","BF16_and_D2D"};
    puts("device,workload,begin_unix_ns,end_unix_ns,steps,wall_s,TFLOPs,D2D_RW_GBps,first_element_ok");
    for(int mode=0;mode<=5;mode++) {
        const bool bf=mode>=4, has_mm=mode>=2, has_copy=mode==1||mode==5;
        auto batch=[&](){
            if(mode==0)std::this_thread::sleep_for(milliseconds(50));
            for(int i=0;i<8;i++){
                if(has_mm)mm(bf,mode==3);
                if(has_copy)copy();
            }
            RT(cudaDeviceSynchronize());
        };
        batch();
        double total=0;
        while(total<(mode==0?3:seconds_per_case)){
            auto t=steady_clock::now();long long begin=ns();
            double wall=0;unsigned steps=0;
            do {batch();steps+=8;wall=duration<double>(steady_clock::now()-t).count();} while(wall<.5);
            auto end=ns();total+=wall;bool ok=true;
            if(has_mm){
                float val;
                if(bf){__nv_bfloat16 v;RT(cudaMemcpy(&v,c,sizeof(v),cudaMemcpyDeviceToHost));val=float(v);}
                else {RT(cudaMemcpy(&val,z,4,cudaMemcpyDeviceToHost));}
                ok=val==(bf?float(__nv_bfloat16(expected)):expected);
            }
            if(has_copy){float val;RT(cudaMemcpy(&val,z,4,cudaMemcpyDeviceToHost));ok=ok&&val==va[0];}
            printf("%d,%s,%lld,%lld,%d,%.7f,%.6f,%.6f,%d\n",device,labels[mode],begin,end,
               mode?steps:0,wall,has_mm?2.*N*n*steps/1e12/wall:0,has_copy?8.*n*steps/1e9/wall:0,ok);
            fflush(stdout); if(!ok)return 4;
        }
    }
}
