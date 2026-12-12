#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#define CUDA(call) do { cudaError_t rc=(call); if(rc!=cudaSuccess){fprintf(stderr,"%d %s\n", __LINE__,cudaGetErrorString(rc));exit(1);} } while(0)

#ifndef NO_IMMA4
__global__ void s4_mma(int loops, unsigned a,unsigned b,uint4 *out) {
    int acc[4][4]={};
    #pragma unroll 1
    for(int i=0;i<loops;i++) {
        #pragma unroll
        for(int j=0;j<16;j++) {
            auto &r=acc[j%4];
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
                  :"+r"(r[0]),"+r"(r[1]),"+r"(r[2]),"+r"(r[3]):"r"(a),"r"(b));
        }
    }
    for(int j=0;j<4;j++) out[4*(blockIdx.x*blockDim.x+threadIdx.x)+j]=
        make_uint4(acc[j][0],acc[j][1],acc[j][2],acc[j][3]);
}
#endif
#include "hal/hal_common.cuh"
using namespace gpucalib;

template<int B,bool F>
__device__ __forceinline__ uint2 decode(unsigned x,float scale){
    float a[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        int v; asm volatile("bfe.s32 %0,%1,%2,%3;":"=r"(v):"r"(x),"r"(i*B),"n"(B));
        a[i]=v*scale;
    }
    if constexpr(F){
        unsigned short l,h;
        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;":"=h"(l):"f"(a[1]),"f"(a[0]));
        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;":"=h"(h):"f"(a[3]),"f"(a[2]));
        return make_uint2(l|(unsigned(h)<<16),0);
    } else {
        unsigned l,h;
        asm volatile("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(l):"f"(a[1]),"f"(a[0]));
        asm volatile("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(h):"f"(a[3]),"f"(a[2]));
        return make_uint2(l,h);
    }
}
template<int B,bool F>
__global__ void check(uint2* out,float s){
    unsigned i=threadIdx.x+blockDim.x*blockIdx.x;
    out[i]=decode<B,F>(i*0x9e3779b9u,s);
}

// mode 0 tensor only, 1 dequant only, 2 independent concurrent pipelines
template<int B,bool F,int Mode>
__global__ void overlap(int loops,float scale,uint4* out,float* result){
    const unsigned t=threadIdx.x;
    alignas(1024) __shared__ unsigned a[4096];
    alignas(8) __shared__ uint64_t done;
    __shared__ unsigned base;
    for(int j=t;j<4096;j+=256) a[j]=F?0x38383838:0x3f803f80;
    hal::fence_proxy_async_shared();
    unsigned bar=hal::cvta_smem_u32(&done);
    if(!t) hal::mbarrier_init(bar,1);
    __syncthreads();
    if(t<32){
        hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(&base),512);
        hal::tcgen05_relinquish_alloc_permit_1sm();
    }
    __syncthreads();
    auto d=hal::make_tcgen05_smem_desc(a,16,128,hal::Tcgen05SmemSwizzle::k128B);
    unsigned id=hal::make_tcgen05_instr_desc(1,F?0:1,F?0:1,128,128);
    unsigned tm=base;
    if(t==0){
        hal::tcgen05_fence_after_thread_sync();
        if constexpr(F)hal::tcgen05_mma_f8f6f4_1sm(tm,d,d,id,0);
        else hal::tcgen05_mma_f16_1sm(tm,d,d,id,0);
        hal::tcgen05_commit_mbar_1sm(bar);
        hal::mbarrier_wait_parity(bar,0);
        hal::tcgen05_fence_before_thread_sync();
    }
    __syncthreads();
    if(t==0 && Mode!=1){
        hal::tcgen05_fence_after_thread_sync();
        #pragma unroll 1
        for(int i=0;i<loops;i++){
            #pragma unroll
            for(int j=0;j<16;j++){
                if constexpr(F)hal::tcgen05_mma_f8f6f4_1sm(tm,d,d,id,1);
                else hal::tcgen05_mma_f16_1sm(tm,d,d,id,1);
            }
            hal::tcgen05_commit_mbar_1sm(bar);
            hal::mbarrier_wait_parity(bar,(i+1)&1);
        }
        hal::tcgen05_fence_before_thread_sync();
    }
    if(t>=128 && Mode!=0){
        unsigned r[4]={t+7,t+4567,t+345,t+81234};
        #pragma unroll 1
        for(int i=0;i<loops;i++){
            #pragma unroll
            for(int j=0;j<16;j++){
                auto u=decode<B,F>(r[j%4],scale);
                r[j%4]=(u.x^u.y)+0x9e3779b9u;
            }
        }
        out[blockIdx.x*128+t-128]=make_uint4(r[0],r[1],r[2],r[3]);
    }
    __syncthreads();
    if(t<32){
        hal::tcgen05_fence_after_thread_sync();
        unsigned val=hal::tcgen05_ld_32x32b_x1(tm);
        hal::tcgen05_wait_ld();
        result[blockIdx.x*32+t]=__uint_as_float(val);
        hal::tcgen05_dealloc_1sm(tm,512);
    }
}

constexpr int N=65536, G=148;
uint4* d_out;
float* d_result;
cudaEvent_t start,finish;
template<class Func> float elapsed(Func f){
    CUDA(cudaEventRecord(start));f();CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(finish)); CUDA(cudaEventSynchronize(finish));
    float t;CUDA(cudaEventElapsedTime(&t,start,finish));return 1000*t;
}
template<int B,bool F> void run(){
    check<B,F><<<N/256,256>>>((uint2*)d_out,0.0625f);
    std::vector<uint2> x(N);
    CUDA(cudaMemcpy(x.data(),d_out,N*sizeof(uint2),cudaMemcpyDeviceToHost));
    int wrong=0;
    for(unsigned i=0;i<N;i++){
        unsigned y=i*0x9e3779b9u;
        for(int j=0;j<4;j++){
            int w=(y>>(B*j))&((1u<<B)-1);
            if(w>=(1<<(B-1)))w-=1<<B;
            float v=w*0.0625f;
            if(F){
                unsigned gold=__nv_fp8_e4m3(v).__x;
                wrong+=gold!=((x[i].x>>(8*j))&255);
            }else{
                unsigned bits;memcpy(&bits,&v,4);
                wrong+=(bits>>16)!=(((j<2?x[i].x:x[i].y)>>(16*(j%2)))&65535);
            }
        }
    }
    fprintf(stderr,"S%d to %s conversion errors=%d/%d\n",B,F?"FP8":"BF16",wrong,N*4);
    if(wrong)exit(1);
    std::vector<uint4> prev(128*G),mix(128*G);
    std::vector<float> t(32*G);
    for(int trial=-2;trial<21;trial++){
        double dt[3],lo[3],hi[3];
        for(int j=0;j<3;j++){
            int mode=(trial+3+j)%3;
            auto time=[&](int count){return elapsed([&](){
                switch(mode){
                case 0:overlap<B,F,0><<<G,256>>>(count,0.0625f,d_out,d_result); break;
                case 1:overlap<B,F,1><<<G,256>>>(count,0.0625f,d_out,d_result); break;
                case 2:overlap<B,F,2><<<G,256>>>(count,0.0625f,d_out,d_result); break;
                }
            });};
            lo[mode]=time(128);hi[mode]=time(1024);dt[mode]=hi[mode]-lo[mode];
            if(dt[mode]<=0)exit(2);
            if(trial==-1){
                CUDA(cudaMemcpy(t.data(),d_result,t.size()*4,cudaMemcpyDeviceToHost));
                int error=0;
                float want=(F?32:16)*(1+(mode==1?0:16*1024));
                for(float y:t)error+=y!=want;
                fprintf(stderr,"mode=%d TMEM check=%g expected=%g errors=%d/%zu\n",mode,t[0],want,error,t.size());
                if(error)exit(3);
                if(mode) CUDA(cudaMemcpy((mode==1?prev:mix).data(),d_out,prev.size()*sizeof(uint4),cudaMemcpyDeviceToHost));
            }
        }
        if(trial==-1){
            if(memcmp(mix.data(),prev.data(),prev.size()*sizeof(uint4)))exit(4);
            fprintf(stderr,"solo vs mixed dequant output match=%zu words\n",prev.size()*4);
        }
        if(trial<0)continue;
        double math=2.*128*128*(F?32:16)*16*G*896/1.e6;
        double vals=128.*16*4*G*896/1.e6;
        printf("%d,%s,%d",B,F?"FP8":"BF16",trial);
        for(int m=0;m<3;m++)printf(",%.6f,%.6f",lo[m],hi[m]);
        printf(",%.8f,%.8f,%.8f,%.8f,%.8f\n",math/dt[0],vals/dt[1],math/dt[2],vals/dt[2],(dt[0]+dt[1]-dt[2])/std::min(dt[0],dt[1]));
    }
}

int main(){
    cudaDeviceProp p;CUDA(cudaGetDeviceProperties(&p,0));
    fprintf(stderr,"name=%s bus=%x SM=%d\n",p.name,p.pciBusID,p.multiProcessorCount);
    if(p.multiProcessorCount!=G)return 1;
    CUDA(cudaMalloc(&d_out,G*4*256*4*sizeof(uint4)));
    CUDA(cudaMalloc(&d_result,G*32*4));
    CUDA(cudaEventCreate(&start));CUDA(cudaEventCreate(&finish));
    FILE* w=fopen("imma.csv","w");if(!w)return 2;
    fprintf(w,"trial,lo_us_16,hi_us_128,effective_TOPS\n");
    for(int i=-2;i<21;i++){
        auto t=[&](int n){return elapsed([&](){s4_mma<<<4*G,256>>>(n,0xffffffffu,0x22222222u,d_out);});};
        double lo=t(16),hi=t(128);
        if(hi<=lo)return 3;
        if(i==-1){
            std::vector<int> buf(G*4*256*16);
            CUDA(cudaMemcpy(buf.data(),d_out,buf.size()*4,cudaMemcpyDeviceToHost));
            int err=0;for(int v:buf)err+=v!=-2*64*4*128;
            fprintf(stderr,"S4 -1 x 2 verify %d errors/%zu\n",err,buf.size());
            if(err)return 4;
        }
        if(i>=0)fprintf(w,"%d,%.6f,%.6f,%.8f\n",i,lo,hi,2.*16*8*64*16*4*G*8*112/(hi-lo)/1.e6);
    }
    fclose(w);
    printf("source_bits,target,trial,mma_lo_us,mma_hi_us,deq_lo_us,deq_hi_us,mix_lo_us,mix_hi_us,mma_TFLOPs,deq_Telements_s,mixed_TFLOPs,mixed_Telements_s,eta\n");
    run<4,true>();run<4,false>();run<8,true>();run<8,false>();
    CUDA(cudaDeviceSynchronize());
}
