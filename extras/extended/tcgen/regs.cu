#include "common.cuh"
#include <cuda_fp6.h>
#include <cuda_fp8.h>
#include <cmath>

template<int Op> DEV u32 convert(float x,float y,u32 r){
    if constexpr(Op<2){
        float m;
        if constexpr(Op==0)asm volatile("redux.sync.max.abs.f32 %0,%1,0xffffffff;":"=f"(m):"f"(x));
        else asm volatile("redux.sync.max.abs.NaN.f32 %0,%1,0xffffffff;":"=f"(m):"f"(x));
        return __float_as_uint(m);
    }else{
        unsigned short q;
        if constexpr(Op==2)asm volatile("cvt.rp.satfinite.ue8m0x2.f32 %0,%1,%2;":"=h"(q):"f"(y),"f"(x));
        if constexpr(Op==3)asm volatile("cvt.rn.satfinite.e2m3x2.f32 %0,%1,%2;":"=h"(q):"f"(y),"f"(x));
        if constexpr(Op==4)asm volatile("cvt.rn.satfinite.e3m2x2.f32 %0,%1,%2;":"=h"(q):"f"(y),"f"(x));
        if constexpr(Op==5)asm volatile("cvt.rs.satfinite.e2m1x4.f32 %0,{%1,%2,%1,%2},%3;":"=h"(q):"f"(y),"f"(x),"r"(r));
        return q;
    }
}
template<int Op> __global__ void accuracy(u32 *out){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    float x=((i%2048)-1024)/128.f,y=((i*151)%2048-1024)/64.f;
    if(Op==1 && i%64==0)x=__uint_as_float(0x7fc00000u);
    if(Op==2){x=fabsf(x);y=fabsf(y);}
    if(Op==5)x=y=1.25f;
    out[i]=convert<Op>(x,y,i*0x9e3779b9u);
}
struct Result{u64 start[16],end[16];u32 value[512],sm;float mma[32];};
template<int Op,int ILP,int Count>
DEV u32 workload(int n,float seed){
    u32 r[ILP];
    #pragma unroll
    for(int j=0;j<ILP;j++)r[j]=__float_as_uint(seed+threadIdx.x*0.0003f+j*0.125f);
    #pragma unroll 1
    for(int i=0;i<n;i++){
        #pragma unroll
        for(int j=0;j<Count;j++){
            u32 x=r[j%ILP];
            u32 y=convert<Op>(Op==5?seed:__uint_as_float(x),seed,x);
            if constexpr(Op<2)r[j%ILP]=y;
            else if constexpr(Op==5)r[j%ILP]=y^0x5a5aa5a5;
            else r[j%ILP]=(y<<7)|0x3f000000;
        }
    }
    u32 sum=0;
    for(int j=0;j<ILP;j++)sum^=r[j];
    return sum;
}
template<int Op,int ILP>
__global__ void micro(Result *o,int n,float seed){
    const int t=threadIdx.x;
    __syncthreads();
    u64 a=hal::read_clock64();
    o->value[t]=workload<Op,ILP,128>(n,seed);
    u64 b=hal::read_clock64();
    if(!(t%32)){o->start[t/32]=a;o->end[t/32]=b;}
    if(!t)o->sm=hal::read_smid();
}
template<int Op,int Mode>
__global__ void coissue(Result *o,int n,float seed){
    alignas(1024) __shared__ u32 tile[4096];
    alignas(8) __shared__ u64 mbar;
    __shared__ u32 base;
    u32 t=threadIdx.x;
    u32 bar=hal::cvta_smem_u32(&mbar);
    for(int i=t;i<4096;i+=256)tile[i]=0x3f803f80;
    hal::fence_proxy_async_shared();
    if(!t)hal::mbarrier_init(bar,1);
    get_tile<1>(&base);
    u64 dm=descriptor(tile);
    u32 id=hal::make_tcgen05_instr_desc(1,1,1,128,128);
    u32 tm=base;
    if(t<32 && elected()){
        u32 phase=0;
        hal::tcgen05_fence_after_thread_sync();
        hal::tcgen05_mma_f16_1sm(tm,dm,dm,id,0);
        flush_mma<1>(bar,phase);
        hal::tcgen05_fence_before_thread_sync();
    }
    __syncthreads();
    u64 a=hal::read_clock64();
    if constexpr(Mode!=1){
        if(t<32 && elected()){
            hal::tcgen05_fence_after_thread_sync();
            #pragma unroll 1
            for(int i=0;i<n;i++){
                #pragma unroll
                for(int j=0;j<16;j++)hal::tcgen05_mma_f16_1sm(tm,dm,dm,id,1);
            }
            u32 phase=1;flush_mma<1>(bar,phase);
            hal::tcgen05_fence_before_thread_sync();
        }
    }
    if constexpr(Mode!=0){
        if(t>=128)o->value[t]=workload<Op,8,64>(n,seed);
    }
    __syncthreads();
    u64 b=hal::read_clock64();
    if(!(t%32)){o->start[t/32]=a;o->end[t/32]=b;}
    if(!t)o->sm=hal::read_smid();
    if(t<32){
        hal::tcgen05_fence_after_thread_sync();
        u32 v=hal::tcgen05_ld_32x32b_x1(tm);hal::tcgen05_wait_ld();
        o->mma[t]=__uint_as_float(v);
    }
    free_tile<1>(tm);
}
u64 span(Result &x,int w){
    return *std::max_element(x.end,x.end+w)-*std::min_element(x.start,x.start+w);
}
template<int Op>void run(int reps,Result *d){
    constexpr int N=65536;
    DeviceBuffer<u32> data(N);
    std::vector<u32> raw(N);
    accuracy<Op><<<N/256,256>>>(data.data());
    CUDA_CHECK(cudaMemcpy(raw.data(),data.data(),N*4,cudaMemcpyDeviceToHost));
    int wrong=0,above[4]={};
    for(int i=0;i<N;i++){
        u32 v=raw[i];
        if constexpr(Op<2){
            float actual;memcpy(&actual,&v,4);float m=0;
            for(int j=i/32*32;j<i/32*32+32;j++)m=std::max(m,fabsf((j%2048-1024)/128.f));
            wrong+=(Op==1 && i%64<32)?!std::isnan(actual):actual!=m;
        }else if constexpr(Op==5){
            for(int j=0;j<4;j++){
                int code=(v>>(j*4))&15;wrong+=code!=2&&code!=3;above[j]+=code==3;
            }
        }else{
            float x=(i%2048-1024)/128.f,y=((i*151)%2048-1024)/64.f;
            auto reference=[](float z)->u32{
                if(Op==2)return __nv_cvt_float_to_e8m0(fabsf(z),__NV_SATFINITE,cudaRoundPosInf);
                return __nv_cvt_float_to_fp6(z,Op==3?__NV_E2M3:__NV_E3M2,cudaRoundNearest);
            };
            wrong+=v!=(reference(x)|(reference(y)<<8));
        }
    }
    std::fprintf(stderr,"op=%d wrong=%d/%d rs_upper=%d,%d,%d,%d\n",Op,wrong,N,above[0],above[1],above[2],above[3]);
    if(wrong)return;
    Result h{};
    auto fetch=[&](int w){CUDA_CHECK(cudaMemcpy(&h,d,sizeof(h),cudaMemcpyDeviceToHost));return span(h,w);};
    for(int warps:{1,4,8,16})for(int ilp:{1,8}){
        if(ilp==1&&warps!=1)continue;
        auto one=[&](int n){
            if(ilp==1)micro<Op,1><<<1,32*warps>>>(d,n,1.25f);else micro<Op,8><<<1,32*warps>>>(d,n,1.25f);
            return fetch(warps);
        };
        for(int trial=-2;trial<reps;trial++){
            u64 lo,hi;
            if(trial%2){lo=one(16);hi=one(128);}else{hi=one(128);lo=one(16);}
            if(trial<0)continue;
            if(hi<=lo)exit(3);
            double step=(hi-lo)/(112.*128);
            printf("%d,micro,%d,%d,%d,%u,%lu,%lu,%.9g,%.9g,,,,,\n",Op,warps,ilp,trial,h.sm,lo,hi,step,warps*32/step);
        }
    }
    for(int trial=-2;trial<reps;trial++){
        u64 lo[3],hi[3];double delta[3];
        Result single{},mix{};
        for(int p=0;p<3;p++){
            int mode=(trial+3+p)%3;
            auto one=[&](int n){
                if(mode==0)coissue<Op,0><<<1,256>>>(d,n,1.25f);
                if(mode==1)coissue<Op,1><<<1,256>>>(d,n,1.25f);
                if(mode==2)coissue<Op,2><<<1,256>>>(d,n,1.25f);
                auto x=fetch(8);
                for(float v:h.mma)if(v!=16.f*(1+(mode==1?0:n*16)))exit(4);
                return x;
            };
            lo[mode]=one(32);hi[mode]=one(256);
            if(mode==1)single=h;
            if(mode==2)mix=h;
            if(hi[mode]<=lo[mode])exit(5);
            delta[mode]=hi[mode]-lo[mode];
        }
        if(memcmp(single.value+128,mix.value+128,128*4))exit(6);
        if(trial<0)continue;
        double eta=(delta[0]+delta[1]-delta[2])/std::min(delta[0],delta[1]);
        printf("%d,overlap,8,8,%d,,%lu,%lu,,,%lu,%lu,%lu,%lu,%.9g\n",Op,trial,lo[0],hi[0],lo[1],hi[1],lo[2],hi[2],eta);
    }
    std::fprintf(stderr,"op=%d data_checks_ok=1\n",Op);
}
int main(int argc,char**argv){
    device();int n=argc>1?atoi(argv[1]):31;
    DeviceBuffer<Result> d(1);
    puts("op,test,warps,ilp,trial,smid,lo,hi,cycles_per_step,lane_ptx_per_sm_cycle,aux_lo,aux_hi,mixed_lo,mixed_hi,eta");
    run<0>(n,d.data());run<1>(n,d.data());run<2>(n,d.data());run<3>(n,d.data());run<4>(n,d.data());run<5>(n,d.data());
}
