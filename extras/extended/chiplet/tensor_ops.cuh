#pragma once
#include "hal/hal_common.cuh"
// 128x256xK resident operands. Four TMEM warps plus 16 optional load warps.
// Launch one CTA per SM, 128 threads when HBM=false or 640 when HBM=true.
namespace b300_power {
namespace hal=gpucalib::hal;
using tick_t=unsigned long long;
struct Map {const int *rank,*ticket;const uint4*pool;int pairs,passes;};
struct Sample {
    tick_t math_begin,math_end,load_begin,load_end;
    unsigned smid,errors,hash,active;
    float ref,actual;
};
__device__ __forceinline__ tick_t now(){
    tick_t x;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(x)::"memory");return x;
}
__device__ __forceinline__ unsigned sid(){
    unsigned x;asm volatile("mov.u32 %0, %%smid;":"=r"(x));return x;
}
__device__ __forceinline__ unsigned bits(unsigned x){
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return x;
}
__device__ __forceinline__ uint4 ld(const uint4*p){
    uint4 v;asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
    return v;
}
template<int K> __device__ __forceinline__ uint64_t operand(const unsigned *p){
    const unsigned lead=K==96?hal::cvta_smem_u32(p+8):16;
    return hal::make_tcgen05_smem_desc(p,lead,1024,hal::Tcgen05SmemSwizzle::k128B) |
      (K==96?1ull<<52:0ull);
}
template<int K,bool HBM>
__global__ void tc(int iters,Sample*results,Map map,bool ones){
    static_assert(K==16||K==32||K==96);
    alignas(1024) __shared__ unsigned a[128*32],b[256*32];
    alignas(8) __shared__ uint64_t barrier;
    __shared__ unsigned base;
    unsigned t=threadIdx.x,sm=sid(),bar=hal::cvta_smem_u32(&barrier);
    Sample *out=results+blockIdx.x;
    constexpr unsigned unity=K==16?0x3f803f80u:(K==32?0x38383838u:0x22222222u);
    constexpr unsigned sign=K==16?0x80008000u:(K==32?0x80808080u:0x88888888u);
    for(unsigned j=t;j<128*32;j+=blockDim.x)a[j]=unity^(ones?0u:(bits(j+93)&sign));
    for(unsigned j=t;j<256*32;j+=blockDim.x)b[j]=unity^(ones?0u:(bits(j+5095)&sign));
    hal::fence_proxy_async_shared();
    if(!t){
        hal::mbarrier_init(bar,1);
        out->smid=sm;out->errors=0;out->active=0;out->hash=0;out->load_begin=out->load_end=0;
    }
    if(t<32){
        hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(&base),512);
        hal::tcgen05_relinquish_alloc_permit_1sm();
    }
    __syncthreads();
    unsigned tile=base,lane_tile=hal::tcgen05_tmem_warp_addr(tile,t/32);
    if constexpr(K==96){
        if(t<128){
            constexpr unsigned sf=0x38383838u;
            hal::tcgen05_fence_after_thread_sync();
            for(int j=0;j<16;j+=4){
                hal::tcgen05_st_32x32b_x4(lane_tile+256+j,sf,sf,sf,sf);
                hal::tcgen05_st_32x32b_x4(lane_tile+320+j,sf,sf,sf,sf);
            }
            hal::tcgen05_wait_st();hal::tcgen05_fence_before_thread_sync();
        }
    }
    __syncthreads();
    auto da=operand<K>(a),db=operand<K>(b);
    unsigned desc=K==96?(hal::make_tcgen05_mx_instr_desc(1,1,128,256)|(1u<<31)):
        hal::make_tcgen05_instr_desc(1,K==16,K==16,128,256);
    auto issue=[&](unsigned acc){
        if constexpr(K==96)hal::tcgen05_mma_mxf4nvf4_1sm(tile,da,db,desc,tile+256,tile+320,acc);
        if constexpr(K==32)hal::tcgen05_mma_f8f6f4_1sm(tile,da,db,desc,acc);
        if constexpr(K==16)hal::tcgen05_mma_f16_1sm(tile,da,db,desc,acc);
    };
    if(!t){
        hal::tcgen05_fence_after_thread_sync();issue(0);
        hal::tcgen05_commit_mbar_1sm(bar);hal::mbarrier_wait_parity(bar,0);
        hal::tcgen05_fence_before_thread_sync();
    }
    __syncthreads();
    unsigned ref[4];
    if(t<128){
        hal::tcgen05_fence_after_thread_sync();
        hal::tcgen05_ld_32x32b_x4(ref,lane_tile);hal::tcgen05_wait_ld();
        hal::tcgen05_fence_before_thread_sync();
    }
    __syncthreads();
    if(!t){
        hal::tcgen05_fence_after_thread_sync();
        out->math_begin=now();
        #pragma unroll 1
        for(int i=0;i<iters;i++){
            #pragma unroll
            for(int j=0;j<32;j++)issue(1);
        }
        hal::tcgen05_commit_mbar_1sm(bar);hal::mbarrier_wait_parity(bar,1);
        out->math_end=now();
        hal::tcgen05_fence_before_thread_sync();
    }
    if constexpr(HBM){
        if(t>=128){
            int rank=map.rank[sm],g=rank/256,k=rank%256;
            if(k<map.pairs){
                if(t==128){out->active=1;out->load_begin=now();}
                int lane=(t-128)&255,half=(t-128)>>8;
                unsigned hash=0;
                for(int r=0;r<map.passes;r++)for(int i=0;i<20;i++){
                    int ticket=map.ticket[k*20+i]^g;
                    #pragma unroll 1
                    for(int idx=half;idx<256;idx+=8){
                        uint4 vec[4];
                        #pragma unroll
                        for(int u=0;u<4;u++){
                            int q=2*(idx+u*2);
                            int stripe=(ticket>>1)*512+q+((ticket^__popc(q&0x1ef))&1);
                            vec[u]=ld(map.pool+stripe*256+lane);
                        }
                        #pragma unroll
                        for(int u=0;u<4;u++)hash+=vec[u].x^vec[u].y^vec[u].z^vec[u].w;
                    }
                }
                // All 16 loader warps rendezvous before their completion timestamp.
                atomicAdd(&out->hash,hash);
                asm volatile("bar.sync 2,512;":::"memory");
                if(t==128)out->load_end=now();
            }
        }
    }
    __syncthreads();
    if(t<128){
        hal::tcgen05_fence_after_thread_sync();
        unsigned wrong=0;
        #pragma unroll 1
        for(int c=0;c<(ones?256:4);c+=4){
            unsigned v[4];hal::tcgen05_ld_32x32b_x4(v,lane_tile+c);hal::tcgen05_wait_ld();
            for(int j=0;j<4;j++){
                float target=ones?float(K):__uint_as_float(ref[j]);
                wrong+=__uint_as_float(v[j])!=target*(1+32*iters);
            }
            if(!t&&!c){out->ref=__uint_as_float(ref[0]);out->actual=__uint_as_float(v[0]);}
        }
        if(wrong)atomicAdd(&out->errors,wrong);
        hal::tcgen05_fence_before_thread_sync();
    }
    __syncthreads();
    if(t<32)hal::tcgen05_dealloc_1sm(tile,512);
}
}
