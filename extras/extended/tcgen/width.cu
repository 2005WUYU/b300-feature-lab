#include "common.cuh"
#include "vector.cuh"
struct Result { u64 a[8],b[8];u32 bad,first,expected,smid; };
DEV u32 word(int t,int c){return (0xa359u+17*t+31*c)^((0x713bu+t+11*c)<<16);}
template<int N,bool Pack,bool Write,int D>
__global__ void ports(Result *out,int steps){
    __shared__ u32 base;
    get_tile<1>(&base);
    const int tid=threadIdx.x,warp=tid/32;
    const u32 start=hal::tcgen05_tmem_warp_addr(base,warp,(warp/4)*256);
    constexpr int stride=N*(Pack?2:1);
    u32 v[D][N];
    hal::tcgen05_fence_after_thread_sync();
    #pragma unroll 1
    for(int j=0;j<D*stride;j++)
        hal::tcgen05_st_32x32b_x1(start+j,Write?0:word(tid,j));
    hal::tcgen05_wait_st();
    if constexpr(Write){
        #pragma unroll
        for(int d=0;d<D;d++){
            #pragma unroll
            for(int j=0;j<N;j++)v[d][j]=word(tid,d*N+j);
        }
    }
    __syncthreads();
    const u64 a=hal::read_clock64();
    #pragma unroll 1
    for(int i=0;i<steps;i++){
        #pragma unroll
        for(int d=0;d<D;d++){
            if constexpr(Write)Vector<N,Pack>::put(start+d*stride,v[d]);
            else Vector<N,Pack>::get(start+d*stride,v[d]);
        }
        if constexpr(Write)hal::tcgen05_wait_st();else hal::tcgen05_wait_ld();
    }
    const u64 b=hal::read_clock64();
    if(!(tid&31)){out->a[warp]=a;out->b[warp]=b;}
    if(!tid)out->smid=hal::read_smid();
    u32 bad=0;
    if constexpr(!Write){
        // Delay the cross-warp result check until all timing windows have closed.
        __syncthreads();
        #pragma unroll
        for(int d=0;d<D;d++){
            #pragma unroll
            for(int j=0;j<N;j++){
                int idx=(d*N+j)*(Pack?2:1);
                u32 expected=Pack?(word(tid,idx)&65535u)|(word(tid,idx+1)<<16):word(tid,idx);
                if(!tid&&!d&&!j){out->first=v[d][j];out->expected=expected;}
                bad+=v[d][j]!=expected;
            }
        }
    }else{
        __syncthreads();
        #pragma unroll 1
        for(int j=0;j<D*stride;j++){
            u32 got=hal::tcgen05_ld_32x32b_x1(start+j);hal::tcgen05_wait_ld();
            u32 expected=word(tid,Pack?j/2:j);
            if(Pack){expected=(expected>>(16*(j%2)))&65535u;got&=65535u;}
            if(!tid&&!j){out->first=got;out->expected=expected;}
            bad+=got!=expected;
        }
    }
    if(bad)atomicAdd(&out->bad,bad);
    free_tile<1>(base);
}
template<int N,bool P,bool W,int D>
void measure(int trials,Result* dp){
    cudaFuncAttributes a{};
    CUDA_CHECK(cudaFuncGetAttributes(&a,ports<N,P,W,D>));
    for(int warps:{4,8}){
        Result h{};
        auto execute=[&](int steps){
            CUDA_CHECK(cudaMemset(dp,0,sizeof(Result)));
            ports<N,P,W,D><<<1,warps*32>>>(dp,steps);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(&h,dp,sizeof(Result),cudaMemcpyDeviceToHost));
            return *std::max_element(h.b,h.b+warps)-*std::min_element(h.a,h.a+warps);
        };
        execute(3);
        fprintf(stderr,"n=%d pack=%d write=%d d=%d warps=%d regs=%d local=%zu first=%x expect=%x errors=%u\n",N,int(P),int(W),D,warps,a.numRegs,a.localSizeBytes,h.first,h.expected,h.bad);
        if(h.bad)continue;
        constexpr int lo=64,hi=512;
        for(int i=-2;i<trials;i++){
            u64 x,y;
            if(i%2){x=execute(lo);if(h.bad)exit(3);y=execute(hi);}
            else{y=execute(hi);if(h.bad)exit(3);x=execute(lo);}
            if(h.bad||y<=x)exit(3);
            if(i<0)continue;
            double bytes=1.*(hi-lo)*D*N*warps*32*4;
            printf("%d,%d,%d,%d,%d,%d,%d,%zu,%d,%d,%lu,%lu,%d,%.8f,%.8f\n",N,int(P),int(W),D,warps,i,a.numRegs,a.localSizeBytes,lo,hi,x,y,h.smid,bytes/(y-x),bytes*(P?2:1)/(y-x));
        }
    }
}
template<int N,bool P,bool W>
void profile(int t,Result *d){
    constexpr int D=N<8?16:128/N;
    measure<N,P,W,D>(t,d);
    if constexpr(D>1)measure<N,P,W,1>(t,d);
}
int main(int argc,char**argv){
    device();
    DeviceBuffer<Result> buf(1);
    int trials=argc>1?atoi(argv[1]):21;
    puts("n,pack,store,depth,warps,sample,regs,local_bytes,lo,hi,lo_cycles,hi_cycles,smid,payload_B_per_cycle_sm,cell_span_B_per_cycle_sm");
#define PROFILE(n) profile<n,0,0>(trials,buf.data());profile<n,0,1>(trials,buf.data());profile<n,1,0>(trials,buf.data());profile<n,1,1>(trials,buf.data());
    PROFILE(1) PROFILE(2) PROFILE(4) PROFILE(8) PROFILE(16) PROFILE(32) PROFILE(64) PROFILE(128)
}
