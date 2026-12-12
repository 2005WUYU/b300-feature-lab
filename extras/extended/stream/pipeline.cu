// Streaming TMA panels and tcgen05. Same data hand-off for timed/instrumented variants.
// Compile with nvcc -O3 -lineinfo -std=c++17 -gencode arch=compute_103a,code=sm_103a -Iinclude pipeline.cu -lcuda
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include "hal/hal_nvidia_ptx.cuh"
using namespace gpucalib;
#define RT(stmt) do{auto rc_=(stmt);if(rc_!=cudaSuccess){fprintf(stderr,"%d %s %s\n",__LINE__,#stmt,cudaGetErrorString(rc_));exit(1);}}while(0)
#define DRV(stmt) do{auto rc_=(stmt);if(rc_!=CUDA_SUCCESS){const char *err;cuGetErrorString(rc_,&err);fprintf(stderr,"%d %s %s\n",__LINE__,#stmt,err);exit(2);}}while(0)
constexpr int MaxDepth=6, Threads=128;
struct Timing { unsigned long long first_ticks,first_ns,all_ticks,all_ns; };
struct Stats { Timing time; float sum[Threads]; unsigned token; };
struct __align__(16) Sync { uint64_t full[MaxDepth],empty[MaxDepth],go; unsigned base; };

__device__ __forceinline__ void arrive(unsigned m){
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(m):"memory");
}
template<int G>
__device__ __forceinline__ void finish(unsigned m){
    if constexpr(G==1)hal::tcgen05_commit_mbar_1sm(m);
    else asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"::"r"(m),"h"((unsigned short)3):"memory");
}
template<int G>
__device__ __forceinline__ void load2d(const CUtensorMap *map,unsigned smem,unsigned bar,int row){
    if constexpr(G==1)
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {0, %3}], [%2];"::"r"(smem),"l"(map),"r"(bar),"r"(row):"memory");
    else
        asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {0, %3}], [%2];"::"r"(smem),"l"(map),"r"(bar & 0xfeffffffu),"r"(row):"memory");
}
template<int G,int W>
__device__ __forceinline__ void enqueue(const CUtensorMap *map,unsigned smem,unsigned bar,int idx,bool leader){
    if(leader)hal::mbarrier_arrive_expect_tx(bar,G*256*W);
    load2d<G>(map,smem,bar,idx*256);
    load2d<G>(map,smem+128*W,bar,idx*256+128);
}
template<int G> __device__ __forceinline__ void join_ctas(){
    if constexpr(G==1)__syncthreads();else hal::cluster_barrier();
}
template<int G,int W,bool FP4,bool Stamp>
__global__ void pipe_kernel(const __grid_constant__ CUtensorMap map,Stats *out,int depth,int panels,
                            int input_mask,int reps){
    constexpr int Panel=256*W;
    constexpr int Count=W/32;
    constexpr auto sw=W==128?hal::Tcgen05SmemSwizzle::k128B:W==64?hal::Tcgen05SmemSwizzle::k64B:hal::Tcgen05SmemSwizzle::k32B;
    extern __shared__ __align__(1024) char cache[];
    __shared__ Sync bars;
    unsigned t=threadIdx.x;
    bool leader=G==1||hal::cluster_ctaid_x()==0;
    unsigned sm=hal::cvta_smem_u32(cache), full=hal::cvta_smem_u32(bars.full),
             empty=hal::cvta_smem_u32(bars.empty), go=hal::cvta_smem_u32(&bars.go);
    if(t==0){
        for(int i=0;i<depth;i++){hal::mbarrier_init(full+8*i);hal::mbarrier_init(empty+8*i);}
        hal::mbarrier_init(go);
        asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
    }
    if(t<32){
        if constexpr(G==1){
            hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(&bars.base),512);
            hal::tcgen05_relinquish_alloc_permit_1sm();
        }else{
            hal::tcgen05_alloc_2sm(hal::cvta_smem_u32(&bars.base),512);
            hal::tcgen05_relinquish_alloc_permit_2sm();
        }
    }
    join_ctas<G>();
    unsigned base=bars.base;
    if constexpr(FP4){
        hal::tcgen05_fence_after_thread_sync();
        unsigned lane=hal::tcgen05_tmem_warp_addr(base,t/32);
        constexpr unsigned one=0x38383838u;
        for(int j=0;j<16;j+=4){
            hal::tcgen05_st_32x32b_x4(lane+256+j,one,one,one,one);
            hal::tcgen05_st_32x32b_x4(lane+320+j,one,one,one,one);
        }
        hal::tcgen05_wait_st();
        hal::tcgen05_fence_before_thread_sync();
    }
    const auto id=FP4?hal::make_tcgen05_mx_instr_desc(1,1,128*G,128*G):hal::make_tcgen05_instr_desc(1,1,1,128*G,128*G);
    hal::fence_proxy_async_shared();
    join_ctas<G>();
    // The first panel is requested and awaited in the same warp. The other
    // producer warp cannot run ahead before the ring's first request is live.
    if(t==0){
        hal::tcgen05_fence_after_thread_sync();
        Timing time{};
        unsigned long long t0=0,n0=0;
        if constexpr(Stamp){n0=hal::read_globaltimer();t0=hal::read_clock64();}
        enqueue<G,W>(&map,sm,full,blockIdx.x,leader);
        arrive(go);
        if(leader){
            int slot=0,phase=0;
            unsigned token=0;
            for(int i=0;i<panels;i++){
                hal::mbarrier_wait_parity(full+slot*8,phase);
                if constexpr(Stamp)if(i==0){
                    time.first_ticks=hal::read_clock64()-t0;
                    time.first_ns=hal::read_globaltimer()-n0;
                }
                char *data=cache+slot*Panel;
                if(reps){
                    const auto a=hal::make_tcgen05_smem_desc(data,16,W*8,sw);
                    const auto b=hal::make_tcgen05_smem_desc(data+Panel/2,16,W*8,sw);
                    #pragma unroll 1
                    for(int r=0;r<reps;r++){
                        #pragma unroll
                        for(int j=0;j<Count;j++){
                            int add=i||r||j;
                            if constexpr(FP4){
                                static_assert(G==1);
                                hal::tcgen05_mma_mxf4nvf4_1sm(base,a+j*2,b+j*2,id,base+256,base+320,add);
                            }else if constexpr(G==1)hal::tcgen05_mma_f16_1sm(base,a+j*2,b+j*2,id,add);
                            else hal::tcgen05_mma_f16_2sm(base,a+j*2,b+j*2,id,add);
                        }
                    }
                    finish<G>(empty+8*slot);
                }else{
                    // Explicit consumer for the zero-compute bandwidth point.
                    token+=*reinterpret_cast<volatile unsigned*>(data);
                    token+=*reinterpret_cast<volatile unsigned*>(data+Panel/2);
                    arrive(empty+8*slot);
                }
                if(i==panels-1)hal::mbarrier_wait_parity(empty+8*slot,phase);
                if(++slot==depth){slot=0;phase^=1;}
            }
            if constexpr(Stamp){
                time.all_ticks=hal::read_clock64()-t0;
                time.all_ns=hal::read_globaltimer()-n0;
                out[blockIdx.x].time=time;
            }
            hal::tcgen05_fence_before_thread_sync();
            out[blockIdx.x].token=token;
        }
    }else if(t==32){
        hal::mbarrier_wait_parity(go,0);
        int slot=depth==1?0:1,prev=0;
        #pragma unroll 1
        for(int i=1;i<panels;i++){
            if(i>=depth)hal::mbarrier_wait_parity(empty+8*slot,prev);
            int idx=(i&input_mask)*gridDim.x+blockIdx.x;
            enqueue<G,W>(&map,sm+Panel*slot,full+8*slot,idx,leader);
            if(++slot==depth){slot=0;if(i>=depth)prev^=1;}
        }
    }
    join_ctas<G>();
    if(reps){
        hal::tcgen05_fence_after_thread_sync();
        uint32_t values[4];
        hal::tcgen05_ld_32x32b_x4(values,hal::tcgen05_tmem_warp_addr(base,t/32));
        hal::tcgen05_wait_ld();
        float sum=0;
        for(unsigned x:values)sum+=__uint_as_float(x);
        out[blockIdx.x].sum[t]=sum;
        hal::tcgen05_fence_before_thread_sync();
    }
    join_ctas<G>();
    if(t<32){
        if constexpr(G==1)hal::tcgen05_dealloc_1sm(base,512);
        else hal::tcgen05_dealloc_2sm(base,512);
    }
}

__host__ __device__ int factor(int idx,int side,int j){
    return 1+(((unsigned(idx)*0x97d8e1du+unsigned(j)*0xb5297a4du)>>(side?13:23))&1);
}
__host__ __device__ unsigned encoded(bool fp4,int v){
    return fp4?(v==1?0x22222222u:0x44444444u):(v==1?0x3f803f80u:0x40004000u);
}
template<int G,int W,bool FP4>
__global__ void fill_data(unsigned *p,int n){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
        unsigned elem=i*4u;
        int idx=elem/(W*256*G),side=(elem/(W*128))&1;
        p[i]=encoded(FP4,factor(idx,side,elem%W/32));
    }
}
__global__ void touch(const uint4 *p,int n,unsigned *q){
    unsigned sum=0;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
        uint4 v=p[i];sum+=v.x+v.y+v.z+v.w;
    }
    q[blockIdx.x*blockDim.x+threadIdx.x]=sum;
}
int sms,l2;
unsigned *input,*scratch,*tokens;
Stats *result;
cudaEvent_t begin_evt,end_evt;
cudaStream_t queue;
FILE *times,*points;
template<int G,int W,bool FP4>
struct Test {
    CUtensorMap map;
    static constexpr int Panel=W*256;
    int grid,panels,mask;
    Test(int grid_,int p,int mask_):grid(grid_),panels(p),mask(mask_){
        size_t bytes=size_t(grid)*(1+mask)*Panel;
        fill_data<G,W,FP4><<<1024,256>>>(input,bytes/4);
        cuuint64_t dims[2]={W,bytes/W},stride[1]={W};
        cuuint32_t box[2]={W,128},step[2]={1,1};
        DRV(cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,input,dims,stride,box,step,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            W==128?CU_TENSOR_MAP_SWIZZLE_128B:W==64?CU_TENSOR_MAP_SWIZZLE_64B:CU_TENSOR_MAP_SWIZZLE_32B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        RT(cudaFuncSetAttribute(pipe_kernel<G,W,FP4,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,Panel*MaxDepth));
        RT(cudaFuncSetAttribute(pipe_kernel<G,W,FP4,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,Panel*MaxDepth));
        RT(cudaDeviceSynchronize());
    }
    template<bool Stamp>
    void launch(int d,int reps){
        cudaLaunchConfig_t cfg{};cfg.stream=queue;cfg.gridDim=grid;cfg.blockDim=Threads;cfg.dynamicSmemBytes=d*Panel;
        cudaLaunchAttribute attr{};
        if constexpr(G==2){
            attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={G,1,1};
            cfg.attrs=&attr;cfg.numAttrs=1;
        }
        RT(cudaLaunchKernelEx(&cfg,pipe_kernel<G,W,FP4,Stamp>,map,result,d,panels,mask,reps));
    }
    std::vector<Stats> verify(int reps){
        RT(cudaStreamSynchronize(queue));
        std::vector<Stats> v(grid);
        RT(cudaMemcpy(v.data(),result,grid*sizeof(Stats),cudaMemcpyDeviceToHost));
        for(int b=0;b<grid;b++){
            int dot=0;unsigned token=0;
            for(int i=0;i<panels;i++){
                int idx=((i&mask)*grid+b)/G;
                for(int j=0;j<W/32;j++)dot+=factor(idx,0,j)*factor(idx,1,j);
                token+=encoded(FP4,factor(idx,0,0))+encoded(FP4,factor(idx,1,0));
            }
            float expected=float(dot*(FP4?64:16)*reps*4);
            if(!reps&&token!=v[b].token){fprintf(stderr,"token mismatch %u %u\n",token,v[b].token);exit(4);}
            if(reps)for(float value:v[b].sum)if(value!=expected){
                fprintf(stderr,"G%d W%d FP%d block%d expected %.0f got %.0f\n",G,W,FP4,b,expected,value);exit(5);
            }
        }
        return v;
    }
};
template<int G,int W,bool FP4>
void pilot(){
    printf("Test %d %d %d\n",G,W,FP4);fflush(stdout);
    Test<G,W,FP4> t(2,11,15);
    for(int d=1;d<=6;d++){
        if(G==1){t.template launch<false>(d,0);t.verify(0);}
        t.template launch<false>(d,3);t.verify(3);
        t.template launch<true>(d,1);auto s=t.verify(1);
        printf("  depth %d ticks %llu first_ns %llu\n",d,s[0].time.first_ticks,s[0].time.first_ns);fflush(stdout);
    }
}
struct Measure {
    cudaGraphExec_t graph;
    template<typename Func> explicit Measure(Func issue){
        cudaGraph_t g;
        RT(cudaStreamBeginCapture(queue,cudaStreamCaptureModeThreadLocal));
        RT(cudaEventRecordWithFlags(begin_evt,queue,cudaEventRecordExternal));
        issue();
        RT(cudaEventRecordWithFlags(end_evt,queue,cudaEventRecordExternal));
        RT(cudaStreamEndCapture(queue,&g));
        RT(cudaGraphInstantiate(&graph,g,0));
        RT(cudaGraphDestroy(g));
    }
    double once(){
        RT(cudaGraphLaunch(graph,queue));
        RT(cudaStreamSynchronize(queue));
        float ms;RT(cudaEventElapsedTime(&ms,begin_evt,end_evt));
        return ms*1000.;
    }
    ~Measure(){RT(cudaGraphExecDestroy(graph));}
};
void prepare(bool cold,int bytes){
    touch<<<1024,256,0,queue>>>((uint4*)input,bytes/16,tokens);
    if(cold)touch<<<1024,256,0,queue>>>((uint4*)scratch,4*l2/16,tokens);
}
template<int G,int W>
void handoff(){
    constexpr int panels=6;
    for(int grid:{G,sms}){
        Test<G,W,false> t(grid,panels,panels-1);
        // Six consecutive panels. The mask is used as an index only, so
        // round up the mask to seven, retaining the six-panel descriptor.
        t.mask=7;
        for(int d=1;d<=6;d++){
            Measure launch([&](){t.template launch<false>(d,1);});
            for(int r=-3;r<21;r++){
                for(int j=0;j<2;j++){
                    bool cold=(j^(r&1))!=0;
                    prepare(cold,panels*W*256*grid);
                    double us=launch.once();
                    if(r==-1)t.verify(1);
                    prepare(cold,panels*W*256*grid);
                    t.template launch<true>(d,1);
                    auto v=t.verify(1);
                    if(r<0)continue;
                    fprintf(times,"%d,%d,%d,%d,%d,%d,%s,%d,%.7f\n",G,Threads,grid,W*256,panels,d,cold?"evicted":"pre_read",r,us);
                    for(int b=0;b<grid;b+=G){
                        auto q=v[b].time;
                        fprintf(points,"%d,%d,%d,%d,%d,%d,%s,%d,%d,%llu,%llu,%llu,%llu\n",
                             G,Threads,grid,W*256,panels,d,cold?"evicted":"pre_read",r,b,
                             q.first_ticks,q.first_ns,q.all_ticks,q.all_ns);
                    }
                }
            }
        }
        fflush(times);fflush(points);
    }
}
template<bool FP4>
void roof(){
    for(bool hot:{true,false}){
        int mask=hot?7:511;
        Test<1,128,FP4> t(sms,512,mask);
        for(int d:{1,2,4,6}){
            for(int reps:{0,1,2,3,4,5,6,7,8,10,12,16,24,32}){
                t.panels=256;Measure low([&](){t.template launch<false>(d,reps);});
                t.panels=512;Measure high([&](){t.template launch<false>(d,reps);});
                for(int r=-4;r<15;r++){
                    double lo,hi;
                    auto run=[&](bool large){
                        double us=(large?high:low).once();
                        if(r==-1||r==14){t.panels=large?512:256;t.verify(reps);}
                        if(large)hi=us;else lo=us;
                    };
                    run(r&1);run(!(r&1));
                    if(r<0)continue;
                    fprintf(times,"%s,%d,%s,%d,%d,%d,%d,%d,%d,%.7f,%.7f\n",
                        FP4?"nvfp4":"bf16",sms,hot?"reuse8":"stream",mask+1,d,reps,256,512,r,lo,hi);
                }
            }
            fprintf(stderr,"roofline FP4=%d hot=%d depth=%d done\n",FP4,hot,d);
            fflush(times);
        }
    }
}
template<int Op> __global__ void native(const unsigned *src,unsigned *out){
    unsigned x=threadIdx.x+blockDim.x*blockIdx.x;
    if constexpr(Op==1){if(!(threadIdx.x&31))out[x/32]=x+1;}
    if constexpr(Op==2){out[x]=src[x];}
    if constexpr(Op==3){
        unsigned v=src[x];
        for(unsigned delta=16;delta;delta>>=1)v+=__shfl_down_sync(0xffffffffu,v,delta);
        if(!(threadIdx.x&31))out[x/32]=v;
    }
}
void native_activity(){
    for(int threads:{32,128,256,512})for(int grid:{1,2,74,148,296}){
        constexpr int batch=64;
        Measure empty([&](){for(int i=0;i<batch;i++)native<0><<<grid,threads,0,queue>>>(scratch,tokens);});
        Measure single([&](){for(int i=0;i<batch;i++)native<1><<<grid,threads,0,queue>>>(scratch,tokens);});
        Measure copy([&](){for(int i=0;i<batch;i++)native<2><<<grid,threads,0,queue>>>(scratch,tokens);});
        Measure shuffle([&](){for(int i=0;i<batch;i++)native<3><<<grid,threads,0,queue>>>(scratch,tokens);});
        Measure *list[]={&empty,&single,&copy,&shuffle};
        for(int r=-4;r<31;r++){
            double values[4];
            for(int j=0;j<4;j++){int i=(r+j+4)%4;values[i]=list[i]->once()/batch;}
            if(r>=0)fprintf(times,"%d,%d,%d,%d,%.9f,%.9f,%.9f,%.9f\n",
                threads,grid,batch,r,values[0],values[1],values[2],values[3]);
        }
    }
}
#ifndef PIPELINE_LIBRARY
int main(int argc,char**argv){
    if(argc!=2)return 2;
    cudaDeviceProp p; RT(cudaGetDeviceProperties(&p,0));int count;
    RT(cudaGetDeviceCount(&count));if(count!=1||!strstr(p.name,"B300"))return 3;
    sms=p.multiProcessorCount;l2=p.l2CacheSize;
    fprintf(stderr,"Device %s PCI %02x L2 bytes %d SMs %d\n",p.name,p.pciBusID,l2,sms);
    RT(cudaStreamCreateWithFlags(&queue,cudaStreamNonBlocking));
    RT(cudaEventCreate(&begin_evt));RT(cudaEventCreate(&end_evt));
    RT(cudaMalloc(&input,size_t(sms)*32768*512));RT(cudaMalloc(&result,sizeof(Stats)*sms));
    RT(cudaMalloc(&scratch,4*l2));RT(cudaMalloc(&tokens,1024*256*4));
    RT(cudaMemset(scratch,0x5a,4*l2));RT(cudaDeviceSynchronize());
    if(!strcmp(argv[1],"pilot")){
        pilot<1,128,false>();pilot<1,128,true>();pilot<1,64,false>();pilot<1,32,false>();
        pilot<2,128,false>();pilot<2,64,false>();pilot<2,32,false>();
    }else if(!strcmp(argv[1],"roof")){
        times=fopen("roof.csv","wx");if(!times)return 6;
        fprintf(times,"dtype,grid,tier,input_panels,depth,repeats,lo_panels,hi_panels,trial,lo_us,hi_us\n");
        roof<false>();roof<true>();fclose(times);
    }else if(!strcmp(argv[1],"panel")){
        times=fopen("native.csv","wx");if(!times)return 6;
        fprintf(times,"threads,grid,batch,trial,empty_us,write_us,copy_us,shuffle_us\n");
        native_activity();fclose(times);
        times=fopen("panel.csv","wx");points=fopen("stamps.csv","wx");if(!times||!points)return 6;
        const char *hdr="cta_group,threads,grid,panel_bytes,panels,depth,prep,trial";
        fprintf(times,"%s,us\n",hdr);
        fprintf(points,"%s,leader,first_ready_ticks,first_ready_ns,all_ticks,all_ns\n",hdr);
        handoff<1,32>();handoff<1,64>();handoff<1,128>();
        handoff<2,32>();handoff<2,64>();handoff<2,128>();
        fclose(times);fclose(points);
    }else return 2;
    fprintf(stderr,"verified\n");
}
#endif
