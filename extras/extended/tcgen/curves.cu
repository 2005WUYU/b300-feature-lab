#include "common.cuh"
DEV bool pick(){
    u32 x;
    asm volatile("{.reg .pred p; elect.sync _|p, 0xffffffff; selp.b32 %0,1,0,p;}" : "=r"(x));
    return x!=0;
}
enum Op {BF,TS,F8,F8TS,MX,NV,M4,SP,SP8,SPMX,SPNV,SPM4};
struct Input {
    int m,n,k,kind,fmt;
    u32 a,b,sfa,sfb,metadata;
    float expected;
};
struct Timing {u32 issue,complete,sm;};
struct Check {u32 seen,bad;float first;u32 used[4];};
struct Args { u64 desc_a,b;u32 tile,id; };
template<Op O,int G>
DEV void issue(Args q,int accumulate){
    const u32 sa=q.tile+256,sb=q.tile+320,aux=q.tile+384;
#define EMIT(g,sp,kind,a,meta,sf) asm volatile( \
  "{.reg .pred p;setp.ne.b32 p, %7, 0;tcgen05.mma" sp ".cta_group::" g ".kind::" kind \
  " [%0], " a ", %2, " meta "%3, " sf "p;}" :: \
  "r"(q.tile),"l"(q.desc_a),"l"(q.b),"r"(q.id),"r"(sa),"r"(sb),"r"(aux),"r"(accumulate):"memory")
#define BOTH(sp,kind,a,meta,sf) do{if constexpr(G==1){EMIT("1",sp,kind,a,meta,sf);}else{EMIT("2",sp,kind,a,meta,sf);}}while(0)
    if constexpr(O==BF) BOTH("","f16","%1","","");
    if constexpr(O==TS) BOTH("","f16","[%6]","","");
    if constexpr(O==F8) BOTH("","f8f6f4","%1","","");
    if constexpr(O==F8TS) BOTH("","f8f6f4","[%6]","","");
    if constexpr(O==MX) BOTH("","mxf8f6f4.block_scale","%1","","[%4], [%5], ");
    if constexpr(O==NV) BOTH("","mxf4nvf4.block_scale.scale_vec::4X","%1","","[%4], [%5], ");
    if constexpr(O==M4) BOTH("","mxf4.block_scale.scale_vec::2X","%1","","[%4], [%5], ");
    if constexpr(O==SP) BOTH(".sp","f16","%1","[%6], ","");
    if constexpr(O==SP8) BOTH(".sp","f8f6f4","%1","[%6], ","");
    if constexpr(O==SPMX) BOTH(".sp","mxf8f6f4.block_scale","%1","[%6], ","[%4], [%5], ");
    if constexpr(O==SPNV) BOTH(".sp","mxf4nvf4.block_scale.scale_vec::4X","%1","[%6], ","[%4], [%5], ");
    if constexpr(O==SPM4) BOTH(".sp","mxf4.block_scale.scale_vec::2X","%1","[%6], ","[%4], [%5], ");
#undef BOTH
#undef EMIT
}
#define BATCHES(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(12) X(16) X(24) X(32) X(48) X(64)
#define VALUE(n) n,
constexpr int batches[]={BATCHES(VALUE)};
constexpr int npts=sizeof(batches)/sizeof(int);
__device__ __constant__ int points[]={BATCHES(VALUE)};
template<Op O,int G>
__global__ void bench(Input p,Timing* times,Check* checks,int reps,int rounds){
    alignas(1024) __shared__ u32 a[4096],b[8192];
    alignas(8) __shared__ u64 barrier;
    __shared__ u32 base;
    const u32 t=threadIdx.x,bar=hal::cvta_smem_u32(&barrier);
    // FP6 payload consists of 16 six-bit values per 16-byte SMEM atom.
    auto repack6=[&](u32 word,int i){
        if constexpr(O==F8||O==MX){
            if(p.fmt==3 || p.fmt==4){
                if((i&3)==3)return 0u;
                u64 repeated=u64(word&63u)*0x0041041041041041ull;
                return u32(repeated>>((i&3)*2));
            }
        }
        return word;
    };
    for(u32 i=t;i<4096;i+=128)a[i]=repack6(p.a,i);
    for(u32 i=t;i<8192;i+=128){
        u32 bv=p.b;
        if constexpr(O==SP)bv=(i&1)?0x40004000:p.b;
        if constexpr(O==SP8 || O==SPMX)bv=(p.b&65535u)|0x40400000u;
        b[i]=repack6(bv,i);
    }
    hal::fence_proxy_async_shared();
    if(!t)hal::mbarrier_init(bar,1);
    get_tile<G>(&base);
    const u32 tile=base,lane=hal::tcgen05_tmem_warp_addr(tile,t/32);
    hal::tcgen05_fence_after_thread_sync();
    if(rounds==0){
        #pragma unroll 1
        for(int j=0;j<256;j+=4)hal::tcgen05_st_32x32b_x4(lane+j,0,0,0,0);
    }
    #pragma unroll 1
    for(int j=0;j<32;j+=4){
        const u32 x=p.sfa,y=p.sfb,z=(O==TS||O==F8TS)?p.a:p.metadata;
        hal::tcgen05_st_32x32b_x4(lane+256+j,x,x,x,x);
        hal::tcgen05_st_32x32b_x4(lane+320+j,y,y,y,y);
        hal::tcgen05_st_32x32b_x4(lane+384+j,z,z,z,z);
    }
    hal::tcgen05_wait_st();hal::tcgen05_fence_before_thread_sync();
    sync_teams<G>();
    if(t<32 && primary<G>() && pick()){
        constexpr bool scaled=O==MX||O==NV||O==M4||O==SPMX||O==SPNV||O==SPM4;
        constexpr bool fp4=O==NV||O==M4||O==SPNV||O==SPM4;
        constexpr bool sparse=O>=SP;
        const bool k96=fp4 && p.k==96;
        u32 id=scaled?hal::make_tcgen05_mx_instr_desc(p.fmt,p.fmt,p.m,p.n,O!=NV && O!=SPNV):
                      hal::make_tcgen05_instr_desc(1,p.fmt,p.fmt,p.m,p.n);
        id|=k96?1u<<31:0;
        id|=sparse?4:0;
        Args args{descriptor(a,k96),descriptor(b,k96),tile,id};
        u32 phase=0;
        hal::tcgen05_fence_after_thread_sync();
        issue<O,G>(args,0);flush_mma<G>(bar,phase);
        if(rounds>0){
            #pragma unroll 1
            for(int i=0;i<rounds;i++){
                #pragma unroll
                for(int j=0;j<32;j++)issue<O,G>(args,1);
            }
            flush_mma<G>(bar,phase);
        }else if(rounds<0){
            for(int idx=0;idx<npts;idx++){
                const int count=points[idx];
                #pragma unroll 1
                for(int s=-3;s<reps;s++){
                    u64 x,y;
#define CASE(nn) case nn:{x=hal::read_clock64(); _Pragma("unroll") for(int u=0;u<nn;u++){issue<O,G>(args,1);} y=hal::read_clock64();break;}
                    switch(count){BATCHES(CASE) default:return;}
#undef CASE
                    flush_mma<G>(bar,phase);
                    u64 z=hal::read_clock64();
                    if(s>=0)times[idx*reps+s]={u32(y-x),u32(z-x),hal::read_smid()};
                }
            }
        }
        hal::tcgen05_fence_before_thread_sync();
    }
    sync_teams<G>();
    if(rounds==0){
        hal::tcgen05_fence_after_thread_sync();
        u32 seen=0,bad=0;
        #pragma unroll 1
        for(int j=0;j<p.n;j+=4){
            u32 v[4];
            hal::tcgen05_ld_32x32b_x4(v,lane+j);hal::tcgen05_wait_ld();
            for(int i=0;i<4;i++){
                seen+=v[i]!=0;
                bad+=(v[i]!=0 && __uint_as_float(v[i])!=p.expected);
            }
            if(!j && !t)checks[blockIdx.x].first=__uint_as_float(v[0]);
        }
        atomicAdd(&checks[blockIdx.x].seen,seen);
        atomicAdd(&checks[blockIdx.x].bad,bad);
        u32 mask=__ballot_sync(0xffffffff,seen!=0);
        if(!(t%32)) checks[blockIdx.x].used[t/32]=mask;
        hal::tcgen05_fence_before_thread_sync();
    }
    free_tile<G>(tile);
}
template<int G,Op O> void run(Input p,int reps,int full){
    int sms=148;
    DeviceBuffer<Check> dc(sms);dc.zero();
    DeviceBuffer<Timing> dt(npts*reps);
    std::vector<Check> host(sms);
    auto do_run=[&](int blocks,int rounds){launch<G>(bench<O,G>,blocks,128,p,dt.data(),dc.data(),reps,rounds);};
    do_run(sms,0);
    CUDA_CHECK(cudaMemcpy(host.data(),dc.data(),sms*sizeof(Check),cudaMemcpyDeviceToHost));
    int bad=0,seen=0,failed=0;
    for(auto v:host){
        bad+=v.bad;seen+=v.seen;
        failed+=v.seen!=p.m*p.n/G || v.bad!=0;
    }
    auto &c=host.front();
    std::fprintf(stderr,"op=%d fmt=%d g=%d shape=%dx%dx%d expected=%g first=%g count=%d/%d bad=%d failed=%d/%d masks=%08x.%08x.%08x.%08x\n",
        int(O),p.fmt,G,p.m,p.n,p.k,p.expected,c.first,seen,p.m*p.n*sms/G,bad,failed,sms,c.used[0],c.used[1],c.used[2],c.used[3]);
    if(failed)return;
    if(!reps)return;
    do_run(G,-1);
    std::vector<Timing> ts(npts*reps);
    CUDA_CHECK(cudaMemcpy(ts.data(),dt.data(),ts.size()*sizeof(Timing),cudaMemcpyDeviceToHost));
    std::puts("mode,k_count,sample,smid,issue_cycles,complete_cycles,lo,hi,lo_ms,hi_ms,logical_tflops");
    for(int j=0;j<npts;j++){
        for(int i=0;i<reps;i++){
            auto t=ts[j*reps+i];
            std::printf("batch,%d,%d,%u,%u,%u,,,,,\n",batches[j],i,t.sm,t.issue,t.complete);
        }
    }
    if(full){
        Timer timer;
        constexpr int lo=256,hi=2048;
        for(int i=-2;i<full;i++){
            auto run=[&](int it){return timer.measure([&](){do_run(sms,it);});};
            double x=0,y=0;
            if(i%2){x=run(lo);y=run(hi);}else{y=run(hi);x=run(lo);}
            if(i<0)continue;
            double rate=2.*p.m*p.n*p.k*(sms/G)*32*(hi-lo)*1e-9/(y-x);
            if(y<=x)std::exit(4);
            std::printf("grid,32,%d,,,,%d,%d,%.10g,%.10g,%.10g\n",i,lo,hi,x,y,rate);
        }
    }
}
int single(int argc,char**argv){
    if(argc!=15)return 2;

    auto arg=[&](int i){return int(std::strtol(argv[i],nullptr,0));};
    int op=arg(1),g=arg(2),r=arg(13),full=arg(14);
    Input p{arg(3),arg(4),arg(5),op,arg(6),u32(arg(7)),u32(arg(8)),u32(arg(9)),u32(arg(10)),u32(arg(11)),float(std::atof(argv[12]))};
#define DISPATCH(o) case o: if(g==1)run<1,o>(p,r,full);else run<2,o>(p,r,full);break;
    switch(op){DISPATCH(BF)DISPATCH(TS)DISPATCH(F8)DISPATCH(F8TS)DISPATCH(MX)DISPATCH(NV)DISPATCH(M4)DISPATCH(SP)DISPATCH(SP8)DISPATCH(SPMX)DISPATCH(SPNV)DISPATCH(SPM4)default:return 2;}
    return 0;
}
#include <sstream>
#include <iostream>
int main(int argc,char**argv){
    device();
    if(argc!=1)return single(argc,argv);
    std::string text;
    while(std::getline(std::cin,text)){
        if(text.empty())continue;
        std::istringstream line(text);
        std::string name;
        line>>name;
        std::vector<std::string> args{argv[0]};
        for(std::string item;line>>item;)args.push_back(item);
        std::vector<char*> words;
        for(auto &a:args)words.push_back(a.data());
        std::fprintf(stderr,"case=%s ",name.c_str());
        std::printf("@%s\n",name.c_str());std::fflush(stdout);
        if(single(words.size(),words.data())!=0)return 5;
        std::fflush(stdout);
    }
}
