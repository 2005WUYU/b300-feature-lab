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
struct Mat {u32 a[4096],b[8192],aux[3][16][128];};
struct Result {u64 da,db;u32 id;u32 cycles,enqueue,smid,rank;float d[256][128];};
template<Op O,int G>
__global__ void calc(const Mat* mat,Result* results,int n,int k,int fmt,int count,int multi,int tail){
    alignas(1024) __shared__ u32 a[4096],b[8192];
    alignas(8) __shared__ u64 mb;
    __shared__ u32 tile;
    const int t=threadIdx.x,rank=G==1?0:hal::cluster_ctaid_x();
    const Mat* p=mat+rank;
    Result* r=results+blockIdx.x;
    const u32 bar=hal::cvta_smem_u32(&mb);
    for(int i=t;i<4096;i+=128){a[i]=p->a[i];b[i]=p->b[i];b[i+4096]=p->b[i+4096];}
    hal::fence_proxy_async_shared();
    if(!t)hal::mbarrier_init(bar,1);
    get_tile<G>(&tile);
    const u32 base=tile,lane=hal::tcgen05_tmem_warp_addr(base,t/32);
    hal::tcgen05_fence_after_thread_sync();
    #pragma unroll 1
    for(int i=0;i<3;i++){
        #pragma unroll 1
        for(int j=0;j<16;j+=4){
            const auto &q=p->aux[i];
            hal::tcgen05_st_32x32b_x4(lane+256+64*i+j,q[j][t],q[j+1][t],q[j+2][t],q[j+3][t]);
        }
    }
    hal::tcgen05_wait_st();
    hal::tcgen05_fence_before_thread_sync();
    sync_teams<G>();
    if(!t)r->rank=rank;
    if(t<32 && pick()){
        hal::tcgen05_fence_after_thread_sync();
        if(rank==0){
            constexpr bool mx=O==MX||O==NV||O==M4||O==SPMX||O==SPNV||O==SPM4;
            u32 id=mx?hal::make_tcgen05_mx_instr_desc(fmt,fmt,128*G,n,O!=NV && O!=SPNV):
                      hal::make_tcgen05_instr_desc(1,fmt,fmt,128*G,n);
            if(k==96)id|=1u<<31;
            if(O>=SP)id|=4;
            auto mk=[&](u32* v){
                if(k!=96)return descriptor(v);
                return u64(hal::make_tcgen05_smem_desc(v+24,hal::cvta_smem_u32(tail==32?b+4096:tail==48?(v==a?b:a):v+tail),1024,hal::Tcgen05SmemSwizzle::k128B)|(1ull<<52));
            };
            Args arg{mk(a),mk(b),base,id};
            r->da=arg.desc_a;r->db=arg.b;r->id=id;u32 phase=0;
            issue<O,G>(arg,0);
            flush_mma<G>(bar,phase);
            u64 x=hal::read_clock64();
            #pragma unroll 1
            for(int i=0;i<count/8;i++){
                #pragma unroll
                for(int j=0;j<8;j++)issue<O,G>(arg,1);
            }
            #pragma unroll 1
            for(int j=0;j<count%8;j++)issue<O,G>(arg,1);
            u64 y=hal::read_clock64();
            if(multi){
                notify_group<G>(bar);
                hal::mbarrier_wait_parity(bar,phase);
            }else flush_mma<G>(bar,phase);
            u64 z=hal::read_clock64();
            r->cycles=z-x;r->enqueue=y-x;r->smid=hal::read_smid();
        }else if(multi)hal::mbarrier_wait_parity(bar,0);
        hal::tcgen05_fence_before_thread_sync();
    }
    sync_teams<G>();
    hal::tcgen05_fence_after_thread_sync();
    #pragma unroll 1
    for(int col=0;col<n;col+=4){
        u32 v[4];
        hal::tcgen05_ld_32x32b_x4(v,lane+col);hal::tcgen05_wait_ld();
        for(int j=0;j<4;j++)r->d[col+j][t]=__uint_as_float(v[j]);
    }
    hal::tcgen05_fence_before_thread_sync();
    free_tile<G>(base);
}
#include <iostream>
int main(int argc,char**argv){
    int sms=device();
    FILE *fdin=fopen(argv[3],"rb"), *fdout=fopen(argv[4],"wb");if(!fdin||!fdout)return 7;
    int trials=atoi(argv[1]),grid=atoi(argv[2]);
    DeviceBuffer<Mat> mat(2);
    DeviceBuffer<Result> result(sms);
    Timer timer;
    std::string name;
    int op,g,n,k,fmt,multi,tail;
    puts("case,blocks,count,trial,issue,complete,smid,event_us,desc_a,desc_b,idesc");
    while(std::cin>>name>>op>>g>>n>>k>>fmt>>multi>>tail){
        std::vector<Mat> h(g);
        if(fread(h.data(),sizeof(Mat),g,fdin)!=g)return 8;
        CUDA_CHECK(cudaMemcpy(mat.data(),h.data(),sizeof(Mat)*g,cudaMemcpyHostToDevice));
        auto go=[&](int blocks,int count){
#define CASE(X) case X: if(g==1)launch<1>(calc<X,1>,blocks,128,mat.data(),result.data(),n,k,fmt,count,multi,tail);else launch<2>(calc<X,2>,blocks,128,mat.data(),result.data(),n,k,fmt,count,multi,tail);break;
            switch(op){CASE(BF) CASE(TS) CASE(F8) CASE(F8TS) CASE(MX) CASE(NV) CASE(M4) CASE(SP) CASE(SP8) CASE(SPMX) CASE(SPNV) CASE(SPM4)}
#undef CASE
        };
        auto measure=[&](int blocks,int count,int rep){
            double ms=timer.measure([&]{go(blocks,count);});
            if(rep<0)return;
            std::vector<Result> r(blocks==sms && rep==0?sms:g);
            CUDA_CHECK(cudaMemcpy(r.data(),result.data(),r.size()*sizeof(Result),cudaMemcpyDeviceToHost));
            printf("%s,%d,%d,%d,%u,%u,%u,%.10g,%llx,%llx,%x\n",name.c_str(),blocks,count,rep,r[0].enqueue,r[0].cycles,r[0].smid,ms*1000.,(unsigned long long)r[0].da,(unsigned long long)r[0].db,r[0].id);
            if(rep==0){
                for(int i=0;i<int(r.size());i++){
                    if(r[i].rank!=i%g)exit(10);
                    if(i>=g && memcmp(r[i].d,r[i%g].d,n*128*4)!=0){fprintf(stderr,"grid data mismatch %s %d %d\n",name.c_str(),count,i);exit(9);}
                    if(i<g)fwrite(r[i].d,4,n*128,fdout);
                }
            }
        };
        for(int count:{0,1,3,8,16,32,64,128})for(int j=-1;j<trials;j++)measure(g,count,j);
        if(grid)for(int j=-1;j<grid;j++){
            measure(sms,(j%2)?256:4096,j);
            measure(sms,(j%2)?4096:256,j);
        }
    }
    fclose(fdin);fclose(fdout);
}
