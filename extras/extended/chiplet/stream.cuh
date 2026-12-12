// 1 MiB per ticket selects exactly one 4 KiB stripe from each 8 KiB pair.
// ticket lower bit is the selector for stripe pair zero.
constexpr int workers=1024;
constexpr int ops=12;
const int ratios[ops]={0,10,20,30,35,40,45,50,60,75,90,100};
const char*kind_name[]={"read4","write4","random4","scatter4","blind4","tma","check4","bulk_read4"};
struct Dispatch {const int*ranks;const int*tickets;int pairs,scope;};
__device__ __forceinline__ int worker(Dispatch d,int &g){
    int rank=d.ranks[sid()];g=rank/capacity;int k=rank%capacity;
    if(k>=d.pairs||(d.scope>=0&&g!=d.scope))return -1;
    return k;
}
__device__ __forceinline__ int stripe_of(int ticket,int q){
    return (ticket>>1)*512+2*q+((ticket&1)^flip(2*q));
}
__device__ __forceinline__ uint4 pattern(unsigned id,unsigned tag){
    return make_uint4(id^tag,id*0x9e3779b9u+tag,(id<<17)^tag,(id>>2)-tag);
}
template<int kind>
__global__ void flow(uint4*base,Dispatch d,unsigned*sum,unsigned tag,int loops,u64 period){
    int g;int k=worker(d,g);if(k<0)return;
    unsigned r0=0,r1=0,r2=0,r3=0;
    int lane=threadIdx.x&255;
    int quad=threadIdx.x>>8;
    if constexpr(kind==3)lane=__brev(lane)>>24;
    u64 start=ns_now();
    for(int rep=0;rep<loops;rep++){
        #pragma unroll 1
        for(int slot=0;slot<steps;slot++){
            int ticket=d.tickets[k*steps+slot]^g;
            unsigned key=(ticket>>1)&255;
            #pragma unroll 1
            for(int idx=quad;idx<256;idx+=16){
                uint4 vec[4];
                #pragma unroll
                for(int u=0;u<4;u++){
                    int q=idx+u*4;
                    if constexpr(kind==2||kind==3)q=(__brev(q)>>24)^key;
                    int stripe=kind==4?(ticket>>1)*512+g*256+q:stripe_of(ticket,q);
                    unsigned id=stripe*256+lane;
                    if constexpr(kind==1)write4(base+id,pattern(id,tag));
                    else if constexpr(kind==6){
                        uint4 v=read4(base+id),w=pattern(id,tag);
                        r0+=((v.x^w.x)|(v.y^w.y)|(v.z^w.z)|(v.w^w.w))!=0;
                    }else vec[u]=read4(base+id);
                }
                if constexpr(kind!=1&&kind!=6){
                    #pragma unroll
                    for(int u=0;u<4;u++){
                        r0+=vec[u].x;r1^=vec[u].y;r2+=vec[u].z;r3^=vec[u].w;
                    }
                }
            }
        }
        if(period){
            __syncthreads();
            u64 target=start+period*(rep+1);
            do{__nanosleep(128);}while(ns_now()<target);
            __syncthreads();
        }
    }
    sum[(g*d.pairs+k)*workers+threadIdx.x]=r0^r1^r2^r3;
}
__global__ void bulk(uint4*base,Dispatch d,unsigned*sum){
    extern __shared__ __align__(128) unsigned char tile[];
    __shared__ __align__(8) u64 barrier;
    int g;int k=worker(d,g);if(k<0)return;
    unsigned b=(unsigned)__cvta_generic_to_shared(&barrier);
    unsigned s=(unsigned)__cvta_generic_to_shared(tile);
    if(threadIdx.x==0){
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(b):"memory");
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
        unsigned state=0;
        for(int slot=0;slot<steps;slot++){
            int ticket=d.tickets[k*steps+slot]^g;
            #pragma unroll 1
            for(int i=0;i<256;i+=16){
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0],65536;"::"r"(b):"memory");
                #pragma unroll
                for(int j=0;j<16;j++){
                    int stripe=stripe_of(ticket,i+j);
                    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],4096,[%2];"::"r"(s+4096*j),"l"(base+stripe*256),"r"(b):"memory");
                }
                unsigned done;
                do{asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p; }":"=r"(done):"r"(b),"r"(state):"memory");}while(!done);
                state^=1;
            }
        }
        asm volatile("mbarrier.inval.shared::cta.b64 [%0];"::"r"(b):"memory");
        sum[(g*d.pairs+k)*workers]=*(unsigned*)tile;
    }
}
struct Choice {int op,pct,scope;};
vector<int> page_order;
int* tickets;
Dispatch setup(int pct,int scope){
    vector<int> v(m*steps);
    for(int k=0;k<m;k++){
        int count=0;
        for(int i=0;i<steps;i++){
            int page=page_order[k*steps+i];
            int remote=((i*7+k*3)%20)<pct/5;count+=remote;
            v[k*steps+i]=2*page+(pagerole[page]^remote);
        }
        REQUIRE(count*5==pct);
    }
    put(tickets,v);return {dev_rank,tickets,m,scope};
}
void launch(int op,Dispatch d,unsigned tag,int repeats=1,u64 period=0){
    #define RUN(X) case X:coop(flow<X>,workers,(uint4*)pool,d,sink,tag,repeats,period);break
    switch(op){
        RUN(0);RUN(1);RUN(2);RUN(3);RUN(4);RUN(6);
        case 5:coop(bulk,32,(uint4*)pool,d,sink);break;
        default:REQUIRE(false);
    }
    #undef RUN
}
void run_bandwidth(){
    FILE*f=output("bandwidth.csv","rep,seq,mode,remote_pct,scope,sm_count,bytes,ms,GBps,tag,errors,hash,start_unix_ns,end_unix_ns");
    vector<Choice> v;
    for(int p:ratios)for(int op:{0,1,2,3,5})v.push_back({op,p,-1});
    v.push_back({4,50,-1});
    for(int p:{0,50,100})for(int op:{0,1,5})for(int g:{0,1})v.push_back({op,p,g});
    int seq=0;
    for(int rep=0;rep<11;rep++){
        std::shuffle(v.begin(),v.end(),rng);
        for(auto c:v){
            Dispatch d=setup(c.pct,c.scope);
            int n=c.scope==-1?2*m:m;
            unsigned tag=0x38d0a09u*(++seq);
            flush(); // independent 512 MiB touch before every timed launch
            RT(cudaEventRecord(t0));
            u64 start=unix_ns();launch(c.op,d,tag);double ms=elapsed();u64 end=unix_ns();
            size_t bytes=size_t(n)*steps*MiB;
            u64 hash=0,err=0;
            if(c.op==1){
                launch(6,d,tag);
            }
            auto h=get(sink,2*m*workers);
            for(int g=0;g<2;g++)if(c.scope<0||g==c.scope)
                for(int k=0;k<m;k++){
                    unsigned *p=&h[(g*m+k)*workers];
                    if(c.op==5){
                        unsigned sample;
                        auto tbl=get(tickets,m*steps);
                        int ticket=tbl[k*steps+steps-1]^g;
                        int stripe=(ticket>>1)*512+480+((ticket&1)^flip(480));
                        RT(cudaMemcpy(&sample,pool+stripe*1024,sizeof(sample),cudaMemcpyDeviceToHost));
                        err+=p[0]!=sample;
                        hash+=p[0];
                    }else{
                        for(int t=0;t<workers;t++){
                            if(c.op==1)err+=p[t];else hash+=p[t];
                        }
                    }
                }
            fprintf(f,"%d,%d,%s,%d,%d,%d,%zu,%.8f,%.6f,%u,%llu,%llu,%llu,%llu\n",rep,seq,kind_name[c.op],c.pct,c.scope,n,bytes,ms,bytes/(ms*1e6),tag,err,hash,start,end);
            REQUIRE(!err&&ms>0.);
        }
        fflush(f);fprintf(stderr,"bw rep %d passed\n",rep);
    }
    fclose(f);
}
#include "mixed.cuh"
void run_power();
void run_stream(std::string mode){
    page_order.resize(pages);std::iota(page_order.begin(),page_order.end(),0);std::shuffle(page_order.begin(),page_order.end(),rng);
    FILE*tab=output("assignment.csv","pair,slot,page,base_class,switch_at_pct");
    for(int k=0;k<m;k++)for(int i=0;i<steps;i++){
        int page=page_order[k*steps+i];fprintf(tab,"%d,%d,%d,%d,%d\n",k,i,page,pagerole[page],5*(1+(i*7+k*3)%20));
    }
    fclose(tab);
    tickets=gpualloc<int>(m*steps);
    allow(flow<0>,workers);allow(flow<1>,workers);allow(flow<2>,workers);
    allow(flow<3>,workers);allow(flow<4>,workers);allow(flow<6>,workers);allow(bulk,32);
    fill<<<2048,256>>>(pool,pool_bytes/4);
    Dispatch d=setup(50,-1);
    for(int i:{0,1,2,3,4,5,6})launch(i,d,731);
    RT(cudaDeviceSynchronize());
    if(mode=="stream"||mode=="both")run_bandwidth();else if(mode=="mixed")run_mixed();else run_power();
}
#include "power.cuh"
