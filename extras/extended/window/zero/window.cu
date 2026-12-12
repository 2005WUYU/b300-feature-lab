#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <set>
#include <vector>
using u64=unsigned long long;
using std::vector;
#define RT(x) do{auto rc_=(x);if(rc_!=cudaSuccess){fprintf(stderr,"CUDA %d %s %s\n",__LINE__,#x,cudaGetErrorString(rc_));exit(2);}}while(0)
#define DR(x) do{auto rc_=(x);if(rc_!=CUDA_SUCCESS){fprintf(stderr,"Driver %d %s %d\n",__LINE__,#x,rc_);exit(3);}}while(0)
#define CHECK(x) do{if(!(x)){fprintf(stderr,"Failed %d %s\n",__LINE__,#x);exit(4);}}while(0)
constexpr int MiB=1<<20, shared=128<<10, sms=148, blocks=96, hotblocks=48, pairs=16;
constexpr int span=90*MiB, stripes=span/4096, traffic=768*MiB, chunks=2048;
template<class T>T* alloc(int n){T*p;RT(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T>vector<T> get(T*p,int n){vector<T>v(n);RT(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
template<class T>void put(T*p,const vector<T>&h){RT(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));}
template<class K>void allow(K k,int threads){RT(cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,shared));int n;RT(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,k,threads,shared));CHECK(n==1);}
template<class K,class...A>void coop(K k,A...args){void *p[]={(void*)&args...};RT(cudaLaunchCooperativeKernel((const void*)k,dim3(sms),dim3(32),p,shared));}
static FILE* file(const char*path,const char*head){FILE*f=fopen(path,"wx");CHECK(f);fprintf(f,"%s\n",head);return f;}
__device__ __forceinline__ unsigned sid(){unsigned x;asm volatile("mov.u32 %0,%%smid;":"=r"(x));return x;}
__device__ __forceinline__ u64 tm(){u64 x;asm volatile("mov.u64 %0,%%globaltimer;":"=l"(x)::"memory");return x;}
__device__ __forceinline__ uint4 ld(const uint4*p){uint4 v;asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");return v;}
__device__ __forceinline__ unsigned reduce(unsigned s){for(int i=16;i>0;i>>=1)s+=__shfl_down_sync(0xffffffff,s,i);return s;}
__device__ __forceinline__ unsigned val(uint4 v){return (v.x^v.z)+(v.y^v.w);}
__device__ __forceinline__ uint4 pattern(unsigned i){
    unsigned x=i+173;x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;
    return make_uint4(x,x*31u+13u,x^i,(x>>3)+91);
}
__global__ void init(uint4*p,int n,unsigned*sum){
    unsigned acc=0;for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){uint4 x=pattern(i);p[i]=x;acc+=val(x);}
    acc=reduce(acc);if(sum&&!(threadIdx.x&31))atomicAdd(sum,acc);
}
struct Row{unsigned sm,dt,last;};
__device__ Row classify(unsigned*p,unsigned mask){
    unsigned x=0;
    #pragma unroll 1
    for(int j=0;j<5;j++)x=atomicAdd(p+(x&mask),1u);
    u64 a=clock64();
    #pragma unroll 1
    for(int j=0;j<48;j++)x=atomicAdd(p+(x&mask),1u);
    asm volatile("{.reg .pred t;setp.eq.u32 t,%0,0xffffffff;@t trap;}"::"r"(x):"memory");
    return {sid(),unsigned(clock64()-a),x};
}
__global__ void train(unsigned*p,Row*r,unsigned mask){
    auto grid=cooperative_groups::this_grid();
    for(int i=0;i<256;i++){
        unsigned k=(i+blockIdx.x)&255;
        if(!threadIdx.x)r[blockIdx.x*256+k]=classify(p+1024*k,mask);
        grid.sync();
    }
}
__global__ void test(unsigned*p,Row*r,unsigned mask,const int*rank,int group,int n,int extra){
    int k=rank[sid()]-256*group;
    if(k<0||k>=n||threadIdx.x)return;
    for(int j=k;j<stripes;j+=n)r[j]=classify(p+1024*j+extra,mask);
}
void mapping(uint4*p,int*ranks,int*labels){
    allow(train,32);allow(test,32);Row*r=alloc<Row>(sms*256);
    RT(cudaMemset(p,0,span));coop(train,(unsigned*)p,r,0u);auto v=get(r,sms*256);
    unsigned anchor=999;int base=0;
    for(int i=0;i<sms;i++)if(v[256*i].sm<anchor){anchor=v[256*i].sm;base=i*256;}
    vector<unsigned> q;for(int j=0;j<256;j++)q.push_back(v[base+j].dt);std::sort(q.begin(),q.end());
    unsigned cut=(q[64]+q[192])/2;CHECK(q[192]>1.4*q[64]);
    int n[2]={0,0};vector<int> rank(256,-1);
    FILE*f=file("train.csv","sm,group,stripe,cycles48,last");
    for(int i=0;i<sms;i++){
        int same=0;for(int j=0;j<256;j++)same+=(v[256*i+j].dt<cut)==(v[base+j].dt<cut);
        int g=same<128;CHECK(std::max(same,256-same)>240);
        int sm=v[256*i].sm;CHECK(sm<256&&rank[sm]==-1);rank[sm]=256*g+n[g]++;
        for(int j=0;j<256;j++){
            Row z=v[i*256+j];CHECK(z.sm==sm&&(z.last+1)%53==0);
            fprintf(f,"%d,%d,%d,%u,%u\n",sm,g,j,z.dt,z.last);
        }
    }
    fclose(f);put(ranks,rank);
    vector<int> first(stripes);
    f=file("address.csv","offset_B,stripe,sm_a,sm_b,cycles48_a,cycles48_b,fast_group");
    for(int offset:{0,512,992}){
        RT(cudaMemset(p,0,span));vector<Row> h[2];
        for(int g=0;g<2;g++){coop(test,(unsigned*)p,r,0u,ranks,g,n[g],offset);h[g]=get(r,stripes);}
        for(int j=0;j<stripes;j++){
            Row a=h[0][j],b=h[1][j];CHECK(a.last==52&&b.last==105);
            int g=a.dt>b.dt;
            if(!offset)first[j]=g;
            fprintf(f,"%d,%d,%u,%u,%u,%u,%d\n",offset*4,j,a.sm,b.sm,a.dt,b.dt,g);
        }
    }
    fclose(f);
    for(int j=0;j<stripes;j+=2)CHECK(first[j]!=first[j+1]);
    put(labels,first);
    fprintf(stderr,"SM groups %d+%d\n",n[0],n[1]);RT(cudaFree(r));
}
struct Stat{u64 start,end;unsigned rounds,sm;};
struct Flags{unsigned ready,stop,timed_out,counts[2],sum;};
__global__ void background(const uint4*src,uint4*dst,unsigned mode,unsigned tag,Flags*flags,Stat*log,u64*times,unsigned*scratch){
    __shared__ unsigned stop;
    const unsigned block=blockIdx.x,t=threadIdx.x;
    constexpr int per=traffic/16/blocks/8;
    u64 start=tm();unsigned n=0,digest=0;
    do{
        #pragma unroll 4
        for(int i=t;i<per;i+=512){
            unsigned pos=block*per*8+(n&7)*per+i;
            uint4 x=(mode==2)?make_uint4(pos,tag,pos^tag,pos+tag):ld(src+pos);
            if(mode==1)digest+=val(x);else{x.y^=tag;dst[pos]=x;}
        }
        __syncthreads();++n;
        if(!t){
            u64 stamp=tm();times[block*chunks+n-1]=stamp;
            if(n==16)atomicAdd(&flags->ready,1u);
            unsigned quit;asm volatile("ld.volatile.global.u32 %0,[%1];":"=r"(quit):"l"(&flags->stop):"memory");
            stop=quit;
            if((stamp-start)>1000000000ull||n>=chunks){stop=1;atomicAdd(&flags->timed_out,1u);}
        }
        __syncthreads();
    }while(!stop);
    if(!t)log[block]={start,tm(),n,sid()};
    scratch[block*512+t]=digest;
}
__global__ void verify(uint4*dst,int mode,unsigned tag,unsigned*bad){
    unsigned fail=0;
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<traffic/16;i+=blockDim.x*gridDim.x){
        uint4 x=mode==2?make_uint4(i,tag,i^tag,i+tag):pattern(i);x.y^=tag;
        uint4 y=dst[i];fail+=((x.x^y.x)|(x.y^y.y)|(x.z^y.z)|(x.w^y.w))!=0;
    }
    unsigned errors=reduce(fail);if(!(threadIdx.x&31)&&errors)atomicAdd(bad,errors);
}
__global__ void foreground(const uint4*p,int stripe_count,const int*rank,const int*label,int pct,int reps,Flags*flags,Stat*log){
    __shared__ unsigned k;
    unsigned t=threadIdx.x,sm=sid(),g=rank[sm]>>8;
    if(!t){k=atomicAdd(&flags->counts[g],1u);log[blockIdx.x]={0,0,0,sm};}
    __syncthreads();
    if(k>=pairs)return;
    u64 start=tm();unsigned s0=0,s1=0,s2=0,s3=0;
    unsigned lane=t&255,quad=t>>8;
    for(int r=0;r<reps;r++){
        #pragma unroll 1
        for(int b=k*16;b<stripe_count/2;b+=pairs*16){
            uint4 v[4];
            #pragma unroll
            for(int u=0;u<4;u++){
                unsigned x=b+quad+4*u,other=(pct==100||(pct==50&&(x&1)));
                int stripe=2*x+(label[2*x]^g^other);
                v[u]=ld(p+stripe*256+lane);
            }
            s0+=val(v[0]);s1+=val(v[1]);s2+=val(v[2]);s3+=val(v[3]);
        }
    }
    unsigned v=reduce(s0+s1+s2+s3);
    if(!(t&31))atomicAdd(&flags->sum,v);
    __syncthreads();if(!t)log[blockIdx.x]={start,tm(),1,sm};
}
__global__ void scrub(const uint4*src,unsigned*dst){
    unsigned tid=threadIdx.x+blockIdx.x*blockDim.x,s=0;
    for(int i=tid;i<traffic/16;i+=blockDim.x*gridDim.x)s+=val(ld(src+i));dst[tid]=s;
}
__global__ void checksum_bg(const uint4*src,unsigned*out){
    unsigned acc=0;
    for(unsigned j=threadIdx.x;j<MiB/16;j+=blockDim.x)acc+=val(ld(src+blockIdx.x*(MiB/16)+j));
    acc=reduce(acc);if(!(threadIdx.x&31))atomicAdd(out+blockIdx.x,acc);
}
int main(int argc,char**argv){
    CHECK(argc==2);int gpu=atoi(argv[1]);CHECK(gpu==2||gpu==3);
    int devices;RT(cudaGetDeviceCount(&devices));CHECK(devices==1);
    RT(cudaSetDevice(0));cudaDeviceProp prop;RT(cudaGetDeviceProperties(&prop,0));
    CHECK(prop.multiProcessorCount==sms&&prop.pciBusID==(gpu==2?0x62:0x73));
    allow(foreground,1024);allow(background,512);
    auto hot=alloc<uint4>(span/16),src=alloc<uint4>(traffic/16),dst=alloc<uint4>(traffic/16);
    int*rank=alloc<int>(256),*label=alloc<int>(stripes);
    auto *fg=alloc<Stat>(hotblocks),*bg=alloc<Stat>(blocks);
    auto flags=alloc<Flags>(1);auto times=alloc<u64>(blocks*chunks);
    auto scratch=alloc<unsigned>(512*512),bad=alloc<unsigned>(1);
    mapping(hot,rank,label);
    init<<<512,256>>>(src,traffic/16,nullptr);RT(cudaDeviceSynchronize());
    auto refbg=alloc<unsigned>(768);RT(cudaMemset(refbg,0,768*4));
    checksum_bg<<<768,256>>>(src,refbg);auto bg_gold=get(refbg,768);
    cudaStream_t a,b;RT(cudaStreamCreateWithFlags(&a,cudaStreamNonBlocking));RT(cudaStreamCreateWithFlags(&b,cudaStreamNonBlocking));
    cudaEvent_t start,end;RT(cudaEventCreate(&start));RT(cudaEventCreate(&end));
    size_t old,quota;RT(cudaDeviceGetLimit(&old,cudaLimitPersistingL2CacheSize));
    RT(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,prop.persistingL2CacheMaxSize));RT(cudaDeviceGetLimit(&quota,cudaLimitPersistingL2CacheSize));
    fprintf(stderr,"gpu=%d pci=%x quota=%zu old=%zu max_window=%d L2=%d\n",gpu,prop.pciBusID,quota,old,prop.accessPolicyMaxWindowSize,prop.l2CacheSize);
    FILE*f=file("raw.csv","seq,MiB,rep,op,other_pct,apw,quota_B,hit_ratio,passes,ms,hot_GBps,t_begin,t_end,bg_latest_start,bg_earliest_end,bg_complete_bytes,bg_lower_GBps,hash,expected,bad,count_a,count_b");
    FILE*g=file("placement.csv","seq,role,cta,sm,begin,end,rounds,in_window");
    int seq=0;std::mt19937 rng(145+gpu);
    for(int mb:{16,32,60,90}){
        int bytes=mb*MiB,loops=4096/mb;
        RT(cudaMemset(bad,0,4));init<<<512,256>>>(hot,bytes/16,bad);
        unsigned ref=get(bad,1)[0];CHECK(ref!=0);
        for(int rep=0;rep<11;rep++){
            vector<int> cases;
            for(int i=0;i<12;i++)cases.push_back(i);
            std::shuffle(cases.begin(),cases.end(),rng);
            for(int i:cases)for(int k=0;k<2;k++){
                int mode=i%4,pct=i/4*50,on=(k+rep+i+gpu)&1;
                unsigned tag=++seq;
                RT(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,on?prop.persistingL2CacheMaxSize:0));
                RT(cudaDeviceGetLimit(&quota,cudaLimitPersistingL2CacheSize));
                cudaStreamAttrValue attr{};
                attr.accessPolicyWindow={hot,on?size_t(bytes):0,on?float(std::min(1.,double(quota)/bytes)):0.f,
                    on?cudaAccessPropertyPersisting:cudaAccessPropertyNormal,cudaAccessPropertyNormal};
                RT(cudaStreamSetAttribute(a,cudaStreamAttributeAccessPolicyWindow,&attr));
                RT(cudaCtxResetPersistingL2Cache());
                scrub<<<512,512>>>(src,scratch);RT(cudaDeviceSynchronize());
                RT(cudaMemsetAsync(flags,0,sizeof(Flags),a));
                foreground<<<hotblocks,1024,shared,a>>>(hot,bytes/4096,rank,label,pct,2,flags,fg);
                RT(cudaStreamSynchronize(a));
                auto warm=get(flags,1)[0];CHECK(warm.sum==2*ref);
                RT(cudaMemsetAsync(flags,0,sizeof(Flags),a));RT(cudaStreamSynchronize(a));
                if(mode){
                    background<<<blocks,512,shared,b>>>(src,dst,mode,tag,flags,bg,times,scratch);
                    RT(cudaGetLastError());
                    DR(cuStreamWaitValue32(a,(CUdeviceptr)&flags->ready,blocks,CU_STREAM_WAIT_VALUE_GEQ));
                }
                RT(cudaEventRecord(start,a));
                foreground<<<hotblocks,1024,shared,a>>>(hot,bytes/4096,rank,label,pct,loops,flags,fg);RT(cudaGetLastError());
                RT(cudaEventRecord(end,a));
                if(mode)DR(cuStreamWriteValue32(a,(CUdeviceptr)&flags->stop,1,0));
                RT(cudaDeviceSynchronize());float ms;RT(cudaEventElapsedTime(&ms,start,end));
                Flags done=get(flags,1)[0];
                if(done.sum!=ref*loops||done.timed_out)fprintf(stderr,"seq=%d counts %u+%u timeout=%u hash %u expected %u\n",seq,done.counts[0],done.counts[1],done.timed_out,done.sum,ref*loops);
                CHECK(done.sum==ref*loops&&done.timed_out==0&&done.counts[0]>=pairs&&done.counts[1]>=pairs&&ms>0);
                auto front=get(fg,hotblocks);
                u64 lo=~0ull,hi=0,latest=0,early=mode?~0ull:0,completed=0;
                std::set<unsigned> ids;
                for(int j=0;j<hotblocks;j++){
                    auto s=front[j];if(!s.rounds)continue;
                    lo=std::min(lo,s.start);hi=std::max(hi,s.end);
                    CHECK(ids.insert(s.sm).second);
                    fprintf(g,"%d,hot,%d,%u,%llu,%llu,1,1\n",seq,j,s.sm,s.start,s.end);
                }
                CHECK(ids.size()==2*pairs&&hi>lo);
                if(mode){
                    auto back=get(bg,blocks);auto t=get(times,blocks*chunks);
                    vector<unsigned> digests;
                    if(mode==1)digests=get(scratch,blocks*512);
                    for(int j=0;j<blocks;j++){
                        auto s=back[j];CHECK(ids.insert(s.sm).second&&s.rounds>=17);
                        latest=std::max(latest,s.start);early=std::min(early,s.end);
                        if(mode==1){
                            unsigned dg=0,expected=0;
                            for(int t=0;t<512;t++)dg+=digests[512*j+t];
                            for(int u=0;u<s.rounds;u++)expected+=bg_gold[8*j+(u&7)];
                            CHECK(dg==expected);
                        }
                        int inside=0;
                        for(int u=1;u<s.rounds;u++)inside+=t[j*chunks+u-1]>=lo&&t[j*chunks+u]<=hi;
                        CHECK(inside>0);completed+=u64(inside)*(traffic/blocks/8)*(mode==3?2:1);
                        fprintf(g,"%d,bg,%d,%u,%llu,%llu,%u,%d\n",seq,j,s.sm,s.start,s.end,s.rounds,inside);
                    }
                    CHECK(latest<=lo&&early>=hi&&done.ready==blocks);
                }
                unsigned errors=0;
                if(mode>=2){
                    RT(cudaMemset(bad,0,4));verify<<<512,256>>>(dst,mode,tag,bad);errors=get(bad,1)[0];CHECK(!errors);
                }
                fprintf(f,"%d,%d,%d,%d,%d,%d,%zu,%.7f,%d,%.8f,%.5f,%llu,%llu,%llu,%llu,%llu,%.6f,%u,%u,%u,%u,%u\n",
                    seq,mb,rep,mode,pct,on,quota,attr.accessPolicyWindow.hitRatio,loops,ms,double(bytes)*loops/1.e6/ms,
                    lo,hi,latest,early,completed,double(completed)/(hi-lo),done.sum,ref*loops,errors,done.counts[0],done.counts[1]);
            }
            fflush(f);fflush(g);
        }
        fprintf(stderr,"%d MiB done\n",mb);
    }
    fclose(f);fclose(g);
    RT(cudaCtxResetPersistingL2Cache());RT(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,old));
    fprintf(stderr,"PASS\n");
}
