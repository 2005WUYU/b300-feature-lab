// Trial-independent mapping from individual CAS probes. No page rule in data path.
#include "common.cuh"
constexpr int pairs=64,tiles=4096,N=pairs*2*tiles,threads=1024;
constexpr size_t bytes=size_t(N)*4096;
__device__ uint4 read16(const uint4*p){
    uint4 v;asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
    return v;
}
__device__ void write16(uint4*p,uint4 v){
    asm volatile("st.global.cg.v4.u32 [%0],{%1,%2,%3,%4};"::"l"(p),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
}
__host__ __device__ uint4 datum(unsigned i,unsigned seed){
    unsigned v=i*0x9e3779b9u+seed;
    return make_uint4(v,(i^seed),v^0x7abcd123u,(i+seed)*123456789u);
}
__device__ unsigned digest(uint4 x){return (x.x+x.z)^(x.y+x.w);}
__device__ unsigned reduce(unsigned x){for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);return x;}
__global__ void seed_kernel(uint4*p,unsigned seed,unsigned*sums,bool initialize){
    unsigned j=blockIdx.x*256+threadIdx.x;uint4 x=datum(j,seed);
    if(initialize)p[j]=x;
    unsigned s=reduce(digest(x));if(!(threadIdx.x&31))atomicAdd(sums+blockIdx.x,s);
}
__global__ void verify_words(const uint4*p,unsigned seed,unsigned*bad){
    unsigned count=0;
    for(unsigned i=blockIdx.x*256+threadIdx.x;i<N*256;i+=gridDim.x*256){
        auto x=read16(p+i),y=datum(i,seed);
        count+=((x.x^y.x)|(x.y^y.y)|(x.z^y.z)|(x.w^y.w))!=0;
    }
    count=reduce(count);if(!(threadIdx.x&31)&&count)atomicAdd(bad,count);
}
struct Out{unsigned smid,group,pair,checksum,tiles;ull start,finish;};
struct Args{uint4*data;int*rank;int*list;Out*out;unsigned*sum;};
template<int Mode>__global__ void transfer(Args a,int loops,unsigned tag,ull period,int intervals){
    unsigned id=sm(),r=a.rank[id],k=r%256,g=r/256;
    if(k>=pairs)return;
    unsigned pos=g*pairs+k,t=threadIdx.x,lane=t&255,quarter=t>>8;
    const int*map=a.list+pos*tiles;
    unsigned s0=0,s1=0,s2=0,s3=0,seen=0;
    int step=tiles/intervals;
    __syncthreads();ull start=stamp();
    for(int loop=0;loop<loops;loop++)for(int part=0;part<intervals;part++){
        #pragma unroll 1
        for(int i=part*step;i<(part+1)*step;i+=16){
            uint4 data[4];
            #pragma unroll
            for(int j=0;j<4;j++){
                unsigned stripe=map[i+4*j+quarter];
                unsigned idx=stripe*256+lane;
                if constexpr(Mode==1)write16(a.data+idx,datum(idx,tag+loop));
                else data[j]=read16(a.data+idx);
            }
            if constexpr(Mode==0){
                s0+=digest(data[0]);s1+=digest(data[1]);s2+=digest(data[2]);s3+=digest(data[3]);
            }
            seen+=16;
        }
        if(period){
            __syncthreads();
            ull target=start+period*(loop*intervals+part+1);
            while(stamp()<target)__nanosleep(64);
            __syncthreads();
        }
    }
    unsigned hash=reduce(s0+s1+s2+s3);
    if(!(t&31))atomicAdd(a.sum+pos,hash);
    __syncthreads();
    ull end=stamp();
    if(!t)a.out[pos]={id,g,k,a.sum[pos],seen,start,end};
}
__global__ void cool(uint4*p,unsigned*sink){
    unsigned j=blockIdx.x*256+threadIdx.x;
    unsigned s=0;
    for(int i=j;i<1024*M/16;i+=gridDim.x*256)s+=digest(read16(p+i));
    sink[j]=s;
}
ull now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();}
static nvmlDevice_t meter;
ull energy(){ull v;NEED(nvmlDeviceGetTotalEnergyConsumption(meter,&v)==NVML_SUCCESS);return v;}
int main(int argc,char**argv){
    NEED(argc==3);device(atoi(argv[1]));NEED(gpu==2||gpu==3);
    int experiment=atoi(argv[2]);
    NEED(nvmlInit_v2()==NVML_SUCCESS);NEED(nvmlDeviceGetHandleByPciBusId_v2(pci,&meter)==NVML_SUCCESS);
    auto data=alloc<uint4>(bytes/16);
    auto temp=alloc<uint4>(1024*M/16);auto scratch=alloc<unsigned>(2048*256);
    CU(cudaMemset(temp,0x5a,1024*M));
    auto sample=alloc<Sample>(N);
    auto reports=alloc<Out>(2*pairs);auto sums=alloc<unsigned>(2*pairs);auto table=alloc<int>(N);
    auto gold=alloc<unsigned>(N);auto bad=alloc<unsigned>(1);
    Schedule conf;
    FILE*train=csv("train.csv","stage,smid,group,correlation,stripe,cycles32,last");
    conf.train((unsigned*)data,N,24,train);fclose(train);NEED(conf.minimum>=pairs);
    vector<int> votes(N),role(N);FILE*fc=csv("stripe.csv","trial,stripe,sm0,sm1,t0,t1");
    int trial=0;
    for(int off:{113,634,1018}){
        vector<Sample> r[2];for(int a=0;a<2;a++){
            int g=a^(trial&1);r[g]=conf.probe((unsigned*)data,N,off,g,trial*21,sample);
        }
        for(int i=0;i<N;i++){
            votes[i]+=r[1][i].t<r[0][i].t;
            fprintf(fc,"%d,%d,%u,%u,%u,%u\n",trial,i,r[0][i].smid,r[1][i].smid,r[0][i].t,r[1][i].t);
        }
        trial++;
    }
    fclose(fc);
    vector<int> home[2];int unstable=0;
    for(int i=0;i<N;i++){role[i]=votes[i]>=2;unstable+=votes[i]==1||votes[i]==2;home[role[i]].push_back(i);}
    fprintf(stderr,"near classes %zu %zu unstable %d\n",home[0].size(),home[1].size(),unstable);
    NEED(home[0].size()==N/2);
    Args arg{data,conf.dev,table,reports,sums};
    vector<unsigned> hostgold;
    auto reset=[&](unsigned tag){
        CU(cudaMemset(gold,0,N*4));seed_kernel<<<N,256>>>(data,tag,gold,true);
        hostgold=get(gold,N);
    };
    reset(13417);
    allow(transfer<0>,threads);allow(transfer<1>,threads);
    cudaEvent_t e0,e1;CU(cudaEventCreate(&e0));CU(cudaEventCreate(&e1));
    std::mt19937 rng(38881+gpu);
    FILE*stats=csv("samples.csv","id,rep,op,routing,requested_pct,remote_stripes,steps,period_ns,intervals,t_start,t_end,mJ_begin,mJ_end,event_ms,globaltimer_ns,GBps,watts,err,hash");
    FILE*fcta=csv("ctas.csv","id,group,pair,smid,seen,hash,expected,start,end");
    FILE*owners=csv("addresses.csv","routing,serial,a,b");
    int serial=0;
    auto address=home[0];auto address2=home[1];
    auto map_record=[&](int which){
        for(int i=0;i<N/2;i++)fprintf(owners,"%d,%d,%d,%d\n",which,i,address[i],address2[i]);fflush(owners);
    };
    auto measure=[&](int rep,int op,int layout,int pct,int target,int intervals){
        int wanted=std::lround((pct/100.)*tiles);
        vector<int> v(N);vector<unsigned> expected(2*pairs,0);int other=0;
        for(int j=0;j<N/2;j++){
            int k=j/tiles,t=j%tiles;
            bool swap=((t*211+k*753)&(tiles-1))<wanted;
            int x=address[j],y=address2[j];if(swap)std::swap(x,y);
            v[j]=x;v[j+N/2]=y;other+=role[x]+1-role[y];
            expected[k]+=hostgold[x];expected[k+pairs]+=hostgold[y];
        }
        NEED(other==wanted*2*pairs);put(table,v);
        ull period=target?llround(double(bytes)/target/intervals):0;
        int loops=period?std::lround(1.55e9/(period*intervals)):1;
        unsigned tag=uint32_t(++serial)*0x93af8191u;
        auto kernel=[&](int count){
            if(op==0)run(transfer<0>,threads,arg,count,tag,period,intervals);
            else run(transfer<1>,threads,arg,count,tag,period,intervals);
        };
        if(target)kernel(std::lround(.65e9/(period*intervals)));
        else cool<<<2048,256>>>(temp,scratch);
        CU(cudaMemset(sums,0,2*pairs*4));CU(cudaDeviceSynchronize());
        ull a=target?energy():0,start=now();
        CU(cudaEventRecord(e0));kernel(loops);CU(cudaEventRecord(e1));CU(cudaEventSynchronize(e1));
        ull end=now(),b=target?energy():0;
        float ms;CU(cudaEventElapsedTime(&ms,e0,e1));
        auto repdata=get(reports,2*pairs);
        ull lo=~0ull,hi=0,hash=0,err=0;
        std::set<int> used;
        for(int j=0;j<2*pairs;j++){
            auto c=repdata[j];
            NEED(c.pair==j%pairs&&c.group==j/pairs&&c.tiles==tiles*loops&&c.finish>c.start);
            NEED(used.insert(c.smid).second&&conf.rank[c.smid]==256*c.group+c.pair);
            unsigned exp=op?0u:expected[j]*loops;
            err+=exp!=c.checksum;hash+=c.checksum;lo=std::min(lo,c.start);hi=std::max(hi,c.finish);
            fprintf(fcta,"%d,%u,%u,%u,%u,%u,%u,%llu,%llu\n",serial,c.group,c.pair,c.smid,c.tiles,c.checksum,exp,c.start,c.finish);
        }
        if(op==1){
            CU(cudaMemset(bad,0,4));verify_words<<<2048,256>>>(data,tag+loops-1,bad);
            err+=get(bad,1)[0];
        }
        fprintf(stats,"%d,%d,%d,%d,%d,%d,%d,%llu,%d,%llu,%llu,%llu,%llu,%.8f,%llu,%.6f,%.6f,%llu,%llu\n",
            serial,rep,op,layout,pct,other,loops,period,intervals,start,end,a,b,ms,hi-lo,double(bytes)*loops/1.e6/ms,
            (b-a)*1.e6/(end-start),err,hash);
        fflush(stats);fflush(fcta);NEED(err==0&&ms>0);
    };
    if(experiment==1){
        map_record(0);
        for(int op:{0,1})for(int round=0;round<4;round++){
            int intervals=round==0||round==3?1:8;
            for(int z=0;z<3;z++){
                int pct=((round+gpu)%2==0?z:2-z)*50;
                measure(round,op,0,pct,3500,intervals);
                fprintf(stderr,"energy op %d rep %d p %d intervals %d\n",op,round,pct,intervals);
            }
        }
    }else if(experiment==2){
        map_record(0);for(int p:{0,50,100})measure(0,0,0,p,0,1);for(int p:{0,50,100})measure(0,1,0,p,0,1);
    }else{
        vector<int> pcts={0,10,20,30,40,50,55,60,62,64,66,68,70,72,75,80,90,100};
        for(int layout=0;layout<2;layout++){
            if(layout){std::shuffle(address.begin(),address.end(),rng);std::shuffle(address2.begin(),address2.end(),rng);}
            map_record(layout);reset(13417);
            for(int op:{0,1})for(int rep=0;rep<9;rep++){
                std::shuffle(pcts.begin(),pcts.end(),rng);
                for(int pct:pcts)measure(rep,op,layout,pct,0,1);
            }
        }
    }
    fclose(stats);fclose(fcta);fclose(owners);fprintf(stderr,"PASS\n");nvmlShutdown();
}
