// A full random Hamiltonian cycle over every 32-byte sector. Every pointer
// includes an epoch bit and is checked by the reader after every rewrite.
struct Chain {
    unsigned *order,n,head,epoch;
    int sm,writer,nwriters;
};
struct RingLog {u64 cycles,ns;unsigned last,errors,sm;};
__global__ void produce(unsigned*pool,const int*rank,Chain c){
    int k=rank[sid()]-capacity*c.writer;
    if(k<0||k>=c.nwriters)return;
    for(unsigned j=k*blockDim.x+threadIdx.x;j<c.n;j+=blockDim.x*c.nwriters){
        unsigned node=c.order[j],next=c.order[(j+1==c.n)?0:j+1];
        asm volatile("st.global.cg.u32 [%0],%1;"::"l"(pool+node*8),"r"(next|(c.epoch<<31)):"memory");
    }
}
__global__ void chase(unsigned*pool,Chain a,Chain b,RingLog*out,int passes){
    unsigned sm=sid();
    if(threadIdx.x||(sm!=a.sm&&sm!=b.sm))return;
    int index=(sm==a.sm)?0:1;
    Chain c=index?b:a;unsigned node=c.head,bad=0;
    for(int t=0;t<passes;t++){
        u64 t0=ns_now(),begin=tick();
        #pragma unroll 16
        for(unsigned j=0;j<c.n;j++){
            unsigned x=cg(pool+(node&0x7fffffffu)*8);
            bad+=(x>>31)!=c.epoch;
            node=x;
        }
        consume(node);u64 end=tick(),t1=ns_now();
        out[index*passes+t]={end-begin,t1-t0,node,bad,sm};
    }
}
template<bool Store>__global__ void tensor_copy(uint4*pool,const int*ranks,int group,int n,int count,
                                 const int*stripe,unsigned tag,unsigned*check){
    int k=ranks[sid()]-group*capacity;
    if(k<0||k>=n)return;
    unsigned err=0;
    for(int i=k;i<count;i+=n){
        unsigned id=stripe[i]*256+threadIdx.x;
        uint4 u=pattern(id,tag);
        if constexpr(Store)write4(pool+id,u);
        else {
            uint4 v=read4(pool+id);
            err+=((u.x^v.x)|(u.y^v.y)|(u.z^v.z)|(u.w^v.w))!=0;
        }
    }
    if constexpr(!Store)if(err)atomicAdd(check,err);
}
static vector<int> perm;
static vector<int> stripe_list(int size,int home,int offset){
    // home 2 alternates classes within every 2 MiB page.
    vector<int> h;h.reserve(size*256);
    if(home==2){
        for(int j=0;j<size*256;j++)h.push_back(perm[offset+j/512]*512+j%512);
    }else{
        for(int j=0;j<size;j++){
            int p=perm[offset+j];
            for(int q=0;q<256;q++)h.push_back(p*512+2*q+(home^pagerole[p]^flip(2*q)));
        }
    }
    std::set<int> unique(h.begin(),h.end());REQUIRE(unique.size()==size*256);
    return h;
}
void post_bw(){
    allow(tensor_copy<false>,256);allow(tensor_copy<true>,256);
    int*stripes=gpualloc<int>(160*256);
    FILE*f=output("post_bw.csv","rep,MiB,home,writer,reader,phase,ms,GBps,tag,errors");
    unsigned tag=0;
    for(int size:{1,4,8,16,32,48,56,60,64,68,80,96,120,160}){
        for(int home:{0,1,2}){
            auto h=stripe_list(size,home,0);put(stripes,h);
            for(int rep=0;rep<9;rep++)for(int q=0;q<4;q++){
                int writer=(rep+q)&1,reader=((rep+q)/2)&1;
                unsigned epoch=(++tag)*0x46b1a799u;
                RT(cudaMemset(sink,0,sizeof(unsigned)));
                // Full pre-read, producer overwrite, then two identical consumers.
                coop(tensor_copy<true>,256,(uint4*)pool,dev_rank,writer,m,int(h.size()),stripes,~epoch,sink);
                coop(tensor_copy<false>,256,(uint4*)pool,dev_rank,reader,m,int(h.size()),stripes,~epoch,sink);
                coop(tensor_copy<true>,256,(uint4*)pool,dev_rank,writer,m,int(h.size()),stripes,epoch,sink);
                for(int phase=0;phase<2;phase++){
                    RT(cudaEventRecord(t0));
                    coop(tensor_copy<false>,256,(uint4*)pool,dev_rank,reader,m,int(h.size()),stripes,epoch,sink);
                    double ms=elapsed();
                    unsigned errors=get(sink,1)[0];REQUIRE(!errors&&ms>0);
                    fprintf(f,"%d,%d,%d,%d,%d,%d,%.9f,%.6f,%u,%u\n",rep,size,home,writer,reader,phase,
                        ms,size*MiB/(ms*1.e6),epoch,errors);
                }
            }
        }
    }
    fclose(f);RT(cudaFree(stripes));
}
void run_cache(int spacing){
    perm.resize(pages);std::iota(perm.begin(),perm.end(),0);std::shuffle(perm.begin(),perm.end(),rng);
    FILE*p=output("cache_pages.csv","position,page");
    for(int j=0;j<pages;j++)fprintf(p,"%d,%d\n",j,perm[j]);fclose(p);
    if(spacing==32)post_bw();
    allow(produce,256);allow(chase,32);
    FILE*f=output("rings.csv","test,rep,MiB,home,writer,reader,smid,pass,nodes,head,epoch,last,errors,cycles,ns,cycles_per_sector");
    auto out=gpualloc<RingLog>(8);
    auto ord=gpualloc<unsigned>(2*160*MiB/32);
    auto prepare=[&](int size,int home,int reader,int writer,int slot,int rep){
        auto h=stripe_list(size,home,slot*192);
        vector<unsigned> nodes;nodes.reserve(size*MiB/32);
        for(int stripe:h)for(int i=0;i<128;i+=spacing/32)nodes.push_back(stripe*128+i);
        std::shuffle(nodes.begin(),nodes.end(),rng);
        Chain c{ord+slot*160*MiB/32,(unsigned)nodes.size(),nodes[0],0,groups[reader][rep%ng[reader]],writer,ng[writer]};
        put(c.order,nodes);
        coop(produce,256,pool,dev_rank,c);return c;
    };
    auto measure=[&](const char*label,int rep,int size,int home,Chain a,Chain b,int passes){
        coop(chase,32,pool,a,b,out,passes);
        auto h=get(out,passes*(b.n?2:1));
        for(size_t j=0;j<h.size();j++){
            auto v=h[j];Chain c=j<passes?a:b;
            REQUIRE(v.sm==c.sm&&v.last==(c.head|(c.epoch<<31))&&!v.errors&&v.cycles>0&&v.ns>0);
            int hc=home==3?smclass[c.sm]:home;
            fprintf(f,"%s,%d,%d,%d,%d,%d,%d,%d,%u,%u,%u,%u,%u,%llu,%llu,%.6f\n",
                label,rep,size,hc,c.writer,smclass[c.sm],c.sm,int(j)%passes,c.n,c.head,c.epoch,v.last,v.errors,v.cycles,v.ns,double(v.cycles)/c.n);
        }
        fflush(f);
    };
    Chain none{};none.sm=-1;
    for(int size:{1,4,16})for(int rep=0;rep<(spacing==128?5:3);rep++)for(int r:{0,1})for(int h:{0,1})for(int w:{0,1}){
        Chain a=prepare(size,h,r,w,0,rep);
        flush();measure("initial",rep,size,h,a,none,2);
        a.epoch=1;coop(produce,256,pool,dev_rank,a);
        measure("rewrite",rep,size,h,a,none,3);
    }
    fprintf(stderr,"rewrite checks complete\n");
    if(spacing!=32){fclose(f);RT(cudaFree(out));RT(cudaFree(ord));return;}
    for(int size:{56,60,64,72})for(int rep=0;rep<2;rep++){
        Chain a=prepare(size,0,0,0,0,rep),b=prepare(size,1,1,1,1,rep);
        flush();measure("disjoint",rep,size,3,a,b,3);
    }
    fprintf(stderr,"disjoint checks complete\n");
    for(int h:{2,0,1}){
        for(int size:{1,4,16,32,48,56,60,62,64,66,72,80,96,112,120,126,128,132,144,160}){
            if(h<2&&size!=16&&size!=56&&size!=60&&size!=64&&size!=72&&size!=96)continue;
            Chain a=prepare(size,h,0,1,0,0);
            flush();measure("footprint",0,size,h,a,none,3);
            fprintf(stderr,"footprint home %d size %d MiB complete\n",h,size);
        }
    }
    fclose(f);RT(cudaFree(out));RT(cudaFree(ord));
}
