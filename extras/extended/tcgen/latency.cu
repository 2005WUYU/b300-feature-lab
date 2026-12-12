#include "common.cuh"
struct Data{u32 a,b,c,d,result,sm;};

template<int G> __global__ void allocation(u32 cols,Data* out,int n){
    __shared__ u32 slot;
    volatile u32 *v=&slot;
    for(int i=0;i<n;i++){
        sync_teams<G>();
        u64 a=hal::read_clock64();
        get_tile<G>(&slot,cols,false);
        u32 base=*v;
        u64 b=hal::read_clock64();
        if constexpr(G==1)hal::tcgen05_dealloc_1sm(base,cols);
        else hal::tcgen05_dealloc_2sm(base,cols);
        __syncwarp();
        u64 c=hal::read_clock64();
        if(!threadIdx.x)out[blockIdx.x*n+i]={u32(b-a),u32(c-b),u32(c-a),0,base,hal::read_smid()};
    }
    if constexpr(G==1)hal::tcgen05_relinquish_alloc_permit_1sm();
    else hal::tcgen05_relinquish_alloc_permit_2sm();
}

template<int Test> __global__ void roundtrip(int n,Data* out){
    __shared__ u32 base; __shared__ volatile u32 dep[32];
    const u32 t=threadIdx.x;
    get_tile<1>(&base);
    const u32 addr=base;
    hal::tcgen05_fence_after_thread_sync();
    hal::tcgen05_st_32x32b_x1(addr,Test==0?1:t);
    hal::tcgen05_st_32x32b_x1(addr+1,0);
    hal::tcgen05_wait_st();
    u32 x=0;
    u64 a=hal::read_clock64();
    #pragma unroll 1
    for(int r=0;r<n;r++){
        #pragma unroll
        for(int j=0;j<16;j++){
            if constexpr(Test==0){
                x=hal::tcgen05_ld_32x32b_x1(addr+x);hal::tcgen05_wait_ld();
            }else{
                x=hal::tcgen05_ld_32x32b_x1(addr);hal::tcgen05_wait_ld();
                x++;
                hal::tcgen05_st_32x32b_x1(addr,x);hal::tcgen05_wait_st();
            }
        }
    }
    dep[t]=x;
    u64 b=hal::read_clock64();
    u32 val=hal::tcgen05_ld_32x32b_x1(addr);hal::tcgen05_wait_ld();
    if(Test==0 ? x!=0||val!=1 : x!=t+16*n||val!=x)atomicAdd(&out->d,1u);
    if(!t){out->a=b-a;out->result=val;out->sm=hal::read_smid();}
    free_tile<1>(addr);
}

template<int G,bool Read> __global__ void handoff(Data *out,int n){
    alignas(1024) __shared__ u32 tile[4096];
    alignas(8) __shared__ u64 mbar;
    __shared__ volatile u32 dep[32];
    __shared__ u32 base;
    const u32 t=threadIdx.x;
    const u32 bar=hal::cvta_smem_u32(&mbar);
    for(int j=t;j<4096;j+=32)tile[j]=0x3f803f80;
    hal::fence_proxy_async_shared();
    if(!t)hal::mbarrier_init(bar,1);
    get_tile<G>(&base);
    const auto desc=descriptor(tile);
    const u32 id=hal::make_tcgen05_instr_desc(1,1,1,128*G,128);
    const auto ptr=base;
    u32 phase=0;
    for(int i=0;i<n;i++){
        sync_teams<G>();
        hal::tcgen05_fence_after_thread_sync();
        u64 start=hal::read_clock64();
        if(primary<G>()&&elected()){
            if constexpr(G==1)hal::tcgen05_mma_f16_1sm(ptr,desc,desc,id,i!=0);
            else hal::tcgen05_mma_f16_2sm(ptr,desc,desc,id,i!=0);
            notify_group<G>(bar);
        }
        __syncwarp();
        hal::mbarrier_wait_parity(bar,phase);phase^=1;
        u64 mid=hal::read_clock64();
        hal::tcgen05_fence_after_thread_sync();
        u32 v=i;
        if constexpr(Read){v=hal::tcgen05_ld_32x32b_x1(ptr);hal::tcgen05_wait_ld();}
        dep[t]=v;
        u64 end=hal::read_clock64();
        auto bad=__ballot_sync(0xffffffff,Read&&__uint_as_float(v)!=16.f*(i+1));
        if(!t)out[blockIdx.x*n+i]={u32(mid-start),u32(end-mid),u32(end-start),bad,v,hal::read_smid()};
        hal::tcgen05_fence_before_thread_sync();
    }
    free_tile<G>(ptr);
}
template<int G> void do_tests(Data* d,int n){
    std::vector<Data> h(n*G);
    auto fetch=[&](){CUDA_CHECK(cudaMemcpy(h.data(),d,h.size()*sizeof(Data),cudaMemcpyDeviceToHost));};
    for(u32 cols:{32,64,128,256,512}){
        launch<G>(allocation<G>,G,32,cols,d,n);fetch();
        for(int rank=0;rank<G;rank++)for(int i=0;i<n;i++){
            auto t=h[rank*n+i];
            if(t.result+cols>512||t.result%32)exit(4);
            printf("alloc,%d,%d,%d,%d,%d,%u,%u,%u,%u,%u\n",G,rank,cols,i,t.sm,t.a,t.b,t.c,t.result,t.d);
        }
    }
    for(int read=0;read<2;read++){
        if(read)launch<G>(handoff<G,true>,G,32,d,n);
        else launch<G>(handoff<G,false>,G,32,d,n);
        fetch();
        for(int rank=0;rank<G;rank++)for(int i=0;i<n;i++){
            auto t=h[rank*n+i];
            printf("%s,%d,%d,512,%d,%d,%u,%u,%u,%u,%u\n",read?"handoff":"control",G,rank,i,t.sm,t.a,t.b,t.c,t.result,t.d);
            if(t.d)exit(5);
        }
    }
}
int main(int argc,char**argv){
    device();
    int n=argc>1?atoi(argv[1]):101;
    int choice=argc>2?atoi(argv[2]):0;
    DeviceBuffer<Data> buf(2*n);
    puts("test,ctas,rank,cols,trial,smid,cycles_a,cycles_b,cycles_total,result,error_mask");
    if(choice==0||choice==1)for(int mode:{0,1}){
        auto run=[&](int k){
            buf.zero();
            if(mode)roundtrip<1><<<1,32>>>(k,buf.data());else roundtrip<0><<<1,32>>>(k,buf.data());
            Data t{};CUDA_CHECK(cudaMemcpy(&t,buf.data(),sizeof(t),cudaMemcpyDeviceToHost));
            if(t.d)exit(3);return t;
        };
        for(int i=0;i<n;i++){
            Data lo,hi;
            if(i%2){lo=run(32);hi=run(256);}else{hi=run(256);lo=run(32);}
            if(hi.a<=lo.a)exit(4);
            printf("%s,1,0,512,%d,%d,%u,%u,%u,%u,0\n",mode?"read_add_write":"read_address_chain",i,hi.sm,lo.a,hi.a,hi.a-lo.a,hi.result);
        }
    }
    fflush(stdout);
    if(choice==0||choice==2)do_tests<1>(buf.data(),n);
    fflush(stdout);
    if(choice==0||choice==3)do_tests<2>(buf.data(),n);
}
