#include "common.cuh"
struct Pair{u32 issue,done,sm;};
enum Format{SHIFT,FULL,HALF,REPEAT,HALF02,HALF01,FOUR};
template<int G,int F,int B>
DEV void transfer(u32 base,u64 desc){
    if constexpr(F==SHIFT){
        if constexpr(G==1)asm volatile("tcgen05.shift.cta_group::1.down [%0];"::"r"(base):"memory");
        else asm volatile("tcgen05.shift.cta_group::2.down [%0];"::"r"(base):"memory");
    }
#define CP(GROUP,SHAPE,BITS) asm volatile("tcgen05.cp.cta_group::" GROUP "." SHAPE BITS " [%0], %1;"::"r"(base),"l"(desc):"memory")
#define BOTH(SHAPE,BITS) do{if constexpr(G==1){CP("1",SHAPE,BITS);}else{CP("2",SHAPE,BITS);}}while(0)
#define MOVE(SHAPE) do{ if constexpr(B==8) BOTH(SHAPE,"");if constexpr(B==4)BOTH(SHAPE,".b8x16.b4x16_p64");if constexpr(B==6)BOTH(SHAPE,".b8x16.b6x16_p32");}while(0)
    if constexpr(F==FULL)MOVE("128x256b");
    if constexpr(F==HALF)MOVE("128x128b");
    if constexpr(F==REPEAT)MOVE("32x128b.warpx4");
    if constexpr(F==HALF02)MOVE("64x128b.warpx2::02_13");
    if constexpr(F==HALF01)MOVE("64x128b.warpx2::01_23");
    if constexpr(F==FOUR)MOVE("4x256b");
#undef MOVE
#undef BOTH
#undef CP
}
constexpr int R=8;
template<int G,int F,int B>
__global__ void motion(u32 *snapshot,Pair *times,int reps,int scenario){
    alignas(1024) __shared__ u32 data[4096],mma[4096];
    alignas(8) __shared__ u64 mbar;
    __shared__ u32 slot;
    int t=threadIdx.x,block=blockIdx.x;
    const u32 bar=hal::cvta_smem_u32(&mbar);
    for(int j=t;j<4096;j+=128){
        u32 word=0;
        for(int bit=0;bit<32;bit++){
            const int pos=32*(j%4)+bit;
            int v=(pos/B+block*5+1)&((1<<B)-1);
            if(pos<16*B)word|=((v>>(pos%B))&1u)<<bit;
        }
        data[j]=word;mma[j]=0x3f803f80;
    }
    hal::fence_proxy_async_shared();
    if(!t)hal::mbarrier_init(bar,1);
    get_tile<G>(&slot);
    const u32 base=slot,lane=hal::tcgen05_tmem_warp_addr(base,t/32);
    hal::tcgen05_fence_after_thread_sync();
    for(int j=0;j<R;j++)hal::tcgen05_st_32x32b_x1(lane+j,1+(block*128+t)*R+j);
    hal::tcgen05_wait_st();hal::tcgen05_fence_before_thread_sync();
    sync_teams<G>();
    if(t<32 && primary<G>() && elected()){
        auto smem=descriptor(data),dm=descriptor(mma);
        const u32 id=hal::make_tcgen05_instr_desc(1,1,1,128*G,128);
        u32 phase=0;
        hal::tcgen05_fence_after_thread_sync();
        auto tensor=[&](int acc){
            if constexpr(G==1)hal::tcgen05_mma_f16_1sm(base+128,dm,dm,id,acc);
            else hal::tcgen05_mma_f16_2sm(base+128,dm,dm,id,acc);
        };
        if(scenario>0){
            tensor(0);flush_mma<G>(bar,phase);
        }
        if(scenario<0){
            transfer<G,F,B>(base,smem);flush_mma<G>(bar,phase);
        }else{
            auto test=[&](auto count,auto scene,int idx){
                constexpr int K=decltype(count)::value;
                #pragma unroll 1
                for(int s=-3;s<reps;s++){
                    const u64 a=hal::read_clock64();
                    #pragma unroll
                    for(int k=0;k<K;k++){
                        if constexpr(F==SHIFT){
                            if constexpr(decltype(scene)::value!=1)transfer<G,F,B>(base,smem);
                            if constexpr(decltype(scene)::value!=0)tensor(1);
                        }else transfer<G,F,B>(base,smem);
                    }
                    const u64 b=hal::read_clock64();
                    flush_mma<G>(bar,phase);
                    const u64 c=hal::read_clock64();
                    if(s>=0)times[idx*reps+s]={u32(b-a),u32(c-a),hal::read_smid()};
                }
            };
            auto profile=[&](auto scene) {
                test(std::integral_constant<int,0>{},scene,0);
                test(std::integral_constant<int,1>{},scene,1);
                test(std::integral_constant<int,16>{},scene,2);
                test(std::integral_constant<int,64>{},scene,3);
            };
            if constexpr(F==SHIFT){
                if(scenario==1)profile(std::integral_constant<int,1>{});
                else if(scenario==2)profile(std::integral_constant<int,2>{});
                else profile(std::integral_constant<int,0>{});
            }else profile(std::integral_constant<int,0>{});
        }
        hal::tcgen05_fence_before_thread_sync();
    }
    sync_teams<G>();
    if(scenario<0 || scenario>0){
        hal::tcgen05_fence_after_thread_sync();
        for(int j=0;j<R;j++){
            auto w=hal::tcgen05_ld_32x32b_x1(lane+(scenario>0?128:0)+j);hal::tcgen05_wait_ld();
            snapshot[(block*128+t)*R+j]=w;
        }
        hal::tcgen05_fence_before_thread_sync();
    }
    free_tile<G>(base);
}
template<int G,int F,int B>
void run(int r,u32* snapshot,Pair* d,FILE *file){
    std::vector<u32> v(128*G*R);
    auto fetch=[&](){CUDA_CHECK(cudaMemcpy(v.data(),snapshot,v.size()*sizeof(u32),cudaMemcpyDeviceToHost));};
    launch<G>(motion<G,F,B>,G,128,snapshot,d,r,-1);
    fetch();
    for(int i=0;i<G*128;i++){
        fprintf(file,"%d,%d,%d,%d,%d",G,F,B,i/128,i%128);
        for(int j=0;j<R;j++)fprintf(file,",%08x",v[i*R+j]);
        fprintf(file,"\n");
    }
    fflush(file);
    std::vector<Pair> h(4*r);
    for(int scenario=0;scenario<=(F==SHIFT?2:0);scenario++){
        launch<G>(motion<G,F,B>,G,128,snapshot,d,r,scenario);
        CUDA_CHECK(cudaMemcpy(h.data(),d,h.size()*sizeof(Pair),cudaMemcpyDeviceToHost));
        if(scenario>0){
            fetch();
            float want=16.f*(1+81*(r+3));u32 golden;std::memcpy(&golden,&want,4);
            int errors=0;for(auto x:v)errors+=x!=golden;
            fprintf(stderr,"group=%d scenario=%d expected_mma=%g errors=%d/%zu\n",G,scenario,want,errors,v.size());
            if(errors)exit(3);
        }
        int j=0;
        for(int k:{0,1,16,64})for(int s=0;s<r;s++){
            auto x=h[j++];
            printf("%d,%d,%d,%d,%d,%d,%u,%u,%u\n",G,F,B,scenario,k,s,x.sm,x.issue,x.done);
        }
    }
    fprintf(stderr,"group=%d shape=%d bits=%d done\n",G,F,B);
}
template<int G> void sweep(int reps,u32* s,Pair* d,FILE *f){
    run<G,SHIFT,8>(reps,s,d,f);
#define DO(X) run<G,X,8>(reps,s,d,f);run<G,X,4>(reps,s,d,f);run<G,X,6>(reps,s,d,f);
    DO(FULL) DO(HALF) DO(REPEAT) DO(HALF02) DO(HALF01) DO(FOUR)
}
int main(int argc,char**argv){
    if(argc!=3)return 2;
    device();
    int reps=atoi(argv[1]);
    auto f=fopen(argv[2],"w");if(!f)return 1;
    fprintf(f,"group,shape,bits,rank,row,w0,w1,w2,w3,w4,w5,w6,w7\n");
    DeviceBuffer<u32> s(256*R);
    DeviceBuffer<Pair> d(reps*4);
    puts("group,shape,bits,scenario,k_count,sample,smid,issue_cycles,complete_cycles");
    sweep<1>(reps,s.data(),d.data(),f);sweep<2>(reps,s.data(),d.data(),f);
    fclose(f);
}
