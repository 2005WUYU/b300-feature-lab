#include "common.cuh"
struct Data{u64 a[16],b[16];u32 words[16*128];u32 sm,aux[512];};
template<bool Store,bool Trans,int B,int N>
__global__ void matrix(Data* d,int n,u32 mask){
    alignas(128) __shared__ u32 mem[16*128];
    const int t=threadIdx.x,w=t/32,l=t%32;
    const int regs=Trans&&!Store?N*2:N;
    for(int j=l;j<128;j+=32){
        u32 x=0;
        if constexpr(!Store){
            for(int q=0;q<32;q++){
                const int idx=(j%4)*32+q;
                const int item=((j/4)*17+idx/B+w*5+1)&((1<<B)-1);
                if(idx<B*16)x|=((item>>(idx%B))&1u)<<q;
            }
        }
        mem[w*128+j]=x;
    }
    u32 v[4]={};
    if constexpr(Store){
        for(int j=0;j<N;j++){
            for(int q=0;q<4;q++)v[j]|=((j*67+l*4+q+w*5+1)&255u)<<(8*q);
        }
    }
    const u32 addr=hal::cvta_smem_u32(mem+w*128+l*4);
    u32 next[8];
    for(int k=0;k<8;k++)next[k]=addr^(mask*(k+1));
    __syncthreads();
    u64 start=hal::read_clock64();
    #pragma unroll 1
    for(int step=0;step<n;step++){
        #pragma unroll
        for(int j=0;j<32;j++){
            const u32 p=next[j%8];
#define LD1(OP) asm volatile(OP " {%0}, [%1];":"=r"(v[0]):"r"(p):"memory")
#define LD2(OP) asm volatile(OP " {%0,%1}, [%2];":"=r"(v[0]),"=r"(v[1]):"r"(p):"memory")
#define LD4(OP) asm volatile(OP " {%0,%1,%2,%3}, [%4];":"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(p):"memory")
#define ORDINARY(SUFFIX) do{if constexpr(N==1)LD1("ldmatrix.sync.aligned.m8n16.x1.shared." SUFFIX);if constexpr(N==2)LD2("ldmatrix.sync.aligned.m8n16.x2.shared." SUFFIX);if constexpr(N==4)LD4("ldmatrix.sync.aligned.m8n16.x4.shared." SUFFIX);}while(0)
#define TRANSPOSE(SUFFIX) do{if constexpr(N==1)LD2("ldmatrix.sync.aligned.m16n16.x1.trans.shared." SUFFIX);if constexpr(N==2)LD4("ldmatrix.sync.aligned.m16n16.x2.trans.shared." SUFFIX);}while(0)
            if constexpr(Store){
                if constexpr(N==1)asm volatile("stmatrix.sync.aligned.m16n8.x1.trans.shared.b8 [%0], {%1};"::"r"(p),"r"(v[0]):"memory");
                if constexpr(N==2)asm volatile("stmatrix.sync.aligned.m16n8.x2.trans.shared.b8 [%0], {%1,%2};"::"r"(p),"r"(v[0]),"r"(v[1]):"memory");
                if constexpr(N==4)asm volatile("stmatrix.sync.aligned.m16n8.x4.trans.shared.b8 [%0], {%1,%2,%3,%4};"::"r"(p),"r"(v[0]),"r"(v[1]),"r"(v[2]),"r"(v[3]):"memory");
            }else if constexpr(Trans){
                if constexpr(B==8)TRANSPOSE("b8");
                if constexpr(B==4)TRANSPOSE("b8x16.b4x16_p64");
                if constexpr(B==6)TRANSPOSE("b8x16.b6x16_p32");
            }else{
                if constexpr(B==4)ORDINARY("b8x16.b4x16_p64");
                if constexpr(B==6)ORDINARY("b8x16.b6x16_p32");
            }
            if constexpr(!Store)next[j%8]=addr^(v[0]&mask);
        }
    }
    u64 end=hal::read_clock64();
    if constexpr(!Store){u32 a=0;for(int j=0;j<8;j++)a^=next[j];d->aux[t]=a;}
    if(!l){d->a[w]=start;d->b[w]=end;}
    if(!t)d->sm=hal::read_smid();
    __syncthreads();
    for(int j=0;j<regs;j++)d->words[128*w+j*32+l]=Store?mem[w*128+j*32+l]:v[j];
}
template<int S,int X,int B,int N>
void run(int reps,Data* d,FILE* f){
    Data h{};
    constexpr int regs=X&&!S?2*N:N;
    for(int w:{1,4,8,16}){
        auto measured=[&](int k){
            matrix<S,X,B,N><<<1,32*w>>>(d,k,0u);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(&h,d,sizeof(h),cudaMemcpyDeviceToHost));
            return *std::max_element(h.b,h.b+w)-*std::min_element(h.a,h.a+w);
        };
        for(int i=-2;i<reps;i++){
            constexpr int lo=32,hi=256;
            u64 x,y;if(i%2){x=measured(lo);y=measured(hi);}else{y=measured(hi);x=measured(lo);}
            if(i<0)continue;
            if(y<=x)exit(3);
            printf("%d,%d,%d,%d,%d,%d,%d,%lu,%lu,%g,%g\n",S,X,B,N,w,i,h.sm,x,y,32.*w*regs*128*(hi-lo)/(y-x),32.*w*regs*128*(hi-lo)/(y-x)*B/8);
        }
        for(int rank=0;rank<w;rank++){
            fprintf(f,"%d,%d,%d,%d,%d,%d",S,X,B,N,w,rank);
            for(int j=0;j<32*regs;j++)fprintf(f,",%08x",h.words[rank*128+j]);
            fprintf(f,"\n");
        }
    }
}
int main(int argc,char**argv){
    if(argc!=3)return 2;
    device();
    auto f=fopen(argv[2],"w");if(!f)return 2;
    DeviceBuffer<Data> d(1);
    puts("store,trans,bits,repeats,warps,trial,smid,lo_cycles,hi_cycles,register_B_per_cycle_sm,logical_B_per_cycle_sm");
    fprintf(f,"store,trans,bits,repeats,warps,warp_id,words...\n");
#define M(S,X,B,N) run<S,X,B,N>(atoi(argv[1]),d.data(),f);
    M(0,1,8,1) M(0,1,8,2) M(0,1,4,1) M(0,1,4,2) M(0,1,6,1) M(0,1,6,2)
    M(0,0,4,1) M(0,0,4,2) M(0,0,4,4) M(0,0,6,1) M(0,0,6,2) M(0,0,6,4)
    M(1,1,8,1) M(1,1,8,2) M(1,1,8,4)
    fclose(f);
}
