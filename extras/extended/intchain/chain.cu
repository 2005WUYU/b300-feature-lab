#include "common.cuh"
#include <cmath>
// A is a matrix of signed, packed weights. Each 32-bit word spans consecutive
// K positions, and words with the same K position are contiguous across M.
// B is generated inside the kernel. Its per-column sign pattern is exactly
// representable in all three formats. FP32 output is fully checked on CPU.
constexpr int M=128,N=128;
template<int Bits> __host__ __device__ inline int quant(u32 row,u32 k){
    u32 v=(row+31u)*0x9e3779b1u+(k+123u)*0x119de1f3u;
    v=(v^(v>>16))*0x7feb352du;v^=v>>15;
    int q=int(v&15)-8;
    // S8 lies on the E4M3 lattice so all reference sums remain exact.
    return Bits==4?q:16*q;
}
template<int Bits> __global__ void create(u32 *a,int k){
    const int pos=blockIdx.x*blockDim.x+threadIdx.x, words=k/(32/Bits);
    const int row=(pos/(M*words))*M+pos%M,j=pos/M%words;
    u32 v=0;
    #pragma unroll
    for(int i=0;i<32/Bits;i++){
        v|=(u32(quant<Bits>(row,j*(32/Bits)+i))&((1u<<Bits)-1))<<(i*Bits);
    }
    a[pos]=v;
}
template<int Bits,bool FP8>
DEV void decode(const u32* __restrict__ ptr,u32 *out,float scale){
    constexpr int K=FP8?32:16;
    constexpr int count=K*Bits/32;
    u32 raw[count];
    #pragma unroll
    for(int i=0;i<count;i++)raw[i]=ptr[i*M];
    #pragma unroll
    for(int i=0;i<8;i++){
        float f[4];
        #pragma unroll
        for(int j=0;j<K/8;j++){
            int index=i*(K/8)+j;
            int w;
            asm volatile("bfe.s32 %0,%1,%2,%3;":"=r"(w):"r"(raw[index/(32/Bits)]),"r"((index*Bits)%32),"n"(Bits));
            f[j]=w*scale;
        }
        if constexpr(FP8){
            unsigned short lo,hi;
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;":"=h"(lo):"f"(f[1]),"f"(f[0]));
            asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;":"=h"(hi):"f"(f[3]),"f"(f[2]));
            out[i]=lo|(u32(hi)<<16);
        }else asm volatile("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(out[i]):"f"(f[1]),"f"(f[0]));
    }
}
template<int Bits,bool FP8>
__global__ void prepare(const u32* a,u32 *pre,float scale){
    unsigned t=threadIdx.x;
    constexpr int K=FP8?32:16;
    u32 v[8];decode<Bits,FP8>(a+blockIdx.x*(K*Bits/32)*M+t,v,scale);
    for(int j=0;j<8;j++)pre[(blockIdx.x*8+j)*M+t]=v[j];
}
template<int Bits,bool FP8,bool Online>
__global__ void consume(const u32* __restrict__ a,float *dst,int ntiles,int batch,float scale){
    alignas(1024) __shared__ u32 b[4096];
    alignas(8) __shared__ u64 mbar;
    __shared__ u32 slot;
    const int t=threadIdx.x;
    const unsigned bar=hal::cvta_smem_u32(&mbar);
    for(int i=t;i<4096;i+=128){
        u32 x=FP8?0xb838b838u:0xbf803f80u;
        if((i/32)&1)x^=FP8?0x80808080u:0x80008000u;
        b[i]=x;
    }
    hal::fence_proxy_async_shared();
    if(!t)hal::mbarrier_init(bar,1);
    get_tile<1>(&slot);
    const u32 d=slot,addr=hal::tcgen05_tmem_warp_addr(d,t/32);
    const u64 db=descriptor(b);
    const u32 id=hal::make_tcgen05_instr_desc(1,FP8?0:1,FP8?0:1,M,N);
    constexpr int K=FP8?32:16;
    constexpr int w=Online?K*Bits/32:8;
    const u32* src=a+blockIdx.x*ntiles*w*M+t;
    u32 phase=0;
    #pragma unroll 1
    for(int tile=0;tile<ntiles;tile+=batch){
        hal::tcgen05_fence_after_thread_sync();
        #pragma unroll 1
        for(int j=0;j<batch;j++){
            u32 v[8];
            const u32 *p=src+(tile+j)*w*M;
            if constexpr(Online)decode<Bits,FP8>(p,v,scale);
            else{
                #pragma unroll
                for(int q=0;q<8;q++)v[q]=p[q*M];
            }
            u32 dest=addr+128+j*8;
            hal::tcgen05_st_32x32b_x4(dest,v[0],v[1],v[2],v[3]);
            hal::tcgen05_st_32x32b_x4(dest+4,v[4],v[5],v[6],v[7]);
        }
        hal::tcgen05_wait_st();
        hal::tcgen05_fence_before_thread_sync();__syncthreads();
        if(t<32 && elected()){
            hal::tcgen05_fence_after_thread_sync();
            #pragma unroll 1
            for(int j=0;j<batch;j++){
                u32 src_a=d+128+j*8;
#define ISSUE(KIND) asm volatile("{.reg .pred acc;setp.ne.b32 acc,%4,0;tcgen05.mma.cta_group::1.kind::" KIND " [%0],[%1],%2,%3,acc;}"::"r"(d),"r"(src_a),"l"(db),"r"(id),"r"(tile+j):"memory")
                if constexpr(FP8){ISSUE("f8f6f4");}else{ISSUE("f16");}
#undef ISSUE
            }
            flush_mma<1>(bar,phase);
            hal::tcgen05_fence_before_thread_sync();
        }
        __syncthreads();
    }
    hal::tcgen05_fence_after_thread_sync();
    #pragma unroll 1
    for(int col=0;col<N;col+=4){
        u32 x[4];hal::tcgen05_ld_32x32b_x4(x,addr+col);hal::tcgen05_wait_ld();
        for(int q=0;q<4;q++)dst[(blockIdx.x*N+col+q)*M+t]=__uint_as_float(x[q]);
    }
    hal::tcgen05_fence_before_thread_sync();free_tile<1>(d);
}

template<int Bits>
__global__ void integer(const u32 *a,float* out,int k,float scale){
    const int lane=threadIdx.x%32;
    const int warp=blockIdx.x*8+threadIdx.x/32;
    const int block=warp/128, row=(warp%8)*16+lane/4,col=warp/8%16*8+lane%4*2;
    constexpr int K=Bits==4?64:32;
    const u32 *p=a+block*(k/K)*8*M+row;
    int v[4]={0,0,0,0};
    // B(k,n)=(-1)^(k+n). Lane group index gives the output column of the B fragment.
    u32 b=Bits==4?((lane/4)&1?0x1f1f1f1fu:0xf1f1f1f1u):((lane/4)&1?0x01ff01ffu:0xff01ff01u);
    #pragma unroll 1
    for(int i=0;i<k/K;i++){
        const u32 *s=p+(8*i+lane%4)*M;
        u32 a0=s[0],a1=s[8],a2=s[4*M],a3=s[4*M+8];
#define MMA(FMT) asm volatile("mma.sync.aligned." FMT " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%8},{%0,%1,%2,%3};":"+r"(v[0]),"+r"(v[1]),"+r"(v[2]),"+r"(v[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b))
        if constexpr(Bits==4){MMA("m16n8k64.row.col.s32.s4.s4.s32");}
        else{MMA("m16n8k32.row.col.s32.s8.s8.s32");}
#undef MMA
    }
    for(int j=0;j<4;j++)out[(block*N+col+(j%2))*M+row+(j/2)*8]=float(v[j])*scale;
}
template<int Bits> int run(int k,int blocks,int rounds){
    const int rows=blocks*M, size=rows*N;
    DeviceBuffer<u32> packed(rows*k/(32/Bits)),converted(rows*k/2);
    DeviceBuffer<float> dst(size);
    u32 *a=packed.data(),*p=converted.data();float *d=dst.data();
    float scale=Bits==4?0.125f:0.0078125f;
    create<Bits><<<rows*k/(32/Bits)/256,256>>>(a,k);
    std::vector<float> ref(rows),h(size);
    for(int r=0;r<rows;r++){
        int v=0;
        for(int j=0;j<k;j++)v+=(j%2?-1:1)*quant<Bits>(r,j);
        ref[r]=v*scale;
    }
    Timer timer;
    int failures=0;
    auto test=[&](const char* name,const char* type,int batch,auto f,bool check=true){
        if(check){
            CUDA_CHECK(cudaMemset(d,255,size*4));f();
            CUDA_CHECK(cudaMemcpy(h.data(),d,size*4,cudaMemcpyDeviceToHost));
            int errors=0;
            for(int i=0;i<size;i++){
                float expect=ref[i/(M*N)*M+i%M]*(i/M%2?-1:1);
                if(h[i]!=expect && errors++<2)fprintf(stderr,"%s %s %d idx=%d expected=%g got=%g\n",name,type,Bits,i,expect,h[i]);
            }
            fprintf(stderr,"s%d k=%d %s %s batch=%d errors=%d/%d\n",Bits,k,name,type,batch,errors,size);
            if(errors){failures++;return;}
        }
        for(int i=-4;i<rounds;i++){
            double ms=timer.measure(f);
            if(i>=0)printf("%d,%d,%d,%s,%s,%d,%d,%.7g,%.7g,%.7g\n",blocks,Bits,k,name,type,batch,i,ms*1e3,check?2.*rows*N*k/(ms*1e9):0.,double(rows)*k/(ms*1e9));
        }
    };
    test("imma","s32",0,[&]{integer<Bits><<<blocks*16,256>>>(a,d,k,scale);});
    auto runType=[&](auto flag){
        constexpr bool fp8=decltype(flag)::value;
        const char *fmt=fp8?"e4m3":"bf16";
        int tiles=k/(fp8?32:16);
        auto prep=[&]{prepare<Bits,fp8><<<blocks*tiles,M>>>(a,p,scale);};
        test("prepare",fmt,0,prep,false);
        for(int batch:{1,4,16,32})if(tiles%batch==0){
            auto pre=[&]{consume<Bits,fp8,false><<<blocks,M>>>(p,d,tiles,batch,scale);};
            test("pre",fmt,batch,pre);
            test("online",fmt,batch,[&]{consume<Bits,fp8,true><<<blocks,M>>>(a,d,tiles,batch,scale);});
            test("split",fmt,batch,[&]{prep();pre();});
        }
    };
    runType(std::false_type{});runType(std::true_type{});
    return failures;
}
int main(int argc,char**argv){
    int blocks=device(),reps=argc>1?atoi(argv[1]):21,errors=0;
    puts("blocks,bits,k,path,format,batch,trial,us,tops,tweights_s");
    for(int k:{512,2048,8192})if(argc<3||atoi(argv[2])==k){
        errors+=run<4>(k,blocks,reps);errors+=run<8>(k,blocks,reps);
    }
    return errors?1:0;
}
