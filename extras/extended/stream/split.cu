// Controlled comparison of streaming FP4 K=384 split vs 768 and 256.
// K lanes use the same deterministic values in all layouts. Tail halves A/B
// are interleaved, with the high XOR bit pre-permuted for 64B TMA swizzling.
#define PIPELINE_LIBRARY
#include "pipeline.cu"
constexpr int Total=49152; // common K, per CTA. 148 * 128 * 49152 input bytes.
__host__ __device__ inline unsigned scalar(int b,int row,int side,int k32){
    unsigned seed=(b*29u+row*7u+side*33u+k32*11u)&255;
    return 1+(((seed*0xb5297a4du)>>(side?19:23))&1);
}
template<int K>
__global__ void pack(unsigned *p,int limit,int blocks){
    for(int idx=blockIdx.x*blockDim.x+threadIdx.x;idx<limit;idx+=blockDim.x*gridDim.x){
        unsigned off=idx*4u;
        int tile=off/(128*K),b=tile%blocks;
        // 128-byte row slabs of A, B in order. The last slab of the K384
        // layout contains 64 bytes each of A and B for the same logical row.
        int sub=(off%(128*K))/(128*128),row=off/128%128,j=off%128/16;
        int side=sub%2,k32=sub/2*8+j;
        if(K==384&&sub==2){
            side=(j/4)^((row/4)&1);
            k32=8+j%4;
        }
        p[idx]=encoded(true,scalar(b,row,side,(tile/blocks)*(K/32)+k32));
    }
}
template<int G>
__global__ void expected(float *out,int total){
    int b=blockIdx.x/128,row=blockIdx.x%128,col=threadIdx.x;
    unsigned sum=0;
    for(int j=0;j<total/32;j++)sum+=scalar(b,row,0,j)*scalar(b/G*G+col/128,col%128,1,j);
    out[(b*128*G+col)*128+row]=sum*32;
}
template<int K,int G,bool MX>
__global__ void stream(const __grid_constant__ CUtensorMap wide,const __grid_constant__ CUtensorMap narrow,
                       float *out,int depth,int count){
    extern __shared__ __align__(1024) char buf[];
    constexpr int P=128*K;
    __shared__ Sync bar;
    unsigned t=threadIdx.x,sm=hal::cvta_smem_u32(buf),f=hal::cvta_smem_u32(bar.full),e=hal::cvta_smem_u32(bar.empty);
    if(t==0){
        for(int i=0;i<depth;i++){hal::mbarrier_init(f+8*i);hal::mbarrier_init(e+8*i);}
        asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
    }
    if(t<32){
        if constexpr(G==2){
            hal::tcgen05_alloc_2sm(hal::cvta_smem_u32(&bar.base),512);
            hal::tcgen05_relinquish_alloc_permit_2sm();
        }else{
            hal::tcgen05_alloc_1sm(hal::cvta_smem_u32(&bar.base),512);
            hal::tcgen05_relinquish_alloc_permit_1sm();
        }
    }
    join_ctas<G>();
    unsigned base=bar.base,lane=hal::tcgen05_tmem_warp_addr(base,t/32);
    hal::tcgen05_fence_after_thread_sync();
    constexpr unsigned one=MX?0x7f7f7f7fu:0x38383838u;
    for(int j=0;j<16;j+=4){
        hal::tcgen05_st_32x32b_x4(lane+256+j,one,one,one,one);
        hal::tcgen05_st_32x32b_x4(lane+320+j,one,one,one,one);
    }
    hal::tcgen05_wait_st();
    hal::tcgen05_fence_before_thread_sync();
    hal::fence_proxy_async_shared();
    join_ctas<G>();
    bool leader=G==1||hal::cluster_ctaid_x()==0;
    if(t==32){
        int s=0,ph=0;
        #pragma unroll 1
        for(int i=0;i<count;i++){
            if(i>=depth)hal::mbarrier_wait_parity(e+8*s,ph^1);
            unsigned barp=f+8*s,dst=sm+P*s;
            if(leader)hal::mbarrier_arrive_expect_tx(barp,P*G);
            int row=(i*gridDim.x+blockIdx.x)*(K);
            #pragma unroll
            for(int k=0;k<K/128;k++){
                if constexpr(K==384){
                    if(k==2)load2d<G>(&narrow,dst+k*16384,barp,2*(row+k*128));
                    else load2d<G>(&wide,dst+k*16384,barp,row+k*128);
                }else load2d<G>(&wide,dst+k*16384,barp,row+k*128);
            }
            if(++s==depth){s=0;ph^=1;}
        }
    }else if(t==0&&leader){
        hal::tcgen05_fence_after_thread_sync();
        unsigned id=hal::make_tcgen05_mx_instr_desc(1,1,128*G,128*G,MX?1:0)|(K==256?0u:1u<<31);
        int s=0,ph=0;
        #pragma unroll 1
        for(int i=0;i<count;i++){
            hal::mbarrier_wait_parity(f+8*s,ph);
            char *p=buf+P*s;
            constexpr int step=K==256?32:48;
            #pragma unroll
            for(int j=0;j<K/2;j+=step){
                constexpr auto sw=hal::Tcgen05SmemSwizzle::k128B;
                const int a_cur=(j/128)*32768+j%128;
                const int b_cur=a_cur+(K==384&&j>=128?64:16384);
                const int a_next=((j/128+1)%(K==768?3:2))*32768;
                const int b_next=a_next+(K==384?64:16384);
                uint64_t a=hal::make_tcgen05_smem_desc(p+a_cur,K==256?16:hal::cvta_smem_u32(p+a_next),1024,sw);
                uint64_t b=hal::make_tcgen05_smem_desc(p+b_cur,K==256?16:hal::cvta_smem_u32(p+b_next),1024,sw);
                if constexpr(K!=256){a|=1ull<<52;b|=1ull<<52;}
                if constexpr(!MX){
                    if constexpr(G==1)hal::tcgen05_mma_mxf4nvf4_1sm(base,a,b,id,base+256,base+320,i||j);
                    else hal::tcgen05_mma_mxf4nvf4_2sm(base,a,b,id,base+256,base+320,i||j);
                }else{
                    #define ISSUE_MX(OP) asm volatile("{.reg .pred p;setp.ne.b32 p,%6,0;" OP " [%0], %1, %2, %3, [%4], [%5], p;}"::"r"(base),"l"(a),"l"(b),"r"(id),"r"(base+256),"r"(base+320),"r"(int(i||j)):"memory")
                    if constexpr(G==1&&K==256)ISSUE_MX("tcgen05.mma.cta_group::1.kind::mxf4.block_scale.block32");
                    else if constexpr(G==2&&K==256)ISSUE_MX("tcgen05.mma.cta_group::2.kind::mxf4.block_scale.block32");
                    else if constexpr(G==1)ISSUE_MX("tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block32");
                    else ISSUE_MX("tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block32");
                    #undef ISSUE_MX
                }
            }
            finish<G>(e+8*s);
            if(i==count-1)hal::mbarrier_wait_parity(e+8*s,ph);
            if(++s==depth){s=0;ph^=1;}
        }
        hal::tcgen05_fence_before_thread_sync();
    }
    join_ctas<G>();
    hal::tcgen05_fence_after_thread_sync();
    #pragma unroll 1
    for(int j=0;j<128*G;j+=16){
        unsigned v[16];hal::tcgen05_ld_32x32b_x16(v,lane+j);hal::tcgen05_wait_ld();
        for(int z=0;z<16;z++)out[(blockIdx.x*128*G+j+z)*128+t]=__uint_as_float(v[z]);
    }
    join_ctas<G>();
    if(t<32){
        if constexpr(G==1)hal::tcgen05_dealloc_1sm(base,512);
        else hal::tcgen05_dealloc_2sm(base,512);
    }
}
template<int K,int G,bool MX>
void measure(int total,float *out,float *ref){
    unsigned bytes=sms*128*total;
    pack<K><<<1024,256>>>(input,bytes/4,sms);
    RT(cudaDeviceSynchronize());
    CUtensorMap maps[2];
    for(int i=0;i<2;i++){
        cuuint32_t w=i?64:128;
        cuuint64_t dims[2]={w,bytes/w},strides[1]={w};
        cuuint32_t box[2]={w,16384/w},step[2]={1,1};
        DRV(cuTensorMapEncodeTiled(&maps[i],CU_TENSOR_MAP_DATA_TYPE_UINT8,2,input,dims,strides,box,step,
            CU_TENSOR_MAP_INTERLEAVE_NONE,i?CU_TENSOR_MAP_SWIZZLE_64B:CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    }
    constexpr int max_depth=1536/K;
    RT(cudaFuncSetAttribute(stream<K,G,MX>,cudaFuncAttributeMaxDynamicSharedMemorySize,196608));
    for(int d=1;d<=max_depth;d++){
        cudaLaunchConfig_t cfg{};cfg.gridDim=sms;cfg.blockDim=128;cfg.stream=queue;cfg.dynamicSmemBytes=128*K*d;
        cudaLaunchAttribute attr{};
        if constexpr(G==2){
            attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={G,1,1};
            cfg.attrs=&attr;cfg.numAttrs=1;
        }
        Measure graph([&](){RT(cudaLaunchKernelEx(&cfg,stream<K,G,MX>,maps[0],maps[1],out,d,total/K));});
        for(int i=-4;i<15;i++){
            double us=graph.once();
            if(i==-1||i==14){
                std::vector<float> a(sms*128*128*G),b(a.size());
                RT(cudaMemcpy(a.data(),out,a.size()*4,cudaMemcpyDeviceToHost));
                RT(cudaMemcpy(b.data(),ref,b.size()*4,cudaMemcpyDeviceToHost));
                int bad=0;
                for(int t=0;t<a.size();t++)if(a[t]!=b[t]){
                    if(bad++<4)fprintf(stderr,"K%d total%d d%d block%d row%d col%d got%.1f expected%.1f\n",
                        K,total,d,t/(16384*G),t%128,t/128%(128*G),a[t],b[t]);
                }
                if(bad){fprintf(stderr,"mismatches %d/%zu\n",bad,a.size());exit(7);}
            }
            if(i>=0)printf("%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f\n",G,sms,K,total,d,bytes,i,us,2.*G*sms*128*128*total/us/1.e6);
        }
        fflush(stdout);
    }
}
template<int G,bool MX>
void sweep(float *out,float *ref){
    for(int total:{768,3072,12288,24576,Total}){
        expected<G><<<sms*128,128*G>>>(ref,total);
        RT(cudaDeviceSynchronize());
        measure<256,G,MX>(total,out,ref);measure<384,G,MX>(total,out,ref);measure<768,G,MX>(total,out,ref);
        fprintf(stderr,"verified MX=%d G=%d K=%d\n",MX,G,total);
    }
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    cudaDeviceProp p;RT(cudaGetDeviceProperties(&p,0));int count;RT(cudaGetDeviceCount(&count));
    if(count!=1||!strstr(p.name,"B300"))return 1;
    sms=p.multiProcessorCount;
    float *out,*ref;RT(cudaMalloc(&out,sms*128*128*8));RT(cudaMalloc(&ref,sms*128*128*8));
    RT(cudaMalloc(&input,size_t(sms)*128*Total));
    RT(cudaStreamCreateWithFlags(&queue,cudaStreamNonBlocking));
    RT(cudaEventCreate(&begin_evt));RT(cudaEventCreate(&end_evt));
    puts("group,sm_count,tile_k,total_k,depth,input_bytes,trial,us,tflops");
    if(!strcmp(argv[1],"mx")){sweep<1,true>(out,ref);sweep<2,true>(out,ref);}
    else {sweep<1,false>(out,ref);sweep<2,false>(out,ref);}
}
