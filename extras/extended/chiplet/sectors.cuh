__global__ void sectors(unsigned*p,Row*out,const int*rank,int group,int num,int page,unsigned mask){
    unsigned sm=sid();int k=rank[sm]-group*capacity;
    if(k<0||k>=num||threadIdx.x)return;
    for(int j=k;j<16384;j+=num){
        unsigned dep=0;unsigned*q=p+page*page_words+j*32;
        #pragma unroll 1
        for(int i=0;i<atom_warm;i++)dep=atomicAdd(q+(dep&mask),1u);
        consume(dep);u64 t=tick();
        #pragma unroll 1
        for(int i=0;i<atom_count;i++)dep=atomicAdd(q+(dep&mask),1u);
        consume(dep);u64 e=tick();
        out[j]={sm,unsigned(e-t),dep};
    }
}
void probe_sector(){
    allow(sectors,32);
    FILE*f=output("sectors.csv","page,base_group,reader,smid,offset_bytes,cycles_total,last");
    auto out=gpualloc<Row>(16384);
    for(int page=0;page<16;page++){
        RT(cudaMemset(pool+page*page_words,0,page_bytes));
        for(int g=0;g<2;g++){
            coop(sectors,32,pool,out,dev_rank,g,ng[g],page,0u);
            auto h=get(out,16384);
            for(int j=0;j<16384;j++){
                Row x=h[j];
                REQUIRE(x.sm==groups[g][j%ng[g]]&&x.last==(g+1)*(atom_warm+atom_count)-1);
                fprintf(f,"%d,%d,%d,%u,%d,%u,%u\n",page,pagerole[page],g,x.sm,j*128,x.dt,x.last);
            }
        }
    }
    RT(cudaFree(out));fclose(f);
}
__host__ __device__ inline int flip(int stripe){
#ifdef __CUDA_ARCH__
    return __popc(stripe&0x1ef)&1;
#else
    return __builtin_popcount(stripe&0x1ef)&1;
#endif
}
__global__ void stripes(unsigned*p,Row*out,const int*rank,int group,int num,unsigned mask){
    unsigned sm=sid();int k=rank[sm]-group*capacity;
    if(k<0||k>=num||threadIdx.x)return;
    for(int j=k;j<pages*512;j+=num){
        unsigned dep=0;unsigned*q=p+j*1024+((j*37)&31)*32;
        #pragma unroll 1
        for(int i=0;i<atom_warm;i++)dep=atomicAdd(q+(dep&mask),1u);
        consume(dep);u64 t=tick();
        #pragma unroll 1
        for(int i=0;i<atom_count;i++)dep=atomicAdd(q+(dep&mask),1u);
        consume(dep);u64 e=tick();
        out[j]={sm,unsigned(e-t),dep};
    }
}
void verify_stripes(){
    allow(stripes,32);
    auto out=gpualloc<Row>(pages*512);vector<Row> data[2];
    RT(cudaMemset(pool,0,pool_bytes));
    for(int g=0;g<2;g++){
        coop(stripes,32,pool,out,dev_rank,g,ng[g],0u);
        data[g]=get(out,pages*512);
    }
    FILE*f=output("stripes.csv","stripe_id,cycles_a,cycles_b");
    int bad=0;
    for(int j=0;j<pages*512;j++){
        for(int g=0;g<2;g++){
            Row x=data[g][j];REQUIRE(x.sm==groups[g][j%ng[g]]&&x.last==(g+1)*(atom_warm+atom_count)-1);
        }
        int pred=pagerole[j/512]^flip(j);
        bad+=data[pred][j].dt>=data[1-pred][j].dt;
        fprintf(f,"%d,%u,%u\n",j,data[0][j].dt,data[1][j].dt);
    }
    fclose(f);RT(cudaFree(out));
    fprintf(stderr,"striping mismatches %d / %d\n",bad,pages*512);REQUIRE(bad<pages);
    RT(cudaMemset(pool,0,pool_bytes));
}
