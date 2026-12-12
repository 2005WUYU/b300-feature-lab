#include "common.cuh"
constexpr int pages=64,bytes=pages*2*M,num=pages*512;
int main(int argc,char**argv){
    NEED(argc==2);device(atoi(argv[1]));
    FILE*tr=csv("train.csv","stage,smid,group,correlation,stripe,cycles32,last");
    FILE*te=csv("cas.csv","stage,round,offset_B,stripe,handle,sm0,sm1,t0,t1");
    FILE*meta=csv("allocation.csv","stage,kind,base,measured,shift_B");
    auto d=alloc<Sample>(num);Schedule table;
    auto collect=[&](int stage,const char*kind,unsigned*base,int shift,vector<int>order){
        unsigned*p=base+shift/4;
        fprintf(meta,"%d,%s,%p,%p,%d\n",stage,kind,(void*)base,(void*)p,shift);
        table.train(p,num,stage,tr);
        int trial=0;
        for(int offset:{31,0,1007}){
            vector<Sample> h[2];
            for(int z=0;z<2;z++){
                int g=z^(trial&1);
                h[g]=table.probe(p,num,offset,g,17*trial+stage,d);
            }
            for(int j=0;j<num;j++)fprintf(te,"%d,%d,%d,%d,%d,%u,%u,%u,%u\n",
                stage,trial,offset*4,j,order.empty()?-1:order[j/512],
                h[0][j].smid,h[1][j].smid,h[0][j].t,h[1][j].t);
            trial++;
        }
    };
    auto a=alloc<unsigned>((bytes+8*M)/4),b=alloc<unsigned>((bytes+8*M)/4);
    auto align=[](unsigned*p){return (unsigned*)(((uintptr_t)p+2*M-1)&~uintptr_t(2*M-1));};
    collect(0,"malloc_A",align(a),0,{});
    collect(1,"malloc_A",align(a),4096,{});
    collect(2,"malloc_A",align(a),124,{});
    collect(3,"malloc_B",align(b),0,{});
    collect(4,"malloc_B",align(b),17*4096+64,{});
    CUmemAllocationProp desc{};desc.location={CU_MEM_LOCATION_TYPE_DEVICE,0};desc.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    CUmemAccessDesc access{};access.location=desc.location;access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    size_t gran;DRV(cuMemGetAllocationGranularity(&gran,&desc,CU_MEM_ALLOC_GRANULARITY_MINIMUM));NEED(gran==2*M);
    CUdeviceptr va;DRV(cuMemAddressReserve(&va,bytes,2*M,0,0));
    vector<CUmemGenericAllocationHandle> h(pages);for(auto&x:h)DRV(cuMemCreate(&x,gran,&desc,0));
    vector<int> order(pages);std::iota(order.begin(),order.end(),0);
    for(int stage=5;stage<=6;stage++){
        if(stage==6)std::shuffle(order.begin(),order.end(),std::mt19937(40233+gpu));
        for(int j=0;j<pages;j++)DRV(cuMemMap(va+j*gran,gran,0,h[order[j]],0));
        DRV(cuMemSetAccess(va,bytes,&access,1));
        collect(stage,"permuted_VMM",(unsigned*)va,0,order);
        for(int j=0;j<pages;j++)DRV(cuMemUnmap(va+j*gran,gran));
    }
    for(auto x:h)DRV(cuMemRelease(x));DRV(cuMemAddressFree(va,bytes));
    fclose(tr);fclose(te);fclose(meta);fprintf(stderr,"PASS\n");
}
