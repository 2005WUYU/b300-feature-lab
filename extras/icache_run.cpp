// Run from the directory containing loop_bytes.csv and hot_NNN.cubin.
// CUDA_VISIBLE_DEVICES=2 ./icache_run 0000:62:00.0 > raw.csv
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(op) do {CUresult rc=(op); if (rc!=CUDA_SUCCESS){const char* msg=nullptr; \
    cuGetErrorString(rc,&msg);std::fprintf(stderr,"CUDA line %d %s %s\n",__LINE__,#op,msg?msg:"");\
    std::exit(1);} }while(0)

struct Result {
    uint64_t cycles;
    unsigned sm;
    unsigned pad;
    float chain[8];
};
static_assert(sizeof(Result)==48);
struct Shape {
    unsigned kib, ffma, hot_bytes;
    CUmodule image;
    CUfunction kernel;
};

int main(int argc,char**argv) {
    if(argc!=2) return 2;
    CK(cuInit(0));
    CUdevice device;
    CK(cuDeviceGetByPCIBusId(&device,argv[1]));
    char name[100], pci[64];
    CK(cuDeviceGetName(name,sizeof(name),device));
    CK(cuDeviceGetPCIBusId(pci,sizeof(pci),device));
    std::fprintf(stderr,"device %s pci %s\n",name,pci);
    CUcontext ctx;
    CK(cuDevicePrimaryCtxRetain(&ctx,device));
    CK(cuCtxSetCurrent(ctx));
    CUdeviceptr out;
    constexpr int max_threads = 256;
    CK(cuMemAlloc(&out,max_threads*sizeof(Result)));
    std::vector<Shape> shapes;
    FILE* table = std::fopen("loop_bytes.csv","r");
    char line[256];
    if(!table || !std::fgets(line,sizeof(line),table)) return 3;
    while(std::fgets(line,sizeof(line),table)) {
        Shape s{};
        unsigned begin, end, slots, ffma, aux;
        if(std::sscanf(line,"%u,%u,%x,%x,%u,%u,%u,%u",
             &s.kib,&s.ffma,&begin,&end,&s.hot_bytes,&slots,&ffma,&aux)!=8 ||
          slots*16!=s.hot_bytes || s.ffma!=ffma || slots!=ffma+aux || aux!=7) return 4;
        char file[64];
        std::snprintf(file,sizeof(file),"hot_%03u.cubin",s.kib);
        CK(cuModuleLoad(&s.image,file));
        CK(cuModuleGetFunction(&s.kernel,s.image,"icache"));
        shapes.push_back(s);
    }
    std::fclose(table);
    std::mt19937 rng(1765);
    std::puts("trial,nominal_kib,hot_bytes,ffma_per_iter,timed_iterations,warps,warp,smid,cycles,cycles_per_warp_ffma,errors");
    for(int trial=-1; trial<15; ++trial) {
        std::shuffle(shapes.begin(),shapes.end(),rng);
        for(const auto& s:shapes) for(int warps : {1,4,8}) {
            unsigned timed=(524288u+s.ffma-1)/s.ffma;
            unsigned rounds=timed+4;
            float a=1.f,b=1.f;
            void* args[]={&out,&rounds,&a,&b};
            CK(cuLaunchKernel(s.kernel,1,1,1,32*warps,1,1,0,nullptr,args,nullptr));
            Result host[max_threads];
            CK(cuMemcpyDtoH(host,out,32*warps*sizeof(Result)));
            for(int w=0; w<warps; ++w){
                const auto& leader=host[32*w];
                int bad=0;
                for(int i=32*w; i<32*(w+1); ++i) {
                    const auto& v=host[i];
                    if(v.sm!=leader.sm || v.cycles!=leader.cycles || !v.cycles) ++bad;
                    for(unsigned c=0;c<8;++c)
                        if(v.chain[c] != float(i + 1 + c + rounds*(s.ffma/8))) ++bad;
                }
                if(trial>=0) std::printf("%d,%u,%u,%u,%u,%d,%d,%u,%llu,%.9f,%d\n",
                   trial,s.kib,s.hot_bytes,s.ffma,timed,warps,w,leader.sm,
                   (unsigned long long)leader.cycles,double(leader.cycles)/(timed*s.ffma),bad);
                if(bad){ std::fprintf(stderr,"validation failed at %u KiB\n",s.kib); return 5; }
            }
        }
    }
    CK(cuMemFree(out));
    for(const auto& s:shapes) CK(cuModuleUnload(s.image));
    CK(cuDevicePrimaryCtxRelease(device));
    std::fprintf(stderr,"pass shapes=%zu warps=1/4/8 rounds=15\n",shapes.size());
}
