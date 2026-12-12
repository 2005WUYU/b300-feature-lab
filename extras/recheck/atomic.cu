#include "included.cuh"
__global__ void mismatch(Pair *p,unsigned *errors) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    Pair start{0xb82e23d0098f5acdULL^i,0x91fccfa514537a94ULL+(long long)i};
    Pair next{~start.lo,~start.hi};
    Pair zero{0,0};
    auto orig=atomicCAS(p+i,zero,start);
    // Only one bit differs in the comparison. Neither CAS may write.
    Pair lo=atomicCAS(p+i,Pair{start.lo^(1ull<<(i%64)),start.hi},next);
    Pair hi=atomicCAS(p+i,Pair{start.lo,start.hi^(1ull<<(i%64))},next);
    Pair both=atomicCAS(p+i,start,next);
    Pair final=atomicCAS(p+i,next,zero);
    if(!equal(orig,zero)||!equal(lo,start)||!equal(hi,start)||!equal(both,start)||!equal(final,next))atomicAdd(errors,1);
}
int main(int argc,char**argv){
    if(argc!=2)return 2;int gpu=atoi(argv[1]);RT(cudaSetDevice(gpu));
    char pci[32];RT(cudaDeviceGetPCIBusId(pci,sizeof pci,gpu));
    int n=256*1024;Pair* p;unsigned *err,bad=0;
    RT(cudaMalloc(&p,sizeof(Pair)*n));RT(cudaMalloc(&err,4));
    RT(cudaMemset(p,0,sizeof(Pair)*n));RT(cudaMemset(err,0,4));
    mismatch<<<1024,256>>>(p,err);RT(cudaGetLastError());
    RT(cudaMemcpy(&bad,err,4,cudaMemcpyDeviceToHost));
    std::vector<Pair> got(n);
    RT(cudaMemcpy(got.data(),p,sizeof(Pair)*n,cudaMemcpyDeviceToHost));
    for(auto v:got)bad+=v.lo||v.hi;
    fprintf(stderr,"pci=%s words=%d errors=%u\n",pci,n,bad);if(bad)return 8;
    RT(cudaFree(p));RT(cudaFree(err));
    return original_probe(argc,argv);
}
