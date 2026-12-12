#define main dispatch_original_main
#include "../../dispatch.cu"
#undef main
// Reuse the identical dispatch probe and runtime queries for all devices.
int main(int argc,char**argv){
 int n; CHECK(cudaGetDeviceCount(&n)); if(n!=8||argc!=2)return 5;
 for(int g=0;g<n;g++){
   CHECK(cudaSetDevice(g));cudaDeviceProp prop;CHECK(cudaGetDeviceProperties(&prop,g));
   Context ctx{};CHECK(cudaStreamCreate(&ctx.stream));
   auto rows=occupancy(ctx,prop);
   std::string f=std::string(argv[1])+"/clusters"+std::to_string(g)+".json";
   FILE* h=fopen(f.c_str(),"w"); if(!h)return 6;
   fprintf(h,"%s\n",rows.dump().c_str()); fclose(h);
   fprintf(stderr,"%d %s SM=%d reserved=%zu\n",g,prop.name,prop.multiProcessorCount,prop.reservedSharedMemPerBlock);
   CHECK(cudaStreamDestroy(ctx.stream));
 }
}
