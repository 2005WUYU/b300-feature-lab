// Decode the same input as de.cu via nvCOMP's explicitly selected CUDA backend.
#define main direct_main
#include "de.cu"
#undef main
#include <nvcomp/lz4.h>
#include <nvcomp/snappy.h>
#include <nvcomp/deflate.h>
#define NV(X) do{auto v_=(X);if(v_!=nvcompSuccess){fprintf(stderr,"line %d status=%d\n",__LINE__,int(v_));exit(11);}}while(0)
template<typename T>T *copyvec(vector<T> &x){T*p=alloc<T>(x.size());RT(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
int main(int argc,char**argv){
 int a=atoi(argv[1]);Timer t;Gemm g;
 const int bytes=256<<20;
 auto src=alloc<char>(bytes),dst=alloc<char>(bytes);auto ref=alloc<char>(1<<20);auto bad=alloc<int>(1);
 puts("algorithm,block_B,batch,compressed_block_B,mode,trial,submits,device_us,host_us,output_GBps,gemms,gemm_us,gemm_TF,errors");
 for(int n:{65536,1048576}){
  int count=bytes/n;vector<char> data(n),comp(n*2);
  unsigned u=123;for(int i=0;i<n;i++){u=u*1664525u+1013904223u;data[i]=(i%256<128)?(u>>24):data[i-128];}
  size_t sz=comp.size();
  if(a==1){z_stream z{};if(deflateInit2(&z,1,Z_DEFLATED,-15,8,Z_DEFAULT_STRATEGY)!=Z_OK)return 6;z.next_in=(Bytef*)data.data();z.avail_in=n;z.next_out=(Bytef*)comp.data();z.avail_out=sz;if(deflate(&z,Z_FINISH)!=Z_STREAM_END)return 7;sz=z.total_out;deflateEnd(&z);}
  if(a==2 && snappy_compress(data.data(),n,comp.data(),&sz))return 8;
  if(a==4)sz=LZ4_compress_default(data.data(),comp.data(),n,sz);
  if(!sz||sz>n)return 9;
  RT(cudaMemcpy(ref,data.data(),n,cudaMemcpyHostToDevice));RT(cudaMemcpy(src,comp.data(),sz,cudaMemcpyHostToDevice));
  for(int m=1;m<count;m*=2)RT(cudaMemcpy(src+n*m,src,n*m,cudaMemcpyDeviceToDevice));
  vector<void*> from(count),to(count);vector<size_t> ins(count,sz),outs(count,n);
  for(int i=0;i<count;i++){from[i]=src+i*n;to[i]=dst+i*n;}
  auto f=copyvec(from),d=copyvec(to);auto len=copyvec(ins),cap=copyvec(outs),actual=alloc<size_t>(count);
  auto status=alloc<nvcompStatus_t>(count);
  auto l=nvcompBatchedLZ4DecompressDefaultOpts;auto s=nvcompBatchedSnappyDecompressDefaultOpts;auto z=nvcompBatchedDeflateDecompressDefaultOpts;
  l.backend=s.backend=z.backend=NVCOMP_DECOMPRESS_BACKEND_CUDA;
  size_t size=0;
  if(a==1)NV(nvcompBatchedDeflateDecompressGetTempSize(count,n,z,&size,bytes,t.s));
  if(a==2)NV(nvcompBatchedSnappyDecompressGetTempSize(count,n,s,&size,bytes,t.s));
  if(a==4)NV(nvcompBatchedLZ4DecompressGetTempSize(count,n,l,&size,bytes,t.s));
  void* temp=alloc<char>(size+1);
  auto run=[&](int reps){
   for(int j=0;j<reps;j++){
    if(a==1)NV(nvcompBatchedDeflateDecompressAsync(f,len,cap,actual,count,temp,size,d,z,status,t.s));
    if(a==2)NV(nvcompBatchedSnappyDecompressAsync(f,len,cap,actual,count,temp,size,d,s,status,t.s));
    if(a==4)NV(nvcompBatchedLZ4DecompressAsync(f,len,cap,actual,count,temp,size,d,l,status,t.s));
   }
  };
  auto check=[&](){
   vector<size_t> h(count);vector<nvcompStatus_t> st(count);
   RT(cudaMemcpy(h.data(),actual,8*count,cudaMemcpyDeviceToHost));RT(cudaMemcpy(st.data(),status,count*sizeof(*status),cudaMemcpyDeviceToHost));
   for(int j=0;j<count;j++)if(h[j]!=n||st[j]!=nvcompSuccess){fprintf(stderr,"bad length=%zu status=%d\n",h[j],st[j]);exit(12);}
   RT(cudaMemset(bad,0,4));verify<<<2048,256>>>((uint32_t*)dst,(uint32_t*)ref,bytes/4,n/4-1,bad);int e;RT(cudaMemcpy(&e,bad,4,cudaMemcpyDeviceToHost));if(e)exit(13);
  };
  RT(cudaDeviceSynchronize());run(2);RT(cudaStreamSynchronize(t.s));check();
  t.start();run(2);t.stop();double dur=t.us()/2;int reps=clamp(int(5000/dur),1,8);
  g.t.start();g.run(24);g.t.stop();int gemms=max(1,int(24*dur*reps/g.t.us()+0.5));
  for(int r=0;r<11;r++)for(int k=0;k<3;k++){
   int mode=(k+r)%3;double begin=wall();
   if(mode){g.t.start();g.run(gemms);g.t.stop();}
   if(mode!=1){t.start();run(reps);t.stop();}
   double us=mode!=1?t.us():0,gu=mode?g.t.us():0,host=(wall()-begin)*1.e6;
   printf("%s,%d,%d,%zu,%s,%d,%d,%.6f,%.6f,%.6f,%d,%.6f,%.6f,0\n",a==1?"deflate":a==2?"snappy":"lz4",n,count,sz,mode==0?"SM":mode==1?"gemm":"both",r,mode==1?0:reps,us,host,us?double(bytes)*reps/1000./us:0,mode?gemms:0,gu,gu?2.*g.n*g.n*g.n*gemms/1e6/gu:0);
  }
  g.check();check();fprintf(stderr,"block=%d passed\n",n);fflush(stdout);
 }
 return 0;
}
