static u64 energy();
#include "tensor_ops.cuh"
static void run_mixed(){
    using b300_power::Sample;
    using b300_power::Map;
    auto fn=b300_power::tc<96,true>;allow(fn,640);
    constexpr int batch=16,iters=2048,passes=5;
    Sample*dev=gpualloc<Sample>(batch*ns);
    FILE*f=output("mixed.csv","pct,start_unix_ns,end_unix_ns,start_mj,end_mj,watts,kernels,ms,PF_per_s,GBps,hash,errors");
    FILE*timing=output("overlap.csv","pct,batch,ms,unix_ns,math_ns_per_sm,load_ns_per_sm,concurrent_ns_per_pair,hash");
    FILE*ctas=output("ctas.csv","pct,smid,active,math_begin,math_end,load_begin,load_end,hash,ref,actual,errors");
    unsigned reference=0;bool recorded=false;
    for(int pct:{50,100,0}){
        Dispatch d=setup(pct,-1);
        Map map{d.ranks,d.tickets,(const uint4*)pool,m,passes};
        auto emit=[&](int count,bool ones){
            RT(cudaEventRecord(t0));
            for(int i=0;i<count;i++)coop(fn,640,iters,dev+i*ns,map,ones);
            double ms=elapsed();
            auto h=get(dev,count*ns);
            double math=0,load=0,overlap=0;
            for(int i=0;i<count;i++){
                unsigned hash=0;int nactive=0;bool seen[capacity]={};
                for(int j=0;j<ns;j++){
                    Sample v=h[i*ns+j];
                    REQUIRE(v.smid<capacity&&!seen[v.smid]);seen[v.smid]=true;
                    if(v.errors)fprintf(stderr,"SMID %d ref %g got %g errors %d\n",v.smid,v.ref,v.actual,v.errors);
                    REQUIRE(v.errors==0&&v.math_end>v.math_begin);
                    hash+=v.hash;math+=v.math_end-v.math_begin;
                    if(v.active){
                        nactive++;REQUIRE(v.load_end>v.load_begin);
                        load+=v.load_end-v.load_begin;
                        u64 begin=std::max(v.math_begin,v.load_begin),end=std::min(v.math_end,v.load_end);
                        REQUIRE(end>begin);overlap+=end-begin;
                    }
                    if(count==2&&i==1)
                        fprintf(ctas,"%d,%d,%u,%llu,%llu,%llu,%llu,%u,%.0f,%.0f,%u\n",pct,v.smid,v.active,v.math_begin,
                            v.math_end,v.load_begin,v.load_end,v.hash,v.ref,v.actual,v.errors);
                }
                REQUIRE(nactive==2*m);
                if(recorded)REQUIRE(reference==hash);else{reference=hash;recorded=true;}
            }
            fprintf(timing,"%d,%d,%.6f,%llu,%.2f,%.2f,%.2f,%u\n",pct,count,ms,unix_ns(),
                    math/(ns*count),load/(2*m*count),overlap/(2*m*count),reference);
            return ms;
        };
        emit(1,true);emit(2,false);
        auto a=energy(),t=unix_ns(),end=t;
        double sum=0.;int kernels=0;
        do{sum+=emit(batch,false);kernels+=batch;end=unix_ns();}while(end-t<30000000000ull);
        auto b=energy();
        double pf=double(kernels)*ns*2*128*256*96*(iters*32+1)/sum/1.e12;
        double bw=double(kernels)*m*2*steps*MiB*passes/sum/1.e6;
        fprintf(f,"%d,%llu,%llu,%llu,%llu,%.5f,%d,%.6f,%.6f,%.6f,%u,0\n",
                pct,t,end,a,b,(b-a)*1e6/(end-t),kernels,sum,pf,bw,reference);
        fflush(f);fflush(ctas);fflush(timing);
        fprintf(stderr,"K96 + HBM %d %% %.4f PF/s %.2f GB/s %.2f W\n",pct,pf,bw,(b-a)*1e6/(end-t));
    }
    fclose(timing);fclose(f);fclose(ctas);
}
