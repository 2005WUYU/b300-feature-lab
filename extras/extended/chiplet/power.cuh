static u64 energy(){u64 mj;NV(nvmlDeviceGetTotalEnergyConsumption(meter,&mj));return mj;}
void run_power(){
    FILE*f=output("energy.csv","seq,block,mode,remote_pct,target_GBps,period_ns,bytes_per_pass,reps,warmups,kernel_ms,start_unix_ns,end_unix_ns,start_mj,end_mj,GBps,watts,checks");
    size_t bytes=size_t(2*m)*steps*MiB;
    int seq=0;
    // Balanced order with opposite directions on the two cards.
    const int orders[][3]={{0,50,100},{100,50,0},{50,0,100},{100,0,50},{0,100,50},{50,100,0}};
    for(int block=0;block<6;block++){
        for(int pair=0;pair<3;pair++){
            int variant=(pair+block+gpu)%3;
            int op=variant==2?1:0;
            int gb=variant==0?2000:3500;
            u64 period=llround(double(bytes)/gb);
            int reps=llround(2.75e9/period);
            int warm=llround(1.25e9/period);
            for(int z=0;z<3;z++){
                int pct=orders[block][(gpu==3)?2-z:z];
                Dispatch d=setup(pct,-1);
                unsigned tag=(++seq)*0x41d56981u;
                launch(op,d,tag,warm,period);RT(cudaDeviceSynchronize());
                u64 a=energy(),t=unix_ns();
                RT(cudaEventRecord(t0));launch(op,d,tag,reps,period);double ms=elapsed();
                u64 t2=unix_ns(),b=energy();
                u64 checks=0;
                if(op==1)launch(6,d,tag);
                auto h=get(sink,2*m*workers);for(auto x:h)checks+=x;
                double speed=double(bytes)*reps/(ms*1e6),w=(b-a)*1.e6/(t2-t);
                fprintf(f,"%d,%d,%s,%d,%d,%llu,%zu,%d,%d,%.6f,%llu,%llu,%llu,%llu,%.6f,%.6f,%llu\n",
                  seq,block,kind_name[op],pct,gb,period,bytes,reps,warm,ms,t,t2,a,b,speed,w,checks);
                fflush(f);
                fprintf(stderr,"test %d/54 %s %d %% %.3f GB/s %.2f W\n",seq,kind_name[op],pct,speed,w);
                REQUIRE(b>a&&ms>0.&&(!op||!checks));
            }
        }
    }
    fclose(f);
}
