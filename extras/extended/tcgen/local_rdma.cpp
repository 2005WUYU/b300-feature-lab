// Local RC pairs only. Both QPs live on this process' same device and port.
// No remote configuration, IP/peer argument or transport endpoint is accepted.
#include <infiniband/verbs.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <chrono>
#include <vector>
#include <algorithm>
#include <stdexcept>
using namespace std;
using Clock=chrono::steady_clock;
constexpr int PORT=1, SIZE=16<<20;
#define CHECK(x) do{if(!(x)){fprintf(stderr,"line=%d %s failed errno=%d %s\n",__LINE__,#x,errno,strerror(errno));exit(3);}}while(0)
#define RT(x) do{auto _e=(x);if(_e!=cudaSuccess){fprintf(stderr,"line=%d %s %s\n",__LINE__,#x,cudaGetErrorString(_e));exit(4);}}while(0)
struct Region {
    void* ptr=nullptr;ibv_mr* mr=nullptr;bool gpu=false;
    bool create(ibv_pd* pd,bool device){
        gpu=device;
        if(gpu){
            RT(cudaMalloc(&ptr,SIZE));
            unsigned on=1;
            CUresult er=cuPointerSetAttribute(&on,CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,CUdeviceptr(ptr));
            fprintf(stderr,"GPU sync_memops=%d\n",int(er));
            if(er!=CUDA_SUCCESS)return false;
        }else CHECK(posix_memalign(&ptr,65536,SIZE)==0);
        mr=ibv_reg_mr(pd,ptr,SIZE,IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE|IBV_ACCESS_REMOTE_READ);
        fprintf(stderr,"%s registration=%s errno=%d\n",gpu?"device":"host",mr?"ok":"failed",mr?0:errno);
        return mr!=nullptr;
    }
    void close(){
        if(mr)CHECK(!ibv_dereg_mr(mr));
        if(ptr){if(gpu)RT(cudaFree(ptr));else free(ptr);}
    }
};
ibv_qp* create_qp(ibv_pd* pd,ibv_cq* cq){
    ibv_qp_init_attr p{};
    p.send_cq=p.recv_cq=cq;p.qp_type=IBV_QPT_RC;
    p.cap.max_send_wr=64;p.cap.max_recv_wr=8;p.cap.max_send_sge=p.cap.max_recv_sge=1;
    auto q=ibv_create_qp(pd,&p);CHECK(q);
    ibv_qp_attr a{};a.qp_state=IBV_QPS_INIT;a.port_num=PORT;a.pkey_index=0;
    a.qp_access_flags=IBV_ACCESS_REMOTE_WRITE|IBV_ACCESS_REMOTE_READ;
    CHECK(!ibv_modify_qp(q,&a,IBV_QP_STATE|IBV_QP_PKEY_INDEX|IBV_QP_PORT|IBV_QP_ACCESS_FLAGS));
    return q;
}
void connect_local(ibv_qp* q,ibv_qp* peer,int idx,ibv_port_attr port){
    ibv_gid self{};CHECK(!ibv_query_gid(q->context,PORT,idx,&self));
    ibv_qp_attr a{};a.qp_state=IBV_QPS_RTR;a.path_mtu=port.active_mtu;
    a.dest_qp_num=peer->qp_num;a.rq_psn=0;a.max_dest_rd_atomic=8;a.min_rnr_timer=12;
    a.ah_attr.port_num=PORT;a.ah_attr.dlid=port.lid;
    if(port.link_layer==IBV_LINK_LAYER_ETHERNET){
        a.ah_attr.is_global=1;
        a.ah_attr.grh.dgid=self;a.ah_attr.grh.sgid_index=idx;a.ah_attr.grh.hop_limit=1;
    }
    CHECK(!ibv_modify_qp(q,&a,IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER));
    a={};a.qp_state=IBV_QPS_RTS;a.timeout=12;a.retry_cnt=2;a.rnr_retry=2;a.sq_psn=0;a.max_rd_atomic=8;
    CHECK(!ibv_modify_qp(q,&a,IBV_QP_STATE|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|IBV_QP_RNR_RETRY|IBV_QP_SQ_PSN|IBV_QP_MAX_QP_RD_ATOMIC));
}
void measure(ibv_qp* qp,ibv_cq* cq,Region& src,Region& dst,int n,int batch,bool read,int trials,vector<unsigned>& expected,vector<unsigned>& result){
    const int bytes=n*batch;
    CHECK(bytes<=SIZE);
    ibv_send_wr wr[16]{};ibv_sge sg[16]{};
    Region &local=read?dst:src,&remote=read?src:dst;
    for(int j=0;j<batch;j++){
        sg[j].addr=uintptr_t(local.ptr)+j*n;sg[j].length=n;sg[j].lkey=local.mr->lkey;
        wr[j].wr_id=1+j;wr[j].sg_list=&sg[j];wr[j].num_sge=1;
        wr[j].opcode=read?IBV_WR_RDMA_READ:IBV_WR_RDMA_WRITE;wr[j].send_flags=IBV_SEND_SIGNALED;
        wr[j].wr.rdma.remote_addr=uintptr_t(remote.ptr)+j*n;wr[j].wr.rdma.rkey=remote.mr->rkey;
        wr[j].next=j+1==batch?nullptr:wr+j+1;
    }
    const int reps=max(1,min(128,(8<<20)/bytes));
    for(int trial=-2;trial<trials;trial++){
        // Change payload for each trial to detect stale completions.
        expected[0]=0xabc00000u^(trial+4);expected[bytes/4-1]=0xabc12340u^(trial+4);
        if(src.gpu)RT(cudaMemcpy(src.ptr,expected.data(),bytes,cudaMemcpyHostToDevice));
        else memcpy(src.ptr,expected.data(),bytes);
        if(dst.gpu)RT(cudaMemset(dst.ptr,0,bytes));else memset(dst.ptr,0,bytes);
        if(src.gpu||dst.gpu)RT(cudaDeviceSynchronize());
        auto start=Clock::now();
        for(int iter=0;iter<reps;iter++){
            ibv_send_wr *bad;
            CHECK(!ibv_post_send(qp,wr,&bad));
            int left=batch;
            ibv_wc wc[16];
            while(left>0){
                int got=ibv_poll_cq(cq,left,wc);CHECK(got>=0);
                if(!got && Clock::now()-start>chrono::seconds(2))throw runtime_error("CQ local timeout");
                for(int i=0;i<got;i++){
                    if(wc[i].status!=IBV_WC_SUCCESS){
                        fprintf(stderr,"wc=%s vendor=%d\n",ibv_wc_status_str(wc[i].status),wc[i].vendor_err);exit(5);
                    }
                }
                left-=got;
            }
        }
        double us=chrono::duration<double,micro>(Clock::now()-start).count();
        if(dst.gpu)RT(cudaMemcpy(result.data(),dst.ptr,bytes,cudaMemcpyDeviceToHost));
        else memcpy(result.data(),dst.ptr,bytes);
        int errors=0;
        for(int j=0;j<bytes/4;j++)errors+=expected[j]!=result[j];
        if(trial>=0)printf("%s,%s,%s,%d,%d,%d,%d,%.8f,%.8f,%.8f,%d\n",
            read?"read":"write",src.gpu?"GPU":"host",dst.gpu?"GPU":"host",n,batch,reps,trial,us/reps,us/(reps*batch),bytes*1.*reps/us/1e3,errors);
        if(errors){fprintf(stderr,"mismatched words %d\n",errors);exit(6);}
    }
    fflush(stdout);
}
int main(int argc,char**argv){
    if(argc!=4)return 2;
    int idx=atoi(argv[2]),trials=atoi(argv[3]);
    int count;auto list=ibv_get_device_list(&count);CHECK(list);
    ibv_context* ctx=nullptr;
    for(int i=0;i<count;i++)if(!strcmp(ibv_get_device_name(list[i]),argv[1]))ctx=ibv_open_device(list[i]);
    CHECK(ctx);ibv_port_attr p{};CHECK(!ibv_query_port(ctx,PORT,&p));CHECK(p.state==IBV_PORT_ACTIVE);
    fprintf(stderr,"device=%s port=1 state=active gid_index=%d link_layer=%d active_mtu=%d\n",argv[1],idx,int(p.link_layer),128<<p.active_mtu);
    auto pd=ibv_alloc_pd(ctx);CHECK(pd);
    auto cq=ibv_create_cq(ctx,128,nullptr,nullptr,0);CHECK(cq);
    auto q1=create_qp(pd,cq),q2=create_qp(pd,cq);
    connect_local(q1,q2,idx,p);connect_local(q2,q1,idx,p);
    vector<unsigned> expected(SIZE/4),result(SIZE/4);
    for(size_t j=0;j<expected.size();j++)expected[j]=0x71a30000u+j*0x9e3779b9u;
    Region a,b,c,d;
    CHECK(a.create(pd,false)&&b.create(pd,false));
    puts("op,source,destination,bytes_per_wr,depth,reps,trial,batch_us,amortized_us,payload_GBps,word_errors");
    auto sweep=[&](Region& x,Region& y){
        for(bool read:{false,true})for(int n:{4,64,4096,65536,1048576,16777216}){
            measure(q1,cq,x,y,n,1,read,trials,expected,result);
            if(n<=(1<<20))measure(q1,cq,x,y,n,16,read,trials,expected,result);
        }
    };
    sweep(a,b);
    RT(cudaSetDevice(0));
    char pci[32];RT(cudaDeviceGetPCIBusId(pci,sizeof(pci),0));
    int supp=0;RT(cudaDeviceGetAttribute(&supp,cudaDevAttrGPUDirectRDMASupported,0));
    fprintf(stderr,"gpu=%s cudaDevAttrGPUDirectRDMASupported=%d\n",pci,supp);
    if(c.create(pd,true)){
        sweep(a,c);sweep(c,b);
        if(d.create(pd,true))sweep(c,d);
    }
    CHECK(!ibv_destroy_qp(q1));CHECK(!ibv_destroy_qp(q2));CHECK(!ibv_destroy_cq(cq));
    a.close();b.close();c.close();d.close();CHECK(!ibv_dealloc_pd(pd));CHECK(!ibv_close_device(ctx));
    ibv_free_device_list(list);
}
