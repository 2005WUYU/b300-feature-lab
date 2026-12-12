// nvcc -O3 -std=c++17 -lineinfo -arch=sm_103a extras/dispatch.cu -o dispatch
// numactl --physcpubind=8 --membind=0 ./dispatch 3 dispatch_gpu3.json
#include "../include/json_writer.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>

using J = gpucalib::JsonValue;
using Clock = std::chrono::steady_clock;
static double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b-a).count();
}
#define CHECK(op) do { auto err = (op); if (err != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error line %d, %s, %s\n", __LINE__, #op, cudaGetErrorString(err)); \
    std::exit(1); } } while (0)

struct Series {
    std::vector<double> data;
    double median() const {
        auto copy = data;
        std::sort(copy.begin(),copy.end());
        return copy[copy.size()/2];
    }
    J json() const {
        J result = J::object();
        J raw = J::array();
        for (double x : data) raw.push_back(x);
        result["samples"] = raw;
        result["median"] = median();
        return result;
    }
};

__global__ void dispatch_probe(unsigned* output) {
    if (threadIdx.x == 0) output[blockIdx.x] = blockIdx.x + 1;
}

struct Context {
    cudaStream_t stream;
    cudaEvent_t begin, end;
    unsigned* output;
};

static cudaLaunchConfig_t config(int cluster, int ctas, int threads, size_t dynamic,
                                 cudaStream_t stream, cudaLaunchAttribute& a) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = dynamic;
    cfg.stream = stream;
    a.id = cudaLaunchAttributeClusterDimension;
    a.val.clusterDim.x = cluster;
    a.val.clusterDim.y = a.val.clusterDim.z = 1;
    cfg.attrs = &a;
    cfg.numAttrs = 1;
    return cfg;
}

static J occupancy(const Context& ctx, const cudaDeviceProp& prop) {
    CHECK(cudaFuncSetAttribute(dispatch_probe, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    CHECK(cudaFuncSetAttribute(dispatch_probe, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(prop.sharedMemPerBlockOptin)));
    J array = J::array();
    for (int threads : {32, 128, 256}) {
        for (int kib : {0,64,128,192,227}) {
            if (kib*1024u > prop.sharedMemPerBlockOptin) continue;
            int per_sm = 0;
            CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_sm,dispatch_probe,threads,kib*1024));
            for (int cluster : {1,2,4,8,16}) {
                cudaLaunchAttribute attr{};
                auto cfg = config(cluster,8192,threads,kib*1024,ctx.stream,attr);
                int n = 0;
                CHECK(cudaOccupancyMaxActiveClusters(&n,dispatch_probe,&cfg));
                J row = J::object();
                row["threads_per_cta"] = threads;
                row["dynamic_smem_kib"] = kib;
                row["cluster_ctas"] = cluster;
                row["max_active_clusters"] = n;
                row["max_active_ctas"] = n * cluster;
                row["unclustered_ctas_per_sm"] = per_sm;
                row["cta_fraction_vs_unclustered"] = static_cast<double>(n * cluster) /
                    (per_sm * prop.multiProcessorCount);
                array.push_back(row);
            }
        }
    }
    return array;
}

enum class Mode { Kernel, Cluster, Graph };
template <Mode M>
static J launch_test(const Context& ctx, int cluster, int blocks) {
    constexpr int count = 1024, sync_count = 128;
    cudaLaunchAttribute attr{};
    auto cfg = config(cluster,blocks,32,0,ctx.stream,attr);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if constexpr (M == Mode::Graph) {
        CHECK(cudaStreamBeginCapture(ctx.stream,cudaStreamCaptureModeThreadLocal));
        dispatch_probe<<<blocks,32,0,ctx.stream>>>(ctx.output);
        CHECK(cudaStreamEndCapture(ctx.stream,&graph));
        CHECK(cudaGraphInstantiate(&exec,graph,0));
        CHECK(cudaGraphUpload(exec,ctx.stream));
    }
    auto launch = [&]() {
        if constexpr (M == Mode::Graph) {
            CHECK(cudaGraphLaunch(exec,ctx.stream));
        } else if constexpr (M == Mode::Cluster) {
            CHECK(cudaLaunchKernelEx(&cfg,dispatch_probe,ctx.output));
        } else {
            dispatch_probe<<<blocks,32,0,ctx.stream>>>(ctx.output);
        }
    };
    for (int i=0; i<64; ++i) launch();
    CHECK(cudaStreamSynchronize(ctx.stream));
    CHECK(cudaMemsetAsync(ctx.output,0,blocks*sizeof(unsigned),ctx.stream));
    CHECK(cudaStreamSynchronize(ctx.stream));
    Series host_submit, stream_batch, host_batch, host_sync;
    for (int round=0; round<9; ++round) {
        CHECK(cudaEventRecord(ctx.begin,ctx.stream));
        auto t0 = Clock::now();
        for (int i=0; i<count; ++i) launch();
        auto t1 = Clock::now();
        CHECK(cudaEventRecord(ctx.end,ctx.stream));
        CHECK(cudaEventSynchronize(ctx.end));
        auto t2 = Clock::now();
        CHECK(cudaGetLastError());
        float ms = 0;
        CHECK(cudaEventElapsedTime(&ms,ctx.begin,ctx.end));
        host_submit.data.push_back(us(t0,t1)/count);
        stream_batch.data.push_back(ms*1000./count);
        host_batch.data.push_back(us(t0,t2)/count);
        auto t3 = Clock::now();
        for (int i=0; i<sync_count; ++i) {
            launch();
            CHECK(cudaStreamSynchronize(ctx.stream));
        }
        auto t4 = Clock::now();
        host_sync.data.push_back(us(t3,t4)/sync_count);
    }
    std::vector<unsigned> host(blocks);
    CHECK(cudaMemcpy(host.data(),ctx.output,blocks*sizeof(unsigned),cudaMemcpyDeviceToHost));
    for (int i=0; i<blocks; ++i) if (host[i] != i+1u) std::exit(3);
    if constexpr (M == Mode::Graph) {
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
    }
    J row = J::object();
    row["mode"] = M == Mode::Graph ? "single_node_graph" : (M == Mode::Cluster ? "cluster" : "kernel");
    row["cluster_ctas"] = cluster;
    row["grid_ctas"] = blocks;
    row["threads_per_cta"] = 32;
    row["batch_count"] = count;
    row["synchronized_count"] = sync_count;
    row["host_submit_us_per_launch"] = host_submit.json();
    row["batch_event_us_per_launch"] = stream_batch.json();
    row["batch_host_us_per_launch"] = host_batch.json();
    row["synchronized_host_us_per_launch"] = host_sync.json();
    return row;
}

static J transfer_test(const Context& ctx) {
    constexpr size_t max_bytes = 256ull << 20;
    unsigned char* device = nullptr;
    CHECK(cudaMalloc(&device,max_bytes));
    J rows = J::array();
    for (bool pinned : {false,true}) {
        unsigned char* host = nullptr;
        if (pinned) CHECK(cudaMallocHost(&host,max_bytes));
        else host = static_cast<unsigned char*>(std::malloc(max_bytes));
        if (!host) std::exit(4);
        std::memset(host,0xab,max_bytes);
        for (bool h2d : {true,false}) {
            if (!h2d) CHECK(cudaMemsetAsync(device,0x5e,max_bytes,ctx.stream));
            CHECK(cudaStreamSynchronize(ctx.stream));
            for (size_t bytes : {4u,64u,1024u,4096u,16384u,65536u,262144u,1048576u,
                                 4194304u,16777216u,67108864u,268435456u}) {
                const auto kind = h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
                auto dst = h2d ? device : host;
                auto src = h2d ? host : device;
                Series api, wall, stream;
                for (int r=-2; r<9; ++r) {
                    CHECK(cudaEventRecord(ctx.begin,ctx.stream));
                    auto t0 = Clock::now();
                    CHECK(cudaMemcpyAsync(dst,src,bytes,kind,ctx.stream));
                    auto t1 = Clock::now();
                    CHECK(cudaEventRecord(ctx.end,ctx.stream));
                    CHECK(cudaEventSynchronize(ctx.end));
                    auto t2 = Clock::now();
                    float ms = 0;
                    CHECK(cudaEventElapsedTime(&ms,ctx.begin,ctx.end));
                    if (r < 0) continue;
                    api.data.push_back(us(t0,t1));
                    wall.data.push_back(us(t0,t2));
                    stream.data.push_back(ms * 1000.);
                }
                if (h2d) {
                    unsigned char c = 0;
                    CHECK(cudaMemcpy(&c,device+bytes-1,1,cudaMemcpyDeviceToHost));
                    if (c != 0xab) std::exit(5);
                } else if (host[bytes-1] != 0x5e) std::exit(6);
                J row = J::object();
                row["host_memory"] = pinned ? "pinned" : "pageable";
                row["direction"] = h2d ? "H2D" : "D2H";
                row["bytes"] = bytes;
                row["host_api_us"] = api.json();
                row["host_completion_us"] = wall.json();
                row["stream_event_us"] = stream.json();
                row["host_completion_GBps"] = static_cast<double>(bytes)/wall.median()/1000.;
                rows.push_back(row);
            }
        }
        if (pinned) CHECK(cudaFreeHost(host));
        else std::free(host);
    }
    CHECK(cudaFree(device));
    return rows;
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const int dev = std::atoi(argv[1]);
    CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop,dev));
    char pci[64];
    CHECK(cudaDeviceGetPCIBusId(pci,sizeof(pci),dev));
    Context ctx{};
    CHECK(cudaStreamCreateWithFlags(&ctx.stream,cudaStreamNonBlocking));
    CHECK(cudaEventCreate(&ctx.begin));
    CHECK(cudaEventCreate(&ctx.end));
    CHECK(cudaMalloc(&ctx.output,256*sizeof(unsigned)));
    J result = J::object();
    result["device"] = prop.name;
    result["device_ordinal"] = dev;
    result["pci_bus_id"] = pci;
    result["host_cpu_start"] = sched_getcpu();
    result["sm_count"] = prop.multiProcessorCount;
    result["occupancy_method"] = "CUDA API estimates with an 8192 CTA grid and a one-store-per-block kernel.";
    result["occupancy"] = occupancy(ctx,prop);
    std::fprintf(stderr,"occupancy done\n");
    result["launch_method"] = "One store per CTA. First sweep uses one block or one cluster, second uses 256 CTAs. Graph instantiation and upload excluded. Batch events include possible host submission stalls.";
    J launches = J::array();
    for (int n : {1,256}) {
        launches.push_back(launch_test<Mode::Kernel>(ctx,1,n));
        for (int k : {2,4,8,16})
            launches.push_back(launch_test<Mode::Cluster>(ctx,k,n == 1 ? k : n));
        launches.push_back(launch_test<Mode::Graph>(ctx,1,n));
    }
    result["launch"] = launches;
    std::fprintf(stderr,"launch done\n");
    result["transfer_method"] = "cudaMemcpyAsync with an end-event wait after every call. Host completion includes recording and waiting on that event. Stream event times may include staging gaps.";
    result["transfer"] = transfer_test(ctx);
    result["host_cpu_end"] = sched_getcpu();
    result.write_to_file(argv[2]);
    CHECK(cudaFree(ctx.output));
    CHECK(cudaEventDestroy(ctx.end));
    CHECK(cudaEventDestroy(ctx.begin));
    CHECK(cudaStreamDestroy(ctx.stream));
}
