// nvcc -O3 -lineinfo -std=c++17 -arch=sm_103a extras/cache_probe.cu -o cache_probe
// ./cache_probe <CUDA ordinal> <output.json>
#include "../include/json_writer.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <set>
#include <vector>

using J = gpucalib::JsonValue;
constexpr size_t KiB = 1024, MiB = 1024 * KiB;
#define CHECK(op) do { auto err = (op); if (err != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error line %d, %s, %s\n", __LINE__, #op, cudaGetErrorString(err)); \
    std::exit(1); } } while (0)

__device__ __forceinline__ unsigned sm_id() {
    unsigned x;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(x));
    return x;
}
__device__ __forceinline__ uint64_t tick() {
    uint64_t x;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(x) :: "memory");
    return x;
}

struct Result {
    unsigned sm, end;
    uint64_t cycles;
};

__global__ void l1_curve(const unsigned* ring, int n, volatile Result* out) {
    unsigned x = 0;
    // Use one CTA for a complete warmup cycle and the timed chain.
    for (int j = 0; j < n; ++j)
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(x) : "l"(ring + x));
    out->end = x;
    uint64_t t = tick();
    #pragma unroll 32
    for (int j = 0; j < 4096; ++j)
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(x) : "l"(ring + x));
    out->end = x;
    out->cycles = tick() - t;
    out->sm = sm_id();
}

// Launch one CTA per SM with dynamic shared memory larger than half the SM
// capacity. Cooperative launch ensures residency. Each block uses a distinct
// sector, the same 2 MiB region, and an actual device-side self-loop.
__global__ void sm_samples(const unsigned* base, volatile Result* out) {
    if (threadIdx.x) return;
    const unsigned* p = base + blockIdx.x * 32;
    unsigned x = 0;
    for (int i = 0; i < 16; ++i)
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(x) : "l"(p + x));
    out[blockIdx.x].end = x;
    const uint64_t t = tick();
    #pragma unroll 32
    for (int i = 0; i < 512; ++i)
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(x) : "l"(p + x));
    out[blockIdx.x].end = x;
    out[blockIdx.x].cycles = tick() - t;
    out[blockIdx.x].sm = sm_id();
}

// A complete, coalesced read. Keep the checksum store outside the loop.
__global__ void sweep(const uint4* data, size_t count, unsigned* sums) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned acc = 0;
    #pragma unroll 4
    for (size_t i = id; i < count; i += blockDim.x * gridDim.x) {
        uint4 v = data[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    sums[id] = acc;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size()/2];
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const int dev = std::atoi(argv[1]);
    CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, dev));
    int max_window;
    CHECK(cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, dev));
    J root = J::object();
    root["name"] = prop.name;
    root["device_ordinal"] = dev;
    char pci[64];
    CHECK(cudaDeviceGetPCIBusId(pci, sizeof(pci), dev));
    root["pci_bus_id"] = pci;
    root["sm_count"] = prop.multiProcessorCount;
    root["driver_l2_bytes"] = prop.l2CacheSize;
    root["smem_per_sm_bytes"] = prop.sharedMemPerMultiprocessor;
    root["max_dynamic_smem_bytes"] = prop.sharedMemPerBlockOptin;
    root["reserved_shared_mem_per_block_bytes"] = prop.reservedSharedMemPerBlock;
    root["persisting_l2_cache_max_bytes"] = prop.persistingL2CacheMaxSize;
    root["max_access_policy_window_bytes"] = max_window;
    const int sms = prop.multiProcessorCount;
    const int blocks = sms * 4;
    uint4 *hot, *pressure;
    unsigned* sums;
    Result* results;
    CHECK(cudaMalloc(&hot, 96*MiB));
    CHECK(cudaMalloc(&pressure, 512*MiB));
    CHECK(cudaMalloc(&sums, blocks * 256 * sizeof(unsigned)));
    CHECK(cudaMalloc(&results, sms * sizeof(Result)));
    CHECK(cudaMemset(pressure, 17, 512*MiB));
    CHECK(cudaMemset(hot, 0, 96*MiB));
    CHECK(cudaFuncSetAttribute(l1_curve, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(prop.sharedMemPerBlockOptin)));
    auto ring = reinterpret_cast<unsigned*>(hot);
    root["l1_method"] = "Single-thread 128 B stride Sattolo ring, one full warm cycle and 4096 timed dependent ca loads. Carveout preferences are hints.";
    J curves = J::array();
    for (int kib : {0,64,128,192,216,227}) {
        const size_t dyn = kib*KiB;
        if (dyn > prop.sharedMemPerBlockOptin) continue;
        const int pref = static_cast<int>((100*dyn + prop.sharedMemPerMultiprocessor - 1)/prop.sharedMemPerMultiprocessor);
        CHECK(cudaFuncSetAttribute(l1_curve, cudaFuncAttributePreferredSharedMemoryCarveout, pref));
        J row = J::object();
        row["dynamic_smem_kib"] = kib;
        row["carveout_preference_pct"] = pref;
        J series = J::array();
        for (int span : {4,8,12,16,20,24,28,32,40,48,56,64,72,80,96,112,128,144,160,176,192,208,224,240,256,288,320}) {
            int n = span * 8;
            std::vector<unsigned> perm(n), padded(n*32);
            std::iota(perm.begin(), perm.end(), 0u);
            std::mt19937 rng(1234 + span);
            for (int i = n-1; i > 0; --i) std::swap(perm[i], perm[rng()%i]);
            for (int i = 0; i < n; ++i) padded[i*32] = perm[i]*32;
            CHECK(cudaMemcpy(ring, padded.data(), span*KiB, cudaMemcpyHostToDevice));
            unsigned expected = 0;
            for (int i = 0; i < 4096; ++i) expected = padded[expected];
            J point = J::object(), raw = J::array();
            std::vector<double> times;
            for (int r = 0; r < 6; ++r) {
                l1_curve<<<1,1,dyn>>>(ring,n,results);
                CHECK(cudaGetLastError());
                Result h{};
                CHECK(cudaMemcpy(&h, results, sizeof(h), cudaMemcpyDeviceToHost));
                if (h.end != expected || !h.cycles) return 3;
                if (!r) continue;
                times.push_back(h.cycles / 4096.0);
                J sample = J::object();
                sample["smid"] = h.sm;
                sample["cycles"] = times.back();
                raw.push_back(sample);
            }
            point["span_kib"] = span;
            point["median_cycles_per_load"] = median(times);
            point["samples"] = raw;
            series.push_back(point);
        }
        row["curve"] = series;
        curves.push_back(row);
    }
    root["l1_smem_curves"] = curves;
    std::fprintf(stderr,"L1 done\n");
    CHECK(cudaMemset(hot, 0, 96*MiB));
    const int dyn = 128*KiB;
    CHECK(cudaFuncSetAttribute(sm_samples, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
    std::vector<Result> records(sms);
    J placement = J::array();
    root["smid_method"] = "Cooperative grid of 128 KiB CTAs, concurrent hot cg chains, each CTA samples its own sector. No die assignment inferred.";
    for (int page = 0; page < 8; ++page) {
        unsigned* ptr = ring + page * 2*MiB/sizeof(unsigned);
        void *args[] = {&ptr, &results};
        CHECK(cudaLaunchCooperativeKernel((void*)sm_samples, sms, 32, args, dyn));
        CHECK(cudaMemcpy(records.data(), results, sizeof(Result)*sms, cudaMemcpyDeviceToHost));
        J row = J::object(), entries = J::array();
        std::set<unsigned> ids;
        int block = 0;
        for (auto& rec : records) {
            if (rec.end != 0 || !rec.cycles) return 4;
            J sample = J::object();
            sample["smid"] = rec.sm;
            sample["offset_bytes"] = page*2*MiB + block++ * 128;
            sample["cycles_per_load"] = rec.cycles / 512.0;
            entries.push_back(sample);
            ids.insert(rec.sm);
        }
        row["unique_sms"] = ids.size();
        row["samples"] = entries;
        placement.push_back(row);
    }
    root["smid_samples"] = placement;
    std::fprintf(stderr,"SMID done\n");
    root.write_to_file(argv[2]);

    cudaStream_t stream;
    cudaEvent_t start, end;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    size_t saved = 0;
    CHECK(cudaDeviceGetLimit(&saved, cudaLimitPersistingL2CacheSize));
    root["persisting_l2_initial_limit_bytes"] = saved;
    root["apw_method"] = "Warm full read then optionally sweep 512 MiB of disjoint data. Time next full read. Ratios are payload bandwidth retention, not hit rates.";
    J apw = J::array();
    for (int mb : {16,32,60,90}) for (bool protect : {false,true}) {
        const size_t bytes = mb*MiB;
        if (protect && (!prop.persistingL2CacheMaxSize || bytes > static_cast<size_t>(max_window))) continue;
        CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, protect ? prop.persistingL2CacheMaxSize : 0));
        size_t actual = 0;
        CHECK(cudaDeviceGetLimit(&actual,cudaLimitPersistingL2CacheSize));
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = hot;
        attr.accessPolicyWindow.num_bytes = protect ? bytes : 0;
        attr.accessPolicyWindow.hitRatio = protect ? std::min(1.0,static_cast<double>(actual)/bytes) : 0;
        attr.accessPolicyWindow.hitProp = protect ? cudaAccessPropertyPersisting : cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        CHECK(cudaStreamSetAttribute(stream,cudaStreamAttributeAccessPolicyWindow,&attr));
        J row = J::object();
        row["window_mib"] = mb;
        row["persisting"] = protect;
        row["requested_hit_ratio"] = static_cast<double>(attr.accessPolicyWindow.hitRatio);
        row["set_aside_bytes"] = actual;
        double baseline = 0;
        for (bool evict : {false,true}) {
            J raw = J::array();
            std::vector<double> times;
            for (int rep = 0; rep < 12; ++rep) {
                CHECK(cudaCtxResetPersistingL2Cache());
                sweep<<<blocks,256,0,stream>>>(pressure,512*MiB/sizeof(uint4),sums);
                sweep<<<blocks,256,0,stream>>>(hot,bytes/sizeof(uint4),sums);
                if (evict) sweep<<<blocks,256,0,stream>>>(pressure,512*MiB/sizeof(uint4),sums);
                CHECK(cudaEventRecord(start,stream));
                sweep<<<blocks,256,0,stream>>>(hot,bytes/sizeof(uint4),sums);
                CHECK(cudaEventRecord(end,stream));
                CHECK(cudaEventSynchronize(end));
                float ms;
                CHECK(cudaEventElapsedTime(&ms,start,end));
                if (!(ms > 0)) return 5;
                if (!rep) continue;
                times.push_back(ms*1000.);
                raw.push_back(times.back());
            }
            double gbps = bytes / median(times) / 1000.;
            row[evict ? "after_pressure_us" : "warm_us"] = raw;
            row[evict ? "after_pressure_gbps" : "warm_gbps"] = gbps;
            if (!evict) baseline = gbps;
            else row["retention"] = gbps / baseline;
        }
        apw.push_back(row);
        cudaStreamAttrValue normal{};
        CHECK(cudaStreamSetAttribute(stream,cudaStreamAttributeAccessPolicyWindow,&normal));
        CHECK(cudaCtxResetPersistingL2Cache());
    }
    CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,saved));
    root["access_policy_window"] = apw;
    root.write_to_file(argv[2]);
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaFree(hot));
    CHECK(cudaFree(pressure));
    CHECK(cudaFree(sums));
    CHECK(cudaFree(results));
}
