#include "common.cuh"
#include <string>
constexpr ull MB = 1ull << 20, chunk = 16 * MB, span = 250ull << 30;
constexpr int N = 128000, segments = span / chunk, epochs = 6;
struct Row {
    ull cycles, ns, last;
    unsigned smid;
};
__device__ __forceinline__ ull cg(const ull *p) {
    ull v;
    asm volatile("ld.global.cg.u64 %0,[%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__global__ void setup(ull *data, ull *where, ull *next, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        data[where[i]] = next[i];
}
__global__ void check(ull *data, ull *where, ull *next, int n, unsigned *bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && cg(data + where[i]) != next[i])
        atomicAdd(bad, 1);
}
__global__ void disrupt(ull *data, ull *dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ull x = 0;
    for (int j = i; j < 512 * 1024 * 1024 / 8; j += gridDim.x * blockDim.x)
        x += cg(data + j);
    dst[i] = x;
}
__global__ void chase(ull *data, int count, Row *out, ull first) {
    if (sm() != 0 || threadIdx.x)
        return;
    ull pos = first;
#pragma unroll 1
    for (int pass = 0; pass < epochs; pass++) {
        ull n0 = stamp(), c0 = tick();
#pragma unroll 1
        for (int rep = 0; rep < count / 32; rep++) {
#pragma unroll
            for (int k = 0; k < 32; k++)
                pos = cg(data + pos);
        }
        asm volatile("{.reg .pred p;setp.ne.u64 p,%0,0;@p trap;}" ::"l"(pos ^ first) : "memory");
        ull c1 = tick(), n1 = stamp();
        out[pass] = {c1 - c0, n1 - n0, pos, sm()};
    }
}
struct VMM {
    CUdeviceptr va;
    CUmemGenericAllocationHandle handle;
    ull *create() {
        CUmemAllocationProp d{};
        d.location = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
        d.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        CUmemAccessDesc a{};
        a.location = d.location;
        a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        size_t gran;
        DRV(cuMemGetAllocationGranularity(&gran, &d, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        NEED(chunk % gran == 0);
        DRV(cuMemAddressReserve(&va, span, chunk, 0, 0));
        DRV(cuMemCreate(&handle, chunk, &d, 0));
        fprintf(stderr, "VMM granule=%zu VA=%llx allocate=%llu maps=%d\n", gran, va, chunk, segments);
        for (int j = 0; j < segments; j++)
            DRV(cuMemMap(va + j * chunk, chunk, 0, handle, 0));
        DRV(cuMemSetAccess(va, span, &a, 1));
        return (ull *)va;
    }
    void clear() {
        for (int j = 0; j < segments; j++)
            DRV(cuMemUnmap(va + j * chunk, chunk));
        DRV(cuMemRelease(handle));
        DRV(cuMemAddressFree(va, span));
    }
};
struct Case {
    int kind, pages, spacing, order, seed;
};
vector<int> link(const Case &x, int n) {
    vector<int> next(n);
    std::iota(next.begin(), next.end(), 0);
    if (x.order == 0) {
        ull base = 0x9e3779b97f4a7c15ull ^ (size_t(n) * 2654435761ull + (2ull << 20));
        std::mt19937_64 rng(base ^ (size_t(n) * 0xbf58476d1ce4e5b9ull) ^ ull(x.seed));
        for (size_t i = n - 1; i > 0; i--) {
            std::uniform_int_distribution<size_t> dist(0, i - 1);
            std::swap(next[i], next[dist(rng)]);
        }
    } else if (x.order == 1)
        std::rotate(next.begin(), next.begin() + 1, next.end());
    else {
        vector<int> v;
        for (int k = 0; k < x.pages; k++)
            for (int i = k; i < n; i += x.pages)
                v.push_back(i);
        for (int i = 0; i < n; i++)
            next[v[i]] = v[(i + 1) % n];
    }
    int start = 0;
    for (int i = 0; i < n; i++) {
        start = next[start];
        NEED((start == 0) == (i == n - 1));
    }
    return next;
}

// Preserve 32-way unroll, shared drain, one-hop indexing and timer order.
__global__ void replay(ull *data, int count, Row *out, int want) {
    if ((want >= 0 && sm() != want) || threadIdx.x)
        return;
    ull pos = 0;
    __syncwarp(1);
    ull t0 = stamp(), c0 = tick();
#pragma unroll 1
    for (int rep = 0; rep < count / 32; rep++) {
#pragma unroll
        for (int k = 0; k < 32; k++)
            pos = cg(data + pos);
    }
    __shared__ volatile ull wait;
    wait = pos;
    __syncwarp(1);
    ull c1 = tick(), t1 = stamp();
    *out = {c1 - c0, t1 - t0, wait, sm()};
}
__global__ void which(int *ids) {
    if (!threadIdx.x)
        ids[blockIdx.x] = sm();
}
void measure_placement() {
    auto w = alloc<ull>(N), nx = alloc<ull>(N), bad = alloc<ull>(1);
    auto res = alloc<Row>(1);
    auto ids = alloc<int>(NSM);
    auto ptr = alloc<ull>(span / 8);
    allow(which, 32);
    allow(replay, 32);
    run(which, 32, ids);
    auto smids = get(ids, NSM);
    std::sort(smids.begin(), smids.end());
    NEED(std::set<int>(smids.begin(), smids.end()).size() == NSM);
    FILE *f = csv("raw.csv", "slots,launch,want,smid,sample,cycles,ns,last,event_ms");
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0));
    CU(cudaEventCreate(&e1));
    for (int n : {32768, 65536, 98304, 128000}) {
        auto next = link({0, n, 0, 0, 0}, n);
        vector<ull> addr(n), dest(n);
        for (int i = 0; i < n; i++)
            addr[i] = ull(i) * 2 * MB / 8 + (i % 32) * 16;
        for (int i = 0; i < n; i++)
            dest[i] = addr[next[i]];
        put(w, addr);
        put(nx, dest);
        setup<<<n / 256, 256>>>(ptr, w, nx, n);
        CU(cudaMemset(bad, 0, 8));
        check<<<n / 256, 256>>>(ptr, w, nx, n, (unsigned *)bad);
        NEED(get(bad, 1)[0] == 0);
        vector<int> wants{-1};
        for (int j = 0; j < NSM; j += 8)
            wants.push_back(smids[j]);
        for (int target : wants) {
            for (int k = 0; k < (target < 0 ? 16 : 4); k++) {
                CU(cudaMemset(res, 0, sizeof(Row)));
                CU(cudaEventRecord(e0));
                if (target < 0)
                    replay<<<1, 1>>>(ptr, n, res, target);
                else
                    run(replay, 32, ptr, n, res, target);
                CU(cudaEventRecord(e1));
                CU(cudaEventSynchronize(e1));
                auto r = get(res, 1)[0];
                NEED((target < 0 || r.smid == target) && r.last == 0 && r.cycles > 0 && r.ns > 0);
                float ms;
                CU(cudaEventElapsedTime(&ms, e0, e1));
                fprintf(f, "%d,%d,%d,%u,%d,%llu,%llu,%llu,%.7f\n", n, int(target < 0), target, r.smid, k,
                        r.cycles, r.ns, r.last, ms);
            }
        }
        fflush(f);
        fprintf(stderr, "slots %d done\n", n);
    }
    fclose(f);
    CU(cudaFree(ptr));
    fprintf(stderr, "PASS\n");
}

vector<Case> make_cases(int experiment) {
    vector<Case> tests;
    if (experiment == 3) {
        for (int s : {8192, 16384, 20480, 24576, 32768, 40960, 49152, 57344})
            for (int layout : {1, 2, 3, 4})
                for (int seed : {0, 1, 2})
                    tests.push_back({3, s, layout, 0, seed});
        return tests;
    }
    if (experiment == 4) {
        for (int s : {16384, 24576, 32768, 49152})
            for (int layout : {1, 2, 3, 4, 5})
                for (int seed : {1705, 631})
                    tests.push_back({4, s, layout, 0, seed});
        return tests;
    }
    int mode = experiment - 1;
    if (!mode)
        for (int s : {8192, 16384, 32768, 40960, 49152, 57344, 65536, 81920, 98304, 128000})
            tests.push_back({0, s, 0, 0, 0});
    for (int s : {8, 512, 4096, 8192, 16384, 24576, 32768, 36864, 40960, 45056, 49152, 57344, 65536,
                  81920, 98304, 114688, 128000}) {
        for (int seed : {0, 1, 2})
            tests.push_back({mode + 1, s, 0, 0, seed});
        if (s == 8 || s == 8192 || s == 32768 || s == 65536 || s == 98304 || s == 128000) {
            tests.push_back({mode + 1, s, 0, 1, 0});
            tests.push_back({mode + 1, s, 0, 2, 0});
            if (s > 8 && s < 128000)
                for (int seed : {0, 1, 2})
                    tests.push_back({mode + 1, s, 1, 0, seed});
        }
    }
    return tests;
}
int main(int argc, char **argv) {
    NEED(argc == 3);
    NEED(std::string(argv[1]) == "0" || std::string(argv[1]) == "1");
    device(atoi(argv[1]));
    std::string suite = argv[2];
    if (suite == "placement") {
        measure_placement();
        return 0;
    }
    int experiment = suite == "span"     ? 1
                     : suite == "alias"  ? 2
                     : suite == "pairs"  ? 3
                     : suite == "direct" ? 4
                                         : 0;
    NEED(experiment);
    const bool alias = experiment == 2 || experiment == 3;
    auto w = alloc<ull>(N), nx = alloc<ull>(N), canonical = alloc<ull>(N);
    auto bad = alloc<unsigned>(1);
    auto out = alloc<Row>(epochs);
    auto scratch = alloc<ull>(512 * MB / 8), sink = alloc<ull>(2048 * 256);
    CU(cudaMemset(scratch, 42, 512 * MB));
    VMM vm;
    ull *ptr = alias ? vm.create() : alloc<ull>(span / 8);
    fprintf(stderr, "allocation=%p\n", ptr);
    allow(chase, 32);
    FILE *f =
        csv("raw.csv",
            "id,kind,slots,spread,order,seed,nodes,span_B,pass,cycles,ns,smid,last,event_ms,checksum");
    if (experiment == 4)
        NEED(uintptr_t(ptr) % (32 * MB) == 0);
    auto tests = make_cases(experiment);
    std::shuffle(tests.begin(), tests.end(), std::mt19937(54733 + gpu));
    cudaEvent_t begin, end;
    CU(cudaEventCreate(&begin));
    CU(cudaEventCreate(&end));
    int id = 0;
    for (auto x : tests) {
        int n = x.kind ? N : x.pages;
        auto next = link(x, n);
        vector<ull> addr(n), dest(n), physical(n);
        ull highest = 0, digest = 0;
        for (int i = 0; i < n; i++) {
            ull slice = i / 8 % (x.pages / 8);
            // Select the virtual 16 MiB segment without changing the physical line.
            if (x.kind < 3) {
                if (x.spacing)
                    slice = slice * (segments - 1) / (x.pages / 8 - 1);
            } else
                switch (x.spacing) {
                case 1:
                    slice = 2 * slice;
                    break;
                case 2:
                    slice = 4 * (slice / 2) + (slice % 2);
                    break;
                case 3:
                    slice = 4 * (slice / 2) + (slice % 2) + 1;
                    break;
                case 4:
                    slice = 8 * (slice / 4) + (slice % 4);
                    break;
                case 5:
                    slice = 6 * (slice / 3) + (slice % 3);
                    break;
                }
            ull line = ull(i % 8) * 16384 + (((i / 8) * 9719) & 16383);
            ull b = x.kind ? slice * chunk + line * 128 : ull(i) * (2 * MB) + (i % 32) * 128;
            NEED((b % 128) == 0 && b < span);
            addr[i] = b / 8;
            physical[i] = alias ? line * 16 : addr[i];
            highest = std::max(highest, b + 8);
        }
        for (int i = 0; i < n; i++) {
            dest[i] = addr[next[i]];
            digest = digest * 0x9e3779b97f4a7c15ull + next[i];
        }
        NEED(addr[0] == (x.spacing == 3 ? chunk / 8 : 0));
        put(w, addr);
        put(nx, dest);
        put(canonical, physical);
        int grid = (n + 255) / 256;
        setup<<<grid, 256>>>(ptr, w, nx, n);
        CU(cudaDeviceSynchronize());
        CU(cudaMemset(bad, 0, 4));
        check<<<grid, 256>>>(ptr, canonical, nx, n, bad);
        check<<<grid, 256>>>(ptr, w, nx, n, bad);
        NEED(get(bad, 1)[0] == 0);
        CU(cudaMemset(out, 0, epochs * sizeof(Row)));
        disrupt<<<2048, 256>>>(scratch, sink);
        CU(cudaEventRecord(begin));
        run(chase, 32, ptr, n, out, addr[0]);
        CU(cudaEventRecord(end));
        CU(cudaEventSynchronize(end));
        float ms;
        CU(cudaEventElapsedTime(&ms, begin, end));
        auto h = get(out, epochs);
        id++;
        for (int p = 0; p < epochs; p++) {
            auto r = h[p];
            NEED(r.smid == 0 && r.last == addr[0] && r.cycles && r.ns);
            fprintf(f, "%d,%d,%d,%d,%d,%d,%d,%llu,%d,%llu,%llu,%u,%llu,%.7f,%llu\n", id, x.kind, x.pages,
                    x.spacing, x.order, x.seed, n, highest, p, r.cycles, r.ns, r.smid, r.last, ms,
                    digest);
        }
        fflush(f);
        if (id % 10 == 0)
            fprintf(stderr, "done %d/%zu\n", id, tests.size());
    }
    fclose(f);
    if (alias)
        vm.clear();
    else
        CU(cudaFree(ptr));
    fprintf(stderr, "PASS\n");
}
