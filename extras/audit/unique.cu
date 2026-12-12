// Reproduce 0547 grid/loop counts while ensuring private words across all CTAs and iterations.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <random>
#include <vector>
#define RT(x)                                                                                      \
    do {                                                                                           \
        auto rc = (x);                                                                             \
        if (rc != cudaSuccess) {                                                                   \
            fprintf(stderr, "line %d %s: %s\n", __LINE__, #x, cudaGetErrorString(rc));             \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)
using U = unsigned;
constexpr U MASK = (1u << 30) - 1;
enum Layout { DIST = 0, COAL = 1, SCOPE = 2, HOT64 = 3, HOT1 = 4 };
enum Operation {
    RED = 0,
    FLOAT = 1,
    REL_GPU = 2,
    REL_CTA = 3,
    REL_CLUSTER = 4,
    REL_SYS = 5,
    AR_CTA = 6,
    AR_CLUSTER = 7,
    AR_GPU = 8,
    AR_SYS = 9,
    R_CTA = 10,
    R_CLUSTER = 11,
    R_SYS = 12,
    RELEASE_CTA = 13,
    RELEASE_CLUSTER = 14,
    RELEASE_GPU = 15,
    RELEASE_SYS = 16
};
#define ATOM(s) asm volatile("atom." s ".global.add.u32 %0, [%1], 1;" : "=r"(r) : "l"(a) : "memory")
#define REDUCE(s) asm volatile("red." s ".global.add.u32 [%0], 1;" ::"l"(a) : "memory")
template <int OP> __device__ __forceinline__ U update(U *a) {
    U r = 0;
    if constexpr (OP == RED)
        REDUCE("relaxed.gpu");
    if constexpr (OP == FLOAT)
        asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(a), "f"(1.f) : "memory");
    if constexpr (OP == REL_GPU)
        ATOM("relaxed.gpu");
    if constexpr (OP == REL_CTA)
        ATOM("relaxed.cta");
    if constexpr (OP == REL_CLUSTER)
        ATOM("relaxed.cluster");
    if constexpr (OP == REL_SYS)
        ATOM("relaxed.sys");
    if constexpr (OP == AR_GPU)
        ATOM("acq_rel.gpu");
    if constexpr (OP == AR_CTA)
        ATOM("acq_rel.cta");
    if constexpr (OP == AR_CLUSTER)
        ATOM("acq_rel.cluster");
    if constexpr (OP == AR_SYS)
        ATOM("acq_rel.sys");
    if constexpr (OP == R_CTA)
        REDUCE("relaxed.cta");
    if constexpr (OP == R_CLUSTER)
        REDUCE("relaxed.cluster");
    if constexpr (OP == R_SYS)
        REDUCE("relaxed.sys");
    if constexpr (OP == RELEASE_CTA)
        REDUCE("release.cta");
    if constexpr (OP == RELEASE_CLUSTER)
        REDUCE("release.cluster");
    if constexpr (OP == RELEASE_GPU)
        REDUCE("release.gpu");
    if constexpr (OP == RELEASE_SYS)
        REDUCE("release.sys");
    return r;
}

template <int L, int OP> __global__ void measure(U *base, U *sink, U loops) {
    U tid = blockIdx.x * blockDim.x + threadIdx.x, step = blockDim.x * gridDim.x;
    U acc = 0;
    for (U i = 0; i < loops; i++) {
        U logical = tid + i * step;
        U idx = logical;
        if constexpr (L == DIST)
            idx = (logical * 37u * 64u + (tid & 31u)) & MASK;
        if constexpr (L == SCOPE)
            idx = (logical * 37u * 32u) & MASK;
        if constexpr (L == HOT64)
            idx = ((tid + i) & 63u) * 32u;
        if constexpr (L == HOT1)
            idx = 0;
        acc |= update<OP>(base + idx);
    }
    if constexpr (OP >= REL_GPU && OP <= AR_SYS)
        sink[tid] = acc;
}
// Independent reference uses 64-bit arithmetic and modulo, no reliance on uint32 wrap.
__global__ void verify(U *base, U *sink, U *bad, U ops, U threads, U layout, U op) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ops)
        return;
    uint64_t idx = i;
    if (layout == DIST)
        idx = (uint64_t(i) * 37 * 64 + i % 32) % (1ull << 30);
    if (layout == SCOPE)
        idx = (uint64_t(i) * 37 * 32) % (1ull << 30);
    U expected = op == FLOAT ? 0x3f800000u : 1u;
    if (layout == HOT64) {
        if (i >= 64)
            return;
        idx = i * 32;
        expected = ops / 64;
    }
    if (layout == HOT1) {
        if (i)
            return;
        idx = 0;
        expected = ops;
    }
    if (base[idx] != expected)
        atomicAdd(bad, 1u);
    if (layout < HOT64 && i < threads && op >= REL_GPU && op <= AR_SYS && sink[i] != 0)
        atomicAdd(bad + 1, 1u);
}

struct Test {
    const char *name;
    int layout, op, blocks, threads, loops;
    void (*launch)(U *, U *, int, int, int);
};
template <int L, int OP> void start(U *base, U *sink, int b, int t, int n) {
    measure<L, OP><<<b, t>>>(base, sink, n);
}
#define TEST(name, layout, op, blocks, threads, loops)                                             \
    { name, layout, op, blocks, threads, loops, start<layout, op> }
#define S(name, op) TEST(name, SCOPE, op, sm * 4, 256, 32)
int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    int gpu = atoi(argv[1]), count;
    RT(cudaGetDeviceCount(&count));
    if (count != 1 || gpu < 0 || gpu > 7)
        return 2;
    RT(cudaSetDevice(0));
    cudaDeviceProp p;
    RT(cudaGetDeviceProperties(&p, 0));
    int sm = p.multiProcessorCount;
    if (sm != 148 || p.major != 10 || p.minor != 3)
        return 3;
    fprintf(stderr, "gpu=%d,uuid=GPU-", gpu);
    for (int i = 0; i < 16; i++) {
        if (i == 4 || i == 6 || i == 8 || i == 10)
            fputc('-', stderr);
        fprintf(stderr, "%02x", (unsigned char)p.uuid.bytes[i]);
    }
    fprintf(stderr, ",sm=%d,l2=%d\n", sm, p.l2CacheSize);
    std::vector<Test> tests{TEST("dist_red", DIST, RED, sm * 4, 256, 64),
                            TEST("dist_atom", DIST, REL_GPU, sm * 4, 256, 64),
                            TEST("dist_red_f32", DIST, FLOAT, sm * 4, 256, 64),
                            TEST("coalesced_red", COAL, RED, sm * 4, 256, 64),
                            TEST("buckets64_red", HOT64, RED, sm, 128, 32),
                            TEST("hot1_atom", HOT1, REL_GPU, sm, 128, 8),
                            TEST("dist_small_red", DIST, RED, sm, 128, 32),
                            S("atom.relaxed.cta", REL_CTA),
                            S("atom.relaxed.cluster", REL_CLUSTER),
                            S("atom.relaxed.gpu", REL_GPU),
                            S("atom.relaxed.sys", REL_SYS),
                            S("atom.acq_rel.cta", AR_CTA),
                            S("atom.acq_rel.cluster", AR_CLUSTER),
                            S("atom.acq_rel.gpu", AR_GPU),
                            S("atom.acq_rel.sys", AR_SYS),
                            S("red.relaxed.cta", R_CTA),
                            S("red.relaxed.cluster", R_CLUSTER),
                            S("red.relaxed.gpu", RED),
                            S("red.relaxed.sys", R_SYS),
                            S("red.release.cta", RELEASE_CTA),
                            S("red.release.cluster", RELEASE_CLUSTER),
                            S("red.release.gpu", RELEASE_GPU),
                            S("red.release.sys", RELEASE_SYS)};
    U *base, *sink, *bad;
    RT(cudaMalloc(&base, 1ull << 32));
    RT(cudaMalloc(&sink, sm * 4 * 256 * 4));
    RT(cudaMalloc(&bad, 8));
    cudaEvent_t a, b;
    RT(cudaEventCreate(&a));
    RT(cudaEventCreate(&b));
    std::mt19937 rng(38712 + gpu);
    puts("gpu,trial,position,case_name,layout,op,blocks,threads,loops,ops,unique_words,ms,Gops,"
         "errors,return_errors,end_ns");
    for (int r = -3; r < 21; r++) {
        std::shuffle(tests.begin(), tests.end(), rng);
        int pos = 0;
        for (auto x : tests) {
            U threads = x.blocks * x.threads, ops = threads * x.loops;
            U distinct = x.layout == HOT64 ? 64 : (x.layout == HOT1 ? 1 : ops);
            if ((x.layout == DIST && ops > (1u << 24)) || (x.layout == SCOPE && ops > (1u << 25)))
                return 4;
            RT(cudaMemset(base, 0, 1ull << 32));
            RT(cudaMemset(sink, 0xff, threads * 4));
            RT(cudaMemset(bad, 0, 8));
            RT(cudaEventRecord(a));
            x.launch(base, sink, x.blocks, x.threads, x.loops);
            RT(cudaEventRecord(b));
            RT(cudaGetLastError());
            RT(cudaEventSynchronize(b));
            float ms;
            RT(cudaEventElapsedTime(&ms, a, b));
            auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::system_clock::now().time_since_epoch())
                          .count();
            verify<<<(distinct + 255) / 256, 256>>>(base, sink, bad, ops, threads, x.layout, x.op);
            RT(cudaGetLastError());
            U e[2];
            RT(cudaMemcpy(e, bad, 8, cudaMemcpyDeviceToHost));
            printf("%d,%d,%d,%s,%d,%d,%d,%d,%d,%u,%u,%.9f,%.9f,%u,%u,%lld\n", gpu, r, pos++, x.name,
                   x.layout, x.op, x.blocks, x.threads, x.loops, ops, distinct, ms,
                   double(ops) / ms / 1e6, e[0], e[1], (long long)ns);
            if (e[0] || e[1] || !(ms > 0))
                return 5;
        }
        fflush(stdout);
    }
    fprintf(stderr, "PASS\n");
}
