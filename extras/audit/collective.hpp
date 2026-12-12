#pragma once
// Shared NCCL setup and CUPTI tracing for fixed-address AllReduce experiments.
#include <cuda_runtime.h>
#include <nccl.h>
#include <cupti.h>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <array>
#include <string>
#include <atomic>
namespace audit {
using namespace std;
#define CU(x)                                                                                      \
    do {                                                                                           \
        auto err = (x);                                                                            \
        if (err) {                                                                                 \
            fprintf(stderr, "%d cuda %s\n", __LINE__, cudaGetErrorString(err));                    \
            exit(4);                                                                               \
        }                                                                                          \
    } while (0)
#define NC(x)                                                                                      \
    do {                                                                                           \
        auto err = (x);                                                                            \
        if (err) {                                                                                 \
            fprintf(stderr, "%d nccl %s\n", __LINE__, ncclGetErrorString(err));                    \
            exit(5);                                                                               \
        }                                                                                          \
    } while (0)
#define TR(x)                                                                                      \
    do {                                                                                           \
        auto err = (x);                                                                            \
        if (err) {                                                                                 \
            fprintf(stderr, "%d cupti %d\n", __LINE__, (int)err);                                  \
            exit(6);                                                                               \
        }                                                                                          \
    } while (0)
inline FILE *trace;
inline atomic<int> marker{-1};
inline void CUPTIAPI request(uint8_t **p, size_t *sz, size_t *maxrec) {
    *sz = 1 << 20;
    *p = (uint8_t *)malloc(*sz);
    *maxrec = 0;
    if (!*p)
        std::abort();
}
inline void CUPTIAPI received(CUcontext c, uint32_t s, uint8_t *ptr, size_t cap, size_t valid) {
    CUpti_Activity *a = nullptr;
    while (cuptiActivityGetNextRecord(ptr, valid, &a) == CUPTI_SUCCESS) {
        if (a->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto k = (CUpti_ActivityKernel10 *)a;
            fprintf(trace, "%d,%d,%llu,%llu,%u,%u,%u,%u,\"%s\"\n", marker.load(), k->deviceId,
                    (unsigned long long)k->start, (unsigned long long)k->end, k->correlationId,
                    k->gridX, k->blockX, k->streamId, k->name);
        }
    }
    size_t lost = 0;
    TR(cuptiActivityGetNumDroppedRecords(c, s, &lost));
    if (lost) {
        fprintf(stderr, "lost %zu\n", lost);
        exit(7);
    }
    free(ptr);
}
struct Type {
    const char *name;
    ncclDataType_t dtype;
    int w;
    unsigned a, b, c, expected;
};
inline const vector<Type> types = {
    {"bf16", ncclBfloat16, 2, 0x3f82, 0x3bc0, 0x4000, 0x3f83},
    {"fp16", ncclFloat16, 2, 0x3c02, 0x1200, 0x4000, 0x3c03},
    {"e4m3", ncclFloat8e4m3, 1, 0x3a, 0x1c, 0x28, 0x3b},
    {"e5m2", ncclFloat8e5m2, 1, 0x3e, 0x32, 0x38, 0x3f},
    {"fp32", ncclFloat32, 4, 0x3f800002, 0x33c00000, 0x40000000, 0x3f800003}};
using Byte = unsigned char;

// Keep device addresses fixed across the initial, modified and restored calls.
// Flush only after all ranks have completed, so each trace row retains its call ID.
class Collective {
    const int n;
    vector<cudaStream_t> s;
    vector<ncclComm_t> comm;

  public:
    vector<void *> a, b;
    Collective(int ranks, int top, const string &dir) : n(ranks), s(n), comm(n), a(n), b(n) {
        trace = fopen((dir + "/kernels.csv").c_str(), "w");
        if (!trace)
            exit(2);
        fprintf(trace, "call,gpu,begin_ns,end_ns,corr,grid,block,stream,kernel\n");
        TR(cuptiActivityRegisterCallbacks(request, received));
        TR(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
        int v = 0;
        NC(ncclGetVersion(&v));
        fprintf(stderr, "nccl=%d\n", v);
        int count;
        CU(cudaGetDeviceCount(&count));
        if (count != n) {
            fprintf(stderr, "Expected %d visible GPUs, saw %d\n", n, count);
            exit(3);
        }

        NC(ncclCommInitAll(comm.data(), n, nullptr));
        for (int g = 0; g < n; g++) {
            CU(cudaSetDevice(g));
            char pci[64];
            CU(cudaDeviceGetPCIBusId(pci, sizeof pci, g));
            CU(cudaStreamCreateWithFlags(&s[g], cudaStreamNonBlocking));
            CU(cudaMalloc(&a[g], top));
            CU(cudaMalloc(&b[g], top));
            fprintf(stderr, "%d %s in=%p out=%p\n", g, pci, a[g], b[g]);
        }
        TR(cuptiActivityFlushAll(0));
    }
    Collective(const Collective &) = delete;
    Collective &operator=(const Collective &) = delete;
    template <class Input> void sum(int call, int bytes, const Type &t, Input source) {
        marker = call;
        for (int g = 0; g < n; g++) {
            CU(cudaSetDevice(g));
            CU(cudaMemcpy(a[g], source(g).data(), bytes, cudaMemcpyHostToDevice));
            CU(cudaMemset(b[g], 0xff, bytes));
            CU(cudaDeviceSynchronize());
        }
        NC(ncclGroupStart());
        for (int g = 0; g < n; g++) {
            CU(cudaSetDevice(g));
            NC(ncclAllReduce(a[g], b[g], bytes / t.w, t.dtype, ncclSum, comm[g], s[g]));
        }
        NC(ncclGroupEnd());
        for (int g = 0; g < n; g++) {
            CU(cudaSetDevice(g));
            CU(cudaStreamSynchronize(s[g]));
        }
        TR(cuptiActivityFlushAll(0));
        fflush(trace);
    }
    ~Collective() {
        marker = -2;
        for (int g = 0; g < n; g++) {
            CU(cudaSetDevice(g));
            NC(ncclCommDestroy(comm[g]));
            CU(cudaFree(a[g]));
            CU(cudaFree(b[g]));
            CU(cudaStreamDestroy(s[g]));
        }
        TR(cuptiActivityFlushAll(0));
        TR(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));

        fclose(trace);
    }
};
} // namespace audit
