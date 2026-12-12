#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_runtime.h>
#include <numeric>
#include <random>
#include <set>
#include <vector>
using std::vector;
using ull = unsigned long long;
constexpr int NSM = 148, M = 1 << 20, SS = 128 << 10;
#define NEED(x)                                                                                         \
    do {                                                                                                \
        if (!(x)) {                                                                                     \
            fprintf(stderr, "line %d failed %s\n", __LINE__, #x);                                       \
            exit(2);                                                                                    \
        }                                                                                               \
    } while (0)
#define CU(x)                                                                                           \
    do {                                                                                                \
        auto e_ = (x);                                                                                  \
        if (e_ != cudaSuccess) {                                                                        \
            fprintf(stderr, "CUDA %d %s %s\n", __LINE__, #x, cudaGetErrorString(e_));                   \
            exit(3);                                                                                    \
        }                                                                                               \
    } while (0)
#define DRV(x)                                                                                          \
    do {                                                                                                \
        auto e_ = (x);                                                                                  \
        if (e_ != CUDA_SUCCESS) {                                                                       \
            fprintf(stderr, "Driver %d %s %d\n", __LINE__, #x, e_);                                     \
            exit(4);                                                                                    \
        }                                                                                               \
    } while (0)
template <class T> T *alloc(size_t n) {
    T *p;
    CU(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
template <class T> vector<T> get(T *d, size_t n) {
    vector<T> h(n);
    CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
template <class T> void put(T *d, const vector<T> &v) {
    CU(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}
FILE *csv(const char *name, const char *head) {
    FILE *f = fopen(name, "wx");
    NEED(f);
    fprintf(f, "%s\n", head);
    return f;
}
template <class K> void allow(K k, int threads) {
    CU(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SS));
    int a;
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, k, threads, SS));
    NEED(a == 1);
}
template <class K, class... A> void run(K k, int t, A... args) {
    void *p[] = {(void *)&args...};
    CU(cudaLaunchCooperativeKernel((void *)k, dim3(NSM), dim3(t), p, SS));
}
__device__ inline unsigned sm() {
    unsigned x;
    asm volatile("mov.u32 %0,%%smid;" : "=r"(x));
    return x;
}
__device__ inline ull stamp() {
    ull x;
    asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(x)::"memory");
    return x;
}
__device__ inline ull tick() {
    ull x;
    asm volatile("mov.u64 %0,%%clock64;" : "=l"(x)::"memory");
    return x;
}
static int gpu;
static char pci[64];
void device(int ordinal) {
    int n;
    CU(cudaGetDeviceCount(&n));
    NEED(n == 1);
    gpu = ordinal;
    CU(cudaSetDevice(0));
    cudaDeviceProp p;
    CU(cudaGetDeviceProperties(&p, 0));
    NEED(p.multiProcessorCount == NSM && p.cooperativeLaunch);
    CU(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
    fprintf(stderr, "gpu=%d pci=%s name=%s\n", gpu, pci, p.name);
}
