#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(err));                \
        exit(EXIT_FAILURE);                                                  \
    }                                                                        \
} while (0)

#define CUBLAS_CHECK(call) do {                                              \
    cublasStatus_t st = (call);                                              \
    if (st != CUBLAS_STATUS_SUCCESS) {                                       \
        fprintf(stderr, "cuBLASLt error at %s:%d: status=%d\n",              \
                __FILE__, __LINE__, (int)st);                                \
        exit(EXIT_FAILURE);                                                  \
    }                                                                        \
} while (0)

__global__ void hbm_copy_kernel(const float4* __restrict__ src,
                                float4* __restrict__ dst,
                                size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = src[i];
    }
}

void bench_hbm_bandwidth(const cudaDeviceProp& prop) {
    printf("\n=== 1. HBM Streaming Bandwidth (1GB Read + 1GB Write, decimal TB/s) ===\n");
    const size_t bytes = 1ULL << 30; // 1 GiB per buffer -> 2 GiB total traffic
    const size_t n = bytes / sizeof(float4);
    float4 *d_src = nullptr, *d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    CUDA_CHECK(cudaMemset(d_src, 1, bytes));
    CUDA_CHECK(cudaMemset(d_dst, 0, bytes));

    int threads = 256;
    int blocks = prop.multiProcessorCount * 32;

    for (int i = 0; i < 5; ++i) {
        hbm_copy_kernel<<<blocks, threads>>>(d_src, d_dst, n);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const int iters = 30;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        hbm_copy_kernel<<<blocks, threads>>>(d_src, d_dst, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double avg_s = (ms / iters) * 1e-3;
    double tbps = (2.0 * (double)bytes) / avg_s / 1e12;
    printf("Avg time: %.3f ms | Effective HBM BW: %.3f TB/s\n", ms / iters, tbps);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
}

void bench_gemm_case(cublasLtHandle_t lt, void* workspace, size_t ws_size,
                     int M, int N, int K, bool use_fp8) {
    cudaDataType_t abType = use_fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    cudaDataType_t cdType = CUDA_R_16BF;
    size_t abBytes = use_fp8 ? 1 : 2;
    size_t cdBytes = 2;

    void *dA = nullptr, *dB = nullptr, *dD = nullptr;
    float *d_scale = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, (size_t)K * N * abBytes));
    CUDA_CHECK(cudaMalloc(&dB, (size_t)K * M * abBytes));
    CUDA_CHECK(cudaMalloc(&dD, (size_t)N * M * cdBytes));
    CUDA_CHECK(cudaMemset(dA, 0x3c, (size_t)K * N * abBytes));
    CUDA_CHECK(cudaMemset(dB, 0x3c, (size_t)K * M * abBytes));
    CUDA_CHECK(cudaMemset(dD, 0, (size_t)N * M * cdBytes));

    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t Adesc = nullptr, Bdesc = nullptr, Ddesc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasOperation_t transB = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));

    if (use_fp8) {
        CUDA_CHECK(cudaMalloc(&d_scale, sizeof(float)));
        float one = 1.0f;
        CUDA_CHECK(cudaMemcpy(d_scale, &one, sizeof(float), cudaMemcpyHostToDevice));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale, sizeof(d_scale)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale, sizeof(d_scale)));
    }

    // Col-major: op(A)[N,K] * op(B)[K,M] = D[N,M]  (equivalent to Row-major [M,K] * [N,K]^T = [M,N])
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Adesc, abType, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Bdesc, abType, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Ddesc, cdType, N, M, N));

    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)));

    cublasLtMatmulHeuristicResult_t heuristic;
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        lt, opDesc, Adesc, Bdesc, Ddesc, Ddesc, pref, 1, &heuristic, &returned);

    const char* dtype_str = use_fp8 ? "FP8 " : "BF16";
    if (st != CUBLAS_STATUS_SUCCESS || returned == 0) {
        printf("%-4s | M=%5d N=%5d K=%5d | SKIP (no heuristic / alignment)\n", dtype_str, M, N, K);
    } else {
        float alpha = 1.0f, beta = 0.0f;
        for (int i = 0; i < 10; ++i) {
            CUBLAS_CHECK(cublasLtMatmul(lt, opDesc, &alpha, dA, Adesc, dB, Bdesc,
                                        &beta, dD, Ddesc, dD, Ddesc,
                                        &heuristic.algo, workspace, ws_size, 0));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        const int iters = (M <= 64) ? 200 : 50;

        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < iters; ++i) {
            CUBLAS_CHECK(cublasLtMatmul(lt, opDesc, &alpha, dA, Adesc, dB, Bdesc,
                                        &beta, dD, Ddesc, dD, Ddesc,
                                        &heuristic.algo, workspace, ws_size, 0));
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        double avg_us = (ms * 1000.0) / iters;
        double flops = 2.0 * (double)M * N * K;
        double tflops = flops / (avg_us * 1e-6) / 1e12;
        double traffic = (double)M * K * abBytes + (double)N * K * abBytes + (double)M * N * cdBytes;
        double bw_tbps = traffic / (avg_us * 1e-6) / 1e12;

        printf("%-4s | M=%5d N=%5d K=%5d | %8.2f us | %8.2f TFLOPS | %6.3f TB/s\n",
               dtype_str, M, N, K, avg_us, tflops, bw_tbps);

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Ddesc);
    cublasLtMatmulDescDestroy(opDesc);
    if (d_scale) cudaFree(d_scale);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dD);
}

void bench_gemm_roofline() {
    printf("\n=== 2. cuBLASLt GEMM Roofline (BF16 & FP8-E4M3 -> BF16) ===\n");
    cublasLtHandle_t lt;
    CUBLAS_CHECK(cublasLtCreate(&lt));
    size_t ws_size = 64ULL << 20; // 64 MiB workspace
    void* workspace = nullptr;
    CUDA_CHECK(cudaMalloc(&workspace, ws_size));

    struct Shape { int N, K; const char* tag; };
    std::vector<Shape> shapes = {
        {4096, 4096, "Attn Proj (4096x4096)"},
        {3072, 4096, "MoE Gate+Up (3072x4096)"},
        {8192, 8192, "Peak Compute (8192x8192)"}
    };
    std::vector<int> ms = {1, 4, 16, 64, 512, 2048, 8192};

    for (auto& s : shapes) {
        printf("\n-- %s --\n", s.tag);
        for (int M : ms) bench_gemm_case(lt, workspace, ws_size, M, s.N, s.K, false);
        for (int M : ms) bench_gemm_case(lt, workspace, ws_size, M, s.N, s.K, true);
    }

    CUDA_CHECK(cudaFree(workspace));
    CUBLAS_CHECK(cublasLtDestroy(lt));
}

void bench_p2p_comm() {
    int n_dev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n_dev));
    printf("\n=== 3. Multi-GPU P2P NVLink/NVSwitch Baseline (%d GPUs) ===\n", n_dev);
    if (n_dev < 2) {
        printf("Less than 2 GPUs detected, skipping P2P benchmark.\n");
        return;
    }

    for (int i = 0; i < n_dev; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        for (int j = 0; j < n_dev; ++j) {
            if (i == j) continue;
            int can_access = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, i, j));
            if (can_access) {
                cudaError_t err = cudaDeviceEnablePeerAccess(j, 0);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                    CUDA_CHECK(err);
                }
                cudaGetLastError();
            }
        }
    }

    const size_t small_bytes = 4096;        // 4 KB for latency alpha
    const size_t large_bytes = 256ULL << 20; // 256 MiB for steady bandwidth beta
    std::vector<void*> bufs(n_dev, nullptr);
    std::vector<cudaStream_t> streams(n_dev);

    for (int i = 0; i < n_dev; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        CUDA_CHECK(cudaMalloc(&bufs[i], large_bytes));
        CUDA_CHECK(cudaMemset(bufs[i], i + 1, large_bytes));
        CUDA_CHECK(cudaStreamCreate(&streams[i]));
    }

    // 3a. Pairwise GPU 0 -> GPU 1 Latency (4 KB) & Unidirectional BW (256 MiB)
    CUDA_CHECK(cudaSetDevice(0));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < 20; ++i)
        CUDA_CHECK(cudaMemcpyPeerAsync(bufs[1], 1, bufs[0], 0, small_bytes, streams[0]));
    CUDA_CHECK(cudaStreamSynchronize(streams[0]));

    CUDA_CHECK(cudaEventRecord(start, streams[0]));
    for (int i = 0; i < 200; ++i)
        CUDA_CHECK(cudaMemcpyPeerAsync(bufs[1], 1, bufs[0], 0, small_bytes, streams[0]));
    CUDA_CHECK(cudaEventRecord(stop, streams[0]));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("P2P GPU0->GPU1  4KB Latency  : %.2f us\n", (ms * 1000.0) / 200.0);

    for (int i = 0; i < 5; ++i)
        CUDA_CHECK(cudaMemcpyPeerAsync(bufs[1], 1, bufs[0], 0, large_bytes, streams[0]));
    CUDA_CHECK(cudaStreamSynchronize(streams[0]));

    CUDA_CHECK(cudaEventRecord(start, streams[0]));
    for (int i = 0; i < 20; ++i)
        CUDA_CHECK(cudaMemcpyPeerAsync(bufs[1], 1, bufs[0], 0, large_bytes, streams[0]));
    CUDA_CHECK(cudaEventRecord(stop, streams[0]));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("P2P GPU0->GPU1  256MB Uni-BW : %.2f GB/s\n", (double)large_bytes / ((ms / 20.0) * 1e-3) / 1e9);

    // 3b. Pairwise GPU 0 <-> GPU 1 Bidirectional BW
    for (int i = 0; i < 5; ++i) {
        CUDA_CHECK(cudaMemcpyPeerAsync(bufs[1], 1, bufs[0], 0, large_bytes, streams[0]));
        CUDA_CHECK(cudaMemcpyPeerAsync(bufs[0], 0, bufs[1], 1, large_bytes, streams[1]));
    }
    for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaStreamSynchronize(streams[i]));

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaEventRecord(start, streams[0]));
    for (int i = 0; i < 20; ++i) {
        CUDA_CHECK(cudaMemcpyPeerAsync(bufs[1], 1, bufs[0], 0, large_bytes, streams[0]));
        CUDA_CHECK(cudaMemcpyPeerAsync(bufs[0], 0, bufs[1], 1, large_bytes, streams[1]));
    }
    CUDA_CHECK(cudaStreamSynchronize(streams[1]));
    CUDA_CHECK(cudaEventRecord(stop, streams[0]));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("P2P GPU0<->GPU1 256MB Bi-BW  : %.2f GB/s (total both dirs)\n",
           (2.0 * (double)large_bytes) / ((ms / 20.0) * 1e-3) / 1e9);

    // 3c. Full-Ring Simultaneous (i -> (i+1)%N) under NVSwitch load
    for (int r = 0; r < 5; ++r) {
        for (int i = 0; i < n_dev; ++i) {
            int dst = (i + 1) % n_dev;
            CUDA_CHECK(cudaSetDevice(i));
            CUDA_CHECK(cudaMemcpyPeerAsync(bufs[dst], dst, bufs[i], i, large_bytes, streams[i]));
        }
    }
    for (int i = 0; i < n_dev; ++i) CUDA_CHECK(cudaStreamSynchronize(streams[i]));

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaEventRecord(start, 0));
    for (int r = 0; r < 20; ++r) {
        for (int i = 0; i < n_dev; ++i) {
            int dst = (i + 1) % n_dev;
            CUDA_CHECK(cudaSetDevice(i));
            CUDA_CHECK(cudaMemcpyPeerAsync(bufs[dst], dst, bufs[i], i, large_bytes, streams[i]));
        }
    }
    for (int i = 0; i < n_dev; ++i) CUDA_CHECK(cudaStreamSynchronize(streams[i]));
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double per_gpu_gbps = (double)large_bytes / ((ms / 20.0) * 1e-3) / 1e9;
    printf("%d-GPU Ring 256MB Per-GPU BW : %.2f GB/s (Aggregate: %.2f GB/s)\n",
           n_dev, per_gpu_gbps, per_gpu_gbps * n_dev);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    for (int i = 0; i < n_dev; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
        CUDA_CHECK(cudaFree(bufs[i]));
    }
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device 0: %s | Compute Cap: %d.%d | SMs: %d | HBM: %.1f GiB\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1ULL << 30));

    bench_hbm_bandwidth(prop);
    bench_gemm_roofline();
    bench_p2p_comm();
    return 0;
}
