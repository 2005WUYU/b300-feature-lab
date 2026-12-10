#include "02_memory/memory_bench.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace gpucalib {
namespace memory {

namespace {

// ============================================================================
// 1. Convolution im2col / Implicit GEMM Sliding-Window Probes (NHWC FP16)
// ============================================================================

__global__ void probe_im2col_explicit_write_kernel(
    const uint16_t* __restrict__ input_nhwc, uint16_t* __restrict__ col_out,
    int N, int H, int W, int C, int H_out, int W_out,
    int Kh, int Kw, int stride, int dilation) {
    const size_t total_out_elems =
        static_cast<size_t>(N) * H_out * W_out * Kh * Kw * C;
    const size_t idx = hal::global_thread_id();
    const size_t step = hal::total_grid_threads();
    const int rsc = Kh * Kw * C;

    for (size_t linear = idx; linear < total_out_elems; linear += step) {
        const int c = static_cast<int>(linear % C);
        size_t tmp = linear / C;
        const int kw = static_cast<int>(tmp % Kw);
        tmp /= Kw;
        const int kh = static_cast<int>(tmp % Kh);
        tmp /= Kh;
        const int w_out = static_cast<int>(tmp % W_out);
        tmp /= W_out;
        const int h_out = static_cast<int>(tmp % H_out);
        const int n = static_cast<int>(tmp / H_out);

        const int h_in = h_out * stride + kh * dilation - (Kh / 2) * dilation;
        const int w_in = w_out * stride + kw * dilation - (Kw / 2) * dilation;

        uint16_t val = 0;
        if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
            const size_t in_off = ((static_cast<size_t>(n) * H + h_in) * W + w_in) * C + c;
            val = hal::ld_global_nc_u16(input_nhwc + in_off);
        }
        const size_t out_row = (static_cast<size_t>(n) * H_out + h_out) * W_out + w_out;
        const int out_col = (kh * Kw + kw) * C + c;
        col_out[out_row * rsc + out_col] = val;
    }
}

__global__ void probe_im2col_implicit_online_kernel(
    const uint16_t* __restrict__ input_nhwc,
    int N, int H, int W, int C, int H_out, int W_out,
    int Kh, int Kw, int stride, int dilation, uint32_t* sink) {
    const size_t total_patches = static_cast<size_t>(N) * H_out * W_out * C;
    const size_t idx = hal::global_thread_id();
    const size_t step = hal::total_grid_threads();
    uint32_t acc = 0u;

    for (size_t p = idx; p < total_patches; p += step) {
        const int c = static_cast<int>(p % C);
        size_t tmp = p / C;
        const int w_out = static_cast<int>(tmp % W_out);
        tmp /= W_out;
        const int h_out = static_cast<int>(tmp % H_out);
        const int n = static_cast<int>(tmp / H_out);

        for (int kh = 0; kh < Kh; ++kh) {
            const int h_in = h_out * stride + kh * dilation - (Kh / 2) * dilation;
            if (h_in >= 0 && h_in < H) {
                for (int kw = 0; kw < Kw; ++kw) {
                    const int w_in = w_out * stride + kw * dilation - (Kw / 2) * dilation;
                    if (w_in >= 0 && w_in < W) {
                        const size_t in_off = ((static_cast<size_t>(n) * H + h_in) * W + w_in) * C + c;
                        acc ^= static_cast<uint32_t>(hal::ld_global_nc_u16(input_nhwc + in_off));
                    }
                }
            }
        }
    }
    hal::prevent_dce_u32(acc, sink);
}

__global__ void probe_im2col_smem_halo_tile_kernel(
    const uint16_t* __restrict__ input_nhwc,
    int N, int H, int W, int C, int H_out, int W_out,
    int Kh, int Kw, int stride, int dilation, uint32_t* sink) {
    __shared__ uint16_t smem_halo[24 * 24 * 32];

    const int tile_w_idx = blockIdx.x % ((W_out + 7) / 8);
    const int tile_h_idx = (blockIdx.x / ((W_out + 7) / 8)) % ((H_out + 7) / 8);
    const int nc_idx = blockIdx.x / (((W_out + 7) / 8) * ((H_out + 7) / 8));
    const int c_tiles = (C + 31) / 32;
    const int n = nc_idx / c_tiles;
    const int c_base = (nc_idx % c_tiles) * 32;
    if (n >= N) return;

    const int c_len = min(32, C - c_base);
    const int h_out_base = tile_h_idx * 8;
    const int w_out_base = tile_w_idx * 8;
    const int pad_h = (Kh / 2) * dilation;
    const int pad_w = (Kw / 2) * dilation;
    const int h_in_base = h_out_base * stride - pad_h;
    const int w_in_base = w_out_base * stride - pad_w;
    const int halo_h = 7 * stride + (Kh - 1) * dilation + 1;
    const int halo_w = 7 * stride + (Kw - 1) * dilation + 1;

    const int total_halo_elems = halo_h * halo_w * c_len;
    for (int idx = threadIdx.x; idx < total_halo_elems; idx += blockDim.x) {
        const int c_loc = idx % c_len;
        const int t = idx / c_len;
        const int hw = t % halo_w;
        const int hh = t / halo_w;
        const int gh = h_in_base + hh;
        const int gw = w_in_base + hw;
        uint16_t val = 0;
        if (gh >= 0 && gh < H && gw >= 0 && gw < W) {
            const size_t off = ((static_cast<size_t>(n) * H + gh) * W + gw) * C + (c_base + c_loc);
            val = hal::ld_global_cg_u16(input_nhwc + off);
        }
        smem_halo[(hh * halo_w + hw) * 32 + c_loc] = val;
    }
    hal::cta_barrier();

    uint32_t acc = 0u;
    const int out_items = 64 * c_len;
    for (int item = threadIdx.x; item < out_items; item += blockDim.x) {
        const int c_loc = item % c_len;
        const int sp = item / c_len;
        const int lh = sp / 8;
        const int lw = sp % 8;
        if (h_out_base + lh < H_out && w_out_base + lw < W_out) {
            for (int kh = 0; kh < Kh; ++kh) {
                for (int kw = 0; kw < Kw; ++kw) {
                    const int sh = lh * stride + kh * dilation;
                    const int sw = lw * stride + kw * dilation;
                    acc ^= smem_halo[(sh * halo_w + sw) * 32 + c_loc];
                }
            }
        }
    }
    hal::prevent_dce_u32(acc, sink);
}

// ============================================================================
// 2. Upsampling & Downsampling Kernels
// ============================================================================

__global__ void probe_upsample_nearest_kernel(
    const float4* __restrict__ src, float4* __restrict__ dst,
    int H_in, int W_in, int H_out, int W_out, float inv_scale) {
    const size_t idx = hal::global_thread_id();
    const size_t total = static_cast<size_t>(H_out) * W_out;
    const size_t step = hal::total_grid_threads();

    for (size_t i = idx; i < total; i += step) {
        const int yo = static_cast<int>(i / W_out);
        const int xo = static_cast<int>(i % W_out);
        const int yi = min(H_in - 1, static_cast<int>(yo * inv_scale));
        const int xi = min(W_in - 1, static_cast<int>(xo * inv_scale));
        dst[i] = src[static_cast<size_t>(yi) * W_in + xi];
    }
}

__global__ void probe_upsample_bilinear_lsu_kernel(
    const float4* __restrict__ src, float4* __restrict__ dst,
    int H_in, int W_in, int H_out, int W_out, float inv_scale) {
    const size_t idx = hal::global_thread_id();
    const size_t total = static_cast<size_t>(H_out) * W_out;
    const size_t step = hal::total_grid_threads();

    for (size_t i = idx; i < total; i += step) {
        const int yo = static_cast<int>(i / W_out);
        const int xo = static_cast<int>(i % W_out);
        const float fy = (yo + 0.5f) * inv_scale - 0.5f;
        const float fx = (xo + 0.5f) * inv_scale - 0.5f;
        const int y0 = max(0, min(H_in - 1, static_cast<int>(floorf(fy))));
        const int x0 = max(0, min(W_in - 1, static_cast<int>(floorf(fx))));
        const int y1 = min(H_in - 1, y0 + 1);
        const int x1 = min(W_in - 1, x0 + 1);
        const float wy = fy - floorf(fy);
        const float wx = fx - floorf(fx);

        const float4 p00 = src[static_cast<size_t>(y0) * W_in + x0];
        const float4 p01 = src[static_cast<size_t>(y0) * W_in + x1];
        const float4 p10 = src[static_cast<size_t>(y1) * W_in + x0];
        const float4 p11 = src[static_cast<size_t>(y1) * W_in + x1];

        const float w00 = (1.0f - wy) * (1.0f - wx);
        const float w01 = (1.0f - wy) * wx;
        const float w10 = wy * (1.0f - wx);
        const float w11 = wy * wx;

        float4 out_px;
        out_px.x = p00.x * w00 + p01.x * w01 + p10.x * w10 + p11.x * w11;
        out_px.y = p00.y * w00 + p01.y * w01 + p10.y * w10 + p11.y * w11;
        out_px.z = p00.z * w00 + p01.z * w01 + p10.z * w10 + p11.z * w11;
        out_px.w = p00.w * w00 + p01.w * w01 + p10.w * w10 + p11.w * w11;
        dst[i] = out_px;
    }
}

__global__ void probe_upsample_bilinear_smem_kernel(
    const float4* __restrict__ src, float4* __restrict__ dst,
    int H_in, int W_in, int H_out, int W_out, float inv_scale) {
    __shared__ float4 s_patch[20][20];
    const int xo_base = blockIdx.x * 16;
    const int yo_base = blockIdx.y * 16;
    if (xo_base >= W_out || yo_base >= H_out) return;

    const int yi_base = max(0, static_cast<int>(floorf((yo_base + 0.5f) * inv_scale - 0.5f)));
    const int xi_base = max(0, static_cast<int>(floorf((xo_base + 0.5f) * inv_scale - 0.5f)));

    for (int idx = threadIdx.y * blockDim.x + threadIdx.x; idx < 20 * 20; idx += blockDim.x * blockDim.y) {
        const int py = idx / 20;
        const int px = idx % 20;
        const int gy = min(H_in - 1, yi_base + py);
        const int gx = min(W_in - 1, xi_base + px);
        s_patch[py][px] = src[static_cast<size_t>(gy) * W_in + gx];
    }
    hal::cta_barrier();

    const int xo = xo_base + threadIdx.x;
    const int yo = yo_base + threadIdx.y;
    if (xo < W_out && yo < H_out) {
        const float fy = (yo + 0.5f) * inv_scale - 0.5f;
        const float fx = (xo + 0.5f) * inv_scale - 0.5f;
        const int y0 = max(0, min(18, static_cast<int>(floorf(fy)) - yi_base));
        const int x0 = max(0, min(18, static_cast<int>(floorf(fx)) - xi_base));
        const float wy = fy - floorf(fy);
        const float wx = fx - floorf(fx);

        const float4 p00 = s_patch[y0][x0];
        const float4 p01 = s_patch[y0][x0 + 1];
        const float4 p10 = s_patch[y0 + 1][x0];
        const float4 p11 = s_patch[y0 + 1][x0 + 1];

        const float w00 = (1.0f - wy) * (1.0f - wx);
        const float w01 = (1.0f - wy) * wx;
        const float w10 = wy * (1.0f - wx);
        const float w11 = wy * wx;

        float4 out_px;
        out_px.x = p00.x * w00 + p01.x * w01 + p10.x * w10 + p11.x * w11;
        out_px.y = p00.y * w00 + p01.y * w01 + p10.y * w10 + p11.y * w11;
        out_px.z = p00.z * w00 + p01.z * w01 + p10.z * w10 + p11.z * w11;
        out_px.w = p00.w * w00 + p01.w * w01 + p10.w * w10 + p11.w * w11;
        dst[static_cast<size_t>(yo) * W_out + xo] = out_px;
    }
}

#if !CALIB_BACKEND_METAX_MACA
__global__ void probe_upsample_bilinear_tex2d_kernel(
    cudaTextureObject_t tex_obj, float4* __restrict__ dst,
    int H_out, int W_out, float inv_scale) {
    const size_t idx = hal::global_thread_id();
    const size_t total = static_cast<size_t>(H_out) * W_out;
    const size_t step = hal::total_grid_threads();

    for (size_t i = idx; i < total; i += step) {
        const int yo = static_cast<int>(i / W_out);
        const int xo = static_cast<int>(i % W_out);
        const float u = (xo + 0.5f) * inv_scale;
        const float v = (yo + 0.5f) * inv_scale;
        dst[i] = tex2D<float4>(tex_obj, u, v);
    }
}
#endif

__global__ void probe_pixel_shuffle_r2_kernel(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
    int H_in, int W_in, int C_out) {
    const int H_out = H_in * 2;
    const int W_out = W_in * 2;
    const size_t total = static_cast<size_t>(H_out) * W_out * C_out;
    const size_t idx = hal::global_thread_id();
    const size_t step = hal::total_grid_threads();

    for (size_t i = idx; i < total; i += step) {
        const int c = static_cast<int>(i % C_out);
        const size_t t = i / C_out;
        const int xo = static_cast<int>(t % W_out);
        const int yo = static_cast<int>(t / W_out);
        const int yi = yo >> 1, ry = yo & 1;
        const int xi = xo >> 1, rx = xo & 1;
        const int c_in = (ry * 2 + rx) * C_out + c;
        const size_t src_off = (static_cast<size_t>(yi) * W_in + xi) * (C_out * 4) + c_in;
        dst[i] = src[src_off];
    }
}

template <int PoolWin, bool FullWindowAvg>
__global__ void probe_downsample_kernel(
    const float4* __restrict__ src, float4* __restrict__ dst,
    int W_in, int H_out, int W_out) {
    const size_t idx = hal::global_thread_id();
    const size_t total = static_cast<size_t>(H_out) * W_out;
    const size_t step = hal::total_grid_threads();

    for (size_t i = idx; i < total; i += step) {
        const int yo = static_cast<int>(i / W_out);
        const int xo = static_cast<int>(i % W_out);
        const int yi_base = yo * PoolWin;
        const int xi_base = xo * PoolWin;

        if constexpr (!FullWindowAvg) {
            dst[i] = src[static_cast<size_t>(yi_base) * W_in + xi_base];
        } else {
            float4 sum = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int dy = 0; dy < PoolWin; ++dy) {
                #pragma unroll
                for (int dx = 0; dx < PoolWin; ++dx) {
                    const float4 v = src[static_cast<size_t>(yi_base + dy) * W_in + (xi_base + dx)];
                    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                }
            }
            constexpr float kInv = 1.0f / static_cast<float>(PoolWin * PoolWin);
            sum.x *= kInv; sum.y *= kInv; sum.z *= kInv; sum.w *= kInv;
            dst[i] = sum;
        }
    }
}

// ============================================================================
// 3. Matrix Transpose & Paged KV Block-Table Indirect Gather
// ============================================================================

template <bool UseSmemTiled, bool PadBankConflict>
__global__ void probe_matrix_transpose_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int rows, int cols) {
    constexpr int kTile = 32;
    constexpr int kPad = PadBankConflict ? 1 : 0;
    __shared__ float tile[kTile][kTile + kPad];

    const int x = blockIdx.x * kTile + threadIdx.x;
    const int y = blockIdx.y * kTile + threadIdx.y;

    if constexpr (!UseSmemTiled) {
        for (int j = 0; j < kTile; j += 8) {
            if (x < cols && (y + j) < rows) {
                dst[static_cast<size_t>(x) * rows + (y + j)] =
                    src[static_cast<size_t>(y + j) * cols + x];
            }
        }
    } else {
        for (int j = 0; j < kTile; j += 8) {
            if (x < cols && (y + j) < rows) {
                tile[threadIdx.y + j][threadIdx.x] =
                    src[static_cast<size_t>(y + j) * cols + x];
            }
        }
        hal::cta_barrier();
        const int tx = blockIdx.y * kTile + threadIdx.x;
        const int ty = blockIdx.x * kTile + threadIdx.y;
        for (int j = 0; j < kTile; j += 8) {
            if (tx < rows && (ty + j) < cols) {
                dst[static_cast<size_t>(ty + j) * rows + tx] =
                    tile[threadIdx.x][threadIdx.y + j];
            }
        }
    }
}

// Paged KV Cache Block-Table Gather: each token vector is 256 Bytes (head_dim=128 FP16 = 16 x uint4).
// Uses `hal::kWaveSize` so 1 wave cooperatively reads `kTokensPerWave` tokens (2 on 32-lane NVIDIA, 4 on 64-lane C550).
__global__ void probe_paged_kv_gather_kernel(
    const uint4* __restrict__ kv_pool, const int32_t* __restrict__ block_table,
    int num_logical_tokens, int page_block_tokens, uint32_t* sink) {
    constexpr int kTokensPerWave = static_cast<int>(hal::kWaveSize / 16u);
    const size_t wave_global = hal::global_wave_id();
    const size_t total_waves = hal::total_grid_waves();
    const uint32_t lane = hal::lane_id();
    uint32_t acc = 0u;

    for (size_t tok = wave_global * kTokensPerWave + (lane / 16u);
         tok < static_cast<size_t>(num_logical_tokens);
         tok += total_waves * kTokensPerWave) {
        const int logical_page = static_cast<int>(tok / static_cast<size_t>(page_block_tokens));
        const int in_page_off = static_cast<int>(tok % static_cast<size_t>(page_block_tokens));
        const int phys_page = block_table[logical_page];
        const size_t vec4_off =
            (static_cast<size_t>(phys_page) * page_block_tokens + in_page_off) * 16ull + (lane & 15u);
        const uint4 v = hal::ld_global_cg_v4(kv_pool + vec4_off);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    hal::prevent_dce_u32(acc, sink);
}

}  // namespace

JsonValue run_special_patterns_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher) {
    if (cfg.verbose) {
        std::printf("\n=== [Memory 4/4] Special Operator Access Patterns (im2col, Up/Downsample, Paged) ===\n");
    }

    DeviceBuffer<uint32_t> d_sink(4);
    d_sink.zero();

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const int default_blocks = ctx.sm_count() * 4;
    constexpr int kThreads = 256;

    JsonValue out = JsonValue::object();

    // ------------------------------------------------------------------------
    // 1. Convolution -> GEMM (im2col vs Implicit GEMM Online vs SMEM Halo Tile)
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [Special] Calibrating Convolution im2col / Implicit GEMM patterns ...\n");
    }
    {
        const int N = cfg.quick_mode ? 4 : 8;
        const int H = 128, W = 128;
        DeviceBuffer<uint16_t> d_in(static_cast<size_t>(N) * H * W * 128);
        DeviceBuffer<uint16_t> d_col(static_cast<size_t>(N) * H * W * 25 * 32);
        d_in.zero();
        d_col.zero();

        struct ConvCase { int C, K, stride, dilation; };
        const std::vector<ConvCase> cases = {
            {3, 3, 1, 1},
            {8, 3, 1, 1},
            {32, 3, 1, 1},
            {64, 3, 1, 1},
            {64, 3, 2, 1},
            {64, 3, 1, 2},
            {32, 5, 1, 1}
        };

        JsonValue conv_lut = JsonValue::array();
        for (const auto& cc : cases) {
            const int H_out = H / cc.stride;
            const int W_out = W / cc.stride;
            const double logical_window_bytes =
                static_cast<double>(N) * H_out * W_out * cc.K * cc.K * cc.C * sizeof(uint16_t);

            auto st_online = run_calibrated_metric(cfg, [&]() -> double {
                l2_flusher.flush();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0));
                probe_im2col_implicit_online_kernel<<<default_blocks, kThreads>>>(
                    d_in.data(), N, H, W, cc.C, H_out, W_out, cc.K, cc.K, cc.stride, cc.dilation, d_sink.data());
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (ms > 0.0f) ? (logical_window_bytes / (ms * 1e-3)) * 1e-9 : 0.0;
            });

            const int grid_halo =
                ((W_out + 7) / 8) * ((H_out + 7) / 8) * N * ((cc.C + 31) / 32);
            auto st_halo = run_calibrated_metric(cfg, [&]() -> double {
                l2_flusher.flush();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0));
                probe_im2col_smem_halo_tile_kernel<<<grid_halo, 128>>>(
                    d_in.data(), N, H, W, cc.C, H_out, W_out, cc.K, cc.K, cc.stride, cc.dilation, d_sink.data());
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (ms > 0.0f) ? (logical_window_bytes / (ms * 1e-3)) * 1e-9 : 0.0;
            });

            double explicit_logical_gbps = 0.0;
            const size_t req_col_elems =
                static_cast<size_t>(N) * H_out * W_out * cc.K * cc.K * cc.C;
            if (req_col_elems <= d_col.size()) {
                auto st_exp = run_calibrated_metric(cfg, [&]() -> double {
                    l2_flusher.flush();
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaEventRecord(ev0));
                    probe_im2col_explicit_write_kernel<<<default_blocks, kThreads>>>(
                        d_in.data(), d_col.data(), N, H, W, cc.C, H_out, W_out,
                        cc.K, cc.K, cc.stride, cc.dilation);
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    return (ms > 0.0f) ? (logical_window_bytes / (ms * 1e-3)) * 1e-9 : 0.0;
                });
                explicit_logical_gbps = st_exp.median;
            }

            JsonValue row = JsonValue::object();
            row["channels"] = cc.C;
            row["kernel_size"] = cc.K;
            row["stride"] = cc.stride;
            row["dilation"] = cc.dilation;
            row["implicit_online_nc_logical_gbps"] = st_online.median;
            row["implicit_smem_halo_logical_gbps"] = st_halo.median;
            if (explicit_logical_gbps > 0.0) {
                row["explicit_im2col_materialized_logical_gbps"] = explicit_logical_gbps;
            }
            conv_lut.push_back(std::move(row));
        }
        out["im2col_efficiency_lut"] = conv_lut;
        out["conv_im2col_sliding_window"] = std::move(conv_lut);
    }

    // ------------------------------------------------------------------------
    // 2. Upsampling & Downsampling
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [Special] Calibrating Upsampling (LSU vs SMEM vs Hardware Tex2D) & Downsampling ...\n");
    }
    {
        const int H_in = 2048, W_in = 2048;
        const int H_up2 = 4096, W_up2 = 4096;
        DeviceBuffer<float4> d_img_in(static_cast<size_t>(H_in) * W_in);
        DeviceBuffer<float4> d_img_out(static_cast<size_t>(H_up2) * W_up2);
        d_img_in.zero();
        d_img_out.zero();

#if !CALIB_BACKEND_METAX_MACA
        cudaChannelFormatDesc chan_desc = cudaCreateChannelDesc<float4>();
        cudaArray_t cu_arr = nullptr;
        CUDA_CHECK(cudaMallocArray(&cu_arr, &chan_desc, W_in, H_in));
        CUDA_CHECK(cudaMemcpy2DToArray(
            cu_arr, 0, 0, d_img_in.data(), W_in * sizeof(float4),
            W_in * sizeof(float4), H_in, cudaMemcpyDeviceToDevice));

        cudaResourceDesc res_desc{};
        res_desc.resType = cudaResourceTypeArray;
        res_desc.res.array.array = cu_arr;

        cudaTextureDesc tex_desc{};
        tex_desc.addressMode[0] = cudaAddressModeClamp;
        tex_desc.addressMode[1] = cudaAddressModeClamp;
        tex_desc.filterMode = cudaFilterModeLinear;
        tex_desc.readMode = cudaReadModeElementType;
        tex_desc.normalizedCoords = 0;

        cudaTextureObject_t tex_obj = 0;
        CUDA_CHECK(cudaCreateTextureObject(&tex_obj, &res_desc, &tex_desc, nullptr));
#endif

        auto measure_upsample_scale = [&](float scale) -> JsonValue {
            const int Ho = std::min(H_up2, static_cast<int>(H_in * scale));
            const int Wo = std::min(W_up2, static_cast<int>(W_in * scale));
            const float inv_s = 1.0f / scale;
            const double out_bytes = static_cast<double>(Ho) * Wo * sizeof(float4);

            auto run_kern = [&](auto launcher) -> double {
                auto st = run_calibrated_metric(cfg, [&]() -> double {
                    l2_flusher.flush();
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaEventRecord(ev0));
                    launcher();
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    return (ms > 0.0f) ? (out_bytes / (ms * 1e-3)) * 1e-9 : 0.0;
                });
                return st.median;
            };

            JsonValue j = JsonValue::object();
            j["scale_factor"] = static_cast<double>(scale);
            j["nearest_out_write_gbps"] = run_kern([&]() {
                probe_upsample_nearest_kernel<<<default_blocks, kThreads>>>(
                    d_img_in.data(), d_img_out.data(), H_in, W_in, Ho, Wo, inv_s);
            });
            j["bilinear_global_lsu_4tap_out_gbps"] = run_kern([&]() {
                probe_upsample_bilinear_lsu_kernel<<<default_blocks, kThreads>>>(
                    d_img_in.data(), d_img_out.data(), H_in, W_in, Ho, Wo, inv_s);
            });
            dim3 grid2d((Wo + 15) / 16, (Ho + 15) / 16);
            dim3 blk2d(16, 16);
            j["bilinear_smem_tile_out_gbps"] = run_kern([&]() {
                probe_upsample_bilinear_smem_kernel<<<grid2d, blk2d>>>(
                    d_img_in.data(), d_img_out.data(), H_in, W_in, Ho, Wo, inv_s);
            });
#if !CALIB_BACKEND_METAX_MACA
            j["bilinear_hw_tex2d_linear_out_gbps"] = run_kern([&]() {
                probe_upsample_bilinear_tex2d_kernel<<<default_blocks, kThreads>>>(
                    tex_obj, d_img_out.data(), Ho, Wo, inv_s);
            });
#endif
            return j;
        };

        JsonValue up_down = JsonValue::object();
        JsonValue up_scales = JsonValue::array();
        up_scales.push_back(measure_upsample_scale(2.0f));
        up_scales.push_back(measure_upsample_scale(1.73f));
        up_down["upsampling_scales"] = std::move(up_scales);

#if !CALIB_BACKEND_METAX_MACA
        CUDA_CHECK(cudaDestroyTextureObject(tex_obj));
        CUDA_CHECK(cudaFreeArray(cu_arr));
#endif

        // Max PixelShuffle input: 512 * 512 * (2*2) * 64 = 67,108,864 uint16_t = 128 MB
        DeviceBuffer<uint16_t> d_ps_in(static_cast<size_t>(512) * 512 * 4 * 64);
        d_ps_in.zero();
        JsonValue pix_shuf = JsonValue::array();
        for (int c_out : {1, 4, 16, 64}) {
            const int hp = 512, wp = 512;
            const double bytes_moved = static_cast<double>(hp * 2) * (wp * 2) * c_out * sizeof(uint16_t) * 2.0;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                l2_flusher.flush();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0));
                probe_pixel_shuffle_r2_kernel<<<default_blocks, kThreads>>>(
                    d_ps_in.data(),
                    reinterpret_cast<uint16_t*>(d_img_out.data()), hp, wp, c_out);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (ms > 0.0f) ? (bytes_moved / (ms * 1e-3)) * 1e-9 : 0.0;
            });
            JsonValue row = JsonValue::object();
            row["out_channels"] = c_out;
            row["effective_rw_gbps"] = st.median;
            pix_shuf.push_back(std::move(row));
        }
        up_down["pixel_shuffle_r2"] = std::move(pix_shuf);

        auto run_down = [&](auto win_tag, auto avg_tag) -> double {
            constexpr int Wp = decltype(win_tag)::value;
            constexpr bool Avg = decltype(avg_tag)::value;
            const int Ho = H_up2 / Wp;
            const int Wo = W_up2 / Wp;
            const double read_elems = Avg ? (static_cast<double>(H_up2) * W_up2) : (static_cast<double>(Ho) * Wo);
            const double useful_bytes = (read_elems + static_cast<double>(Ho) * Wo) * sizeof(float4);
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                l2_flusher.flush();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0));
                probe_downsample_kernel<Wp, Avg><<<default_blocks, kThreads>>>(
                    d_img_out.data(), d_img_in.data(), W_up2, Ho, Wo);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (ms > 0.0f) ? (useful_bytes / (ms * 1e-3)) * 1e-9 : 0.0;
            });
            return st.median;
        };

        JsonValue down_obj = JsonValue::object();
        down_obj["avg_pool_2x2_useful_gbps"] = run_down(std::integral_constant<int, 2>{}, std::true_type{});
        down_obj["strided_subsample_2x2_useful_gbps"] = run_down(std::integral_constant<int, 2>{}, std::false_type{});
        down_obj["avg_pool_4x4_useful_gbps"] = run_down(std::integral_constant<int, 4>{}, std::true_type{});
        down_obj["strided_subsample_4x4_useful_gbps"] = run_down(std::integral_constant<int, 4>{}, std::false_type{});
        up_down["downsampling"] = std::move(down_obj);
        out["upsample_downsample_lut"] = up_down;
        out["upsample_and_downsample"] = std::move(up_down);
    }

    // ------------------------------------------------------------------------
    // 3. 2D Transpose & Paged KV Cache Block-Table Gather
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [Special] Calibrating 2D Matrix Transpose & Paged KV Block-Table Gather ...\n");
    }
    {
        const int dim = 8192;
        DeviceBuffer<float> d_mat_a(static_cast<size_t>(dim) * dim);
        DeviceBuffer<float> d_mat_b(static_cast<size_t>(dim) * dim);
        d_mat_a.zero();
        d_mat_b.zero();

        const double bytes_rw = 2.0 * dim * dim * sizeof(float);
        dim3 grid_tr(dim / 32, dim / 32);
        dim3 blk_tr(32, 8);

        auto run_tr = [&](auto smem_tag, auto pad_tag) -> double {
            constexpr bool Sm = decltype(smem_tag)::value;
            constexpr bool Pd = decltype(pad_tag)::value;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                l2_flusher.flush();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0));
                probe_matrix_transpose_kernel<Sm, Pd><<<grid_tr, blk_tr>>>(
                    d_mat_a.data(), d_mat_b.data(), dim, dim);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (ms > 0.0f) ? (bytes_rw / (ms * 1e-3)) * 1e-9 : 0.0;
            });
            return st.median;
        };

        JsonValue tr_obj = JsonValue::object();
        tr_obj["naive_direct_transpose_gbps"] = run_tr(std::false_type{}, std::false_type{});
        tr_obj["smem_tiled_unpadded_bank_conflict_gbps"] = run_tr(std::true_type{}, std::false_type{});
        tr_obj["smem_tiled_padded_conflict_free_gbps"] = run_tr(std::true_type{}, std::true_type{});
        out["matrix_transpose_8192x8192"] = std::move(tr_obj);
    }

    {
        constexpr int kTotalTokens = 1024 * 1024;  // 256 MB at 256B/token
        DeviceBuffer<uint4> d_kv_pool(static_cast<size_t>(kTotalTokens) * 16ull);
        DeviceBuffer<int32_t> d_block_table(kTotalTokens);
        d_kv_pool.zero();

        JsonValue paged_lut = JsonValue::array();
        for (int page_tokens : {1, 8, 16, 32, 64, 128}) {
            const int num_pages = kTotalTokens / page_tokens;
            std::vector<int32_t> h_table(num_pages);
            std::iota(h_table.begin(), h_table.end(), 0);
            std::mt19937 rng(42 + page_tokens);
            std::shuffle(h_table.begin(), h_table.end(), rng);
            CUDA_CHECK(cudaMemcpy(
                d_block_table.data(), h_table.data(), num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

            const double total_bytes = static_cast<double>(kTotalTokens) * 256.0;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                l2_flusher.flush();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0));
                probe_paged_kv_gather_kernel<<<default_blocks, kThreads>>>(
                    d_kv_pool.data(), d_block_table.data(), kTotalTokens, page_tokens, d_sink.data());
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return (ms > 0.0f) ? (total_bytes / (ms * 1e-3)) * 1e-9 : 0.0;
            });

            JsonValue row = JsonValue::object();
            row["page_block_tokens"] = page_tokens;
            row["page_block_bytes"] = page_tokens * 256;
            row["effective_kv_read_gbps"] = st.median;
            paged_lut.push_back(std::move(row));
        }
        out["paged_kv_block_table_gather"] = std::move(paged_lut);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return out;
}

}  // namespace memory
}  // namespace gpucalib
