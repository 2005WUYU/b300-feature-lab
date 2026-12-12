#include "02_memory/memory_bench.cuh"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace gpucalib {
namespace memory {

namespace {

// ============================================================================
// 1. Contiguous Access: Element Widths, Store Hints, R/W Ratios & Misalignment
// ============================================================================

template <typename ElemT, int OpType>
// OpType: 0 = ReadOnly, 1 = WriteOnly (.wb), 2 = WriteStreaming (.cs), 3 = WriteThrough (.wt), 4 = InPlace RMW
__global__ void probe_contiguous_width_kernel(
    const uint8_t* __restrict__ src_bytes, uint8_t* __restrict__ dst_bytes,
    size_t num_elems, size_t misalign_bytes, uint32_t* sink) {
    const ElemT* src = reinterpret_cast<const ElemT*>(src_bytes + misalign_bytes);
    ElemT* dst = reinterpret_cast<ElemT*>(dst_bytes + misalign_bytes);

    const size_t idx = hal::global_thread_id();
    const size_t step = hal::total_grid_threads();
    uint32_t acc = 0u;

    // Four independent vector loads per thread before folding the payload.
    // Keep the tail exact for non-multiple sizes and aligned offset sweeps.
    if constexpr (OpType == 0 && sizeof(ElemT) == 16) {
        const uint4* ptr = reinterpret_cast<const uint4*>(src);
        size_t i = idx;
        for (; i + 3 * step < num_elems; i += 4 * step) {
            const uint4 a = hal::ld_global_cg_v4(ptr + i);
            const uint4 b = hal::ld_global_cg_v4(ptr + i + step);
            const uint4 c = hal::ld_global_cg_v4(ptr + i + 2 * step);
            const uint4 d = hal::ld_global_cg_v4(ptr + i + 3 * step);
            acc ^= (a.x ^ a.y ^ a.z ^ a.w) ^ (b.x ^ b.y ^ b.z ^ b.w)
                 ^ (c.x ^ c.y ^ c.z ^ c.w) ^ (d.x ^ d.y ^ d.z ^ d.w);
        }
        for (; i < num_elems; i += step) {
            const uint4 v = hal::ld_global_cg_v4(ptr + i);
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    } else for (size_t i = idx; i < num_elems; i += step) {
        if constexpr (OpType == 0) {
            const ElemT v = src[i];
            if constexpr (sizeof(ElemT) == 8) {
                acc ^= static_cast<uint32_t>(v) ^ static_cast<uint32_t>(v >> 32);
            } else {
                acc ^= static_cast<uint32_t>(v);
            }
        } else if constexpr (OpType == 1) {
            if constexpr (sizeof(ElemT) == 16) {
                const uint4 u = make_uint4(static_cast<uint32_t>(i), 1u, 2u, 3u);
                hal::st_global_wb_v4(reinterpret_cast<uint4*>(dst + i), u);
            } else {
                dst[i] = static_cast<ElemT>(i);
            }
        } else if constexpr (OpType == 2) {
            if constexpr (sizeof(ElemT) == 16) {
                const uint4 u = make_uint4(static_cast<uint32_t>(i), 1u, 2u, 3u);
                hal::st_global_cs_v4(reinterpret_cast<uint4*>(dst + i), u);
            }
        } else if constexpr (OpType == 3) {
            if constexpr (sizeof(ElemT) == 16) {
                const uint4 u = make_uint4(static_cast<uint32_t>(i), 1u, 2u, 3u);
                hal::st_global_wt_v4(reinterpret_cast<uint4*>(dst + i), u);
            }
        } else if constexpr (OpType == 4) {
            ElemT v = dst[i];
            if constexpr (sizeof(ElemT) == 16) {
                // Force all four words through the RMW, including the unchanged words.
                v.x += 1u;
                hal::st_global_wb_v4(reinterpret_cast<uint4*>(dst + i), v);
            } else {
                dst[i] = static_cast<ElemT>(v + static_cast<ElemT>(1));
            }
        }
    }

    if constexpr (OpType == 0) {
        hal::prevent_dce_u32(acc, sink);
    }
}

// Deterministic Multi-Stream Read:Write Ratio Kernel (16B vectors)
template <int NumReads, int NumWrites>
__global__ void probe_rw_ratio_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst,
    size_t chunk_elems, uint32_t* sink) {
    const size_t idx = hal::global_thread_id();
    const size_t step = hal::total_grid_threads();
    uint32_t acc = 0u;

    for (size_t i = idx; i < chunk_elems; i += step) {
        uint4 sum = make_uint4(0, 0, 0, 0);
        #pragma unroll
        for (int r = 0; r < NumReads; ++r) {
            const uint4 v = hal::ld_global_cg_v4(src + static_cast<size_t>(r) * chunk_elems + i);
            sum.x ^= v.x; sum.y ^= v.y; sum.z ^= v.z; sum.w ^= v.w;
        }
        acc ^= sum.x;
        #pragma unroll
        for (int w = 0; w < NumWrites; ++w) {
            hal::st_global_wb_v4(dst + static_cast<size_t>(w) * chunk_elems + i, sum);
        }
    }
    hal::prevent_dce_u32(acc, sink);
}

// ============================================================================
// 2. Strided Access: Global Sector/Partition Stride & Shared Bank Conflicts
// ============================================================================

template <int OpMode>
// OpMode: 0 = Read, 1 = Write, 2 = RMW
__global__ void probe_global_strided_kernel(
    uint32_t* __restrict__ buf, size_t mask_elems, size_t stride_elems,
    size_t total_accesses_per_thread, uint32_t* sink) {
    const size_t tid = hal::global_thread_id();
    const size_t total_threads = hal::total_grid_threads();
    uint32_t acc = 0u;

    for (size_t r = 0; r < total_accesses_per_thread; ++r) {
        const size_t logical = tid + r * total_threads;
        // Transpose each warp-by-stride tile. A flat multiplicative mask
        // aliases high-stride writes and shrinks the working set by stride.
        const size_t lane = logical % hal::kWaveSize;
        const size_t row = (logical / hal::kWaveSize) & (stride_elems - 1);
        const size_t tile = logical & ~(stride_elems * hal::kWaveSize - 1);
        const size_t pos = (tile + lane * stride_elems + row) & mask_elems;
        if constexpr (OpMode == 0) {
            acc ^= hal::ld_global_cg_u32(buf + pos);
        } else if constexpr (OpMode == 1) {
            hal::st_global_wb_u32(buf + pos, static_cast<uint32_t>(logical));
        } else {
            uint32_t v = hal::ld_global_cg_u32(buf + pos);
            v += 1u;
            hal::st_global_wb_u32(buf + pos, v);
        }
    }
    if constexpr (OpMode == 0) {
        hal::prevent_dce_u32(acc, sink);
    }
}

template <int OpMode>
// OpMode: 0 = Shared Read, 1 = Shared Write
__global__ void probe_shared_bank_conflict_kernel(
    int iters, uint32_t bank_stride, uint64_t* out_cycles, uint32_t* sink) {
    __shared__ uint32_t smem[4096];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = hal::lane_id();
    const uint32_t wave = hal::wave_id_in_cta();
    for (uint32_t i = tid; i < 4096u; i += blockDim.x) smem[i] = i + 1u;
    hal::cta_barrier();

    // Separate waves into distinct 1024-word regions while controlling intra-wave bank stride
    const uint32_t base_idx = ((wave * 1024u) + lane * bank_stride) & 4095u;
    // Volatile *memory* forces every LDS / STS to remain in the timed loop.
    // A volatile asm block by itself still allows ptxas to hoist invariant loads.
    volatile uint32_t* const slot = smem + base_idx;
    __shared__ volatile uint64_t warp_elapsed[4];
    uint32_t acc = tid;
    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < 64; ++k) {
            if constexpr (OpMode == 0) {
                acc ^= *slot;
            } else {
                *slot = acc;
            }
        }
    }
    // Each warp times its own work. The longest warp defines CTA throughput
    // even when the compiler defers blocking after a CTA barrier.
    const uint64_t c1 = hal::read_clock64();
    if (lane == 0u) warp_elapsed[wave] = c1 - c0;
    hal::cta_barrier();
    if (tid == 0u) {
        uint64_t longest = 0;
        for (int w = 0; w < 4; ++w) {
            const uint64_t elapsed = warp_elapsed[w];
            if (elapsed > longest) longest = elapsed;
        }
        out_cycles[0] = longest;
    }
    hal::prevent_dce_u32(acc, sink);
}

// ============================================================================
// 3. Random Access & Random Read/Write Mix (Uniform, 80/20 & 95/5 Zipf Hotspot)
// ============================================================================

__device__ __forceinline__ uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

enum class SkewDist : int {
    kUniform = 0,
    kHotspot80_20,  // 80% land in 64 KB hot working set
    kZipf95_5       // 95% land in 16 KB ultra-hot region (models scatter/embedding hotspot)
};

template <int Mode, SkewDist Skew>
// Mode: 0 = Random Read Gather, 1 = Random Write Scatter, 2 = Random RMW, 3 = Dynamic Random R/W Mix
__global__ void probe_random_access_kernel(
    uint4* __restrict__ buf, size_t window_mask_vec4, int loops_per_thread,
    uint32_t read_prob_threshold_u8, uint32_t* sink) {
    const uint32_t gid = static_cast<uint32_t>(hal::global_thread_id());
    uint32_t rng = 0x9e3779b9u ^ (gid * 747796405u + 2891336453u);
    if (rng == 0u) rng = 1u;

    uint32_t acc = 0u;
    constexpr size_t kHot64kMaskVec4 = (64ull * 1024ull / sizeof(uint4)) - 1ull;
    constexpr size_t kHot16kMaskVec4 = (16ull * 1024ull / sizeof(uint4)) - 1ull;

    #pragma unroll 1
    for (int i = 0; i < loops_per_thread; ++i) {
        const uint32_t r = xorshift32(rng);
        size_t pos = 0;
        if constexpr (Skew == SkewDist::kHotspot80_20) {
            if ((r & 255u) < 205u) {
                pos = (r >> 8) & (kHot64kMaskVec4 & window_mask_vec4);
            } else {
                pos = (r >> 8) & window_mask_vec4;
            }
        } else if constexpr (Skew == SkewDist::kZipf95_5) {
            if ((r & 255u) < 243u) {
                pos = (r >> 8) & (kHot16kMaskVec4 & window_mask_vec4);
            } else {
                pos = (r >> 8) & window_mask_vec4;
            }
        } else {
            pos = r & window_mask_vec4;
        }

        if constexpr (Mode == 0) {
            const uint4 v = hal::ld_global_ca_v4(buf + pos);
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        } else if constexpr (Mode == 1) {
            hal::st_global_wb_v4(buf + pos, make_uint4(r, gid, 1u, 2u));
        } else if constexpr (Mode == 2) {
            uint4 v = hal::ld_global_ca_v4(buf + pos);
            v.x += 1u;
            hal::st_global_wb_v4(buf + pos, v);
        } else {
            const uint32_t coin = xorshift32(rng) & 255u;
            if (coin < read_prob_threshold_u8) {
                const uint4 v = hal::ld_global_ca_v4(buf + pos);
                acc ^= v.x ^ v.y;
            } else {
                hal::st_global_wb_v4(buf + pos, make_uint4(r, acc, 1u, 2u));
            }
        }
    }
    hal::prevent_dce_u32(acc, sink);
}

}  // namespace

JsonValue run_access_matrix_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher) {
    if (cfg.verbose) {
        std::printf("\n=== [Memory 2/4] Spatial Pattern x Read/Write Orthogonal Matrix ===\n");
    }

    const size_t arena_bytes = std::max<size_t>(
        cfg.quick_mode ? (256ull << 20) : (512ull << 20),
        static_cast<size_t>(4) * ctx.reported_l2_bytes());
    DeviceBuffer<uint8_t> d_src(arena_bytes + 1024);
    DeviceBuffer<uint8_t> d_dst(arena_bytes + 1024);
    DeviceBuffer<uint32_t> d_sink(4);
    DeviceBuffer<uint64_t> d_clk(4);
    d_src.zero();
    d_dst.zero();
    d_sink.zero();
    d_clk.zero();

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const int blocks = ctx.sm_count() * 4;
    constexpr int kThreads = 256;

    JsonValue out = JsonValue::object();

    // ------------------------------------------------------------------------
    // 1. Contiguous Coalesced Bandwidth: Element Widths & Store Cache Policies
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [AccessMatrix] Measuring contiguous widths, misalignment & R/W ratios ...\n");
    }
    auto run_contig = [&](auto elem_sample, auto op_tag, size_t misalign, double traffic_mult) -> double {
        using T = decltype(elem_sample);
        constexpr int Op = decltype(op_tag)::value;
        const size_t n_elems = arena_bytes / sizeof(T);
        const double total_bytes = static_cast<double>(n_elems) * sizeof(T) * traffic_mult;

        auto st = run_calibrated_metric(cfg, [&]() -> double {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            probe_contiguous_width_kernel<T, Op><<<2 * blocks, kThreads>>>(
                d_src.data(), d_dst.data(), n_elems, misalign, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms > 0.0f) ? (total_bytes / (ms * 1e-3)) * 1e-9 : 0.0;
        });
        return st.median;
    };

    JsonValue contig = JsonValue::object();
    JsonValue widths = JsonValue::object();
    const double contig_r_16b = run_contig(uint4{}, std::integral_constant<int, 0>{}, 0, 1.0);
    const double contig_w_wb_16b = run_contig(uint4{}, std::integral_constant<int, 1>{}, 0, 1.0);
    const double contig_w_cs_16b = run_contig(uint4{}, std::integral_constant<int, 2>{}, 0, 1.0);
    const double contig_w_wt_16b = run_contig(uint4{}, std::integral_constant<int, 3>{}, 0, 1.0);
    const double contig_rmw_16b = run_contig(uint4{}, std::integral_constant<int, 4>{}, 0, 2.0);

    widths["read_1B_u8_gbps"] = run_contig(uint8_t{}, std::integral_constant<int, 0>{}, 0, 1.0);
    widths["read_2B_u16_gbps"] = run_contig(uint16_t{}, std::integral_constant<int, 0>{}, 0, 1.0);
    widths["read_4B_u32_gbps"] = run_contig(uint32_t{}, std::integral_constant<int, 0>{}, 0, 1.0);
    widths["read_8B_u64_gbps"] = run_contig(uint64_t{}, std::integral_constant<int, 0>{}, 0, 1.0);
    widths["read_16B_v4_gbps"] = contig_r_16b;
    widths["write_wb_4B_u32_gbps"] = run_contig(uint32_t{}, std::integral_constant<int, 1>{}, 0, 1.0);
    widths["write_wb_16B_v4_gbps"] = contig_w_wb_16b;
    widths["write_cs_streaming_16B_gbps"] = contig_w_cs_16b;
    widths["write_wt_through_16B_gbps"] = contig_w_wt_16b;
    widths["inplace_rmw_16B_effective_gbps"] = contig_rmw_16b;
    contig["element_widths_and_store_policies"] = std::move(widths);

    // Spec 7.2 canonical summary shortcuts
    out["contiguous_read_v4_gbps"] = contig_r_16b;
    out["contiguous_write_cs_v4_gbps"] = contig_w_cs_16b;
    out["contiguous_write_wb_v4_gbps"] = contig_w_wb_16b;
    out["contiguous_rmw_v4_gbps"] = contig_rmw_16b;

    // Misalignment sweep
    JsonValue misalign_lut = JsonValue::array();
    for (size_t off : {0ull, 4ull, 8ull, 16ull, 32ull, 64ull}) {
        JsonValue row = JsonValue::object();
        row["offset_bytes"] = static_cast<uint64_t>(off);
        row["read_4B_gbps"] = run_contig(uint32_t{}, std::integral_constant<int, 0>{}, off, 1.0);
        if (off % 16 == 0) {
            row["read_16B_gbps"] = run_contig(uint4{}, std::integral_constant<int, 0>{}, off, 1.0);
        }
        misalign_lut.push_back(std::move(row));
    }
    contig["misaligned_offset_sweep"] = std::move(misalign_lut);

    // Deterministic Read:Write Ratio Sweep (8:1, 4:1, 2:1, 1:1, 1:2, 1:4 per Spec Sec 3.3.1)
    auto run_ratio = [&](auto r_tag, auto w_tag) -> double {
        constexpr int R = decltype(r_tag)::value;
        constexpr int W = decltype(w_tag)::value;
        const size_t max_streams = std::max(R, W);
        const size_t chunk_vec4 = (arena_bytes / sizeof(uint4)) / max_streams;
        const double total_bytes = static_cast<double>(chunk_vec4) * sizeof(uint4) * (R + W);
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            probe_rw_ratio_kernel<R, W><<<blocks, kThreads>>>(
                reinterpret_cast<const uint4*>(d_src.data()),
                reinterpret_cast<uint4*>(d_dst.data()),
                chunk_vec4, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms > 0.0f) ? (total_bytes / (ms * 1e-3)) * 1e-9 : 0.0;
        });
        return st.median;
    };

    JsonValue rw_ratios = JsonValue::object();
    rw_ratios["rw_8to1_total_gbps"] = run_ratio(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
    rw_ratios["rw_4to1_total_gbps"] = run_ratio(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    const double rw_2to1 = run_ratio(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    rw_ratios["rw_2to1_total_gbps"] = rw_2to1;
    rw_ratios["rw_1to1_total_gbps"] = run_ratio(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    rw_ratios["rw_1to2_total_gbps"] = run_ratio(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
    rw_ratios["rw_1to4_total_gbps"] = run_ratio(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    out["contiguous_rw_2to1_gbps"] = rw_2to1;
    contig["deterministic_rw_ratios"] = std::move(rw_ratios);
    out["contiguous_access"] = std::move(contig);

    // ------------------------------------------------------------------------
    // 2. Strided Access: Global Stride & Shared Memory Bank Conflicts
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [AccessMatrix] Sweeping Global strided access & Shared bank conflicts ...\n");
    }
    size_t pow2_u32 = 1;
    while ((pow2_u32 << 1) <= (arena_bytes / sizeof(uint32_t))) pow2_u32 <<= 1;
    const size_t mask_u32 = pow2_u32 - 1;
    const size_t accesses_per_thread = cfg.quick_mode ? 128 : 256;
    const double strided_useful_bytes =
        static_cast<double>(blocks) * kThreads * accesses_per_thread * sizeof(uint32_t);

    auto run_g_stride = [&](auto mode_tag, size_t stride_elems, double mult) -> double {
        constexpr int M = decltype(mode_tag)::value;
        auto st = run_calibrated_metric(cfg, [&]() -> double {
            l2_flusher.flush();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            probe_global_strided_kernel<M><<<blocks, kThreads>>>(
                reinterpret_cast<uint32_t*>(d_dst.data()), mask_u32, stride_elems,
                accesses_per_thread, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms > 0.0f) ? ((strided_useful_bytes * mult) / (ms * 1e-3)) * 1e-9 : 0.0;
        });
        return st.median;
    };

    JsonValue g_stride_lut = JsonValue::array();
    JsonValue spec_strided_read_lut = JsonValue::object();
    for (size_t s : {1ull, 2ull, 4ull, 8ull, 16ull, 32ull, 64ull, 128ull, 256ull, 512ull, 1024ull}) {
        const double rd_gbps = run_g_stride(std::integral_constant<int, 0>{}, s, 1.0);
        JsonValue row = JsonValue::object();
        row["stride_u32_elems"] = static_cast<uint64_t>(s);
        row["stride_bytes"] = static_cast<uint64_t>(s * 4ull);
        row["useful_read_gbps"] = rd_gbps;
        row["useful_write_gbps"] = run_g_stride(std::integral_constant<int, 1>{}, s, 1.0);
        row["useful_rmw_gbps"] = run_g_stride(std::integral_constant<int, 2>{}, s, 2.0);
        spec_strided_read_lut[std::to_string(s * 4ull) + "B"] = rd_gbps;
        g_stride_lut.push_back(std::move(row));
    }
    out["strided_read_lut"] = std::move(spec_strided_read_lut);

    // Shared Memory Bank Conflict Sweep (Single SM, 4 waves per CTA)
    constexpr int kSmemThreads = 4 * static_cast<int>(hal::kWaveSize);
    JsonValue smem_bank_lut = JsonValue::array();
    for (uint32_t bs : {0u, 1u, 2u, 4u, 8u, 16u, 32u}) {
        constexpr int kLo = 16, kHi = 64;
        const double delta_bytes = static_cast<double>(kHi - kLo) * 64.0 * kSmemThreads * 4.0;
        auto measure_smem = [&](auto mode_tag) -> double {
            constexpr int M = decltype(mode_tag)::value;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_shared_bank_conflict_kernel<M><<<1, kSmemThreads>>>(kLo, bs, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_shared_bank_conflict_kernel<M><<<1, kSmemThreads>>>(kHi, bs, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? (delta_bytes / static_cast<double>(c1 - c0)) : 0.0;
            });
            return st.median;
        };
        JsonValue row = JsonValue::object();
        row["bank_stride"] = bs;
        row["mode_desc"] = (bs == 0u) ? "wave_broadcast" : "strided_bank_access";
        row["smem_read_bytes_per_cycle_sm"] = measure_smem(std::integral_constant<int, 0>{});
        // Simultaneous stores to one address are a race, not a write broadcast.
        if (bs != 0u) {
            row["smem_write_bytes_per_cycle_sm"] = measure_smem(std::integral_constant<int, 1>{});
        } else {
            row["smem_write_bytes_per_cycle_sm"] = nullptr;
        }
        smem_bank_lut.push_back(std::move(row));
    }

    JsonValue strided_obj = JsonValue::object();
    strided_obj["global_strided_sweep"] = std::move(g_stride_lut);
    strided_obj["shared_mem_bank_conflict_sweep"] = std::move(smem_bank_lut);
    out["strided_access"] = std::move(strided_obj);

    // ------------------------------------------------------------------------
    // 3. Random Gather/Scatter & Dynamic Random R/W Mix (Uniform + Skewed Hotspots)
    // ------------------------------------------------------------------------
    if (cfg.verbose) {
        std::printf("  [AccessMatrix] Sweeping Random Gather/Scatter, Hotspot Write Scatter & R/W Mix ...\n");
    }
    const int rand_loops = cfg.quick_mode ? 128 : 256;
    const double rand_bytes_1x = static_cast<double>(blocks) * kThreads * rand_loops * sizeof(uint4);

    auto run_rand = [&](auto mode_tag, auto skew_tag, size_t win_bytes, uint32_t p_read_u8, double mult) -> double {
        constexpr int M = decltype(mode_tag)::value;
        constexpr SkewDist Skew = decltype(skew_tag)::value;
        size_t p2_vec4 = 1;
        while ((p2_vec4 << 1) <= (win_bytes / sizeof(uint4))) p2_vec4 <<= 1;
        const size_t mask_v4 = p2_vec4 - 1;

        const bool is_cold_hbm = (win_bytes >= (128ull << 20));
        if (!is_cold_hbm) {
            probe_random_access_kernel<0, Skew><<<blocks, kThreads>>>(
                reinterpret_cast<uint4*>(d_dst.data()), mask_v4, 16, p_read_u8, d_sink.data());
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        auto st = run_calibrated_metric(cfg, [&]() -> double {
            if (is_cold_hbm) {
                l2_flusher.flush();
                CUDA_CHECK(cudaDeviceSynchronize());
            }
            CUDA_CHECK(cudaEventRecord(ev0));
            probe_random_access_kernel<M, Skew><<<blocks, kThreads>>>(
                reinterpret_cast<uint4*>(d_dst.data()), mask_v4, rand_loops, p_read_u8, d_sink.data());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms > 0.0f) ? ((rand_bytes_1x * mult) / (ms * 1e-3)) * 1e-9 : 0.0;
        });
        return st.median;
    };

    JsonValue rand_lut = JsonValue::array();
    JsonValue spec_rand_gather_lut = JsonValue::object();
    JsonValue spec_rand_rw_mix_lut = JsonValue::object();

    for (size_t win_kb : {32ull, 8192ull, 262144ull}) {
        const size_t win_bytes = std::min<size_t>(win_kb * 1024ull, arena_bytes);
        const double uni_rd = run_rand(
            std::integral_constant<int, 0>{},
            std::integral_constant<SkewDist, SkewDist::kUniform>{}, win_bytes, 255u, 1.0);
        const double uni_wr = run_rand(
            std::integral_constant<int, 1>{},
            std::integral_constant<SkewDist, SkewDist::kUniform>{}, win_bytes, 0u, 1.0);
        const double uni_rmw = run_rand(
            std::integral_constant<int, 2>{},
            std::integral_constant<SkewDist, SkewDist::kUniform>{}, win_bytes, 128u, 2.0);

        const double mix_25r = run_rand(
            std::integral_constant<int, 3>{},
            std::integral_constant<SkewDist, SkewDist::kUniform>{}, win_bytes, 64u, 1.0);
        const double mix_50r = run_rand(
            std::integral_constant<int, 3>{},
            std::integral_constant<SkewDist, SkewDist::kUniform>{}, win_bytes, 128u, 1.0);
        const double mix_75r = run_rand(
            std::integral_constant<int, 3>{},
            std::integral_constant<SkewDist, SkewDist::kUniform>{}, win_bytes, 192u, 1.0);
        const double mix_90r = run_rand(
            std::integral_constant<int, 3>{},
            std::integral_constant<SkewDist, SkewDist::kUniform>{}, win_bytes, 230u, 1.0);

        // Skewed Hotspot Gather, Scatter & RMW (Spec Sec 3.3.3 & Defect 8)
        const double skew80_rd = run_rand(
            std::integral_constant<int, 0>{},
            std::integral_constant<SkewDist, SkewDist::kHotspot80_20>{}, win_bytes, 255u, 1.0);
        const double skew80_wr = run_rand(
            std::integral_constant<int, 1>{},
            std::integral_constant<SkewDist, SkewDist::kHotspot80_20>{}, win_bytes, 0u, 1.0);
        const double skew80_rmw = run_rand(
            std::integral_constant<int, 2>{},
            std::integral_constant<SkewDist, SkewDist::kHotspot80_20>{}, win_bytes, 128u, 2.0);
        const double zipf95_wr = run_rand(
            std::integral_constant<int, 1>{},
            std::integral_constant<SkewDist, SkewDist::kZipf95_5>{}, win_bytes, 0u, 1.0);

        JsonValue row = JsonValue::object();
        row["window_kb"] = static_cast<uint64_t>(win_bytes / 1024ull);
        row["uniform_read_gather_gbps"] = uni_rd;
        row["uniform_write_scatter_gbps"] = uni_wr;
        row["uniform_rmw_gbps"] = uni_rmw;
        row["dynamic_random_rw_mix_25r_75w_gbps"] = mix_25r;
        row["dynamic_random_rw_mix_50_50_gbps"] = mix_50r;
        row["dynamic_random_rw_mix_75r_25w_gbps"] = mix_75r;
        row["dynamic_random_rw_mix_90r_10w_gbps"] = mix_90r;
        row["skewed_80_20_hotspot_read_gbps"] = skew80_rd;
        row["skewed_80_20_hotspot_write_scatter_gbps"] = skew80_wr;
        row["skewed_80_20_hotspot_rmw_gbps"] = skew80_rmw;
        row["skewed_95_5_zipf_hotspot_write_scatter_gbps"] = zipf95_wr;

        const std::string tag = std::to_string(win_bytes / 1024ull) + "KB";
        spec_rand_gather_lut[tag] = uni_rd;
        if (win_kb == 262144ull) {
            spec_rand_rw_mix_lut["p_read_0.25_gbps"] = mix_25r;
            spec_rand_rw_mix_lut["p_read_0.50_gbps"] = mix_50r;
            spec_rand_rw_mix_lut["p_read_0.75_gbps"] = mix_75r;
            spec_rand_rw_mix_lut["p_read_0.90_gbps"] = mix_90r;
            spec_rand_rw_mix_lut["skewed_80_20_write_scatter_gbps"] = skew80_wr;
            spec_rand_rw_mix_lut["skewed_95_5_zipf_write_scatter_gbps"] = zipf95_wr;
        }
        rand_lut.push_back(std::move(row));
    }
    out["random_gather_lut"] = std::move(spec_rand_gather_lut);
    out["random_rw_mix_lut"] = std::move(spec_rand_rw_mix_lut);
    out["random_access_and_mix"] = std::move(rand_lut);
    out["random_traffic_semantics"] =
        "Requested payload only. Colliding writes and RMW are non-atomic, with no correctness guarantee.";

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return out;
}

}  // namespace memory
}  // namespace gpucalib
