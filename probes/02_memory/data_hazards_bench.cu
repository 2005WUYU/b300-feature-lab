#include "02_memory/memory_bench.cuh"

#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>

namespace gpucalib {
namespace memory {

namespace {

// ============================================================================
// Part A: Register-Level Scoreboard Hazards (RAW, WAW, WAR) via HAL
// ============================================================================

enum class RegProducerKind : int {
    kSharedLoad = 0,
    kGlobalLoadL1Hit,
    kGlobalLoadL2Hit,
    kFp32Fma,
    kSfuRcp
};

template <RegProducerKind Prod, int FillerCount>
__global__ void probe_reg_raw_kernel(
    const uint32_t* __restrict__ g_buf, int iters,
    uint64_t* out_cycles, uint32_t* sink) {
    __shared__ uint32_t s_buf[256];
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) s_buf[i] = 0u;
    hal::cta_barrier();

    const uint32_t s_base = hal::cvta_smem_u32(s_buf);
    uint32_t dep_u = 0u;
    float dep_f = 1.3f;
    // Independent integer filler chain. Repeated immediate additions are
    // strength-reduced by ptxas into one add regardless of FillerCount.
    uint32_t indep = 0x12345678u + threadIdx.x + static_cast<uint32_t>(iters);

    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    if (threadIdx.x == 0u) {
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            if constexpr (Prod == RegProducerKind::kSfuRcp) {
                // Use a negated operand to retain the native FTZ reciprocal chain.
                CALIB_REP_32({
                    dep_f = hal::sfu_rcp(-dep_f);
                    _Pragma("unroll")
                    for (int f = 0; f < FillerCount; ++f) {
                        indep = indep * indep + 7u;
                    }
                    hal::alu_fp32_add(dep_f, 0.0f);
                })
            } else {
                CALIB_REP_32({
                    if constexpr (Prod == RegProducerKind::kSharedLoad) {
                        const uint32_t addr = s_base + (dep_u & 127u) * 4u;
                        dep_u = hal::ld_shared_u32(addr);
                    } else if constexpr (Prod == RegProducerKind::kGlobalLoadL1Hit) {
                        dep_u = hal::ld_global_ca_u32(g_buf + (dep_u & 127u));
                    } else if constexpr (Prod == RegProducerKind::kGlobalLoadL2Hit) {
                        dep_u = hal::ld_global_cg_u32(g_buf + (dep_u & 127u));
                    } else if constexpr (Prod == RegProducerKind::kFp32Fma) {
                        hal::alu_fp32_fma_imm(dep_f, 1.00001f);
                    }

                    // Independent filler instructions issued while waiting on Producer
                    _Pragma("unroll")
                    for (int f = 0; f < FillerCount; ++f) {
                        indep = indep * indep + 7u;
                    }

                    // Consumer strictly reads Producer's destination register
                    if constexpr (Prod == RegProducerKind::kFp32Fma) {
                        hal::alu_fp32_add(dep_f, 0.0f);
                    } else {
                        hal::alu_u32_and_imm127(dep_u);
                    }
                })
            }
        }
        s_buf[0] = dep_u ^ indep ^ hal::bitcast_f32_to_u32(dep_f);
    }

    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    if (threadIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(s_buf[0], sink);
    }
}

// Register WAW (Write-After-Write): uses HAL scoreboard WAW block vs disjoint register baseline
template <bool SameDestReg, bool UseGlobalLoad>
__global__ void probe_reg_waw_kernel(
    const uint32_t* __restrict__ g_buf, int iters, uint32_t runtime_true_flag,
    uint64_t* out_cycles, uint32_t* sink) {
    __shared__ volatile uint32_t s_drain;
    uint32_t acc = 1u;
    uint32_t aux = 7u;

    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    if (threadIdx.x == 0u) {
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            CALIB_REP_32({
                const uint32_t* ptr = g_buf + (acc & 255u);
                if constexpr (SameDestReg) {
                    if constexpr (UseGlobalLoad) {
                        hal::reg_waw_gld_iadd(acc, ptr, runtime_true_flag);
                    } else {
                        hal::reg_waw_rcp_mov(acc, runtime_true_flag);
                    }
                } else {
                    if constexpr (UseGlobalLoad) {
                        // Baseline must keep every load observable: `aux = ld(...)`
                        // lets ptxas keep only the final rep's load (aux is overwritten
                        // each rep). XOR-accumulate so all 32 loads survive.
                        aux ^= hal::ld_global_cg_u32(ptr);
                        hal::alu_u32_add_imm1(acc);
                    } else {
                        float tmp_f = hal::bitcast_u32_to_f32((acc & 0x007fffffu) | 0x3f800000u);
                        tmp_f = hal::sfu_rcp(tmp_f);
                        aux ^= hal::bitcast_f32_to_u32(tmp_f);
                        hal::alu_u32_add_imm1(acc);
                    }
                }
            })
        }
        s_drain = acc ^ aux;
    }

    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    if (threadIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(s_drain, sink);
    }
}

// Register WAR (Write-After-Read): store queue read-hold vs disjoint register
template <bool OverwriteStoreSrc>
__global__ void probe_reg_war_kernel(
    uint4* __restrict__ g_out, int iters, uint64_t* out_cycles, uint32_t* sink) {
    __shared__ volatile uint32_t s_drain;
    const uint32_t lane = hal::lane_id();
    uint4 v = make_uint4(lane + 1u, lane + 2u, lane + 3u, lane + 4u);
    const uint4 alt = make_uint4(9u, 10u, 11u, 12u);

    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    // Opaque zero: ptxas cannot prove address provenance through it, so
    // dead-store elimination cannot collapse the 32 same-address stores that
    // build the WAR store-queue pattern. At runtime oz == 0, so every store
    // still targets the same address as before.
    const uint32_t oz = hal::opaque_zero_u32(sink);
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            uint4* dst = g_out + (((static_cast<uint32_t>(i) * hal::kWaveSize + lane) & 1023u) +
                                  (oz & static_cast<uint32_t>(k + 1)));
            if constexpr (OverwriteStoreSrc) {
                hal::reg_war_st_v4_overwrite(dst, v);
            } else {
                hal::reg_war_st_v4_disjoint(dst, alt, v);
            }
        }
    }

    if (lane == 0u) s_drain = v.x ^ v.y ^ v.z ^ v.w;
    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    if (lane == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(s_drain, sink);
    }
}

// ============================================================================
// Part B: Memory-Address-Level Aliasing & Forwarding Hazards (RAW, WAR, WAW)
// ============================================================================

enum class MemSpaceMode : int {
    kSharedMem = 0,
    kGlobalCaL1,
    kGlobalCgL2
};

template <MemSpaceMode Space, int IndepAluFill>
__global__ void probe_mem_raw_forwarding_kernel(
    uint32_t* __restrict__ g_slot, int iters, uint64_t* out_cycles, uint32_t* sink) {
    __shared__ uint32_t s_slot[hal::kWaveSize];
    s_slot[hal::lane_id()] = 1u;
    hal::cta_barrier();

    const uint32_t s_addr = hal::cvta_smem_u32(&s_slot[0]);
    uint32_t val = 1u;
    uint32_t filler = 7u + static_cast<uint32_t>(iters);

    // ptxas performs compile-time store->load forwarding: ld([s_addr]) after
    // st([s_addr], val) gets replaced by the stored register, silently deleting
    // the RAW memory dependency this kernel measures. Derive the load address
    // through an opaque zero (host-zeroed sink buffer): identical address at
    // runtime, but unprovable provenance, so forwarding is impossible.
    const uint32_t oz = hal::opaque_zero_u32(sink);
    const uint32_t s_addr_opaque = s_addr ^ oz;
    uint32_t* g_slot_opaque = g_slot + (oz & 1u);

    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    if (threadIdx.x == 0u) {
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            CALIB_REP_32({
                val += 1u;
                if constexpr (Space == MemSpaceMode::kSharedMem) {
                    hal::st_shared_u32(s_addr, val);
                    _Pragma("unroll")
                    for (int f = 0; f < IndepAluFill; ++f) {
                        filler = filler * filler + 7u;
                    }
                    val = hal::ld_shared_u32(s_addr_opaque);
                } else if constexpr (Space == MemSpaceMode::kGlobalCaL1) {
                    hal::st_global_wb_u32(g_slot, val);
                    _Pragma("unroll")
                    for (int f = 0; f < IndepAluFill; ++f) {
                        filler = filler * filler + 7u;
                    }
                    val = hal::ld_global_ca_u32(g_slot_opaque);
                } else {
                    hal::st_global_wt_u32(g_slot, val);
                    _Pragma("unroll")
                    for (int f = 0; f < IndepAluFill; ++f) {
                        filler = filler * filler + 7u;
                    }
                    val = hal::ld_global_cg_u32(g_slot_opaque);
                }
            })
        }
        s_slot[0] = val ^ filler;
    }

    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    if (threadIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(s_slot[0], sink);
    }
}

template <bool SameAddr, bool SharedSpace>
__global__ void probe_mem_war_kernel(
    uint32_t* __restrict__ g_buf, int iters, uint64_t* out_cycles, uint32_t* sink) {
    __shared__ uint32_t s_buf[128];
    for (uint32_t i = threadIdx.x; i < 128u; i += blockDim.x) s_buf[i] = i;
    hal::cta_barrier();

    const uint32_t s_a = hal::cvta_smem_u32(&s_buf[0]);
    const uint32_t s_b = hal::cvta_smem_u32(&s_buf[64]);
    uint32_t* g_a = g_buf;
    uint32_t* g_b = g_buf + 64;
    uint32_t acc = 0u;
    uint32_t wval = 1u;

    // Same-address loads (and the st->ld WAR pair) get CSE'd / compile-time
    // forwarded by ptxas, silently deleting the memory dependency under test.
    // Derive the load address through an opaque zero (host-zeroed sink buffer):
    // identical address at runtime, unprovable provenance at compile time.
    const uint32_t oz = hal::opaque_zero_u32(sink);
    const uint32_t s_a_opaque = s_a ^ oz;
    uint32_t* g_a_opaque = g_a + (oz & 1u);

    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    if (threadIdx.x == 0u) {
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            CALIB_REP_32({
                uint32_t ld_v = 0u;
                wval += 1u;
                if constexpr (SharedSpace) {
                    ld_v = hal::ld_shared_u32(s_a_opaque);
                    hal::st_shared_u32(SameAddr ? s_a : s_b, wval);
                } else {
                    ld_v = hal::ld_global_ca_u32(g_a_opaque);
                    hal::st_global_wb_u32(SameAddr ? g_a : g_b, wval);
                }
                acc ^= ld_v;
            })
        }
        s_buf[0] = acc;
    }

    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    if (threadIdx.x == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(s_buf[0], sink);
    }
}

template <bool SameCacheLine>
__global__ void probe_mem_waw_coalescing_kernel(
    uint32_t* __restrict__ g_buf, int iters, uint64_t* out_cycles, uint32_t* sink) {
    const uint32_t lane = hal::lane_id();
    uint32_t val = lane + 1u;

    // With SameCacheLine=true all 32 stores per iteration hit the same address
    // per lane; ptxas dead-store elimination would silently drop all but the
    // last, destroying the WAW store-queue coalescing pattern under test.
    // Opaque-provenance offsets (oz == 0 at runtime, from the host-zeroed sink
    // buffer) keep every store while preserving identical runtime addresses.
    const uint32_t oz = hal::opaque_zero_u32(sink);

    hal::cta_barrier();
    const uint64_t c0 = hal::read_clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            // 64 u32 words = 256B spacing guarantees distinct 128B cache lines for both 32-lane and 64-lane waves
            const size_t offset =
                SameCacheLine ? (static_cast<size_t>(lane) + (oz & static_cast<uint32_t>(k + 1)))
                              : (static_cast<size_t>(k) * 64ull + lane);
            val += 1u;
            hal::st_global_wb_u32(g_buf + offset, val);
        }
    }

    hal::cta_barrier();
    const uint64_t c1 = hal::read_clock64();
    if (lane == 0u) {
        out_cycles[0] = c1 - c0;
        hal::prevent_dce_u32(val, sink);
    }
}

}  // namespace

JsonValue run_data_hazards_benchmarks(const DeviceContext& ctx, const BenchmarkConfig& cfg) {
    (void)ctx;
    if (cfg.verbose) {
        std::printf("\n=== [Memory 3/4] Register & Memory RAW / WAR / WAW Hazards ===\n");
    }

    DeviceBuffer<uint32_t> d_gbuf(65536);
    DeviceBuffer<uint4> d_gvec(4096);
    DeviceBuffer<uint64_t> d_clk(4);
    DeviceBuffer<uint32_t> d_sink(4);
    d_gbuf.zero();
    d_gvec.zero();
    d_clk.zero();
    d_sink.zero();

    JsonValue out = JsonValue::object();

    if (cfg.verbose) {
        std::printf("  [Hazards] Probing Register Scoreboard RAW / WAW / WAR stalls ...\n");
    }
    out["raw_filler_semantics"] =
        "Independent uint32 IMAD chain per dependency step. Final issue order is compiler scheduled.";
    auto run_reg_raw_curve = [&](auto prod_tag) -> JsonValue {
        constexpr RegProducerKind P = decltype(prod_tag)::value;
        auto run_fill = [&](auto fill_tag) -> double {
            constexpr int F = decltype(fill_tag)::value;
            constexpr int kLo = 8, kHi = 40;
            constexpr double kDelta = static_cast<double>(kHi - kLo) * 32.0;
            probe_reg_raw_kernel<P, F><<<1, hal::kWaveSize>>>(d_gbuf.data(), 4, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaDeviceSynchronize());

            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_reg_raw_kernel<P, F><<<1, hal::kWaveSize>>>(d_gbuf.data(), kLo, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_reg_raw_kernel<P, F><<<1, hal::kWaveSize>>>(d_gbuf.data(), kHi, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? static_cast<double>(c1 - c0) / kDelta : 0.0;
            });
            return st.median;
        };

        JsonValue j = JsonValue::object();
        j["cycles_per_dep_step_fill0"] = run_fill(std::integral_constant<int, 0>{});
        j["cycles_per_dep_step_fill2"] = run_fill(std::integral_constant<int, 2>{});
        j["cycles_per_dep_step_fill4"] = run_fill(std::integral_constant<int, 4>{});
        j["cycles_per_dep_step_fill8"] = run_fill(std::integral_constant<int, 8>{});
        j["cycles_per_dep_step_fill16"] = run_fill(std::integral_constant<int, 16>{});
        return j;
    };

    JsonValue reg_raw = JsonValue::object();
    reg_raw["shared_ld_to_alu"] = run_reg_raw_curve(std::integral_constant<RegProducerKind, RegProducerKind::kSharedLoad>{});
    reg_raw["global_ca_l1_ld_to_alu"] = run_reg_raw_curve(std::integral_constant<RegProducerKind, RegProducerKind::kGlobalLoadL1Hit>{});
    reg_raw["global_cg_l2_ld_to_alu"] = run_reg_raw_curve(std::integral_constant<RegProducerKind, RegProducerKind::kGlobalLoadL2Hit>{});
    reg_raw["fp32_fma_to_alu"] = run_reg_raw_curve(std::integral_constant<RegProducerKind, RegProducerKind::kFp32Fma>{});
    reg_raw["sfu_rcp_to_alu"] = run_reg_raw_curve(std::integral_constant<RegProducerKind, RegProducerKind::kSfuRcp>{});

    auto measure_reg_waw = [&](auto use_gld_tag) -> JsonValue {
        constexpr bool G = decltype(use_gld_tag)::value;
        constexpr int kLo = 8, kHi = 40;
        constexpr double kDelta = static_cast<double>(kHi - kLo) * 32.0;
        auto run_case = [&](auto same_tag) -> double {
            constexpr bool S = decltype(same_tag)::value;
            probe_reg_waw_kernel<S, G><<<1, hal::kWaveSize>>>(d_gbuf.data(), 4, 1u, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaDeviceSynchronize());
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_reg_waw_kernel<S, G><<<1, hal::kWaveSize>>>(d_gbuf.data(), kLo, 1u, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_reg_waw_kernel<S, G><<<1, hal::kWaveSize>>>(d_gbuf.data(), kHi, 1u, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? static_cast<double>(c1 - c0) / kDelta : 0.0;
            });
            return st.median;
        };
        const double same_cyc = run_case(std::true_type{});
        const double disj_cyc = run_case(std::false_type{});
        JsonValue j = JsonValue::object();
        j["same_dest_reg_waw_cycles"] = same_cyc;
        j["disjoint_dest_reg_baseline_cycles"] = disj_cyc;
        j["waw_scoreboard_stall_cycles"] = std::max(0.0, same_cyc - disj_cyc);
        return j;
    };

    JsonValue reg_waw = JsonValue::object();
    reg_waw["global_cg_ld_then_iadd_waw"] = measure_reg_waw(std::true_type{});
    reg_waw["sfu_rcp_then_mov_waw"] = measure_reg_waw(std::false_type{});

    JsonValue reg_war = JsonValue::object();
    {
        constexpr int kLo = 8, kHi = 40;
        constexpr double kDelta = static_cast<double>(kHi - kLo) * 32.0;
        auto run_war = [&](auto ovw_tag) -> double {
            constexpr bool O = decltype(ovw_tag)::value;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_reg_war_kernel<O><<<1, hal::kWaveSize>>>(d_gvec.data(), kLo, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_reg_war_kernel<O><<<1, hal::kWaveSize>>>(d_gvec.data(), kHi, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? static_cast<double>(c1 - c0) / kDelta : 0.0;
            });
            return st.median;
        };
        const double war_cyc = run_war(std::true_type{});
        const double base_cyc = run_war(std::false_type{});
        reg_war["store_v4_then_overwrite_src_cycles"] = war_cyc;
        reg_war["store_v4_disjoint_reg_cycles"] = base_cyc;
        reg_war["war_read_hold_stall_cycles"] = std::max(0.0, war_cyc - base_cyc);
    }

    if (cfg.verbose) {
        std::printf("  [Hazards] Probing Memory same-address RAW forwarding, WAR & WAW merging ...\n");
    }

    auto measure_mem_raw = [&](auto space_tag) -> JsonValue {
        constexpr MemSpaceMode S = decltype(space_tag)::value;
        auto run_f = [&](auto fill_tag) -> double {
            constexpr int F = decltype(fill_tag)::value;
            constexpr int kLo = 8, kHi = 32;
            constexpr double kDelta = static_cast<double>(kHi - kLo) * 32.0;
            probe_mem_raw_forwarding_kernel<S, F><<<1, hal::kWaveSize>>>(d_gbuf.data(), 2, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaDeviceSynchronize());
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_mem_raw_forwarding_kernel<S, F><<<1, hal::kWaveSize>>>(d_gbuf.data(), kLo, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_mem_raw_forwarding_kernel<S, F><<<1, hal::kWaveSize>>>(d_gbuf.data(), kHi, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? static_cast<double>(c1 - c0) / kDelta : 0.0;
            });
            return st.median;
        };
        JsonValue j = JsonValue::object();
        j["store_to_load_roundtrip_fill0_cycles"] = run_f(std::integral_constant<int, 0>{});
        j["store_to_load_roundtrip_fill4_cycles"] = run_f(std::integral_constant<int, 4>{});
        j["store_to_load_roundtrip_fill16_cycles"] = run_f(std::integral_constant<int, 16>{});
        return j;
    };

    JsonValue mem_raw = JsonValue::object();
    mem_raw["shared_memory_st_to_ld"] = measure_mem_raw(std::integral_constant<MemSpaceMode, MemSpaceMode::kSharedMem>{});
    mem_raw["global_l1_wb_ca_st_to_ld"] = measure_mem_raw(std::integral_constant<MemSpaceMode, MemSpaceMode::kGlobalCaL1>{});
    mem_raw["global_l2_wt_cg_st_to_ld"] = measure_mem_raw(std::integral_constant<MemSpaceMode, MemSpaceMode::kGlobalCgL2>{});

    auto measure_mem_war = [&](auto shmem_tag) -> JsonValue {
        constexpr bool Sh = decltype(shmem_tag)::value;
        constexpr int kLo = 8, kHi = 32;
        constexpr double kDelta = static_cast<double>(kHi - kLo) * 32.0;
        auto run_c = [&](auto same_tag) -> double {
            constexpr bool Sm = decltype(same_tag)::value;
            probe_mem_war_kernel<Sm, Sh><<<1, hal::kWaveSize>>>(d_gbuf.data(), 2, d_clk.data(), d_sink.data());
            CUDA_CHECK(cudaDeviceSynchronize());
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_mem_war_kernel<Sm, Sh><<<1, hal::kWaveSize>>>(d_gbuf.data(), kLo, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_mem_war_kernel<Sm, Sh><<<1, hal::kWaveSize>>>(d_gbuf.data(), kHi, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? static_cast<double>(c1 - c0) / kDelta : 0.0;
            });
            return st.median;
        };
        const double s_cyc = run_c(std::true_type{});
        const double d_cyc = run_c(std::false_type{});
        JsonValue j = JsonValue::object();
        j["same_addr_ld_then_st_cycles"] = s_cyc;
        j["disjoint_addr_ld_then_st_cycles"] = d_cyc;
        j["aliasing_war_penalty_cycles"] = std::max(0.0, s_cyc - d_cyc);
        return j;
    };

    JsonValue mem_war = JsonValue::object();
    mem_war["shared_memory"] = measure_mem_war(std::true_type{});
    mem_war["global_memory"] = measure_mem_war(std::false_type{});

    JsonValue mem_waw = JsonValue::object();
    {
        constexpr int kLo = 8, kHi = 40;
        constexpr double kDelta = static_cast<double>(kHi - kLo) * 32.0;
        auto run_waw = [&](auto same_tag) -> double {
            constexpr bool Sm = decltype(same_tag)::value;
            auto st = run_calibrated_metric(cfg, [&]() -> double {
                uint64_t c0 = 0, c1 = 0;
                probe_mem_waw_coalescing_kernel<Sm><<<1, hal::kWaveSize>>>(d_gbuf.data(), kLo, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c0, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                probe_mem_waw_coalescing_kernel<Sm><<<1, hal::kWaveSize>>>(d_gbuf.data(), kHi, d_clk.data(), d_sink.data());
                CUDA_CHECK(cudaMemcpy(&c1, d_clk.data(), sizeof(uint64_t), cudaMemcpyDeviceToHost));
                return (c1 > c0) ? static_cast<double>(c1 - c0) / kDelta : 0.0;
            });
            return st.median;
        };
        const double same_line_cyc = run_waw(std::true_type{});
        const double distinct_line_cyc = run_waw(std::false_type{});
        mem_waw["same_cacheline_repeated_st_cycles"] = same_line_cyc;
        mem_waw["distinct_cachelines_st_cycles"] = distinct_line_cyc;
        mem_waw["write_combining_speedup_ratio"] =
            (same_line_cyc > 1e-6) ? (distinct_line_cyc / same_line_cyc) : 1.0;
    }

    // Spec 7.2 canonical keys + nested hazard objects
    out["reg_raw"] = reg_raw;
    out["reg_waw"] = reg_waw;
    out["reg_war"] = reg_war;
    out["mem_raw_forwarding"] = mem_raw;
    out["mem_war"] = mem_war;
    out["mem_waw"] = mem_waw;

    JsonValue reg_hazards = JsonValue::object();
    reg_hazards["raw_true_dependency"] = std::move(reg_raw);
    reg_hazards["waw_output_dependency"] = std::move(reg_waw);
    reg_hazards["war_anti_dependency"] = std::move(reg_war);
    out["register_scoreboard_hazards"] = std::move(reg_hazards);

    JsonValue mem_hazards = JsonValue::object();
    mem_hazards["raw_store_to_load_forwarding"] = std::move(mem_raw);
    mem_hazards["war_load_before_store_aliasing"] = std::move(mem_war);
    mem_hazards["waw_store_coalescing_buffer"] = std::move(mem_waw);
    out["memory_aliasing_hazards"] = std::move(mem_hazards);

    return out;
}

}  // namespace memory
}  // namespace gpucalib
