#pragma once

#include "core/benchmark_runner.hpp"
#include "hal/hal_common.cuh"
#include "json_writer.hpp"

namespace gpucalib {
namespace compute {

// A deferred CTA barrier may let an idle warp read its clock before working
// warps finish. Collect both timestamps per wave and reduce *after* the timed
// region. All waves of a CTA share the SM clock; never combine clocks across SMs.
__device__ __forceinline__ void record_cta_span(
    uint64_t start, uint64_t finish, uint64_t* out_cycles) {
    if (blockIdx.x != 0u) return;
    constexpr int kMaxWaves = 1024 / hal::kWaveSize;
    __shared__ volatile uint64_t starts[kMaxWaves], ends[kMaxWaves];
    if (hal::lane_id() == 0u) {
        starts[hal::wave_id_in_cta()] = start;
        ends[hal::wave_id_in_cta()] = finish;
    }
    hal::cta_barrier();
    if (threadIdx.x == 0u) {
        uint64_t first = starts[0], last = ends[0];
        for (unsigned w = 1; w * hal::kWaveSize < blockDim.x; ++w) {
            const uint64_t lo = starts[w], hi = ends[w];
            first = lo < first ? lo : first;
            last = hi > last ? hi : last;
        }
        out_cycles[0] = last - first;
    }
}

JsonValue run_single_isa_benchmarks(const DeviceContext& ctx, const BenchmarkConfig& cfg);

JsonValue run_sfu_benchmarks(const DeviceContext& ctx, const BenchmarkConfig& cfg);

JsonValue run_tensor_core_benchmarks(const DeviceContext& ctx, const BenchmarkConfig& cfg);

JsonValue run_pipeline_concurrency_benchmarks(const DeviceContext& ctx, const BenchmarkConfig& cfg);

JsonValue run_roofline_sweep_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher);

inline JsonValue run_all_compute_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher,
    ProbeTelemetryRunner* telemetry = nullptr) {
    auto run_sub = [&](const std::string& name, SoftwareStackTier tier, auto&& fn) -> JsonValue {
        if (telemetry) {
            return telemetry->run_subprobe(name, tier, std::forward<decltype(fn)>(fn));
        }
        return fn();
    };

    JsonValue isa = run_sub("compute.single_isa", SoftwareStackTier::kS0_SiliconInvariant,
                            [&]() { return run_single_isa_benchmarks(ctx, cfg); });
    JsonValue sfu = run_sub("compute.sfu", SoftwareStackTier::kS0_SiliconInvariant,
                            [&]() { return run_sfu_benchmarks(ctx, cfg); });
    JsonValue tc = run_sub("compute.tensor_core", SoftwareStackTier::kS1_BareIsaToolchain,
                           [&]() { return run_tensor_core_benchmarks(ctx, cfg); });
    JsonValue conc = run_sub("compute.pipeline_concurrency", SoftwareStackTier::kS0_SiliconInvariant,
                             [&]() { return run_pipeline_concurrency_benchmarks(ctx, cfg); });
    JsonValue roof = run_sub("compute.empirical_roofline", SoftwareStackTier::kS1_BareIsaToolchain,
                             [&]() { return run_roofline_sweep_benchmarks(ctx, cfg, l2_flusher); });

    // Populate Spec 7.2 cross-references inside single_instruction_isa
    if (const auto* hw_sfu = sfu.find("hardware_approx_mufu")) {
        if (const auto* ex2 = hw_sfu->find("ex2.approx.ftz.f32")) {
            isa["mufu.ex2.f32"] = *ex2;
        }
    }
    if (const auto* wgmma = tc.find("hopper_wgmma_async")) {
        if (const auto* fp8_256 = wgmma->find("m64n256k32.f32.e4m3.e4m3")) {
            JsonValue w_std = JsonValue::object();
            w_std["group_latency_cycles"] =
                fp8_256->find("single_group_drain_cycles") ? fp8_256->find("single_group_drain_cycles")->as_double() : 0.0;
            w_std["peak_ops_per_cycle_per_sm"] =
                fp8_256->find("pipelined_ops_per_cycle_per_sm") ? fp8_256->find("pipelined_ops_per_cycle_per_sm")->as_double() : 0.0;
            w_std["full_chip_sustained_tflops_or_tops"] =
                fp8_256->find("full_chip_sustained_tflops_or_tops") ? fp8_256->find("full_chip_sustained_tflops_or_tops")->as_double() : 0.0;
            isa["wgmma.m64n256k32.f32.e4m3.e4m3"] = std::move(w_std);
        }
    }

    JsonValue out = JsonValue::object();
    out["single_instruction_isa"] = std::move(isa);
    out["sfu_special_functions"] = std::move(sfu);
    out["tensor_core"] = std::move(tc);
    out["pipeline_concurrency_matrix"] = std::move(conc);
    if (const auto* lut = roof.find("empirical_roofline_lut")) {
        out["empirical_roofline_lut"] = *lut;
    }
    out["empirical_roofline"] = std::move(roof);
    return out;
}

}  // namespace compute
}  // namespace gpucalib
