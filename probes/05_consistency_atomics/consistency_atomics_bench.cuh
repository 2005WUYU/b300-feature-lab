#pragma once

#include "core/benchmark_runner.hpp"
#include "hal/hal_common.cuh"
#include "json_writer.hpp"

namespace gpucalib {
namespace consistency {

JsonValue run_fences_and_orderings_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher);

JsonValue run_atomics_full_suite_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher);

inline JsonValue run_all_consistency_atomics_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher,
    ProbeTelemetryRunner* telemetry = nullptr) {
    auto run_sub = [&](const std::string& name, SoftwareStackTier tier, auto&& fn) -> JsonValue {
        if (telemetry) {
            return telemetry->run_subprobe(name, tier, std::forward<decltype(fn)>(fn));
        }
        return fn();
    };

    JsonValue fences = run_sub("consistency.fences_and_orderings", SoftwareStackTier::kS0_SiliconInvariant,
                               [&]() { return run_fences_and_orderings_benchmarks(ctx, cfg, l2_flusher); });
    JsonValue atom = run_sub("consistency.atomics_four_scenarios", SoftwareStackTier::kS1_BareIsaToolchain,
                             [&]() { return run_atomics_full_suite_benchmarks(ctx, cfg, l2_flusher); });

    JsonValue out = JsonValue::object();
    // Spec 7.2 canonical keys + detailed subsystem objects
    if (const auto* fl = fences.find("fence_and_barrier_latencies")) {
        out["fence_latency_cycles"] = *fl;
    }
    if (const auto* s1 = atom.find("scenario1_single_unit_baseline")) {
        out["single_unit_atomics"] = *s1;
    }
    if (const auto* s2 = atom.find("scenario2_concurrent_non_colliding")) {
        out["concurrent_uncontended_atomics"] = *s2;
    }
    if (const auto* s3 = atom.find("scenario3_collision_and_contention")) {
        out["collision_sweep_raw_ptx_vs_compiler"] = *s3;
    }
    if (const auto* s4 = atom.find("scenario4_scope_and_ordering_matrix")) {
        out["scope_and_ordering_delta_matrix"] = *s4;
    }

    out["fences_and_memory_orderings"] = std::move(fences);
    out["atomic_operations_four_scenarios"] = std::move(atom);
    return out;
}

}  // namespace consistency
}  // namespace gpucalib
