#pragma once

#include "core/benchmark_runner.hpp"
#include "hal/hal_common.cuh"
#include "json_writer.hpp"

namespace gpucalib {
namespace memory {

JsonValue run_hierarchy_topology_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher);

JsonValue run_access_matrix_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher);

JsonValue run_data_hazards_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg);

JsonValue run_special_patterns_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher);

inline JsonValue run_all_memory_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher,
    ProbeTelemetryRunner* telemetry = nullptr) {
    auto run_sub = [&](const std::string& name, SoftwareStackTier tier, auto&& fn) -> JsonValue {
        if (telemetry) {
            return telemetry->run_subprobe(name, tier, std::forward<decltype(fn)>(fn));
        }
        return fn();
    };

    JsonValue hier = run_sub("memory.hierarchy_topology", SoftwareStackTier::kS0_SiliconInvariant,
                             [&]() { return run_hierarchy_topology_benchmarks(ctx, cfg, l2_flusher); });
    JsonValue mat = run_sub("memory.access_matrix", SoftwareStackTier::kS0_SiliconInvariant,
                            [&]() { return run_access_matrix_benchmarks(ctx, cfg, l2_flusher); });
    JsonValue haz = run_sub("memory.data_hazards", SoftwareStackTier::kS0_SiliconInvariant,
                            [&]() { return run_data_hazards_benchmarks(ctx, cfg); });
    JsonValue spec = run_sub("memory.special_patterns", SoftwareStackTier::kS1_BareIsaToolchain,
                             [&]() { return run_special_patterns_benchmarks(ctx, cfg, l2_flusher); });

    JsonValue out = JsonValue::object();
    // Spec 7.2 canonical top-level keys + detailed probe tables
    if (const auto* dh = hier.find("detected_hierarchy")) {
        out["detected_hierarchy"] = *dh;
    }
    out["access_pattern_bw_lut"] = mat;
    out["hazards_cycles"] = haz;
    out["special_patterns"] = spec;

    out["hierarchy_and_topology"] = std::move(hier);
    out["access_pattern_matrix"] = std::move(mat);
    out["data_hazards_raw_war_waw"] = std::move(haz);
    out["special_operator_patterns"] = std::move(spec);
    return out;
}

}  // namespace memory
}  // namespace gpucalib
