#pragma once

#include "core/benchmark_runner.hpp"
#include "hal/hal_common.cuh"
#include "json_writer.hpp"

namespace gpucalib {
namespace movement {

JsonValue run_intra_sm_movement_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher);

JsonValue run_tma_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher);

JsonValue run_dma_and_overlap_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher);

inline JsonValue run_all_movement_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher,
    ProbeTelemetryRunner* telemetry = nullptr) {
    auto run_sub = [&](const std::string& name, SoftwareStackTier tier, auto&& fn) -> JsonValue {
        if (telemetry) {
            return telemetry->run_subprobe(name, tier, std::forward<decltype(fn)>(fn));
        }
        return fn();
    };

    JsonValue intra = run_sub("movement.intra_sm_async", SoftwareStackTier::kS1_BareIsaToolchain,
                              [&]() { return run_intra_sm_movement_benchmarks(ctx, cfg, l2_flusher); });
    JsonValue tma = run_sub("movement.hopper_tma", SoftwareStackTier::kS1_BareIsaToolchain,
                            [&]() { return run_tma_benchmarks(ctx, cfg, l2_flusher); });
    JsonValue dma = run_sub("movement.dma_and_overlap", SoftwareStackTier::kS2_VendorRuntimeLib,
                            [&]() { return run_dma_and_overlap_benchmarks(ctx, cfg, l2_flusher); });

    JsonValue out = JsonValue::object();
    // Spec 7.2 canonical keys + detailed subsystem objects
    out["cp_async_lut"] = intra;
    out["tma_bulk_and_multicast_lut"] = tma;
    if (const auto* ce = dma.find("dma_copy_engines")) {
        out["dma_copy_engines"] = *ce;
    }
    if (const auto* ov = dma.find("compute_movement_overlap_interference")) {
        out["compute_movement_overlap_degradation_lut"] = *ov;
    }

    out["intra_sm_and_async_copy"] = std::move(intra);
    out["hopper_tma_engine"] = std::move(tma);
    out["dma_engines_and_compute_overlap"] = std::move(dma);
    return out;
}

}  // namespace movement
}  // namespace gpucalib
