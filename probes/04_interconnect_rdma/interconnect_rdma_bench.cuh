#pragma once

#include "core/benchmark_runner.hpp"
#include "hal/hal_common.cuh"
#include "json_writer.hpp"

namespace gpucalib {
namespace interconnect {

JsonValue run_intra_and_nvlink_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher);

JsonValue run_ptx_rdma_and_consistency_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher);

inline JsonValue run_all_interconnect_rdma_benchmarks(
    const DeviceContext& ctx, const BenchmarkConfig& cfg, L2FlushController& l2_flusher,
    ProbeTelemetryRunner* telemetry = nullptr) {
    auto run_sub = [&](const std::string& name, SoftwareStackTier tier, auto&& fn) -> JsonValue {
        if (telemetry) {
            return telemetry->run_subprobe(name, tier, std::forward<decltype(fn)>(fn));
        }
        return fn();
    };

    JsonValue topo = run_sub("interconnect.cluster_and_nvlink", SoftwareStackTier::kS1_BareIsaToolchain,
                             [&]() { return run_intra_and_nvlink_benchmarks(ctx, cfg, l2_flusher); });
    JsonValue rdma = run_sub("interconnect.ptx_rdma_and_ibgda", SoftwareStackTier::kS2_VendorRuntimeLib,
                             [&]() { return run_ptx_rdma_and_consistency_benchmarks(ctx, cfg, l2_flusher); });

    JsonValue out = JsonValue::object();
    // Spec 7.2 canonical keys + detailed subsystem objects
    if (const auto* dsmem = topo.find("tier0_hopper_cluster_dsmem_ring")) {
        out["cluster_dsmem_lut"] = *dsmem;
    }
    if (const auto* nv = topo.find("tier1_nvlink_p2p_and_nvls")) {
        out["nvlink_p2p_and_multimem_lut"] = *nv;
    } else if (const auto* note = topo.find("tier1_nvlink_note")) {
        out["nvlink_p2p_and_multimem_lut"] = *note;
    }
    if (const auto* ib = rdma.find("ibgda_kernel_initiated_rdma_primitives")) {
        JsonValue pp = *ib;
        if (const auto* nv_pp = rdma.find("nvlink_ptx_onesided_pingpong")) {
            pp["nvlink_ptx_onesided_pingpong"] = *nv_pp;
        }
        out["ptx_rdma_doorbell_and_pingpong"] = std::move(pp);
    }
    if (const auto* coh = rdma.find("rdma_receiver_coherence_boundaries")) {
        out["proxy_and_sys_fence_overhead_cycles"] = *coh;
    }

    out["cluster_and_nvlink_topology"] = std::move(topo);
    out["ptx_rdma_and_consistency_boundaries"] = std::move(rdma);
    return out;
}

}  // namespace interconnect
}  // namespace gpucalib
