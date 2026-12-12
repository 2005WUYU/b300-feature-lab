#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <utility>

#include "01_compute/compute_bench.cuh"
#include "02_memory/memory_bench.cuh"
#include "03_movement/movement_bench.cuh"
#include "04_interconnect_rdma/interconnect_rdma_bench.cuh"
#include "05_consistency_atomics/consistency_atomics_bench.cuh"
#include "core/benchmark_runner.hpp"
#include "hal/hal_common.cuh"
#include "json_writer.hpp"
#include "nvml_monitor.hpp"
#include "profile_fitter.hpp"

namespace gpucalib {
namespace {

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "Options:\n"
        "  --device <id>                 GPU device index (default: 0)\n"
        "  --suite <name>                Top-level: all | compute | memory | movement | interconnect | consistency\n"
        "                                Sub-suites: isa | sfu | tensor | concurrency | roofline |\n"
        "                                            hierarchy | access | hazards | special |\n"
        "                                            intra_move | tma | dma_overlap |\n"
        "                                            nvlink | ptx_rdma | fences | atomics\n"
        "  --output <path>               Output JSON profile path (default: profiles/calibrated_profile.json)\n"
        "  --rounds <N>                  Timed measurement rounds per point (default: 15)\n"
        "  --quick                       Fast calibration mode (fewer rounds and smaller HBM sweep buffer)\n"
        "  --no-adaptive                 Disable second-order knee detection & local sweep densification\n"
        "  --ibgda-uar-bar-addr <hex>    Optional physical RNIC PCIe BAR0 UAR GPU-mapped address (default: 0 = host-simulated)\n"
        "  --quiet                       Suppress step-by-step console logs\n"
        "  --help, -h                    Show this help message\n",
        prog);
}

std::string iso8601_utc_now() {
    std::time_t now = std::time(nullptr);
    std::tm utc_tm{};
#if defined(_WIN32)
    gmtime_s(&utc_tm, &now);
#else
    gmtime_r(&now, &utc_tm);
#endif
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc_tm);
    return std::string(buf);
}

}  // namespace
}  // namespace gpucalib

int main(int argc, char** argv) {
    using namespace gpucalib;

    BenchmarkConfig cfg;
    std::string suite = "all";
    std::string output_path = "profiles/calibrated_profile.json";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            cfg.device_id = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--suite") == 0 && i + 1 < argc) {
            suite = argv[++i];
        } else if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            output_path = argv[++i];
        } else if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
            cfg.timed_rounds = std::max(3, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--quick") == 0) {
            cfg.quick_mode = true;
        } else if (std::strcmp(argv[i], "--no-adaptive") == 0) {
            cfg.enable_adaptive_sweep = false;
        } else if (std::strcmp(argv[i], "--ibgda-uar-bar-addr") == 0 && i + 1 < argc) {
            cfg.ibgda_uar_bar_ptr = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 0));
        } else if (std::strcmp(argv[i], "--quiet") == 0) {
            cfg.verbose = false;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    DeviceContext ctx(cfg.device_id);
    NvmlMonitor nvml;
    L2FlushController l2_flusher(ctx);
    ProbeTelemetryRunner telemetry(ctx, cfg, nvml);

    const double pre_sm_mhz = telemetry.initial_burst_mhz();
    const NvmlSnapshot& pre_nvml = telemetry.initial_nvml();

    if (cfg.verbose) {
        std::printf("================================================================\n");
        std::printf(" GPU Hardware Performance Calibrator (4-Layer HAL Architecture)\n");
        std::printf(" Target Device : [%d] %s (Arch %s, %d SMs, Wave=%d)\n",
                    ctx.device_id, ctx.prop.name, ctx.arch_string().c_str(),
                    ctx.sm_count(), ctx.wave_size());
        std::printf(" Silicon Clock : %.2f MHz (on-chip cycle/timer ratio)\n", pre_sm_mhz);
        if (pre_nvml.available) {
            std::printf(" NVML Snapshot : SM %u MHz, Mem %u MHz, Temp %u C, Power %.1f W\n",
                        pre_nvml.sm_clock_mhz, pre_nvml.mem_clock_mhz,
                        pre_nvml.temperature_c, pre_nvml.power_mw / 1000.0);
        }
        std::printf(" Mode          : %s (warmup=%d, rounds=%d, adaptive=%s)\n",
                    cfg.quick_mode ? "QUICK" : "FULL",
                    cfg.effective_warmup(), cfg.effective_rounds(),
                    cfg.enable_adaptive_sweep ? "ON" : "OFF");
        std::printf("================================================================\n");
    }

    JsonValue root = JsonValue::object();
    root["schema_version"] = "2.1.0-modular-hal";
    root["timestamp_utc"] = iso8601_utc_now();

    if (suite == "all") {
        root["compute_subsystem"] =
            compute::run_all_compute_benchmarks(ctx, cfg, l2_flusher, &telemetry);
        root["memory_subsystem"] =
            memory::run_all_memory_benchmarks(ctx, cfg, l2_flusher, &telemetry);
        root["movement_subsystem"] =
            movement::run_all_movement_benchmarks(ctx, cfg, l2_flusher, &telemetry);
        root["interconnect_and_rdma"] =
            interconnect::run_all_interconnect_rdma_benchmarks(ctx, cfg, l2_flusher, &telemetry);
        root["consistency_and_atomics"] =
            consistency::run_all_consistency_atomics_benchmarks(ctx, cfg, l2_flusher, &telemetry);
    } else if (suite == "compute") {
        root["compute_subsystem"] =
            compute::run_all_compute_benchmarks(ctx, cfg, l2_flusher, &telemetry);
    } else if (suite == "memory") {
        root["memory_subsystem"] =
            memory::run_all_memory_benchmarks(ctx, cfg, l2_flusher, &telemetry);
    } else if (suite == "movement") {
        root["movement_subsystem"] =
            movement::run_all_movement_benchmarks(ctx, cfg, l2_flusher, &telemetry);
    } else if (suite == "interconnect") {
        root["interconnect_and_rdma"] =
            interconnect::run_all_interconnect_rdma_benchmarks(ctx, cfg, l2_flusher, &telemetry);
    } else if (suite == "consistency") {
        root["consistency_and_atomics"] =
            consistency::run_all_consistency_atomics_benchmarks(ctx, cfg, l2_flusher, &telemetry);
    } else if (suite == "isa") {
        JsonValue c = JsonValue::object();
        c["single_instruction_isa"] = telemetry.run_subprobe(
            "compute.single_isa", SoftwareStackTier::kS0_SiliconInvariant,
            [&]() { return compute::run_single_isa_benchmarks(ctx, cfg); });
        root["compute_subsystem"] = std::move(c);
    } else if (suite == "sfu") {
        JsonValue c = JsonValue::object();
        c["sfu_special_functions"] = telemetry.run_subprobe(
            "compute.sfu", SoftwareStackTier::kS0_SiliconInvariant,
            [&]() { return compute::run_sfu_benchmarks(ctx, cfg); });
        root["compute_subsystem"] = std::move(c);
    } else if (suite == "tensor") {
        JsonValue c = JsonValue::object();
        c["tensor_core"] = telemetry.run_subprobe(
            "compute.tensor_core", SoftwareStackTier::kS1_BareIsaToolchain,
            [&]() { return compute::run_tensor_core_benchmarks(ctx, cfg); });
        root["compute_subsystem"] = std::move(c);
    } else if (suite == "concurrency") {
        JsonValue c = JsonValue::object();
        c["pipeline_concurrency_matrix"] = telemetry.run_subprobe(
            "compute.pipeline_concurrency", SoftwareStackTier::kS0_SiliconInvariant,
            [&]() { return compute::run_pipeline_concurrency_benchmarks(ctx, cfg); });
        root["compute_subsystem"] = std::move(c);
    } else if (suite == "roofline") {
        JsonValue c = JsonValue::object();
        JsonValue roof = telemetry.run_subprobe(
            "compute.empirical_roofline", SoftwareStackTier::kS1_BareIsaToolchain,
            [&]() { return compute::run_roofline_sweep_benchmarks(ctx, cfg, l2_flusher); });
        if (const auto* lut = roof.find("empirical_roofline_lut")) {
            c["empirical_roofline_lut"] = *lut;
        }
        c["empirical_roofline"] = std::move(roof);
        root["compute_subsystem"] = std::move(c);
    } else if (suite == "hierarchy") {
        JsonValue m = JsonValue::object();
        JsonValue hier = telemetry.run_subprobe(
            "memory.hierarchy_topology", SoftwareStackTier::kS0_SiliconInvariant,
            [&]() { return memory::run_hierarchy_topology_benchmarks(ctx, cfg, l2_flusher); });
        if (const auto* dh = hier.find("detected_hierarchy")) {
            m["detected_hierarchy"] = *dh;
        }
        m["hierarchy_and_topology"] = std::move(hier);
        root["memory_subsystem"] = std::move(m);
    } else if (suite == "access") {
        JsonValue m = JsonValue::object();
        JsonValue mat = telemetry.run_subprobe(
            "memory.access_matrix", SoftwareStackTier::kS0_SiliconInvariant,
            [&]() { return memory::run_access_matrix_benchmarks(ctx, cfg, l2_flusher); });
        m["access_pattern_bw_lut"] = mat;
        m["access_pattern_matrix"] = std::move(mat);
        root["memory_subsystem"] = std::move(m);
    } else if (suite == "hazards") {
        JsonValue m = JsonValue::object();
        JsonValue haz = telemetry.run_subprobe(
            "memory.data_hazards", SoftwareStackTier::kS0_SiliconInvariant,
            [&]() { return memory::run_data_hazards_benchmarks(ctx, cfg); });
        m["hazards_cycles"] = haz;
        m["data_hazards_raw_war_waw"] = std::move(haz);
        root["memory_subsystem"] = std::move(m);
    } else if (suite == "special") {
        JsonValue m = JsonValue::object();
        JsonValue spec = telemetry.run_subprobe(
            "memory.special_patterns", SoftwareStackTier::kS1_BareIsaToolchain,
            [&]() { return memory::run_special_patterns_benchmarks(ctx, cfg, l2_flusher); });
        m["special_patterns"] = spec;
        m["special_operator_patterns"] = std::move(spec);
        root["memory_subsystem"] = std::move(m);
    } else if (suite == "intra_move") {
        JsonValue mv = JsonValue::object();
        JsonValue intra = telemetry.run_subprobe(
            "movement.intra_sm_async", SoftwareStackTier::kS1_BareIsaToolchain,
            [&]() { return movement::run_intra_sm_movement_benchmarks(ctx, cfg, l2_flusher); });
        mv["cp_async_lut"] = intra;
        mv["intra_sm_and_async_copy"] = std::move(intra);
        root["movement_subsystem"] = std::move(mv);
    } else if (suite == "tma") {
        JsonValue mv = JsonValue::object();
        JsonValue tma = telemetry.run_subprobe(
            "movement.hopper_tma", SoftwareStackTier::kS1_BareIsaToolchain,
            [&]() { return movement::run_tma_benchmarks(ctx, cfg, l2_flusher); });
        mv["tma_bulk_and_multicast_lut"] = tma;
        mv["hopper_tma_engine"] = std::move(tma);
        root["movement_subsystem"] = std::move(mv);
    } else if (suite == "dma_overlap") {
        JsonValue mv = JsonValue::object();
        JsonValue dma = telemetry.run_subprobe(
            "movement.dma_and_overlap", SoftwareStackTier::kS2_VendorRuntimeLib,
            [&]() { return movement::run_dma_and_overlap_benchmarks(ctx, cfg, l2_flusher); });
        if (const auto* ce = dma.find("dma_copy_engines")) {
            mv["dma_copy_engines"] = *ce;
        }
        if (const auto* ov = dma.find("compute_movement_overlap_interference")) {
            mv["compute_movement_overlap_degradation_lut"] = *ov;
        }
        mv["dma_engines_and_compute_overlap"] = std::move(dma);
        root["movement_subsystem"] = std::move(mv);
    } else if (suite == "nvlink") {
        JsonValue ic = JsonValue::object();
        ic["cluster_and_nvlink_topology"] = telemetry.run_subprobe(
            "interconnect.cluster_and_nvlink", SoftwareStackTier::kS1_BareIsaToolchain,
            [&]() { return interconnect::run_intra_and_nvlink_benchmarks(ctx, cfg, l2_flusher); });
        root["interconnect_and_rdma"] = std::move(ic);
    } else if (suite == "ptx_rdma") {
        JsonValue ic = JsonValue::object();
        ic["ptx_rdma_and_consistency_boundaries"] = telemetry.run_subprobe(
            "interconnect.ptx_rdma_and_ibgda", SoftwareStackTier::kS2_VendorRuntimeLib,
            [&]() { return interconnect::run_ptx_rdma_and_consistency_benchmarks(ctx, cfg, l2_flusher); });
        root["interconnect_and_rdma"] = std::move(ic);
    } else if (suite == "fences") {
        JsonValue ca = JsonValue::object();
        ca["fences_and_memory_orderings"] = telemetry.run_subprobe(
            "consistency.fences_and_orderings", SoftwareStackTier::kS0_SiliconInvariant,
            [&]() { return consistency::run_fences_and_orderings_benchmarks(ctx, cfg, l2_flusher); });
        root["consistency_and_atomics"] = std::move(ca);
    } else if (suite == "atomics") {
        JsonValue ca = JsonValue::object();
        ca["atomic_operations_four_scenarios"] = telemetry.run_subprobe(
            "consistency.atomics_four_scenarios", SoftwareStackTier::kS1_BareIsaToolchain,
            [&]() { return consistency::run_atomics_full_suite_benchmarks(ctx, cfg, l2_flusher); });
        root["consistency_and_atomics"] = std::move(ca);
    } else {
        std::fprintf(stderr, "Unsupported suite '%s'\n", suite.c_str());
        return 1;
    }

    const double post_sm_mhz = measure_silicon_sm_clock_mhz(ctx, false);
    const NvmlSnapshot post_nvml = nvml.query(cfg.device_id);
    const double calibrated_mem_mhz = post_nvml.available
        ? static_cast<double>(post_nvml.mem_clock_mhz)
        : (pre_nvml.available ? static_cast<double>(pre_nvml.mem_clock_mhz) : 0.0);

    const double clock_drift_pct =
        (pre_sm_mhz > 1e-6) ? (100.0 * std::abs(post_sm_mhz - pre_sm_mhz) / pre_sm_mhz) : 0.0;
    const double max_clock_span_pct = (telemetry.max_observed_sm_mhz() > 1e-6)
        ? (100.0 * (telemetry.max_observed_sm_mhz() - telemetry.min_observed_sm_mhz()) /
           telemetry.max_observed_sm_mhz())
        : 0.0;

    bool any_throttled = false;
    for (const auto& rec : telemetry.records()) {
        if (rec.thermal_throttling_suspected) {
            any_throttled = true;
            break;
        }
    }

    root["device_meta"] = ctx.to_json(telemetry.median_post_sm_mhz(), calibrated_mem_mhz);
    root["per_probe_telemetry"] = telemetry.timeline_to_json();

    JsonValue env = JsonValue::object();
    env["silicon_sm_clock_pre_mhz"] = pre_sm_mhz;
    env["silicon_sm_clock_post_mhz"] = post_sm_mhz;
    env["max_observed_silicon_sm_clock_mhz"] = telemetry.max_observed_sm_mhz();
    env["min_observed_silicon_sm_clock_mhz"] = telemetry.min_observed_sm_mhz();
    env["median_sustained_silicon_sm_clock_mhz"] = telemetry.median_post_sm_mhz();
    env["clock_drift_pct"] = clock_drift_pct;
    env["max_inter_probe_clock_span_pct"] = max_clock_span_pct;
    env["clock_stable"] = (clock_drift_pct < 2.0 && !any_throttled);
    env["thermal_throttling_detected"] = any_throttled;
    env["suite"] = suite;
    env["quick_mode"] = cfg.quick_mode;
    env["warmup_rounds"] = cfg.effective_warmup();
    env["timed_rounds"] = cfg.effective_rounds();
    env["adaptive_sweep_enabled"] = cfg.enable_adaptive_sweep;
    env["ibgda_uar_bar_override_active"] = (cfg.ibgda_uar_bar_ptr != 0);
    env["nvml_pre"] = pre_nvml.to_json();
    env["nvml_post"] = post_nvml.to_json();
    root["calibration_environment"] = std::move(env);

    root["calibrated_model_summary"] =
        fitters::fit_calibrated_model_summary(ctx, telemetry, root).to_json();

    root.write_to_file(output_path);

    if (cfg.verbose) {
        std::printf("\n[DONE] Hardware calibration profile written to: %s\n", output_path.c_str());
        std::printf("       Observed SM Clock Range: %.1f ~ %.1f MHz (Sustained Median: %.1f MHz)\n",
                    telemetry.min_observed_sm_mhz(), telemetry.max_observed_sm_mhz(),
                    telemetry.median_post_sm_mhz());
        if (any_throttled || max_clock_span_pct >= 5.0) {
            std::printf("[WARN] Detected SM clock drop of %.2f%% across sub-probes. "
                        "Consider locking GPU clocks via 'nvidia-smi -lgc' for deterministic wall-clock runs.\n",
                        max_clock_span_pct);
        }
    }
    return 0;
}
