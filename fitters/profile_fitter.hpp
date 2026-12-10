#pragma once

// White-Box Hardware Parameter Fitter (fitters/profile_fitter.hpp).
// Calibrates Smooth-Roofline exponent p, cache hierarchy steps, Little's Law half-saturation
// bytes V_{1/2}, per-wave in-flight bytes, co-issue efficiency tables eta, and S0/S1/S2
// provenance records directly from raw microbenchmark JSON outputs (zero magic priors).

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "core/benchmark_runner.hpp"
#include "core/profile_schema.hpp"
#include "hal/hal_common.cuh"
#include "json_writer.hpp"

namespace gpucalib {
namespace fitters {

namespace detail {

inline double calc_mape_pct(const std::vector<double>& actuals, const std::vector<double>& preds) {
    if (actuals.empty() || actuals.size() != preds.size()) return 0.0;
    double sum_rel = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i < actuals.size(); ++i) {
        if (std::abs(actuals[i]) > 1e-12) {
            sum_rel += 100.0 * std::abs(preds[i] - actuals[i]) / std::abs(actuals[i]);
            ++cnt;
        }
    }
    return (cnt > 0) ? (sum_rel / static_cast<double>(cnt)) : 0.0;
}

// Least-squares log-relative fit of Smooth-Roofline exponent p in [1.3, 12.0]:
//   P_pred(AI) = ( (AI * BW_0)^(-p) + P_peak^(-p) )^(-1/p)
inline std::pair<double, double> fit_smooth_roofline_p(const JsonValue& curve_summary) {
    const auto* pts_j = curve_summary.find("sweep_points");
    const auto* bw0_j = curve_summary.find("zero_compute_peak_bw_gbps");
    const auto* pk_j = curve_summary.find("asymptotic_peak_tflops_or_tops");
    if (!pts_j || !bw0_j || !pk_j || !pts_j->is_array()) {
        return {4.0, 0.0};
    }

    const double bw_gbps = bw0_j->as_double();
    const double peak_tflops = pk_j->as_double();
    if (bw_gbps <= 1e-9 || peak_tflops <= 1e-9) {
        return {4.0, 0.0};
    }

    std::vector<double> ais;
    std::vector<double> actuals;
    for (const auto& row : pts_j->as_array()) {
        const auto* ai_p = row.find("arithmetic_intensity_ops_per_byte");
        const auto* pf_p = row.find("achieved_compute_tflops_or_tops");
        if (!ai_p || !pf_p) continue;
        const double ai = ai_p->as_double();
        const double pf = pf_p->as_double();
        if (ai > 0.0 && pf > 1e-9) {
            ais.push_back(ai);
            actuals.push_back(pf);
        }
    }
    if (ais.size() < 3) return {4.0, 0.0};

    auto eval_pred = [&](double ai, double p) -> double {
        const double mem_bound_tflops = (ai * bw_gbps) * 1e-3;
        const double inv_m = std::pow(std::max(1e-12, mem_bound_tflops), -p);
        const double inv_c = std::pow(std::max(1e-12, peak_tflops), -p);
        return std::pow(inv_m + inv_c, -1.0 / p);
    };

    double best_p = 4.0;
    double best_loss = 1e300;
    for (int step = 130; step <= 1200; ++step) {
        const double cand_p = static_cast<double>(step) * 0.01;
        double loss = 0.0;
        for (size_t i = 0; i < ais.size(); ++i) {
            const double pred = eval_pred(ais[i], cand_p);
            const double rel = (pred - actuals[i]) / actuals[i];
            loss += rel * rel;
        }
        if (loss < best_loss) {
            best_loss = loss;
            best_p = cand_p;
        }
    }

    std::vector<double> preds(ais.size());
    for (size_t i = 0; i < ais.size(); ++i) {
        preds[i] = eval_pred(ais[i], best_p);
    }
    return {best_p, calc_mape_pct(actuals, preds)};
}

// Least-squares fit of per-wave effective in-flight bytes V_wave on Little's Law curve:
//   BW_pred(W) = BW_peak * (W * V_wave) / (W * V_wave + V_half)
inline std::pair<double, double> fit_inflight_bytes_per_wave(
    const JsonValue& littles_law_obj, double bw_peak, double v_half_bytes) {
    const auto* curve_j = littles_law_obj.find("concurrency_curve");
    if (!curve_j || !curve_j->is_array() || bw_peak <= 1e-9 || v_half_bytes <= 1e-6) {
        return {512.0, 0.0};
    }

    std::vector<double> waves;
    std::vector<double> actual_bws;
    for (const auto& row : curve_j->as_array()) {
        const auto* w_p = row.find("active_warps_chipwide");
        const auto* b_p = row.find("achieved_hbm_bw_gbps");
        if (w_p && b_p && w_p->as_double() > 0.0 && b_p->as_double() > 0.0) {
            waves.push_back(w_p->as_double());
            actual_bws.push_back(b_p->as_double());
        }
    }
    if (waves.size() < 2) return {512.0, 0.0};

    double best_v = 512.0;
    double best_mape = 1e300;
    for (int cand = 128; cand <= 2048; cand += 8) {
        const double vw = static_cast<double>(cand);
        std::vector<double> preds(waves.size());
        for (size_t i = 0; i < waves.size(); ++i) {
            const double vin = waves[i] * vw;
            preds[i] = bw_peak * (vin / (vin + v_half_bytes));
        }
        const double m = calc_mape_pct(actual_bws, preds);
        if (m < best_mape) {
            best_mape = m;
            best_v = vw;
        }
    }
    return {best_v, best_mape};
}

}  // namespace detail

inline CalibratedModelSummary fit_calibrated_model_summary(
    const DeviceContext& ctx,
    const ProbeTelemetryRunner& telemetry,
    const JsonValue& root) {
    CalibratedModelSummary m{};

    // 1. S0 Hardware Identity & Frequency Telemetry
    m.device_name = std::string(ctx.prop.name);
    m.arch_code = ctx.arch_string();
    m.sm_count = ctx.sm_count();
    m.wave_size = ctx.wave_size();
    m.tmem_per_sm_bytes = static_cast<uint64_t>(ctx.tmem_per_sm_bytes());
    m.l2_total_bytes = static_cast<uint64_t>(ctx.reported_l2_bytes());
    m.burst_sm_clock_mhz = telemetry.max_observed_sm_mhz();
    m.sustained_sm_clock_mhz = telemetry.median_post_sm_mhz();

    // 2. Memory Hierarchy, Little's Law & Loaded Latency
    if (const auto* mem_sub = root.find("memory_subsystem")) {
        if (const auto* hier = mem_sub->find("hierarchy_and_topology")) {
            if (const auto* det = hier->find("detected_hierarchy")) {
                if (const auto* l1 = det->find("l1_data_cache")) {
                    if (const auto* cap = l1->find("capacity_per_sm_bytes")) {
                        m.l1_capacity_bytes = cap->as_uint64();
                    }
                    if (const auto* cyc = l1->find("hit_latency_cycles")) {
                        m.l1_hit_cycles = cyc->as_double();
                    }
                }
                if (const auto* l2 = det->find("l2_cache")) {
                    if (const auto* cap = l2->find("total_capacity_bytes")) {
                        m.l2_total_bytes = cap->as_uint64(m.l2_total_bytes);
                    }
                    int parts = 1;
                    if (const auto* pc = l2->find("partition_count")) {
                        parts = std::max(1, static_cast<int>(pc->as_int64(1)));
                    }
                    m.l2_local_partition_bytes = m.l2_total_bytes / static_cast<uint64_t>(parts);
                    if (const auto* near_c = l2->find("near_partition_hit_cycles")) {
                        m.l2_near_hit_cycles = near_c->as_double();
                    } else if (const auto* hit_c = l2->find("hit_latency_cycles")) {
                        m.l2_near_hit_cycles = hit_c->as_double();
                    }
                    if (const auto* far_c = l2->find("far_partition_hit_cycles")) {
                        m.l2_far_hit_cycles = far_c->as_double();
                    } else {
                        m.l2_far_hit_cycles = m.l2_near_hit_cycles;
                    }
                }
            }

            double hbm_zero_ns = 0.0;
            if (const auto* ll_lat = hier->find("loaded_latency_vs_bandwidth")) {
                if (const auto* uc = ll_lat->find("unloaded_hbm_latency_cycles")) {
                    m.hbm_zero_load_cycles = uc->as_double();
                }
                if (const auto* un = ll_lat->find("unloaded_hbm_latency_ns")) {
                    hbm_zero_ns = un->as_double();
                }
                if (const auto* mult = ll_lat->find("max_loaded_latency_multiplier")) {
                    m.loaded_latency_max_multiplier = mult->as_double(1.0);
                }
            }

            if (const auto* sat = hier->find("hbm_littles_law_saturation")) {
                if (const auto* pbw = sat->find("peak_hbm_read_bw_gbps")) {
                    m.hbm_peak_read_gbps = pbw->as_double();
                }
                // Derive Little's Law half-saturation V_{1/2} = BW_peak * Lat_0 (GB/s * ns == Bytes)
                if (m.hbm_peak_read_gbps > 1e-6 && hbm_zero_ns > 1e-6) {
                    m.littles_law_half_sat_bytes = m.hbm_peak_read_gbps * hbm_zero_ns;
                } else if (const auto* vh = sat->find("half_bandwidth_inflight_bytes_v_half")) {
                    m.littles_law_half_sat_bytes = static_cast<double>(vh->as_uint64());
                }

                auto [vw, vw_mape] = detail::fit_inflight_bytes_per_wave(
                    *sat, m.hbm_peak_read_gbps, std::max(1024.0, m.littles_law_half_sat_bytes));
                m.inflight_bytes_per_wave_base = vw;

                m.fitted_records.push_back(FittedParamRecord{
                    "memory.littles_law_half_sat_bytes",
                    m.littles_law_half_sat_bytes,
                    "Bytes",
                    SoftwareStackTier::kS0_SiliconInvariant,
                    "V_1/2 = BW_peak_hbm_read * Lat_hbm_unloaded (Little's Law zero-free-parameter product)",
                    {"memory.hierarchy_topology.hbm_littles_law_saturation",
                     "memory.hierarchy_topology.loaded_latency_vs_bandwidth"},
                    vw_mape
                });
                m.fitted_records.push_back(FittedParamRecord{
                    "memory.inflight_bytes_per_wave_base",
                    m.inflight_bytes_per_wave_base,
                    "Bytes/Wave",
                    SoftwareStackTier::kS1_BareIsaToolchain,
                    "BW(W) = BW_peak * (W * V_wave) / (W * V_wave + V_1/2) least-squares fit across active wave sweep",
                    {"memory.hierarchy_topology.hbm_littles_law_saturation"},
                    vw_mape
                });
            }
        }

        if (const auto* mat = mem_sub->find("access_pattern_matrix")) {
            if (const auto* r = mat->find("contiguous_read_v4_gbps")) {
                m.hbm_peak_read_gbps = std::max(m.hbm_peak_read_gbps, r->as_double());
            }
            if (const auto* w = mat->find("contiguous_write_cs_v4_gbps")) {
                m.hbm_peak_write_gbps = w->as_double();
            }
            if (const auto* rw = mat->find("contiguous_rw_2to1_gbps")) {
                m.hbm_peak_2r1w_gbps = rw->as_double();
            }
        }
    }

    // 3. Compute Units, Co-Issue Efficiency Matrix & Smooth-Roofline Exponent p
    if (const auto* comp = root.find("compute_subsystem")) {
        const double sustained_ghz = std::max(0.5, m.sustained_sm_clock_mhz * 1e-3);

        auto add_isa_unit = [&](const JsonValue& isa_obj, const char* primary_key,
                                const char* alt_key, const std::string& unit_id) {
            const JsonValue* u = isa_obj.find(primary_key);
            if (!u && alt_key) u = isa_obj.find(alt_key);
            if (u) {
                CalibratedUnitEntry entry{};
                entry.unit_name = unit_id;
                if (const auto* l = u->find("true_latency_cycles")) entry.true_latency_cycles = l->as_double();
                if (const auto* p = u->find("peak_ops_per_cycle_per_sm")) entry.peak_ops_per_cycle_per_sm = p->as_double();
                if (const auto* f = u->find("full_chip_sustained_tops_or_tflops")) {
                    entry.full_chip_sustained_tops = f->as_double();
                } else if (const auto* f2 = u->find("full_chip_sustained_tflops_or_tops")) {
                    entry.full_chip_sustained_tops = f2->as_double();
                } else {
                    entry.full_chip_sustained_tops =
                        entry.peak_ops_per_cycle_per_sm * m.sm_count * sustained_ghz * 1e-3;
                }
                entry.tier = SoftwareStackTier::kS1_BareIsaToolchain;
                m.compute_units[unit_id] = entry;
            }
        };

        if (const auto* isa = comp->find("single_instruction_isa")) {
            add_isa_unit(*isa, "fma.rn.f32", "fp32_fma", "fp32_fma");
            add_isa_unit(*isa, "add.rn.f32", "fp32_add", "fp32_add");
            add_isa_unit(*isa, "fma.rn.f16x2", "fp16x2_fma", "fp16x2_fma");
            add_isa_unit(*isa, "fma.rn.bf16x2", "bf16x2_fma", "bf16x2_fma");
            add_isa_unit(*isa, "add.s32", "int32_add", "int32_add");
            add_isa_unit(*isa, "mad.lo.s32", "int32_mad_lo", "int32_mad");
            add_isa_unit(*isa, "cvt.rn.e4m3x2.f32", "cvt_e4m3x2_f32", "cvt_fp8");
            add_isa_unit(*isa, "cvt.rn.e2m1x2.f32", "cvt_e2m1x2_f32", "cvt_fp4");
        }
        if (const auto* sfu = comp->find("sfu_special_functions")) {
            if (const auto* hw = sfu->find("hardware_approx_mufu")) {
                add_isa_unit(*hw, "ex2.approx.ftz.f32", nullptr, "sfu_ex2");
                add_isa_unit(*hw, "ex2.approx.f16x2", nullptr, "sfu_ex2_f16x2");
                add_isa_unit(*hw, "ex2.approx.ftz.bf16x2", nullptr, "sfu_ex2_bf16x2");
                add_isa_unit(*hw, "rsqrt.approx.ftz.f32", nullptr, "sfu_rsqrt");
                add_isa_unit(*hw, "tanh.approx.f32", nullptr, "sfu_tanh");
                add_isa_unit(*hw, "tanh.approx.bf16x2", nullptr, "sfu_tanh_bf16x2");
            }
        }
        if (const auto* tc = comp->find("tensor_core")) {
            if (const auto* wmma = tc->find("warp_mma_sync")) {
                auto add_mma = [&](const char* k, const std::string& id) {
                    if (const auto* u = wmma->find(k)) {
                        CalibratedUnitEntry e{};
                        e.unit_name = id;
                        if (const auto* l = u->find("true_latency_cycles")) e.true_latency_cycles = l->as_double();
                        if (const auto* p = u->find("peak_math_ops_per_cycle_per_sm")) e.peak_ops_per_cycle_per_sm = p->as_double();
                        if (const auto* f = u->find("full_chip_sustained_tflops_or_tops")) e.full_chip_sustained_tops = f->as_double();
                        m.compute_units[id] = e;
                    }
                };
                add_mma("m16n8k16.f32.f16.f16.f32", "mma_f16");
                add_mma("m16n8k16.f32.bf16.bf16.f32", "mma_bf16");
                add_mma("m16n8k8.f32.tf32.tf32.f32", "mma_tf32");
                add_mma("m16n8k32.f32.e4m3.e4m3.f32", "mma_fp8_e4m3");
                add_mma("m16n8k32.s32.s8.s8.s32", "mma_int8");
            }
            if (const auto* wgmma = tc->find("hopper_wgmma_async")) {
                auto add_wg = [&](const char* k, const std::string& id) {
                    if (const auto* u = wgmma->find(k)) {
                        CalibratedUnitEntry e{};
                        e.unit_name = id;
                        if (const auto* l = u->find("single_group_drain_cycles")) e.true_latency_cycles = l->as_double();
                        if (const auto* p = u->find("pipelined_ops_per_cycle_per_sm")) e.peak_ops_per_cycle_per_sm = p->as_double();
                        if (const auto* f = u->find("full_chip_sustained_tflops_or_tops")) e.full_chip_sustained_tops = f->as_double();
                        m.compute_units[id] = e;
                    }
                };
                add_wg("m64n128k16.f32.bf16.bf16", "wgmma_bf16_n128");
                add_wg("m64n256k16.f32.bf16.bf16", "wgmma_bf16_n256");
                add_wg("m64n128k16.f32.f16.f16", "wgmma_f16_n128");
                add_wg("m64n256k32.f32.e4m3.e4m3", "wgmma_fp8_e4m3_n256");
                add_wg("m64n128k32.s32.s8.s8", "wgmma_int8_n128");
            }
            if (const auto* tc5 = tc->find("blackwell_tcgen05")) {
                auto add_tc5 = [&](const char* k, const std::string& id) {
                    if (const auto* u = tc5->find(k)) {
                        CalibratedUnitEntry e{};
                        e.unit_name = id;
                        if (const auto* l = u->find("single_group_drain_cycles")) e.true_latency_cycles = l->as_double();
                        if (const auto* p = u->find("pipelined_ops_per_cycle_per_sm")) e.peak_ops_per_cycle_per_sm = p->as_double();
                        if (const auto* f = u->find("full_chip_sustained_tflops_or_tops")) e.full_chip_sustained_tops = f->as_double();
                        m.compute_units[id] = e;
                    }
                };
                add_tc5("1sm_m128n128k16.f32.bf16.bf16", "tcgen05_1sm_bf16_n128");
                add_tc5("1sm_m128n256k16.f32.bf16.bf16", "tcgen05_1sm_bf16_n256");
                add_tc5("1sm_m128n256k16.f32.f16.f16", "tcgen05_1sm_fp16_n256");
                add_tc5("1sm_m128n128k8.f32.tf32.tf32", "tcgen05_1sm_tf32_n128");
                add_tc5("1sm_m128n256k32.f32.e4m3.e4m3", "tcgen05_1sm_fp8_n256");
                add_tc5("1sm_m128n256k64.f32.nvfp4.e2m1", "tcgen05_1sm_nvfp4_n256");
                add_tc5("1sm_m128n128k32.s32.s8.s8", "tcgen05_1sm_int8_n128");
                add_tc5("2sm_m256n256k16.f32.bf16.bf16", "tcgen05_2sm_bf16_n256");
                add_tc5("2sm_m256n256k16.f32.f16.f16", "tcgen05_2sm_fp16_n256");
                add_tc5("2sm_m256n128k8.f32.tf32.tf32", "tcgen05_2sm_tf32_n128");
                add_tc5("2sm_m256n256k32.f32.e4m3.e4m3", "tcgen05_2sm_fp8_n256");
                add_tc5("2sm_m256n256k64.f32.nvfp4.e2m1", "tcgen05_2sm_nvfp4_n256");
                add_tc5("2sm_m256n128k32.s32.s8.s8", "tcgen05_2sm_int8_n128");
            }
        }

        if (const auto* conc = comp->find("pipeline_concurrency_matrix")) {
            if (const auto* sw = conc->find("same_warp_interleaved")) {
                for (const auto& kv : sw->as_object()) {
                    if (const auto* eta = kv.second.find("concurrency_efficiency_eta")) {
                        m.co_issue_eta_same_wave[kv.first] = eta->as_double();
                    }
                }
            }
            if (const auto* cw = conc->find("cross_warp_specialized")) {
                for (const auto& kv : cw->as_object()) {
                    if (const auto* eta = kv.second.find("concurrency_efficiency_eta")) {
                        m.co_issue_eta_cross_wave[kv.first] = eta->as_double();
                    }
                }
            }
            if (const auto* wg = conc->find("hopper_wgmma_warpgroup_overlap")) {
                for (const auto& kv : wg->as_object()) {
                    if (const auto* eta = kv.second.find("concurrency_efficiency_eta")) {
                        m.co_issue_eta_cross_wave[kv.first] = eta->as_double();
                    }
                }
            }
            if (const auto* tc5o = conc->find("blackwell_tcgen05_overlap")) {
                for (const auto& kv : tc5o->as_object()) {
                    if (const auto* eta = kv.second.find("concurrency_efficiency_eta")) {
                        m.co_issue_eta_cross_wave[kv.first] = eta->as_double();
                    }
                }
            }
        }

        if (const auto* roof = comp->find("empirical_roofline")) {
            if (const auto* hbm_t = roof->find("hbm_cold_tier")) {
                const JsonValue* ref_curve = hbm_t->find("blackwell_tcgen05_bf16");
                std::string ref_name = "compute.empirical_roofline.hbm_cold_tier.blackwell_tcgen05_bf16";
                if (!ref_curve) {
                    ref_curve = hbm_t->find("hopper_wgmma_bf16");
                    ref_name = "compute.empirical_roofline.hbm_cold_tier.hopper_wgmma_bf16";
                }
                if (!ref_curve) {
                    ref_curve = hbm_t->find("fp32_fma");
                    ref_name = "compute.empirical_roofline.hbm_cold_tier.fp32_fma";
                }
                if (ref_curve) {
                    auto [best_p, p_mape] = detail::fit_smooth_roofline_p(*ref_curve);
                    m.roofline_lp_exponent = best_p;
                    m.fitted_records.push_back(FittedParamRecord{
                        "compute.roofline_lp_exponent",
                        best_p,
                        "dimensionless",
                        SoftwareStackTier::kS1_BareIsaToolchain,
                        "P_pred(AI) = ((AI * BW_0)^(-p) + P_peak^(-p))^(-1/p) least-squares fit across adaptive AI sweep",
                        {ref_name},
                        p_mape
                    });
                }
            }
        }
    }

    // 4. Data Movement (TMA, cp.async, DMA Copy Engines & Overlap)
    if (const auto* mov = root.find("movement_subsystem")) {
        if (const auto* intra = mov->find("intra_sm_and_async_copy")) {
            if (const auto* wcmp = intra->find("global_to_shared_width_comparison")) {
                if (const auto* cg = wcmp->find("cp_async_cg_bypass_l1_16B_gbps")) {
                    m.cp_async_peak_g2s_gbps = cg->as_double();
                }
            }
            if (const auto* tmem = intra->find("blackwell_tmem_and_clc_movement")) {
                const double sm_ghz = std::max(0.5, m.sustained_sm_clock_mhz * 1e-3);
                if (const auto* ld = tmem->find("tmem_ld_32x32b_x16_bytes_per_cycle_sm")) {
                    m.tmem_ld_peak_gbps = ld->as_double() * m.sm_count * sm_ghz;
                }
                if (const auto* cp = tmem->find("tmem_cp_32x128b_warpx4_bytes_per_cycle_sm")) {
                    m.tmem_cp_peak_gbps = cp->as_double() * m.sm_count * sm_ghz;
                }
            }
        }
        if (const auto* tma = mov->find("hopper_tma_engine")) {
            if (const auto* swp = tma->find("tma_1d_tile_size_sweep")) {
                for (const auto& row : swp->as_array()) {
                    if (const auto* b = row.find("full_chip_hbm_g2s_gbps")) {
                        m.tma_peak_g2s_gbps = std::max(m.tma_peak_g2s_gbps, b->as_double());
                    }
                }
            }
        }
        if (const auto* dma = mov->find("dma_engines_and_compute_overlap")) {
            if (const auto* ce = dma->find("dma_copy_engines")) {
                if (const auto* p = ce->find("peak_pinned_h2d_gbps")) m.ce_h2d_peak_gbps = p->as_double();
                if (const auto* p = ce->find("peak_pinned_d2h_gbps")) m.ce_d2h_peak_gbps = p->as_double();
                if (const auto* p = ce->find("peak_d2d_ce_hbm_rw_gbps")) {
                    m.ce_d2d_payload_gbps = 0.5 * p->as_double();
                }
            }
            if (const auto* ov = dma->find("compute_movement_overlap_interference")) {
                if (const auto* sl = ov->find("with_d2d_ce_streaming_gemm_slowdown_pct")) {
                    m.ce_overlap_compute_slowdown_pct = sl->as_double();
                }
            }
        }
    }

    // 5. Interconnect & Consistency/Atomics
    if (const auto* ic = root.find("interconnect_and_rdma")) {
        if (const auto* pr = ic->find("ptx_rdma_and_consistency_boundaries")) {
            if (const auto* ib = pr->find("ibgda_kernel_initiated_rdma_primitives")) {
                if (const auto* sim = ib->find("simulated_via_host_mapped_memory")) {
                    m.ibgda_doorbell_is_host_simulated = sim->as_bool(true);
                }
            }
        }
    }

    if (const auto* ca = root.find("consistency_and_atomics")) {
        if (const auto* at = ca->find("atomic_operations_four_scenarios")) {
            if (const auto* s2 = at->find("scenario2_concurrent_non_colliding")) {
                if (const auto* r32 = s2->find("red.add.u32")) {
                    if (const auto* d = r32->find("distributed_distinct_cacheline_gops")) {
                        m.distributed_atomic_peak_gops = d->as_double();
                    }
                }
            }
            if (const auto* s3 = at->find("scenario3_collision_and_contention")) {
                if (const auto* hs = s3->find("intersm_hotspot_bucket_sweep")) {
                    const auto& arr = hs->as_array();
                    if (!arr.empty()) {
                        if (const auto* g = arr.front().find("atom_add_u32_chipwide_gops")) {
                            m.single_hotspot_atomic_gops = g->as_double();
                        }
                    }
                }
            }
        }
    }

    return m;
}

}  // namespace fitters
}  // namespace gpucalib
