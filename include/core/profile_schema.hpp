#pragma once

// Strongly-Typed Calibrated Hardware Profile Schema & JSON Serializer (profile_schema.hpp).
// Separates calibrated hardware parameters by Software-Stack Coupling Tier:
//   - S0: Silicon Physical Invariants (latency ticks, wave size, SM count, cache capacities)
//   - S1: Bare ISA / Compiler / Firmware Ceilings (sustained TFLOPS/GBs, roofline p, spill slope)
//   - S2: Vendor Driver / Copy Engine / Runtime Characteristics (CE H2D/D2H/P2P, simulated MMIO)

#include <cstdint>
#include <map>
#include <optional>
#include <limits>
#include <string>
#include <vector>

#include "core/benchmark_runner.hpp"
#include "json_writer.hpp"

namespace gpucalib {

// Throughput, latency and capacity must be positive to be usable.
// The legacy numeric structs use zero for "missing". Keep it out of JSON.
template <typename T>
inline JsonValue positive_profile_metric(T value) {
    return value > 0 ? JsonValue(value) : JsonValue(nullptr);
}

struct FittedParamRecord {
    std::string param_name;
    double value = 0.0;
    std::string unit;
    SoftwareStackTier tier = SoftwareStackTier::kS1_BareIsaToolchain;
    std::string formula_desc;
    std::vector<std::string> source_probes;
    double fit_mape_pct = std::numeric_limits<double>::quiet_NaN();

    JsonValue to_json() const {
        JsonValue j = JsonValue::object();
        j["param_name"] = param_name;
        j["value"] = value;
        j["unit"] = unit;
        j["tier"] = tier_to_cstr(tier);
        j["formula_desc"] = formula_desc;
        JsonValue srcs = JsonValue::array();
        for (const auto& s : source_probes) srcs.push_back(s);
        j["source_probes"] = std::move(srcs);
        j["fit_mape_pct"] = fit_mape_pct;
        return j;
    }

    static FittedParamRecord from_json(const JsonValue& j) {
        FittedParamRecord r{};
        if (const auto* p = j.find("param_name")) r.param_name = p->as_string();
        if (const auto* p = j.find("value")) r.value = p->as_double();
        if (const auto* p = j.find("unit")) r.unit = p->as_string();
        if (const auto* p = j.find("tier")) {
            const std::string ts = p->as_string("S1");
            if (ts == "S0") r.tier = SoftwareStackTier::kS0_SiliconInvariant;
            else if (ts == "S2") r.tier = SoftwareStackTier::kS2_VendorRuntimeLib;
            else r.tier = SoftwareStackTier::kS1_BareIsaToolchain;
        }
        if (const auto* p = j.find("formula_desc")) r.formula_desc = p->as_string();
        if (const auto* p = j.find("source_probes")) {
            for (const auto& item : p->as_array()) r.source_probes.push_back(item.as_string());
        }
        if (const auto* p = j.find("fit_mape_pct")) r.fit_mape_pct = p->as_double(r.fit_mape_pct);
        return r;
    }
};

struct CalibratedUnitEntry {
    std::string unit_name;
    double single_group_drain_cycles = 0.0;  // async MMA + commit + wait
    double true_latency_cycles = 0.0;        // S0
    double peak_ops_per_cycle_per_sm = 0.0;  // S1
    double full_chip_sustained_tops = 0.0;   // S1
    SoftwareStackTier tier = SoftwareStackTier::kS1_BareIsaToolchain;

    JsonValue to_json() const {
        JsonValue j = JsonValue::object();
        j["unit_name"] = unit_name;
        j["single_group_drain_cycles"] = positive_profile_metric(single_group_drain_cycles);
        j["true_latency_cycles"] = positive_profile_metric(true_latency_cycles);
        j["peak_ops_per_cycle_per_sm"] = positive_profile_metric(peak_ops_per_cycle_per_sm);
        j["full_chip_sustained_tops"] = positive_profile_metric(full_chip_sustained_tops);
        j["tier"] = tier_to_cstr(tier);
        return j;
    }

    static CalibratedUnitEntry from_json(const JsonValue& j) {
        CalibratedUnitEntry u{};
        if (const auto* p = j.find("unit_name")) u.unit_name = p->as_string();
        if (const auto* p = j.find("single_group_drain_cycles")) u.single_group_drain_cycles = p->as_double();
        if (const auto* p = j.find("true_latency_cycles")) u.true_latency_cycles = p->as_double();
        if (const auto* p = j.find("peak_ops_per_cycle_per_sm")) u.peak_ops_per_cycle_per_sm = p->as_double();
        if (const auto* p = j.find("full_chip_sustained_tops")) u.full_chip_sustained_tops = p->as_double();
        if (const auto* p = j.find("tier")) {
            u.tier = (p->as_string() == "S0") ? SoftwareStackTier::kS0_SiliconInvariant
                                              : SoftwareStackTier::kS1_BareIsaToolchain;
        }
        return u;
    }
};

struct CalibratedModelSummary {
    // S0: Silicon Invariants
    std::string device_name;
    std::string arch_code;
    int sm_count = 0;
    int wave_size = 0;
    uint64_t l1_capacity_bytes = 0;
    uint64_t tmem_per_sm_bytes = 0;
    uint64_t l2_local_partition_bytes = 0;
    uint64_t l2_total_bytes = 0;
    double l1_hit_cycles = 0.0;
    double l2_cg_hit_cycles = 0.0;
    double l2_near_hit_cycles = 0.0;
    double l2_far_hit_cycles = 0.0;
    double hbm_zero_load_cycles = 0.0;
    double littles_law_half_sat_bytes = 0.0;

    // S1: Bare ISA / Toolchain Ceilings
    double burst_sm_clock_mhz = 0.0;
    double sustained_sm_clock_mhz = 0.0;
    double roofline_lp_exponent = 0;
    double hbm_peak_read_gbps = 0.0;
    double hbm_peak_write_gbps = 0.0;
    double hbm_peak_2r1w_gbps = 0.0;
    double loaded_latency_max_multiplier = 0;
    double inflight_bytes_per_wave_base = 0;
    double tma_peak_g2s_gbps = 0.0;
    double cp_async_peak_g2s_gbps = 0.0;
    double tmem_ld_peak_gbps = 0.0;
    double tmem_cp_peak_gbps = 0.0;
    double single_hotspot_atomic_gops = 0.0;
    double distributed_atomic_peak_gops = 0.0;
    std::map<std::string, CalibratedUnitEntry> compute_units;
    std::map<std::string, double> co_issue_eta_same_wave;
    std::map<std::string, double> co_issue_eta_cross_wave;

    // S2: Runtime / Copy Engine / Simulated MMIO Characteristics
    double ce_h2d_peak_gbps = 0.0;
    double ce_d2h_peak_gbps = 0.0;
    double ce_d2d_payload_gbps = 0.0;
    double ce_overlap_compute_slowdown_pct = std::numeric_limits<double>::quiet_NaN();
    std::optional<bool> ibgda_doorbell_is_host_simulated;

    // Provenance records
    std::vector<FittedParamRecord> fitted_records;

    JsonValue to_json() const {
        JsonValue s0 = JsonValue::object();
        s0["tier"] = "S0";
        s0["device_name"] = device_name;
        s0["arch_code"] = arch_code;
        s0["sm_count"] = positive_profile_metric(sm_count);
        s0["wave_size"] = positive_profile_metric(wave_size);
        s0["l1_capacity_bytes"] = positive_profile_metric(l1_capacity_bytes);
        s0["tmem_per_sm_bytes"] = positive_profile_metric(tmem_per_sm_bytes);
        s0["l2_local_partition_bytes"] = positive_profile_metric(l2_local_partition_bytes);
        s0["l2_total_bytes"] = positive_profile_metric(l2_total_bytes);
        s0["l1_hit_cycles"] = positive_profile_metric(l1_hit_cycles);
        s0["l2_cg_hit_cycles"] = positive_profile_metric(l2_cg_hit_cycles);
        s0["l2_near_hit_cycles"] = positive_profile_metric(l2_near_hit_cycles);
        s0["l2_far_hit_cycles"] = positive_profile_metric(l2_far_hit_cycles);
        s0["hbm_zero_load_cycles"] = positive_profile_metric(hbm_zero_load_cycles);
        s0["littles_law_half_sat_bytes"] = positive_profile_metric(littles_law_half_sat_bytes);

        JsonValue s1 = JsonValue::object();
        s1["tier"] = "S1";
        s1["burst_sm_clock_mhz"] = positive_profile_metric(burst_sm_clock_mhz);
        s1["sustained_sm_clock_mhz"] = positive_profile_metric(sustained_sm_clock_mhz);
        s1["roofline_lp_exponent"] = positive_profile_metric(roofline_lp_exponent);
        s1["hbm_peak_read_gbps"] = positive_profile_metric(hbm_peak_read_gbps);
        s1["hbm_peak_write_gbps"] = positive_profile_metric(hbm_peak_write_gbps);
        s1["hbm_peak_2r1w_gbps"] = positive_profile_metric(hbm_peak_2r1w_gbps);
        s1["loaded_latency_max_multiplier"] = positive_profile_metric(loaded_latency_max_multiplier);
        s1["inflight_bytes_per_wave_base"] = positive_profile_metric(inflight_bytes_per_wave_base);
        s1["tma_peak_g2s_gbps"] = positive_profile_metric(tma_peak_g2s_gbps);
        s1["cp_async_peak_g2s_gbps"] = positive_profile_metric(cp_async_peak_g2s_gbps);
        s1["tmem_ld_peak_gbps"] = positive_profile_metric(tmem_ld_peak_gbps);
        s1["tmem_cp_peak_gbps"] = positive_profile_metric(tmem_cp_peak_gbps);
        s1["single_hotspot_atomic_gops"] = positive_profile_metric(single_hotspot_atomic_gops);
        s1["distributed_atomic_peak_gops"] = positive_profile_metric(distributed_atomic_peak_gops);

        JsonValue units_j = JsonValue::object();
        for (const auto& kv : compute_units) {
            units_j[kv.first] = kv.second.to_json();
        }
        s1["compute_units"] = std::move(units_j);

        JsonValue eta_same = JsonValue::object();
        for (const auto& kv : co_issue_eta_same_wave) eta_same[kv.first] = kv.second;
        s1["co_issue_eta_same_wave"] = std::move(eta_same);

        JsonValue eta_cross = JsonValue::object();
        for (const auto& kv : co_issue_eta_cross_wave) eta_cross[kv.first] = kv.second;
        s1["co_issue_eta_cross_wave"] = std::move(eta_cross);

        JsonValue s2 = JsonValue::object();
        s2["tier"] = "S2";
        s2["ce_h2d_peak_gbps"] = positive_profile_metric(ce_h2d_peak_gbps);
        s2["ce_d2h_peak_gbps"] = positive_profile_metric(ce_d2h_peak_gbps);
        s2["ce_d2d_payload_gbps"] = positive_profile_metric(ce_d2d_payload_gbps);
        s2["ce_overlap_compute_slowdown_pct"] = ce_overlap_compute_slowdown_pct;
        s2["ibgda_doorbell_is_host_simulated"] = ibgda_doorbell_is_host_simulated
            ? JsonValue(*ibgda_doorbell_is_host_simulated) : JsonValue(nullptr);

        JsonValue recs = JsonValue::array();
        for (const auto& r : fitted_records) recs.push_back(r.to_json());

        JsonValue out = JsonValue::object();
        out["s0_silicon_invariants"] = std::move(s0);
        out["s1_bare_isa_ceilings"] = std::move(s1);
        out["s2_runtime_and_driver_characteristics"] = std::move(s2);
        out["fitted_parameter_records"] = std::move(recs);
        return out;
    }

    static CalibratedModelSummary from_json(const JsonValue& out) {
        CalibratedModelSummary m{};
        if (const auto* s0 = out.find("s0_silicon_invariants")) {
            if (const auto* p = s0->find("device_name")) m.device_name = p->as_string();
            if (const auto* p = s0->find("arch_code")) m.arch_code = p->as_string();
            if (const auto* p = s0->find("sm_count")) m.sm_count = static_cast<int>(p->as_int64());
            if (const auto* p = s0->find("wave_size")) m.wave_size = static_cast<int>(p->as_int64());
            if (const auto* p = s0->find("l1_capacity_bytes")) m.l1_capacity_bytes = p->as_uint64();
            if (const auto* p = s0->find("tmem_per_sm_bytes")) m.tmem_per_sm_bytes = p->as_uint64();
            if (const auto* p = s0->find("l2_local_partition_bytes")) m.l2_local_partition_bytes = p->as_uint64();
            if (const auto* p = s0->find("l2_total_bytes")) m.l2_total_bytes = p->as_uint64();
            if (const auto* p = s0->find("l1_hit_cycles")) m.l1_hit_cycles = p->as_double();
            if (const auto* p = s0->find("l2_cg_hit_cycles")) m.l2_cg_hit_cycles = p->as_double();
            if (const auto* p = s0->find("l2_near_hit_cycles")) m.l2_near_hit_cycles = p->as_double();
            if (const auto* p = s0->find("l2_far_hit_cycles")) m.l2_far_hit_cycles = p->as_double();
            if (const auto* p = s0->find("hbm_zero_load_cycles")) m.hbm_zero_load_cycles = p->as_double();
            if (const auto* p = s0->find("littles_law_half_sat_bytes")) m.littles_law_half_sat_bytes = p->as_double();
        }
        if (const auto* s1 = out.find("s1_bare_isa_ceilings")) {
            if (const auto* p = s1->find("burst_sm_clock_mhz")) m.burst_sm_clock_mhz = p->as_double();
            if (const auto* p = s1->find("sustained_sm_clock_mhz")) m.sustained_sm_clock_mhz = p->as_double();
            if (const auto* p = s1->find("roofline_lp_exponent")) m.roofline_lp_exponent = p->as_double();
            if (const auto* p = s1->find("hbm_peak_read_gbps")) m.hbm_peak_read_gbps = p->as_double();
            if (const auto* p = s1->find("hbm_peak_write_gbps")) m.hbm_peak_write_gbps = p->as_double();
            if (const auto* p = s1->find("hbm_peak_2r1w_gbps")) m.hbm_peak_2r1w_gbps = p->as_double();
            if (const auto* p = s1->find("loaded_latency_max_multiplier")) m.loaded_latency_max_multiplier = p->as_double();
            if (const auto* p = s1->find("inflight_bytes_per_wave_base")) m.inflight_bytes_per_wave_base = p->as_double();
            if (const auto* p = s1->find("tma_peak_g2s_gbps")) m.tma_peak_g2s_gbps = p->as_double();
            if (const auto* p = s1->find("cp_async_peak_g2s_gbps")) m.cp_async_peak_g2s_gbps = p->as_double();
            if (const auto* p = s1->find("tmem_ld_peak_gbps")) m.tmem_ld_peak_gbps = p->as_double();
            if (const auto* p = s1->find("tmem_cp_peak_gbps")) m.tmem_cp_peak_gbps = p->as_double();
            if (const auto* p = s1->find("single_hotspot_atomic_gops")) m.single_hotspot_atomic_gops = p->as_double();
            if (const auto* p = s1->find("distributed_atomic_peak_gops")) m.distributed_atomic_peak_gops = p->as_double();
            if (const auto* uobj = s1->find("compute_units")) {
                for (const auto& kv : uobj->as_object()) {
                    m.compute_units[kv.first] = CalibratedUnitEntry::from_json(kv.second);
                }
            }
            if (const auto* es = s1->find("co_issue_eta_same_wave")) {
                for (const auto& kv : es->as_object()) m.co_issue_eta_same_wave[kv.first] = kv.second.as_double();
            }
            if (const auto* ec = s1->find("co_issue_eta_cross_wave")) {
                for (const auto& kv : ec->as_object()) m.co_issue_eta_cross_wave[kv.first] = kv.second.as_double();
            }
        }
        if (const auto* s2 = out.find("s2_runtime_and_driver_characteristics")) {
            if (const auto* p = s2->find("ce_h2d_peak_gbps")) m.ce_h2d_peak_gbps = p->as_double();
            if (const auto* p = s2->find("ce_d2h_peak_gbps")) m.ce_d2h_peak_gbps = p->as_double();
            if (const auto* p = s2->find("ce_d2d_payload_gbps")) m.ce_d2d_payload_gbps = p->as_double();
            if (const auto* p = s2->find("ce_overlap_compute_slowdown_pct")) m.ce_overlap_compute_slowdown_pct = p->as_double(m.ce_overlap_compute_slowdown_pct);
            if (const auto* p = s2->find("ibgda_doorbell_is_host_simulated"); p && p->is_bool())
                m.ibgda_doorbell_is_host_simulated = p->as_bool();
        }
        if (const auto* recs = out.find("fitted_parameter_records")) {
            for (const auto& r : recs->as_array()) {
                m.fitted_records.push_back(FittedParamRecord::from_json(r));
            }
        }
        return m;
    }
};

}  // namespace gpucalib
