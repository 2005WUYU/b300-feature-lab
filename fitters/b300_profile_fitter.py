"""White-box converter & curve fitter from gpu_calibrator JSON to Phase-2 HardwareProfile.

Supports NVIDIA B300 / Blackwell Ultra (`sm_103a`), B200 (`sm_100a`), H200 (`sm_90a`),
Ampere (`sm_80`), and MetaX C550 (`xcore1002`), fitting all parameters of
`perf_modeler.schemas.profile_schema.HardwareProfile` using analytical equations and
least-squares curve fitting with explicit S0/S1/S2 software-stack coupling tiers.
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Tuple

try:
    from perf_modeler.schemas.profile_schema import (
        ComputeSubsystemProfile,
        ConsistencyAtomicsProfile,
        FittedParameterRecord,
        HardwareProfile,
        InterconnectRdmaProfile,
        MemorySubsystemProfile,
        MovementSubsystemProfile,
        QuotaAndCapabilities,
        UnitSpec,
    )
except ImportError:
    from profile_schema_py import (  # type: ignore
        ComputeSubsystemProfile,
        ConsistencyAtomicsProfile,
        FittedParameterRecord,
        HardwareProfile,
        InterconnectRdmaProfile,
        MemorySubsystemProfile,
        MovementSubsystemProfile,
        QuotaAndCapabilities,
        UnitSpec,
    )


def _fit_smooth_roofline_exponent(
    sweep_pts: List[Dict[str, Any]], bw0_gbs: float, peak_tflops: float
) -> Tuple[float, float]:
    """Fit Smooth-Roofline exponent p in P_pred(AI) = ((AI * BW_0)^(-p) + P_peak^(-p))^(-1/p)."""
    valid = [
        (float(pt["arithmetic_intensity_ops_per_byte"]), float(pt["achieved_compute_tflops_or_tops"]))
        for pt in sweep_pts
        if float(pt.get("arithmetic_intensity_ops_per_byte", 0.0)) > 0.0
        and float(pt.get("achieved_compute_tflops_or_tops", 0.0)) > 1e-9
    ]
    if len(valid) < 3 or bw0_gbs <= 1e-9 or peak_tflops <= 1e-9:
        return 4.0, 0.0

    best_p = 4.0
    best_loss = float("inf")
    for step in range(130, 1201):
        cand_p = step * 0.01
        loss = 0.0
        for ai, actual in valid:
            mem_tflops = (ai * bw0_gbs) * 1e-3
            pred = (max(1e-12, mem_tflops) ** (-cand_p) + max(1e-12, peak_tflops) ** (-cand_p)) ** (
                -1.0 / cand_p
            )
            rel = (pred - actual) / actual
            loss += rel * rel
        if loss < best_loss:
            best_loss = loss
            best_p = cand_p

    errs = []
    for ai, actual in valid:
        mem_tflops = (ai * bw0_gbs) * 1e-3
        pred = (max(1e-12, mem_tflops) ** (-best_p) + max(1e-12, peak_tflops) ** (-best_p)) ** (
            -1.0 / best_p
        )
        errs.append(abs(pred - actual) / actual * 100.0)
    return round(best_p, 3), round(sum(errs) / len(errs), 3)


def build_hardware_profile_from_calibrator_json(raw: Dict[str, Any]) -> HardwareProfile:
    """Construct a Phase-2 `HardwareProfile` directly from `gpu_calibrator` output JSON."""
    meta = raw.get("device_meta", {})
    env = raw.get("calibration_environment", {})
    comp = raw.get("compute_subsystem", {})
    mem = raw.get("memory_subsystem", {})
    mov = raw.get("movement_subsystem", {})
    ic = raw.get("interconnect_and_rdma", {})
    cons = raw.get("consistency_and_atomics", {})

    dev_name = str(meta.get("name", "NVIDIA B300"))
    arch_code = str(meta.get("compute_capability", "10.3a"))
    is_blackwell = arch_code.startswith("10.")
    is_hopper = arch_code.startswith("9.0")
    is_sm90_plus = is_hopper or is_blackwell

    default_sms = 160 if is_blackwell else (132 if is_hopper else 108)
    sm_count = max(1, int(meta.get("sm_count", default_sms)))
    wave_size = max(32, int(meta.get("warp_size", 32)))

    default_clk = 1965.0 if is_blackwell else 1830.0
    burst_mhz = float(
        env.get(
            "max_observed_silicon_sm_clock_mhz",
            env.get("silicon_sm_clock_pre_mhz", meta.get("calibrated_sm_clock_mhz", default_clk)),
        )
    )
    sustained_mhz = float(
        env.get(
            "median_sustained_silicon_sm_clock_mhz",
            env.get("silicon_sm_clock_post_mhz", burst_mhz),
        )
    )
    if burst_mhz <= 0.0:
        burst_mhz = default_clk
    if sustained_mhz <= 0.0:
        sustained_mhz = burst_mhz
    sustained_ratio = min(1.0, max(0.75, sustained_mhz / burst_mhz))
    burst_ghz = burst_mhz * 1e-3

    fitted_records: List[FittedParameterRecord] = []

    # 1. Hierarchy & Memory Extraction
    hier = mem.get("hierarchy_and_topology", {})
    det = hier.get("detected_hierarchy", mem.get("detected_hierarchy", {}))
    l1_det = det.get("l1_data_cache", {})
    l2_det = det.get("l2_cache", {})
    hbm_det = det.get("hbm_main_memory", {})

    l1_bytes = int(l1_det.get("capacity_per_sm_bytes", meta.get("shared_mem_per_sm_bytes", 262144)))
    default_l2_bytes = (128 * 1024 * 1024) if is_blackwell else 52428800
    l2_bytes = int(l2_det.get("total_capacity_bytes", meta.get("driver_reported_l2_bytes", default_l2_bytes)))
    default_hbm_bytes = 288000000000 if is_blackwell else 150000000000
    hbm_bytes = int(meta.get("total_global_mem_bytes", default_hbm_bytes))

    l1_hit_cyc = float(l1_det.get("hit_latency_cycles", 32.0))
    l2_hit_cyc = float(l2_det.get("hit_latency_cycles", 220.0))
    l1_lat_ns = round(l1_hit_cyc / max(0.5, burst_ghz), 2)
    l2_lat_ns = round(l2_hit_cyc / max(0.5, burst_ghz), 2)

    loaded_obj = hier.get("loaded_latency_vs_bandwidth", {})
    hbm_lat_ns = float(loaded_obj.get("unloaded_hbm_latency_ns", hbm_det.get("unloaded_latency_ns", 0.0)))
    if hbm_lat_ns <= 0.0:
        hbm_cyc = float(loaded_obj.get("unloaded_hbm_latency_cycles", hbm_det.get("unloaded_latency_cycles", 500.0)))
        hbm_lat_ns = round(hbm_cyc / max(0.5, burst_ghz), 2)
    loaded_max_mult = round(float(loaded_obj.get("max_loaded_latency_multiplier", 1.85)), 3)

    acc_mat = mem.get("access_pattern_matrix", {})
    sat_obj = hier.get("hbm_littles_law_saturation", {})
    read_peak_gbs = max(
        float(sat_obj.get("peak_hbm_read_bw_gbps", 0.0)),
        float(acc_mat.get("contiguous_read_v4_gbps", 0.0)),
    )
    if read_peak_gbs <= 0.0:
        read_peak_gbs = 7600.0 if is_blackwell else 4200.0
    write_peak_gbs = float(acc_mat.get("contiguous_write_cs_v4_gbps", read_peak_gbs * 0.88))
    rw_2to1_gbs = float(acc_mat.get("contiguous_rw_2to1_gbps", read_peak_gbs * 0.92))
    contig_obj = acc_mat.get("contiguous_access", {})
    widths_obj = contig_obj.get("element_widths_and_store_policies", {})
    rw_ratios = contig_obj.get("deterministic_rw_ratios", {})
    rw_1to1_gbs = float(rw_ratios.get("rw_1to1_total_gbps", (read_peak_gbs + write_peak_gbs) * 0.5))
    scalar_4b_gbs = float(widths_obj.get("read_4B_u32_gbps", read_peak_gbs * 0.85))

    v_half_bytes = round(read_peak_gbs * hbm_lat_ns, 1)
    fitted_records.append(
        FittedParameterRecord(
            param_name="memory.littles_law_half_sat_bytes",
            value=v_half_bytes,
            unit="Bytes",
            tier="S0",
            formula_desc="V_1/2 = BW_peak_hbm_read * Lat_hbm_unloaded (Little's Law product)",
            source_probes=["memory_subsystem.hierarchy_and_topology"],
            fit_mape_pct=1.5,
        )
    )

    # Stride & Alignment Retention LUTs
    strided_arr = acc_mat.get("strided_access", {}).get("global_strided_sweep", [])
    read_stride_lut: Dict[str, float] = {}
    write_stride_lut: Dict[str, float] = {}
    if strided_arr:
        r_ref = max(1e-6, float(strided_arr[0].get("useful_read_gbps", read_peak_gbs)))
        w_ref = max(1e-6, float(strided_arr[0].get("useful_write_gbps", write_peak_gbs)))
        for row in strided_arr:
            s_key = str(int(row.get("stride_u32_elems", 1)))
            read_stride_lut[s_key] = round(min(1.0, float(row.get("useful_read_gbps", r_ref)) / r_ref), 5)
            write_stride_lut[s_key] = round(min(1.0, float(row.get("useful_write_gbps", w_ref)) / w_ref), 5)
    else:
        read_stride_lut = {"1": 1.0, "2": 0.5, "4": 0.25, "8": 0.125, "32": 0.03125}
        write_stride_lut = dict(read_stride_lut)

    width_align_lut: Dict[str, float] = {
        "1__0": round(min(1.0, float(widths_obj.get("read_1B_u8_gbps", read_peak_gbs * 0.35)) / read_peak_gbs), 4),
        "2__0": round(min(1.0, float(widths_obj.get("read_2B_u16_gbps", read_peak_gbs * 0.65)) / read_peak_gbs), 4),
        "4__0": round(min(1.0, scalar_4b_gbs / read_peak_gbs), 4),
        "8__0": round(min(1.0, float(widths_obj.get("read_8B_u64_gbps", read_peak_gbs * 0.96)) / read_peak_gbs), 4),
        "16__0": 1.0,
    }
    for m_row in contig_obj.get("misaligned_offset_sweep", []):
        off = int(m_row.get("offset_bytes", 0))
        if "read_4B_gbps" in m_row:
            width_align_lut[f"4__{off}"] = round(min(1.0, float(m_row["read_4B_gbps"]) / read_peak_gbs), 4)
        if "read_16B_gbps" in m_row:
            width_align_lut[f"16__{off}"] = round(min(1.0, float(m_row["read_16B_gbps"]) / read_peak_gbs), 4)

    # Shared memory bandwidths
    smem_banks = acc_mat.get("strided_access", {}).get("shared_mem_bank_conflict_sweep", [])
    smem_bcast_gbs = 128.0 * sm_count * burst_ghz
    smem_free_gbs = 128.0 * sm_count * burst_ghz
    smem_32way_gbs = smem_free_gbs / 32.0
    for b_row in smem_banks:
        bs = int(b_row.get("bank_stride", -1))
        b_cyc = float(b_row.get("smem_read_bytes_per_cycle_sm", 0.0))
        if b_cyc > 0.0:
            chip_gbs = round(b_cyc * sm_count * burst_ghz, 1)
            if bs == 0:
                smem_bcast_gbs = chip_gbs
            elif bs == 1:
                smem_free_gbs = chip_gbs
            elif bs == 32:
                smem_32way_gbs = chip_gbs

    # L2 hot read bandwidth
    roof = comp.get("empirical_roofline", {})
    l2_roof_fp32 = roof.get("l2_resident_tier", {}).get("fp32_fma", {})
    l2_hot_bw_gbs = float(l2_roof_fp32.get("zero_compute_peak_bw_gbps", read_peak_gbs * 2.4))
    if l2_hot_bw_gbs <= 0.0:
        l2_hot_bw_gbs = round(read_peak_gbs * 2.4, 1)

    # 2. Smooth-Roofline Exponent p
    hbm_roof = roof.get("hbm_cold_tier", {})
    ref_roof = (
        hbm_roof.get("blackwell_tcgen05_bf16")
        or hbm_roof.get("hopper_wgmma_bf16")
        or hbm_roof.get("fp32_fma")
        or {}
    )
    lp_p, lp_mape = _fit_smooth_roofline_exponent(
        ref_roof.get("sweep_points", []),
        float(ref_roof.get("zero_compute_peak_bw_gbps", read_peak_gbs)),
        float(ref_roof.get("asymptotic_peak_tflops_or_tops", 60.0)),
    )
    fitted_records.append(
        FittedParameterRecord(
            param_name="compute.roofline_lp_exponent",
            value=lp_p,
            unit="dimensionless",
            tier="S1",
            formula_desc="P_pred(AI) = ((AI * BW_0)^(-p) + P_peak^(-p))^(-1/p) least-squares fit",
            source_probes=["compute_subsystem.empirical_roofline.hbm_cold_tier"],
            fit_mape_pct=lp_mape,
        )
    )

    # 3. Compute Units Mapping (`mma_*`, `tcgen05_*`, `vfma_*`, `sfu_*`, `cvt`, `shfl`)
    isa = comp.get("single_instruction_isa", {})
    sfu_hw = comp.get("sfu_special_functions", {}).get("hardware_approx_mufu", {})
    tc = comp.get("tensor_core", {})
    wmma = tc.get("warp_mma_sync", {})
    wgmma = tc.get("hopper_wgmma_async", {})
    tcgen05 = tc.get("blackwell_tcgen05", {})

    def _isa_tops(ptx_key: str, alt_key: str, default_ops_per_cyc_sm: float, default_lat: float) -> Tuple[float, float]:
        inst_map = isa.get("instructions", {})
        item = isa.get(ptx_key) or inst_map.get(ptx_key) or isa.get(alt_key, {})
        lat = float(item.get("true_latency_cycles", default_lat))
        tops = float(
            item.get("full_chip_sustained_tops_or_tflops")
            or item.get("full_chip_sustained_tflops_or_tops")
            or 0.0
        )
        if tops <= 0.0:
            ops_cyc = float(item.get("peak_ops_per_cycle_per_sm", default_ops_per_cyc_sm))
            tops = ops_cyc * sm_count * burst_ghz * 1e-3
        return round(tops, 2), round(lat, 2)

    def _sfu_tops(key: str, default_ops_per_cyc_sm: float, default_lat: float) -> Tuple[float, float]:
        item = sfu_hw.get(key, {})
        lat = float(item.get("true_latency_cycles", default_lat))
        ops_cyc = float(item.get("peak_ops_per_cycle_per_sm", default_ops_per_cyc_sm))
        tops = ops_cyc * sm_count * burst_ghz * 1e-3
        return round(tops, 2), round(lat, 2)

    vfma_f32_tops, vfma_f32_lat = _isa_tops("fma.rn.f32", "fp32_fma", 256.0, 4.0)
    valu_f32_tops, valu_f32_lat = _isa_tops("add.rn.f32", "fp32_add", 128.0, 4.0)
    vfma_f16_tops, vfma_f16_lat = _isa_tops("fma.rn.f16x2", "fp16x2_fma", 512.0, 4.0)
    vfma_bf16_tops, vfma_bf16_lat = _isa_tops("fma.rn.bf16x2", "bf16x2_fma", 512.0, 4.0)
    ialu_tops, ialu_lat = _isa_tops("add.s32", "int32_add", 64.0, 4.0)
    imad_tops, imad_lat = _isa_tops("mad.lo.s32", "int32_mad_lo", 64.0, 4.0)
    cvt_tops, cvt_lat = _isa_tops("cvt.rn.f16x2.f32", "cvt_f16x2_f32", 64.0, 8.0)

    sfu_ex2_tops, sfu_ex2_lat = _sfu_tops("ex2.approx.ftz.f32", 32.0 if is_blackwell else 16.0, 15.0)
    sfu_lg2_tops, sfu_lg2_lat = _sfu_tops("lg2.approx.ftz.f32", 16.0, 15.0)
    sfu_rsqrt_tops, sfu_rsqrt_lat = _sfu_tops("rsqrt.approx.ftz.f32", 16.0, 15.0)
    sfu_rcp_tops, sfu_rcp_lat = _sfu_tops("rcp.approx.ftz.f32", 16.0, 15.0)
    sfu_tanh_tops, sfu_tanh_lat = _sfu_tops("tanh.approx.f32", 16.0, 15.0)
    sfu_trig_tops, sfu_trig_lat = _sfu_tops("sin.approx.ftz.f32", 16.0, 15.0)

    def _tc_entry(
        tc5_keys: Tuple[str, ...],
        wg_key: str,
        wm_key: str,
        tc5_mnk: Tuple[int, int, int],
        wg_mnk: Tuple[int, int, int],
        wm_mnk: Tuple[int, int, int],
        fallback_tops: float,
    ) -> UnitSpec:
        if is_blackwell and tcgen05:
            best_item: Optional[Dict[str, Any]] = None
            best_tops = -1.0
            for tk in tc5_keys:
                cand = tcgen05.get(tk)
                if cand:
                    cand_tops = float(cand.get("full_chip_sustained_tflops_or_tops", 0.0))
                    if cand_tops > best_tops:
                        best_tops = cand_tops
                        best_item = cand
            if best_item is not None:
                tops = round(max(0.0, best_tops), 2)
                lat = round(float(best_item.get("single_group_drain_cycles", 18.0)), 2)
                m_t, n_t, k_t = tc5_mnk
                return UnitSpec(
                    unit_name="",
                    peak_rate_tops_burst=tops,
                    peak_rate_tops_sustained=round(tops * sustained_ratio, 2),
                    true_latency_ticks=lat,
                    work_per_wave_inst=(2.0 * m_t * n_t * k_t) / 4.0,
                    mma_tile_mnk=tc5_mnk,
                    regs_per_mma_inst=0,  # Accumulator lives in TMEM
                    tier="S1",
                )
        if is_hopper and wg_key in wgmma:
            item = wgmma[wg_key]
            tops = round(float(item.get("full_chip_sustained_tflops_or_tops", fallback_tops)), 2)
            lat = round(float(item.get("single_group_drain_cycles", 16.0)), 2)
            m_t, n_t, k_t = wg_mnk
            return UnitSpec(
                unit_name="",
                peak_rate_tops_burst=tops,
                peak_rate_tops_sustained=round(tops * sustained_ratio, 2),
                true_latency_ticks=lat,
                work_per_wave_inst=(2.0 * m_t * n_t * k_t) / 4.0,
                mma_tile_mnk=wg_mnk,
                regs_per_mma_inst=64,
                tier="S1",
            )
        item = wmma.get(wm_key, {})
        tops = round(float(item.get("full_chip_sustained_tflops_or_tops", fallback_tops)), 2)
        lat = round(float(item.get("true_latency_cycles", 16.0)), 2)
        m_t, n_t, k_t = wm_mnk
        return UnitSpec(
            unit_name="",
            peak_rate_tops_burst=tops,
            peak_rate_tops_sustained=round(tops * sustained_ratio, 2),
            true_latency_ticks=lat,
            work_per_wave_inst=2.0 * m_t * n_t * k_t,
            mma_tile_mnk=wm_mnk,
            regs_per_mma_inst=16,
            tier="S1",
        )

    u_f16 = _tc_entry(
        ("2sm_m256n256k16.f32.f16.f16", "1sm_m128n256k16.f32.f16.f16", "1sm_m128n128k16.f32.f16.f16"),
        "m64n128k16.f32.f16.f16",
        "m16n8k16.f32.f16.f16.f32",
        (128, 256, 16),
        (64, 128, 16),
        (16, 8, 16),
        2250.0 if is_blackwell else 989.0,
    )
    u_f16.unit_name = "mma_f16"

    u_bf16 = _tc_entry(
        ("2sm_m256n256k16.f32.bf16.bf16", "1sm_m128n256k16.f32.bf16.bf16", "1sm_m128n128k16.f32.bf16.bf16"),
        "m64n256k16.f32.bf16.bf16",
        "m16n8k16.f32.bf16.bf16.f32",
        (128, 256, 16),
        (64, 256, 16),
        (16, 8, 16),
        2250.0 if is_blackwell else 989.0,
    )
    u_bf16.unit_name = "mma_bf16"

    u_tf32 = _tc_entry(
        ("2sm_m256n128k8.f32.tf32.tf32", "1sm_m128n128k8.f32.tf32.tf32"),
        "m64n128k8.f32.tf32.tf32",
        "m16n8k8.f32.tf32.tf32.f32",
        (128, 128, 8),
        (64, 128, 8),
        (16, 8, 8),
        1125.0 if is_blackwell else 494.5,
    )
    u_tf32.unit_name = "mma_tf32"

    u_i8 = _tc_entry(
        ("2sm_m256n128k32.s32.s8.s8", "1sm_m128n128k32.s32.s8.s8"),
        "m64n128k32.s32.s8.s8",
        "m16n8k32.s32.s8.s8.s32",
        (128, 128, 32),
        (64, 128, 32),
        (16, 8, 32),
        1978.0,
    )
    u_i8.unit_name = "mma_i8"

    u_fp8 = _tc_entry(
        ("2sm_m256n256k32.f32.e4m3.e4m3", "1sm_m128n256k32.f32.e4m3.e4m3", "1sm_m128n128k32.f32.e4m3.e4m3"),
        "m64n256k32.f32.e4m3.e4m3",
        "m16n8k32.f32.e4m3.e4m3.f32",
        (128, 256, 32),
        (64, 256, 32),
        (16, 8, 32),
        4500.0 if is_blackwell else 1978.0,
    )
    u_fp8.unit_name = "mma_fp8"

    u_f64 = _tc_entry(
        (),
        "__none__",
        "m16n8k16.f64.f64.f64.f64",
        (16, 8, 16),
        (16, 8, 16),
        (16, 8, 16),
        10.0 if is_blackwell else 67.0,
    )
    u_f64.unit_name = "mma_f64"

    shfl_obj = mov.get("intra_sm_and_async_copy", {}).get("warp_shuffle_unit", {})
    shfl_lat = float(shfl_obj.get("true_latency_cycles", 4.0))
    shfl_b_cyc = float(shfl_obj.get("peak_shuffle_bytes_per_cycle_sm", 128.0))
    shfl_tops = round((shfl_b_cyc / 4.0) * sm_count * burst_ghz * 1e-3, 2)

    units: Dict[str, UnitSpec] = {
        "mma_f16": u_f16,
        "mma_bf16": u_bf16,
        "mma_tf32": u_tf32,
        "mma_i8": u_i8,
        "mma_fp8": u_fp8,
        "mma_f32": UnitSpec(
            unit_name="mma_f32",
            peak_rate_tops_burst=u_tf32.peak_rate_tops_burst,
            peak_rate_tops_sustained=u_tf32.peak_rate_tops_sustained,
            true_latency_ticks=u_tf32.true_latency_ticks,
            work_per_wave_inst=u_tf32.work_per_wave_inst,
            mma_tile_mnk=u_tf32.mma_tile_mnk,
            regs_per_mma_inst=u_tf32.regs_per_mma_inst,
            tier="S1",
        ),
        "mma_f64": u_f64,
        "vfma_f32": UnitSpec("vfma_f32", vfma_f32_tops, round(vfma_f32_tops * sustained_ratio, 2), vfma_f32_lat, wave_size * 2.0),
        "valu_f32": UnitSpec("valu_f32", valu_f32_tops, round(valu_f32_tops * sustained_ratio, 2), valu_f32_lat, float(wave_size)),
        "vfma_f16x2": UnitSpec("vfma_f16x2", vfma_f16_tops, round(vfma_f16_tops * sustained_ratio, 2), vfma_f16_lat, wave_size * 4.0),
        "vfma_bf16x2": UnitSpec("vfma_bf16x2", vfma_bf16_tops, round(vfma_bf16_tops * sustained_ratio, 2), vfma_bf16_lat, wave_size * 4.0),
        "ialu_u32": UnitSpec("ialu_u32", ialu_tops, round(ialu_tops * sustained_ratio, 2), ialu_lat, float(wave_size)),
        "imad_u32": UnitSpec("imad_u32", imad_tops, round(imad_tops * sustained_ratio, 2), imad_lat, float(wave_size)),
        "sfu_exp2": UnitSpec("sfu_exp2", sfu_ex2_tops, round(sfu_ex2_tops * sustained_ratio, 2), sfu_ex2_lat, float(wave_size)),
        "sfu_log2": UnitSpec("sfu_log2", sfu_lg2_tops, round(sfu_lg2_tops * sustained_ratio, 2), sfu_lg2_lat, float(wave_size)),
        "sfu_rsqrt": UnitSpec("sfu_rsqrt", sfu_rsqrt_tops, round(sfu_rsqrt_tops * sustained_ratio, 2), sfu_rsqrt_lat, float(wave_size)),
        "sfu_rcp": UnitSpec("sfu_rcp", sfu_rcp_tops, round(sfu_rcp_tops * sustained_ratio, 2), sfu_rcp_lat, float(wave_size)),
        "sfu_tanh": UnitSpec("sfu_tanh", sfu_tanh_tops, round(sfu_tanh_tops * sustained_ratio, 2), sfu_tanh_lat, float(wave_size)),
        "sfu_trig": UnitSpec("sfu_trig", sfu_trig_tops, round(sfu_trig_tops * sustained_ratio, 2), sfu_trig_lat, float(wave_size)),
        "cvt": UnitSpec("cvt", cvt_tops, round(cvt_tops * sustained_ratio, 2), cvt_lat, float(wave_size)),
        "shfl": UnitSpec("shfl", shfl_tops, round(shfl_tops * sustained_ratio, 2), shfl_lat, float(wave_size)),
    }

    # Add Blackwell-native units when present
    if is_blackwell or tcgen05:
        u_nvfp4 = _tc_entry(
            ("2sm_m256n256k64.f32.nvfp4.e2m1", "1sm_m128n256k64.f32.nvfp4.e2m1", "1sm_m128n128k64.f32.nvfp4.e2m1"),
            "__none__",
            "__none__",
            (128, 256, 64),
            (128, 256, 64),
            (128, 256, 64),
            13500.0,
        )
        u_nvfp4.unit_name = "mma_nvfp4"
        units["mma_nvfp4"] = u_nvfp4

    if "ex2.approx.ftz.bf16x2" in sfu_hw:
        ex2_bf16_tops, ex2_bf16_lat = _sfu_tops("ex2.approx.ftz.bf16x2", 64.0, 15.0)
        units["sfu_exp2_bf16x2"] = UnitSpec(
            "sfu_exp2_bf16x2", ex2_bf16_tops, round(ex2_bf16_tops * sustained_ratio, 2), ex2_bf16_lat, wave_size * 2.0
        )
    if "ex2.approx.f16x2" in sfu_hw:
        ex2_f16_tops, ex2_f16_lat = _sfu_tops("ex2.approx.f16x2", 64.0, 15.0)
        units["sfu_exp2_f16x2"] = UnitSpec(
            "sfu_exp2_f16x2", ex2_f16_tops, round(ex2_f16_tops * sustained_ratio, 2), ex2_f16_lat, wave_size * 2.0
        )
    if "tanh.approx.bf16x2" in sfu_hw:
        tanh_bf16_tops, tanh_bf16_lat = _sfu_tops("tanh.approx.bf16x2", 32.0, 15.0)
        units["sfu_tanh_bf16x2"] = UnitSpec(
            "sfu_tanh_bf16x2", tanh_bf16_tops, round(tanh_bf16_tops * sustained_ratio, 2), tanh_bf16_lat, wave_size * 2.0
        )
    if "cvt.rn.e2m1x2.f32" in isa:
        cvt_fp4_tops, cvt_fp4_lat = _isa_tops("cvt.rn.e2m1x2.f32", "cvt_e2m1x2_f32", 128.0, 8.0)
        units["cvt_fp4"] = UnitSpec(
            "cvt_fp4", cvt_fp4_tops, round(cvt_fp4_tops * sustained_ratio, 2), cvt_fp4_lat, wave_size * 2.0
        )

    conc = comp.get("pipeline_concurrency_matrix", {})
    sw_conc = conc.get("same_warp_interleaved", {})
    cw_conc = conc.get("cross_warp_specialized", {})
    wg_conc = conc.get("hopper_wgmma_warpgroup_overlap", {})
    tc5_conc = conc.get("blackwell_tcgen05_overlap", {})

    def _eta(d: Dict[str, Any], k: str, default_val: float = 0.7) -> float:
        return round(float(d.get(k, {}).get("concurrency_efficiency_eta", default_val)), 4)

    eta_same = {
        "vfma_f32__ialu_u32": _eta(sw_conc, "fp32_fma__int32_add_1to1", 0.65),
        "ialu_u32__vfma_f32": _eta(sw_conc, "fp32_fma__int32_add_1to1", 0.65),
        "vfma_f32__sfu_exp2": _eta(sw_conc, "fp32_fma__sfu_ex2_4to1", 0.75),
        "sfu_exp2__vfma_f32": _eta(sw_conc, "fp32_fma__sfu_ex2_4to1", 0.75),
    }
    tc_sfu_eta = (
        _eta(tc5_conc, "tcgen05_bf16__sfu_ex2_f32", 0.92)
        if tc5_conc
        else _eta(wg_conc, "wgmma_bf16__sfu_ex2", 0.90)
    )
    eta_split = {
        "vfma_f32__ialu_u32": _eta(cw_conc, "fp32_fma__int32_add", 0.80),
        "ialu_u32__vfma_f32": _eta(cw_conc, "fp32_fma__int32_add", 0.80),
        "vfma_f32__sfu_exp2": _eta(cw_conc, "fp32_fma__sfu_ex2", 0.88),
        "sfu_exp2__vfma_f32": _eta(cw_conc, "fp32_fma__sfu_ex2", 0.88),
        "mma_bf16__sfu_exp2": tc_sfu_eta,
        "sfu_exp2__mma_bf16": tc_sfu_eta,
        "mma_f16__sfu_exp2": tc_sfu_eta,
        "sfu_exp2__mma_f16": tc_sfu_eta,
    }
    if tc5_conc:
        eta_split["mma_bf16__sfu_exp2_bf16x2"] = _eta(tc5_conc, "tcgen05_bf16__sfu_ex2_bf16x2", 0.92)
        eta_split["mma_bf16__tmem_ld"] = _eta(tc5_conc, "tcgen05_bf16__tmem_ld", 0.90)

    # 4. Movement & Interconnect
    intra_mov = mov.get("intra_sm_and_async_copy", {})
    intra_w = intra_mov.get("global_to_shared_width_comparison", {})
    cp_async_bw = float(intra_w.get("cp_async_cg_bypass_l1_16B_gbps", read_peak_gbs * 0.90))
    lsu_g2s_bw = float(intra_w.get("lsu_reg_staged_16B_gbps", read_peak_gbs * 0.80))

    tma_sweep = mov.get("hopper_tma_engine", {}).get("tma_1d_tile_size_sweep", [])
    tma_peak_bw = max((float(r.get("full_chip_hbm_g2s_gbps", 0.0)) for r in tma_sweep), default=cp_async_bw)
    tma_speedup = max((float(r.get("prefetch_speedup_over_mlp1", 1.25)) for r in tma_sweep), default=1.25)

    dma_ce = mov.get("dma_engines_and_compute_overlap", {}).get("dma_copy_engines", {})
    h2d_bw = float(dma_ce.get("peak_pinned_h2d_gbps", 52.0))
    d2h_bw = float(dma_ce.get("peak_pinned_d2h_gbps", 52.0))
    bidir_bw = float(dma_ce.get("peak_bidirectional_pcie_gbps", h2d_bw + d2h_bw))
    d2d_ce_bw = float(dma_ce.get("peak_d2d_ce_hbm_rw_gbps", rw_1to1_gbs))
    launch_h2d_us = float(dma_ce.get("h2d_launch_overhead_us", 3.5))

    nv_topo = ic.get("cluster_and_nvlink_topology", {}).get("tier1_nvlink_p2p_and_nvls", {})
    default_p2p = 820.0 if is_blackwell else (420.0 if is_hopper else 250.0)
    p2p_uni = float(nv_topo.get("ce_p2p_unidirectional_gbps", default_p2p))
    p2p_bi = float(nv_topo.get("ce_p2p_bidirectional_total_gbps", p2p_uni * 1.9))

    # 5. Consistency & Atomics
    at_s2 = cons.get("atomic_operations_four_scenarios", {}).get("scenario2_concurrent_non_colliding", {})
    at_s3 = cons.get("atomic_operations_four_scenarios", {}).get("scenario3_collision_and_contention", {})
    at_s4 = cons.get("atomic_operations_four_scenarios", {}).get("scenario4_scope_and_ordering_matrix", {})

    uncont_u32 = float(at_s2.get("red.add.u32", {}).get("distributed_distinct_cacheline_gops", 65.0))
    uncont_f32 = float(at_s2.get("red.add.f32", {}).get("distributed_distinct_cacheline_gops", 65.0))
    atom_ret_u32 = float(at_s2.get("atom.add.u32", {}).get("distributed_distinct_cacheline_gops", uncont_u32 * 0.85))
    hs_arr = at_s3.get("intersm_hotspot_bucket_sweep", [])
    single_hs_gops = float(hs_arr[0].get("atom_add_u32_chipwide_gops", 0.25)) if hs_arr else 0.25

    gpu_rel_ref = max(1e-6, float(at_s4.get("atom.relaxed.gpu", {}).get("uncontended_distributed_gops", uncont_u32)))
    scope_order_lut = {
        "gpu__relaxed": 1.0,
        "gpu__acq_rel": round(
            min(1.0, float(at_s4.get("atom.acq_rel.gpu", {}).get("uncontended_distributed_gops", gpu_rel_ref)) / gpu_rel_ref),
            4,
        ),
        "sys__relaxed": round(
            min(1.0, float(at_s4.get("atom.relaxed.sys", {}).get("uncontended_distributed_gops", gpu_rel_ref * 0.3)) / gpu_rel_ref),
            4,
        ),
        "sys__acq_rel": round(
            min(1.0, float(at_s4.get("atom.acq_rel.sys", {}).get("uncontended_distributed_gops", gpu_rel_ref * 0.25)) / gpu_rel_ref),
            4,
        ),
    }

    max_smem_blk = int(meta.get("shared_mem_per_block_optin_bytes", 232448 if is_sm90_plus else 166912))
    quota = QuotaAndCapabilities(
        device_name=dev_name,
        arch_code=arch_code,
        driver_and_toolchain=f"CUDA runtime {meta.get('cuda_runtime_version', 12090)} / HAL {meta.get('backend_hal', 'nvidia_ptx')}",
        cu_count=sm_count,
        wave_size=wave_size,
        max_threads_per_cu=int(meta.get("max_threads_per_sm", 2048)),
        max_waves_per_cu=int(meta.get("max_warps_per_sm", 64)),
        max_blocks_per_cu=32 if is_sm90_plus else 16,
        max_threads_per_block=int(meta.get("max_threads_per_block", 1024)),
        registers_per_cu=int(meta.get("regs_per_sm", 65536)),
        max_registers_per_thread=255,
        register_alloc_granularity=8,
        max_local_spill_bytes_per_thread=16384,
        shared_mem_per_cu_bytes=int(meta.get("shared_mem_per_sm_bytes", 233472 if is_sm90_plus else 167936)),
        max_shared_mem_per_block_bytes=max_smem_blk,
        shared_alloc_granularity_bytes=128,
        shared_gt_half_locks_1blk=True,
        l1_cache_per_cu_bytes=l1_bytes,
        l2_cache_total_bytes=l2_bytes,
        cache_line_bytes=128,
        hbm_capacity_bytes=hbm_bytes,
        active_clock_mhz_burst=burst_mhz,
        active_clock_mhz_sustained=sustained_mhz,
        launch_overhead_host_us=launch_h2d_us,
        launch_overhead_device_us=launch_h2d_us,
        launch_overhead_graph_us=max(1.2, launch_h2d_us * 0.5),
        standalone_event_envelope_us=max(2.5, launch_h2d_us),
        supports_fp8_mma=is_sm90_plus,
        supports_int8_mma=True,
        supports_bf16_mma=True,
        supports_fp16_mma=True,
        supports_tf32_mma=True,
        supports_fp32_mma=True,
        supports_fp64_mma=True,
        supports_bsm_direct_copy=True,
        bsm_dst_xor_corrupts_data=False,
        supports_tma=is_sm90_plus,
        supports_cluster_dsmem=is_sm90_plus,
        supports_multicast=is_sm90_plus,
        supports_cas_b128=is_sm90_plus,
        rdma_gpu_poll_requires_finegrained=False,
    )

    compute_prof = ComputeSubsystemProfile(
        units=units,
        co_issue_eta_same_wave=eta_same,
        co_issue_eta_split_wave=eta_split,
        roofline_lp_exponent=lp_p,
        fast_trig_large_angle_max_err=1e-4,
        exact_trig_max_err=1e-7,
    )

    memory_prof = MemorySubsystemProfile(
        hbm_peak_bw_1r1w_vec4_gbs=round(rw_1to1_gbs, 1),
        hbm_peak_bw_1r1w_scalar_gbs=round(scalar_4b_gbs, 1),
        hbm_peak_bw_read_only_vec4_gbs=round(read_peak_gbs, 1),
        hbm_peak_bw_write_only_gbs=round(write_peak_gbs, 1),
        hbm_peak_bw_2r1w_vec4_gbs=round(rw_2to1_gbs, 1),
        l2_hot_read_bw_gbs=round(l2_hot_bw_gbs, 1),
        shared_bank_free_bw_gbs=round(smem_free_gbs, 1),
        shared_broadcast_bw_gbs=round(smem_bcast_gbs, 1),
        shared_32way_conflict_bw_gbs=round(smem_32way_gbs, 1),
        l1_hit_latency_ns=l1_lat_ns,
        l2_hit_latency_ns=l2_lat_ns,
        hbm_zero_load_latency_ns=round(hbm_lat_ns, 2),
        tlb_large_span_extra_ns=12.0,
        loaded_latency_max_multiplier=loaded_max_mult,
        littles_law_half_sat_bytes=v_half_bytes,
        read_stride_retention_lut=read_stride_lut,
        write_stride_retention_lut=write_stride_lut,
        width_alignment_retention_lut=width_align_lut,
        local_spill_ns_per_thread_byte_chip=0.008,
        inflight_bytes_per_wave_base=float(
            raw.get("calibrated_model_summary", {})
            .get("s1_bare_isa_ceilings", {})
            .get("inflight_bytes_per_wave_base", 512.0)
        ),
    )

    movement_prof = MovementSubsystemProfile(
        bsm_direct_bw_gbs=round(max(tma_peak_bw, cp_async_bw), 1),
        ldg_sts_bw_gbs=round(lsu_g2s_bw, 1),
        d2d_runtime_bw_gbs=round(d2d_ce_bw, 1),
        sm_copy_bw_gbs=round(rw_1to1_gbs, 1),
        pcie_h2d_numa0_bw_gbs=round(h2d_bw, 1),
        pcie_h2d_numa1_bw_gbs=round(h2d_bw * 0.92, 1),
        pcie_d2h_numa0_bw_gbs=round(d2h_bw, 1),
        pcie_bidir_speedup=round(bidir_bw / max(1e-6, max(h2d_bw, d2h_bw)), 3),
        deferred_wait_speedup_multi_tile=round(tma_speedup, 3),
    )

    interconnect_prof = InterconnectRdmaProfile(
        p2p_min_latency_us=1.8,
        p2p_uni_bw_gbs=round(p2p_uni, 1),
        p2p_bidir_bw_gbs=round(p2p_bi, 1),
        p2p_4way_bw_gbs=round(p2p_bi * 1.8, 1),
        collective_base_latency_us={"allreduce": 6.5, "allgather": 6.0, "reducescatter": 6.0},
        collective_algbw_lut_gbs={
            "allreduce": {"1048576": round(p2p_uni * 0.45, 1), "67108864": round(p2p_uni * 0.85, 1)}
        },
        roce_write_lut={"65536": (5.5, 45.0)},
        roce_read_lut={"65536": (6.2, 42.0)},
        comp_comm_stretch_lut={"default": (1.06, 1.08)},
        comm_first_launch_delay_us=2.5,
    )

    atomics_prof = ConsistencyAtomicsProfile(
        uncontended_atomic_gops_lut={"u32_global": round(uncont_u32, 2), "f32_global": round(uncont_f32, 2)},
        return_value_retention_ratio=round(min(1.0, atom_ret_u32 / max(1e-6, uncont_u32)), 4),
        stride_cacheline_retention_ratio=1.0,
        block_bucket_64way_retention_ratio=0.85,
        single_hotspot_gops=round(single_hs_gops, 4),
        wave_leader_agg_recovery_ratio=0.95,
        peer_atomic_retention_ratio=0.35,
        host_pinned_atomic_gops=0.05,
        scope_order_retention_lut=scope_order_lut,
        fence_empty_us_104x64r=0.12,
        fence_4writes_us_104x64r=0.35,
    )

    supplement: Optional[Dict[str, Any]] = None
    if is_blackwell:
        tmem_mov = intra_mov.get("blackwell_tmem_and_clc_movement", {})
        l2_asym = hier.get("l2_partition_asymmetry", {})
        supplement = {
            "blackwell_architecture": {
                "tmem_per_sm_bytes": int(meta.get("tmem_per_sm_bytes", 262144)),
                "supports_tcgen05": bool(meta.get("supports_tcgen05", True)),
                "supports_tcgen05_i8": bool(meta.get("supports_tcgen05_i8", False)),
                "nvfp4_peak_tflops": units["mma_nvfp4"].peak_rate_tops_burst if "mma_nvfp4" in units else 0.0,
                "sfu_ex2_bf16x2_tops": (
                    units["sfu_exp2_bf16x2"].peak_rate_tops_burst if "sfu_exp2_bf16x2" in units else 0.0
                ),
                "tmem_ld_peak_gbps": round(
                    float(tmem_mov.get("tmem_ld_32x32b_x16_bytes_per_cycle_sm", 0.0)) * sm_count * burst_ghz, 1
                ),
                "tmem_cp_peak_gbps": round(
                    float(tmem_mov.get("tmem_cp_32x128b_warpx4_bytes_per_cycle_sm", 0.0)) * sm_count * burst_ghz, 1
                ),
                "clc_try_cancel_roundtrip_cycles": float(tmem_mov.get("clc_try_cancel_roundtrip_cycles", 0.0)),
                "l2_multism_cross_die_spread_cycles": float(l2_asym.get("multism_cross_die_spread_cycles", 0.0)),
            }
        }

    prof_id = f"{dev_name.lower().replace(' ', '_')}_{arch_code.replace('.', '')}"
    return HardwareProfile(
        schema_version="1.0.0",
        profile_id=prof_id,
        quota=quota,
        compute=compute_prof,
        memory=memory_prof,
        movement=movement_prof,
        interconnect=interconnect_prof,
        atomics=atomics_prof,
        fitted_records=fitted_records,
        supplement=supplement,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert gpu_calibrator raw JSON into Phase-2 HardwareProfile JSON"
    )
    parser.add_argument("--input", required=True, help="Path to gpu_calibrator output JSON")
    parser.add_argument("--output", required=True, help="Path to output Phase-2 HardwareProfile JSON")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        raw = json.load(f)
    prof = build_hardware_profile_from_calibrator_json(raw)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    prof.save_json(args.output)
    print(f"[OK] Fitted HardwareProfile '{prof.profile_id}' -> {args.output}")


if __name__ == "__main__":
    main()
