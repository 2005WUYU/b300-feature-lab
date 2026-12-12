"""Fit the memory hierarchy, bandwidth-delay model and access patterns."""

import statistics

from . import schema
from .numeric import _obj, _peak, _positive, _rows


def _fit_inflight(sat, unloaded_ns, records):
    """Return modeled bandwidth-delay product and effective per-wave bytes."""
    peak = _positive(sat.get("peak_hbm_read_bw_gbps"))
    if not (peak and unloaded_ns and _positive(peak * unloaded_ns)):
        return None, None
    v_half = peak * unloaded_ns
    sources = [
        "memory_subsystem.hierarchy_and_topology." + name
        for name in ("hbm_littles_law_saturation", "loaded_latency_vs_bandwidth")
    ]
    records.append(
        schema.FittedParameterRecord(
            "memory.littles_law_half_sat_bytes",
            v_half,
            "bytes",
            "S1",
            "Model V_1/2 = read sweep peak (GB/s) * unloaded latency (ns)",
            sources,
        )
    )
    samples = []
    for row in _rows(sat.get("concurrency_curve")):
        waves = _positive(row.get("active_warps_chipwide"))
        bw = _positive(row.get("achieved_hbm_bw_gbps"))
        if waves and bw:
            samples.append((waves, bw))
    estimates = [v_half * bw / (w * (peak - bw)) for w, bw in samples if bw < peak]
    if len(estimates) < 2:
        return v_half, None
    vw = statistics.median(estimates)
    mape = 100 * statistics.mean(abs(peak * w * vw / (w * vw + v_half) / bw - 1) for w, bw in samples)
    records.append(
        schema.FittedParameterRecord(
            "memory.inflight_bytes_per_wave_base",
            vw,
            "bytes/wave",
            "S1",
            "Median V_1/2 * BW / (waves * (BW_peak - BW)) over 0 < BW < BW_peak",
            sources,
            mape,
        )
    )
    return v_half, vw


def _memory(mem, roof, clock, project, records, legacy):
    hier = _obj(mem.get("hierarchy_and_topology"))
    paths = _obj(hier.get("memory_paths_latency"))
    loaded = _obj(hier.get("loaded_latency_vs_bandwidth"))
    sat = _obj(hier.get("hbm_littles_law_saturation"))
    l1 = _obj(_obj(hier.get("detected_hierarchy")).get("l1_data_cache"))
    tel = _obj(hier.get("probe_telemetry"))
    local_clocks = [_positive(tel.get(f"silicon_sm_clock_{phase}_mhz")) for phase in ("pre", "post")]
    mhz = statistics.mean(local_clocks) if all(local_clocks) else clock
    frequency_source = (
        "memory_subsystem.hierarchy_and_topology.probe_telemetry"
        if all(local_clocks)
        else "device_meta/calibration_environment"
    )

    def latency(label, name):
        cycles = _positive(paths.get(name))
        if cycles and mhz:
            ns = cycles * 1000 / mhz
            records.append(
                schema.FittedParameterRecord(
                    "memory." + label,
                    ns,
                    "ns",
                    "S0",
                    "cycles * 1000 / SM clock (MHz)",
                    ["memory_subsystem.hierarchy_and_topology.memory_paths_latency." + name, frequency_source],
                )
            )
            return ns

    unloaded = _positive(loaded.get("unloaded_hbm_latency_ns"))
    v_half, vw = _fit_inflight(sat, unloaded, records)
    access = _obj(mem.get("access_pattern_matrix"))
    contig = _obj(access.get("contiguous_access"))
    widths = _obj(contig.get("element_widths_and_store_policies"))
    rw = _obj(contig.get("deterministic_rw_ratios"))
    strides = _obj(access.get("strided_access"))
    sweep = {r.get("stride_u32_elems"): r for r in _rows(strides.get("global_strided_sweep"))}

    def stride_lut(key):
        ref = _positive(sweep.get(1, {}).get(key))
        if ref:
            return {
                str(s): row[key] / ref for s, row in sweep.items() if _positive(s) and _positive(row.get(key))
            } or None

    width_lut = {}
    ref = _positive(widths.get("read_16B_v4_gbps"))
    if ref:
        for width, dtype in ((1, "u8"), (2, "u16"), (4, "u32"), (8, "u64"), (16, "v4")):
            bw = _positive(widths.get(f"read_{width}B_{dtype}_gbps"))
            if bw:
                width_lut[f"{width}__0"] = bw / ref
        for row in _rows(contig.get("misaligned_offset_sweep")):
            off = _positive(row.get("offset_bytes"))
            for width in (4, 16):
                bw = _positive(row.get(f"read_{width}B_gbps"))
                if off and bw:
                    width_lut[f"{width}__{off}"] = bw / ref

    banks = {r.get("bank_stride"): r for r in _rows(strides.get("shared_mem_bank_conflict_sweep"))}

    def smem(stride, field):
        if legacy:
            return None
        source = "memory_subsystem.access_pattern_matrix.strided_access.shared_mem_bank_conflict_sweep"
        return project(
            "memory." + field,
            f"{source}[bank_stride={stride}].smem_read_bytes_per_cycle_sm",
            _positive(banks.get(stride, {}).get("smem_read_bytes_per_cycle_sm")),
            "GB/s",
        )

    l2 = _obj(_obj(roof.get("l2_resident_tier")).get("fp32_fma"))
    return schema.MemorySubsystemProfile(
        hbm_peak_bw_1r1w_vec4_gbs=_positive(rw.get("rw_1to1_total_gbps")),
        hbm_peak_bw_1r1w_scalar_gbs=_positive(rw.get("rw_1to1_scalar_total_gbps")),
        hbm_peak_bw_read_only_scalar_gbs=_positive(widths.get("read_4B_u32_gbps")),
        hbm_peak_bw_read_only_vec4_gbs=_peak(
            sat.get("peak_hbm_read_bw_gbps"), access.get("contiguous_read_v4_gbps"), ref
        ),
        hbm_peak_bw_write_only_gbs=_peak(
            access.get("contiguous_write_cs_v4_gbps"),
            access.get("contiguous_write_wb_v4_gbps"),
            widths.get("write_wt_through_16B_gbps"),
        ),
        hbm_peak_bw_2r1w_vec4_gbs=_positive(
            rw.get("rw_2to1_total_gbps"), access.get("contiguous_rw_2to1_gbps")
        ),
        l2_hot_read_bw_gbs=_positive(l2.get("zero_compute_peak_bw_gbps")),
        shared_bank_free_bw_gbs=smem(1, "shared_bank_free_bw_gbs"),
        shared_broadcast_bw_gbs=smem(0, "shared_broadcast_bw_gbs"),
        shared_32way_conflict_bw_gbs=smem(32, "shared_32way_conflict_bw_gbs"),
        l1_hit_latency_ns=latency("l1_hit_latency_ns", "ld_global_ca_l1_hit_cycles"),
        l2_hit_latency_ns=latency("l2_hit_latency_ns", "ld_global_cg_l2_hit_cycles"),
        hbm_zero_load_latency_ns=unloaded,
        loaded_latency_max_multiplier=(
            None if legacy else _positive(loaded.get("max_loaded_latency_multiplier"))
        ),
        littles_law_half_sat_bytes=v_half,
        nominal_bytes_at_half_bandwidth=_positive(sat.get("half_bandwidth_inflight_bytes_v_half")),
        l1_warm_plateau_end_bytes=(
            _positive(l1.get("capacity_per_sm_bytes")) if "plateau" in str(l1.get("capacity_source")) else None
        ),
        inflight_bytes_per_wave_base=vw,
        read_stride_retention_lut=stride_lut("useful_read_gbps"),
        write_stride_retention_lut=stride_lut("useful_write_gbps"),
        width_alignment_retention_lut=width_lut or None,
        die_topology=hier.get("die_topology"),
        hbm_bw_vs_cross_die_ratio_lut=hier.get("hbm_bw_vs_cross_die_ratio_lut"),
    )
