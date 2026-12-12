"""Derive chip projections, declared capabilities and Blackwell-specific metrics."""

from . import schema
from .numeric import _number, _obj, _positive, _rows


def projector(sm_count, burst, records, warnings):
    """Record each valid chip-wide projection alongside its inputs."""
    def project(label, source, rate, unit):
        if not (rate and sm_count and burst):
            return None
        divisor = 1e6 if unit == "TOPS" else 1e3
        result = rate * sm_count * burst / divisor
        if not _positive(result):
            warnings.append(f"{label} projection is outside the representable range.")
            return None
        records.append(
            schema.FittedParameterRecord(
                label,
                result,
                unit,
                "S1",
                f"Projection from per-SM {'ops' if unit == 'TOPS' else 'bytes'}/cycle * SM count * max observed MHz / {divisor:g}",
                [source, "device_meta.sm_count", "calibration_environment.max_observed_silicon_sm_clock_mhz"],
            )
        )
        return result

    return project


def fit_quota(meta, env, comp, mov, units, burst, sustained):
    name, arch = meta.get("name"), meta.get("compute_capability")
    sm_count = _positive(meta.get("sm_count"))
    warp = _positive(meta.get("warp_size"))
    tools = [
        f"{label} {meta[key]}"
        for key, label in (
            ("cuda_driver_version", "CUDA driver"),
            ("cuda_runtime_version", "CUDA runtime"),
            ("backend_hal", "HAL"),
        )
        if meta.get(key)
    ]
    warp_mma = _obj(_obj(comp.get("tensor_core")).get("warp_mma_sync"))
    legacy_i8 = _obj(warp_mma.get("m16n8k32.s32.s8.s8.s32"))
    tma = _obj(mov.get("hopper_tma_engine"))
    b300 = str(arch).startswith("10.3")
    return schema.QuotaAndCapabilities(
        device_name=name,
        arch_code=arch,
        driver_and_toolchain=" / ".join(tools) or None,
        cu_count=sm_count,
        wave_size=warp,
        max_threads_per_cu=_positive(meta.get("max_threads_per_sm")),
        max_waves_per_cu=_positive(meta.get("max_warps_per_sm")),
        max_blocks_per_cu=_positive(meta.get("max_blocks_per_sm")),
        max_threads_per_block=_positive(meta.get("max_threads_per_block")),
        registers_per_cu=_positive(meta.get("regs_per_sm")),
        shared_mem_per_cu_bytes=_positive(meta.get("shared_mem_per_sm_bytes")),
        max_shared_mem_per_block_bytes=_positive(meta.get("shared_mem_per_block_optin_bytes")),
        reserved_shared_mem_per_block_bytes=_positive(meta.get("reserved_shared_mem_per_block_bytes")),
        l1_cache_per_cu_bytes=_positive(meta.get("driver_reported_l1_per_sm_bytes")),
        l2_cache_total_bytes=_positive(meta.get("driver_reported_l2_bytes")),
        hbm_capacity_bytes=_positive(meta.get("total_global_mem_bytes")),
        active_clock_mhz_burst=burst,
        active_clock_mhz_sustained=sustained,
        supports_fp8_mma=True if "mma_fp8" in units else None,
        supports_int8_mma=True if "mma_i8" in units else None,
        supports_tcgen05_int8=meta.get("supports_tcgen05_i8"),
        supports_legacy_warp_imma_int8=(
            True if _positive(legacy_i8.get("full_chip_sustained_tflops_or_tops")) else None
        ),
        supports_bf16_mma=True if "mma_bf16" in units else None,
        supports_fp16_mma=True if "mma_f16" in units else None,
        supports_tf32_mma=True if "mma_tf32" in units else None,
        supports_fp32_mma=False if b300 else meta.get("supports_fp32_mma"),
        supports_fp64_mma=True if "mma_f64" in units else None,
        supports_tma=meta.get("supports_tma"),
        supports_cluster_dsmem=meta.get("supports_cluster_dsmem"),
        supports_multicast=(
            True
            if any(
                _positive(r.get("cluster_size"))
                and r["cluster_size"] > 1
                and _positive(r.get("aggregate_smem_delivery_gbps"))
                for r in _rows(tma.get("tma_cluster_multicast_sweep"))
            )
            else None
        ),
        supports_cas_b128=meta.get("supports_cas_b128"),
        max_active_clusters_per_wave_lut=meta.get("max_active_clusters_per_wave_lut"),
        enforced_power_limit_watts=_positive(env.get("enforced_power_limit_watts")),
        sustained_clock_mhz_by_regime=env.get("sustained_clock_mhz_by_regime"),
    )


def blackwell_metrics(meta, intra, units, project, legacy, warnings):
    tmem = _obj(intra.get("blackwell_tmem_and_clc_movement"))
    tmem_source = "movement_subsystem.intra_sm_and_async_copy.blackwell_tmem_and_clc_movement."
    bw = {
        "supports_tcgen05": meta.get("supports_tcgen05"),
        "supports_tcgen05_i8": meta.get("supports_tcgen05_i8"),
        "tmem_per_sm_bytes": _positive(meta.get("tmem_per_sm_bytes")),
        "nvfp4_peak_tflops": units["mma_nvfp4"].peak_rate_tops_sustained if "mma_nvfp4" in units else None,
        "sfu_ex2_bf16x2_tops": (
            units["sfu_exp2_bf16x2"].peak_rate_tops_burst if "sfu_exp2_bf16x2" in units else None
        ),
        "clc_accounting_ok": tmem.get("clc_accounting_ok"),
    }
    for op, variant in (("ld", "32x32b_x16"), ("st", "32x32b_x4"), ("cp", "32x128b_warpx4")):
        metric = f"tmem_{op}_{variant}_bytes_per_cycle_sm"
        key = f"tmem_{op}_peak_gbps"
        rate = None if legacy and op == "ld" else _positive(tmem.get(metric))
        bw[key] = project("supplement.blackwell_architecture." + key, tmem_source + metric, rate, "GB/s")
    for outcome in ("success", "failure"):
        key = f"clc_{outcome}"
        stats = _obj(tmem.get(key + "_cycles"))
        bw[key + "_count"] = tmem.get(key + "_count")
        bw[key + "_cv_pct"] = _number(stats.get("cv_pct"))
        bw[key + "_noisy"] = stats.get("noisy")
        if stats.get("noisy"):
            warnings.append(f"{key} has high sample variation. Inspect the raw distribution.")
        bw[key + "_median_cycles"] = (
            _positive(stats.get("median")) if tmem.get("clc_accounting_ok") is True else None
        )
    if str(meta.get("compute_capability")).startswith("10.") or tmem:
        return bw
    return None
