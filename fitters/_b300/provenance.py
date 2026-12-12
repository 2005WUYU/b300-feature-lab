"""Describe input provenance, measurement limits and supporting observations."""

from .numeric import _obj, _positive


def supplement(raw, fits, blackwell, warnings):
    meta = _obj(raw.get("device_meta"))
    env = _obj(raw.get("calibration_environment"))
    mem = _obj(raw.get("memory_subsystem"))
    hier = _obj(mem.get("hierarchy_and_topology"))
    ic = _obj(raw.get("interconnect_and_rdma"))
    legacy = raw.get("schema_version") == "2.0.0-modular-hal"
    return {
        "warnings": warnings,
        "input": {
            "schema_version": raw.get("schema_version"),
            "timestamp_utc": raw.get("timestamp_utc"),
            "device_id": meta.get("device_id"),
            "merge_note": raw.get("merge_note"),
            "suite": env.get("suite"),
            "quick_mode": env.get("quick_mode"),
            "timed_rounds": env.get("timed_rounds"),
            "clock_stable": env.get("clock_stable"),
        },
        "interpretation": {
            "missing": "null means unavailable, invalid or unmeasured. Absent units have no usable samples.",
            "frequency": "Max observed and median post-probe SM clocks, without a thermal steady-state guarantee.",
            "burst": "Per-SM rates projected at max observed clock. Sustained fields use full-chip timings.",
            "capabilities": "HAL declarations and observed instruction paths. IEEE FP32 MMA is disabled for 10.3. TF32 has its own unit.",
            "tcgen05": "Work is 2*M*N*K per issued tile. Effective II = work / (ops per SM cycle * CTA group size). Drain includes commit and wait.",
            "retention": "Unclipped measured ratios. Width reference is 16B aligned. Stride reference is one u32.",
            "numa": "NUMA IDs use per-node results. Near and far are highest and lowest observed H2D.",
            "loaded_latency": "Maximum observed over the sampled loads. See background traffic for achieved load.",
            "inflight": "Measured threshold uses nominal launched bytes. Model bytes are derived from the read sweep.",
            "roofline": "Interior solutions on p=1.30..12.00 at step 0.01 with samples on both sides of the ridge.",
        },
        "legacy_input_warning": (
            "Historical probes have known biases. Excluded CVT, add.s32, suspect SFU latencies, shared reads, "
            "TMEM read and loaded multiplier. HBM and tensor rates are historical observations only."
            if legacy
            else None
        ),
        "hbm_roofline_fits": fits or None,
        "peak_background_hbm_gbps": _positive(
            _obj(hier.get("loaded_latency_vs_bandwidth")).get("peak_concurrent_background_hbm_gbps")
        ),
        "blackwell_architecture": blackwell,
        "ibgda_measurement_mode": _obj(
            _obj(ic.get("ptx_rdma_and_consistency_boundaries")).get("ibgda_kernel_initiated_rdma_primitives")
        ).get("measurement_mode"),
    }
