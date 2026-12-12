"""HardwareProfile v2. Missing evidence is JSON null. Dynamic unit maps contain observed units only.

Rates are in decimal units. The v1 positional layout is preserved for core unit
fields, and old JSON can still be loaded. Obsolete fixed-grid fields from v1
are ignored on import.
"""

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class FittedParameterRecord:
    param_name: str
    value: float
    unit: str
    tier: str
    formula_desc: str
    source_probes: List[str]
    fit_mape_pct: Optional[float] = None  # Only applicable when fitted against samples


@dataclass
class QuotaAndCapabilities:
    device_name: Optional[str] = None
    arch_code: Optional[str] = None
    driver_and_toolchain: Optional[str] = None
    cu_count: Optional[int] = None
    wave_size: Optional[int] = None
    max_threads_per_cu: Optional[int] = None
    max_waves_per_cu: Optional[int] = None
    max_blocks_per_cu: Optional[int] = None
    max_threads_per_block: Optional[int] = None
    registers_per_cu: Optional[int] = None
    max_registers_per_thread: Optional[int] = None
    register_alloc_granularity: Optional[int] = None
    max_local_spill_bytes_per_thread: Optional[int] = None
    shared_mem_per_cu_bytes: Optional[int] = None
    max_shared_mem_per_block_bytes: Optional[int] = None
    shared_alloc_granularity_bytes: Optional[int] = None
    shared_gt_half_locks_1blk: Optional[bool] = None
    l1_cache_per_cu_bytes: Optional[int] = None
    l2_cache_total_bytes: Optional[int] = None
    cache_line_bytes: Optional[int] = None
    hbm_capacity_bytes: Optional[int] = None
    active_clock_mhz_burst: Optional[float] = None
    active_clock_mhz_sustained: Optional[float] = None
    launch_overhead_host_us: Optional[float] = None
    launch_overhead_device_us: Optional[float] = None
    launch_overhead_graph_us: Optional[float] = None
    standalone_event_envelope_us: Optional[float] = None
    supports_fp8_mma: Optional[bool] = None
    supports_int8_mma: Optional[bool] = None
    supports_bf16_mma: Optional[bool] = None
    supports_fp16_mma: Optional[bool] = None
    supports_tf32_mma: Optional[bool] = None
    supports_fp32_mma: Optional[bool] = None
    supports_fp64_mma: Optional[bool] = None
    supports_bsm_direct_copy: Optional[bool] = None
    bsm_dst_xor_corrupts_data: Optional[bool] = None
    supports_tma: Optional[bool] = None
    supports_cluster_dsmem: Optional[bool] = None
    supports_multicast: Optional[bool] = None
    supports_cas_b128: Optional[bool] = None
    rdma_gpu_poll_requires_finegrained: Optional[bool] = None
    register_alloc_granularity_256thr: Optional[int] = None
    subcores_per_cu: Optional[int] = None
    python_dispatch_per_launch_us: Optional[float] = None
    aten_metadata_call_us: Optional[float] = None
    supports_tcgen05_int8: Optional[bool] = None
    supports_legacy_warp_imma_int8: Optional[bool] = None
    reserved_shared_mem_per_block_bytes: Optional[int] = None
    max_active_clusters_per_wave_lut: Optional[Dict[str, Dict[str, int]]] = None
    enforced_power_limit_watts: Optional[float] = None
    nvhbi_energy_pj_per_bit: Optional[float] = None
    sustained_clock_mhz_by_regime: Optional[Dict[str, float]] = None


@dataclass
class UnitSpec:
    unit_name: str
    peak_rate_tops_burst: Optional[float] = None  # Derived from per-SM issue rate and max observed SM clock
    peak_rate_tops_sustained: Optional[float] = None  # Full-grid timing from the raw probe
    true_latency_ticks: Optional[float] = None
    work_per_wave_inst: Optional[float] = None
    mma_tile_mnk: Optional[Tuple[int, int, int]] = None
    regs_per_mma_inst: Optional[int] = None
    tier: str = "S1"
    source_probe: Optional[str] = None
    latency_scope: Optional[str] = None
    throughput_scope: Optional[str] = None
    full_chip_cv_pct: Optional[float] = None
    cta_group_size: Optional[int] = None
    single_group_drain_cycles: Optional[float] = None  # MMA + commit + wait
    roundtrip_mean_cycles_per_ptx_op: Optional[float] = None
    issue_enqueue_cycles: Optional[float] = None
    cmd_fifo_depth: Optional[int] = None
    initiation_interval_lut_by_mnk: Optional[Dict[str, float]] = None
    commit_mbar_drain_base_cycles: Optional[float] = None
    block_scale_tmem_fetch_extra_cycles: Optional[float] = None


@dataclass
class ComputeSubsystemProfile:
    units: Dict[str, UnitSpec] = field(default_factory=dict)
    co_issue_eta_same_wave: Optional[Dict[str, float]] = None
    co_issue_eta_split_wave: Optional[Dict[str, float]] = None
    roofline_lp_exponent: Optional[float] = None
    fast_trig_large_angle_max_err: Optional[float] = None
    exact_trig_max_err: Optional[float] = None
    bare_mma_cu_scaling_tops: Optional[Dict[str, Dict[str, float]]] = None


@dataclass
class MemorySubsystemProfile:
    hbm_peak_bw_1r1w_vec4_gbs: Optional[float] = None
    hbm_peak_bw_1r1w_scalar_gbs: Optional[float] = None
    hbm_peak_bw_read_only_vec4_gbs: Optional[float] = None
    hbm_peak_bw_write_only_gbs: Optional[float] = None
    hbm_peak_bw_2r1w_vec4_gbs: Optional[float] = None
    l2_hot_read_bw_gbs: Optional[float] = None
    shared_bank_free_bw_gbs: Optional[float] = None
    shared_broadcast_bw_gbs: Optional[float] = None
    shared_32way_conflict_bw_gbs: Optional[float] = None
    l1_hit_latency_ns: Optional[float] = None
    l2_hit_latency_ns: Optional[float] = None
    hbm_zero_load_latency_ns: Optional[float] = None
    tlb_large_span_extra_ns: Optional[float] = None
    loaded_latency_max_multiplier: Optional[float] = None
    littles_law_half_sat_bytes: Optional[float] = None
    read_stride_retention_lut: Optional[Dict[str, float]] = None
    write_stride_retention_lut: Optional[Dict[str, float]] = None
    width_alignment_retention_lut: Optional[Dict[str, float]] = None
    local_spill_ns_per_thread_byte_chip: Optional[float] = None
    inflight_bytes_per_wave_base: Optional[float] = None
    hbm_peak_bw_read_only_scalar_gbs: Optional[float] = None
    nominal_bytes_at_half_bandwidth: Optional[int] = None
    l1_warm_plateau_end_bytes: Optional[int] = None
    die_topology: Optional[Dict[str, Any]] = None
    hbm_bw_vs_cross_die_ratio_lut: Optional[Dict[str, float]] = None


@dataclass
class MovementSubsystemProfile:
    bsm_direct_bw_gbs: Optional[float] = None
    ldg_sts_bw_gbs: Optional[float] = None
    d2d_runtime_bw_gbs: Optional[float] = None  # HBM read plus write traffic, twice payload
    sm_copy_bw_gbs: Optional[float] = None
    pcie_h2d_numa0_bw_gbs: Optional[float] = None
    pcie_h2d_numa1_bw_gbs: Optional[float] = None
    pcie_d2h_numa0_bw_gbs: Optional[float] = None
    pcie_bidir_speedup: Optional[float] = None
    deferred_wait_speedup_multi_tile: Optional[float] = None
    pcie_h2d_near_socket_bw_gbs: Optional[float] = None
    pcie_h2d_far_socket_bw_gbs: Optional[float] = None
    cp_async_cg_16B_bw_gbs: Optional[float] = None
    tma_1d_peak_g2s_bw_gbs: Optional[float] = None
    hardware_decompression_lut: Optional[Dict[str, Any]] = None
    software_decompression_lut: Optional[Dict[str, Any]] = None


@dataclass
class InterconnectRdmaProfile:
    p2p_min_latency_us: Optional[float] = None  # One-way estimate from the ping-pong RTT
    p2p_uni_bw_gbs: Optional[float] = None
    p2p_bidir_bw_gbs: Optional[float] = None
    p2p_4way_bw_gbs: Optional[float] = None
    collective_base_latency_us: Optional[Dict[str, float]] = None
    collective_algbw_lut_gbs: Optional[Dict[str, Dict[str, float]]] = None
    roce_write_lut: Optional[Dict[str, Tuple[float, float]]] = None
    roce_read_lut: Optional[Dict[str, Tuple[float, float]]] = None
    comp_comm_stretch_lut: Optional[Dict[str, Tuple[float, float]]] = None
    comm_first_launch_delay_us: Optional[float] = None
    ranks_per_node: Optional[int] = None
    intra_node_8gpu_ring_agg_bw_gbs: Optional[float] = None
    roce_24gpu_ring_lut: Optional[Dict[str, Tuple[float, float]]] = None


@dataclass
class ConsistencyAtomicsProfile:
    uncontended_atomic_gops_lut: Optional[Dict[str, float]] = None
    return_value_retention_ratio: Optional[float] = None
    stride_cacheline_retention_ratio: Optional[float] = None
    block_bucket_64way_retention_ratio: Optional[float] = None  # RED at 64 buckets / RED distributed
    single_hotspot_gops: Optional[float] = None
    wave_leader_agg_recovery_ratio: Optional[float] = None
    peer_atomic_retention_ratio: Optional[float] = None
    host_pinned_atomic_gops: Optional[float] = None
    scope_order_retention_lut: Optional[Dict[str, float]] = None
    fence_cycles_by_scope: Optional[Dict[str, Any]] = None


@dataclass
class HardwareProfile:
    schema_version: str
    profile_id: str
    quota: QuotaAndCapabilities
    compute: ComputeSubsystemProfile
    memory: MemorySubsystemProfile
    movement: MovementSubsystemProfile
    interconnect: InterconnectRdmaProfile
    atomics: ConsistencyAtomicsProfile
    fitted_records: List[FittedParameterRecord] = field(default_factory=list)
    supplement: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")

    @classmethod
    def load_json(cls, path: str) -> "HardwareProfile":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HardwareProfile":
        compute = dict(data["compute"])
        units = {}
        for key, raw_unit in compute["units"].items():
            unit = dict(raw_unit)
            if unit.get("mma_tile_mnk"):
                unit["mma_tile_mnk"] = tuple(unit["mma_tile_mnk"])
            units[key] = UnitSpec(**unit)
        compute["units"] = units
        interconnect = dict(data["interconnect"])
        for name in ("roce_write_lut", "roce_read_lut", "comp_comm_stretch_lut", "roce_24gpu_ring_lut"):
            if interconnect.get(name):
                interconnect[name] = {k: tuple(v) for k, v in interconnect[name].items()}
        atomics = dict(data["atomics"])
        for key in ("fence_empty_us_104x64r", "fence_4writes_us_104x64r", "global_u32_add_bucket_gops_104x256"):
            atomics.pop(key, None)
        return cls(
            schema_version=data["schema_version"],
            profile_id=data["profile_id"],
            quota=QuotaAndCapabilities(**data["quota"]),
            compute=ComputeSubsystemProfile(**compute),
            memory=MemorySubsystemProfile(**data["memory"]),
            movement=MovementSubsystemProfile(**data["movement"]),
            interconnect=InterconnectRdmaProfile(**interconnect),
            atomics=ConsistencyAtomicsProfile(**atomics),
            fitted_records=[FittedParameterRecord(**r) for r in data.get("fitted_records", [])],
            supplement=data.get("supplement"),
        )
