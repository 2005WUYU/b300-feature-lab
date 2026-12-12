"""Model movement paths and interconnect timings in GB/s and microseconds."""

from . import schema
from .numeric import _obj, _peak, _positive, _ratio, _rows


def _movement(mov, intra, records):
    widths = _obj(intra.get("global_to_shared_width_comparison"))
    tma = _rows(_obj(mov.get("hopper_tma_engine")).get("tma_1d_tile_size_sweep"))
    dma = _obj(mov.get("dma_engines_and_compute_overlap"))
    ce = _obj(dma.get("dma_copy_engines")) or _obj(mov.get("dma_copy_engines"))
    numa = _obj(dma.get("host_numa_pcie_affinity"))
    nodes = {r.get("numa_node"): r for r in _rows(numa.get("per_node_results"))}
    h2d = _positive(ce.get("peak_pinned_h2d_gbps"))
    d2h = _positive(ce.get("peak_pinned_d2h_gbps"))
    bidir = _positive(ce.get("peak_bidirectional_pcie_gbps"))
    speedup = None
    if h2d and d2h and bidir:
        speedup = bidir / max(h2d, d2h)
        records.append(
            schema.FittedParameterRecord(
                "movement.pcie_bidir_speedup",
                speedup,
                "ratio",
                "S2",
                "peak bidirectional / max(peak pinned H2D, peak pinned D2H)",
                ["movement_subsystem.dma_engines_and_compute_overlap.dma_copy_engines"],
            )
        )
    return schema.MovementSubsystemProfile(
        ldg_sts_bw_gbs=_positive(widths.get("lsu_reg_staged_16B_gbps")),
        cp_async_cg_16B_bw_gbs=_positive(widths.get("cp_async_cg_bypass_l1_16B_gbps")),
        tma_1d_peak_g2s_bw_gbs=_peak(*(r.get("full_chip_hbm_g2s_gbps") for r in tma)),
        d2d_runtime_bw_gbs=_positive(ce.get("peak_d2d_ce_hbm_rw_gbps")),
        pcie_h2d_numa0_bw_gbs=_positive(nodes.get(0, {}).get("pinned_h2d_gbps")),
        pcie_h2d_numa1_bw_gbs=_positive(nodes.get(1, {}).get("pinned_h2d_gbps")),
        pcie_d2h_numa0_bw_gbs=_positive(nodes.get(0, {}).get("pinned_d2h_gbps")),
        pcie_h2d_near_socket_bw_gbs=_positive(numa.get("near_socket_h2d_gbps")),
        pcie_h2d_far_socket_bw_gbs=(
            _positive(numa.get("far_socket_h2d_gbps"))
            if len(nodes) > 1 or "per_node_results" not in numa
            else None
        ),
        pcie_bidir_speedup=speedup,
        deferred_wait_speedup_multi_tile=_peak(*(r.get("prefetch_speedup_over_mlp1") for r in tma)),
    )


def _interconnect(ic, records):
    topo = _obj(ic.get("cluster_and_nvlink_topology"))
    nv = _obj(topo.get("tier1_nvlink_p2p_and_nvls"))
    boundaries = _obj(ic.get("ptx_rdma_and_consistency_boundaries"))
    ping = _obj(boundaries.get("nvlink_ptx_onesided_pingpong"))
    one_way = _ratio(_positive(ping.get("one_way_latency_ns")), 1000)
    if one_way:
        records.append(
            schema.FittedParameterRecord(
                "interconnect.p2p_min_latency_us",
                one_way,
                "us",
                "S1",
                "PTX one-way estimate from ping-pong RTT, ns / 1000. Single peer pair.",
                [
                    "interconnect_and_rdma.ptx_rdma_and_consistency_boundaries.nvlink_ptx_onesided_pingpong.one_way_latency_ns"
                ],
            )
        )
    return schema.InterconnectRdmaProfile(
        p2p_min_latency_us=one_way,
        p2p_uni_bw_gbs=_positive(nv.get("ce_p2p_unidirectional_gbps")),
        p2p_bidir_bw_gbs=_positive(nv.get("ce_p2p_bidirectional_total_gbps")),
        ranks_per_node=_positive(topo.get("detected_gpu_count")),
    )
