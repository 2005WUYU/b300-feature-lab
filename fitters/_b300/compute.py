"""Fit scalar instructions, tensor tiles and pipeline overlap by measurement scope."""

import math
import re

from . import schema
from .numeric import _number, _obj, _positive, _ratio


def _compute_units(comp, intra, warp, project, legacy):
    units = {}

    def add(name, source, item, ops, per_cycle, **kw):
        latency = _positive(item.get("true_latency_cycles"))
        sustained = _positive(
            item.get("full_chip_sustained_tops_or_tflops"), item.get("full_chip_sustained_tflops_or_tops")
        )
        drain = _positive(item.get("single_group_drain_cycles"))
        if not (per_cycle or sustained or latency or drain):
            return
        units[name] = schema.UnitSpec(
            unit_name=name,
            source_probe=source,
            latency_scope=item.get("latency_scope"),
            throughput_scope=item.get("throughput_scope"),
            full_chip_cv_pct=_number(
                _obj(item.get("full_chip_differential_stats")).get("cv_pct", item.get("cv_pct"))
            ),
            peak_rate_tops_burst=project(
                "compute.units." + name + ".peak_rate_tops_burst", source, per_cycle, "TOPS"
            ),
            peak_rate_tops_sustained=sustained,
            true_latency_ticks=latency,
            work_per_wave_inst=ops,
            single_group_drain_cycles=drain,
            roundtrip_mean_cycles_per_ptx_op=_positive(item.get("roundtrip_mean_cycles_per_ptx_op")),
            **kw,
        )

    isa = _obj(comp.get("single_instruction_isa"))
    instructions = _obj(isa.get("instructions"))
    for key, name, factor in (
        ("fma.rn.f32", "vfma_f32", 2),
        ("fma.rn.f64", "vfma_f64", 2),
        ("add.rn.f32", "valu_f32", 1),
        ("add.rn.f64", "valu_f64", 1),
        ("fma.rn.f16x2", "vfma_f16x2", 4),
        ("fma.rn.bf16x2", "vfma_bf16x2", 4),
        ("add.s32", "ialu_u32", 1),
        ("mad.lo.s32", "imad_u32", 2),
        ("cvt.rn.f16x2.f32", "cvt", 2),
        ("cvt.rn.e2m1x2.f32", "cvt_fp4", 2),
        ("cvt.rn.e4m3x2.f32", "cvt_fp8", 2),
        ("cvt.rn.bf16x2.f32", "cvt_bf16", 2),
        ("cvt.rni.s32.f32", "cvt_s32", 1),
    ):
        if legacy and (key.startswith("cvt.") or key == "add.s32"):
            continue
        item = _obj(isa.get(key)) or _obj(instructions.get(key))
        source = "compute_subsystem.single_instruction_isa." + ("" if isa.get(key) else "instructions.") + key
        add(
            name,
            source,
            item,
            warp * factor if warp else None,
            _positive(item.get("peak_ops_per_cycle_per_sm")),
        )

    sfu = _obj(_obj(comp.get("sfu_special_functions")).get("hardware_approx_mufu"))
    for key, name in (
        ("ex2.approx.ftz.f32", "sfu_exp2"),
        ("lg2.approx.ftz.f32", "sfu_log2"),
        ("rsqrt.approx.ftz.f32", "sfu_rsqrt"),
        ("rcp.approx.ftz.f32", "sfu_rcp"),
        ("sqrt.approx.ftz.f32", "sfu_sqrt"),
        ("sin.approx.ftz.f32", "sfu_trig"),
        ("cos.approx.ftz.f32", "sfu_cos"),
        ("tanh.approx.f32", "sfu_tanh"),
        ("ex2.approx.ftz.bf16x2", "sfu_exp2_bf16x2"),
        ("ex2.approx.f16x2", "sfu_exp2_f16x2"),
        ("tanh.approx.bf16x2", "sfu_tanh_bf16x2"),
        ("tanh.approx.f16x2", "sfu_tanh_f16x2"),
    ):
        item = _obj(sfu.get(key))
        if legacy and name in ("sfu_rcp", "sfu_exp2_f16x2", "sfu_exp2_bf16x2"):
            item = dict(item, true_latency_cycles=None)
        add(
            name,
            "compute_subsystem.sfu_special_functions.hardware_approx_mufu." + key,
            item,
            warp * (2 if key.endswith("x2") else 1) if warp else None,
            _positive(item.get("peak_ops_per_cycle_per_sm")),
        )
    shuffle = _obj(intra.get("warp_shuffle_unit"))
    add(
        "shfl",
        "movement_subsystem.intra_sm_and_async_copy.warp_shuffle_unit",
        shuffle,
        warp,
        _ratio(_positive(shuffle.get("peak_shuffle_bytes_per_cycle_sm")), 4),
    )

    _add_tensor_units(comp, add)
    return units


def _add_tensor_units(comp, add):
    """Select each format's winning full-grid tile while preserving per-shape intervals."""
    suffixes = {
        "f32.f16.f16": "mma_f16",
        "f32.bf16.bf16": "mma_bf16",
        "f32.tf32.tf32": "mma_tf32",
        "f32.e4m3.e4m3": "mma_fp8",
        "f32.nvfp4.e2m1": "mma_nvfp4",
        "s32.s8.s8": "mma_i8",
        "f64.f64.f64": "mma_f64",
    }
    tensor = _obj(comp.get("tensor_core"))
    candidates = {}
    intervals = {}
    for family in ("blackwell_tcgen05", "hopper_wgmma_async", "warp_mma_sync"):
        for key, item in _obj(tensor.get(family)).items():
            match = re.fullmatch(r"(?:(\d+)sm_)?m(\d+)n(\d+)k(\d+)\.(.+)", key)
            if not match or not isinstance(item, dict):
                continue
            group, m, n, k, suffix = match.groups()
            if family == "warp_mma_sync":
                suffix = suffix.rsplit(".", 1)[0]
            name = suffixes.get(suffix)
            if not name:
                continue
            tile = int(m), int(n), int(k)
            if name == "mma_f64" and tile != (8, 8, 4):
                # Expanded PTX macro, not one native DMMA instruction.
                continue
            rate = _positive(item.get("full_chip_sustained_tflops_or_tops"))
            per_sm = _positive(
                item.get("pipelined_ops_per_cycle_per_sm"), item.get("peak_math_ops_per_cycle_per_sm")
            )
            if not (rate or per_sm):
                continue
            group = int(group) if group else None
            if group is not None and (group <= 0 or item.get("cta_group_size", group) != group):
                continue
            work = 2 * math.prod(tile)
            if family == "hopper_wgmma_async":
                work /= 4
            if group and per_sm:
                intervals.setdefault(name, {})[key] = work / (per_sm * group)
            source = "compute_subsystem.tensor_core." + family + "." + key
            candidate = (rate or 0, source, tile, work, group, per_sm, item)
            if name not in candidates or candidate[0] > candidates[name][0]:
                candidates[name] = candidate

    for name, (_, source, tile, work, group, per_sm, item) in candidates.items():
        add(
            name,
            source,
            item,
            work,
            per_sm,
            mma_tile_mnk=tile,
            cta_group_size=group,
            initiation_interval_lut_by_mnk=intervals.get(name) if group else None,
            issue_enqueue_cycles=_positive(item.get("issue_enqueue_cycles")),
            cmd_fifo_depth=_positive(item.get("cmd_fifo_depth")),
            commit_mbar_drain_base_cycles=_positive(item.get("commit_mbar_drain_base_cycles")),
            block_scale_tmem_fetch_extra_cycles=_number(item.get("block_scale_tmem_fetch_extra_cycles")),
        )


def _overlap(comp):
    matrix = _obj(comp.get("pipeline_concurrency_matrix"))
    same, split = {}, {}

    def add(dest, group, src, pair):
        row = _obj(_obj(matrix.get(group)).get(src))
        if not all(
            _positive(row.get(k)) for k in ("pipe_a_solo_cycles", "pipe_b_solo_cycles", "combined_cycles")
        ):
            return
        eta = _number(row.get("concurrency_efficiency_eta"))
        if eta is not None:
            a, b = pair.split("__")
            dest[a + "__" + b] = dest[b + "__" + a] = eta

    for key, name, mix in (
        ("int32_add", "ialu_u32", "1to1"),
        ("int32_mad", "imad_u32", "1to1"),
        ("sfu_ex2", "sfu_exp2", "4to1"),
        ("shared_ld_v4", "shared_ld_v4", "2to1"),
        ("global_ld_cg_v4", "global_ld_cg_v4", "2to1"),
    ):
        add(same, "same_warp_interleaved", "fp32_fma__" + key + "_" + mix, "vfma_f32__" + name)
        add(split, "cross_warp_specialized", "fp32_fma__" + key, "vfma_f32__" + name)
    add(split, "hopper_wgmma_warpgroup_overlap", "wgmma_bf16__sfu_ex2", "mma_bf16__sfu_exp2")
    for key, name in (
        ("sfu_ex2_f32", "sfu_exp2"),
        ("sfu_ex2_bf16x2", "sfu_exp2_bf16x2"),
        ("tmem_ld", "tmem_ld"),
        ("fp32_fma", "vfma_f32"),
        ("cvt_e2m1x2", "cvt_fp4"),
    ):
        add(split, "blackwell_tcgen05_overlap", "tcgen05_bf16__" + key, "mma_bf16__" + name)
    return same or None, split or None


def fit_compute(comp, intra, warp, project, legacy, warnings):
    """Keep per-SM projections and full-grid observations in separate fields."""
    units = _compute_units(comp, intra, warp, project, legacy)
    for unit in units.values():
        if (
            unit.peak_rate_tops_burst
            and unit.peak_rate_tops_sustained
            and unit.peak_rate_tops_sustained > unit.peak_rate_tops_burst
        ):
            warnings.append(f"{unit.unit_name} full-grid result exceeds per-SM projection. Both retained.")
    same, split = _overlap(comp)
    return units, same, split
