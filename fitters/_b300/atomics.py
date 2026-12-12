"""Fit same-device atomics while respecting probe address-plan provenance."""

from . import schema
from .numeric import _obj, _positive, _ratio, _rows


def _atomics(cons, records):
    atom = _obj(cons.get("atomic_operations_four_scenarios"))
    # Legacy launch masks allowed address reuse across different CTAs.
    unique = atom.get("address_plan_version") == 2
    distributed = _obj(atom.get("scenario2_concurrent_non_colliding")) if unique else {}
    contention = _obj(atom.get("scenario3_collision_and_contention"))
    hotspots = {
        r.get("shared_hotspot_buckets"): r for r in _rows(contention.get("intersm_hotspot_bucket_sweep"))
    }
    scopes = _obj(atom.get("scenario4_scope_and_ordering_matrix")) if unique else {}
    field = "distributed_distinct_cacheline_gops"
    red = _obj(distributed.get("red.add.u32"))
    base = _positive(red.get(field))
    atom_rate = _positive(_obj(distributed.get("atom.add.u32")).get(field))
    bucket_rate = _positive(hotspots.get(64, {}).get("red_add_u32_chipwide_gops"))
    ret = _ratio(bucket_rate, base)
    prefix = "consistency_and_atomics.atomic_operations_four_scenarios."
    if ret is not None:
        records.append(
            schema.FittedParameterRecord(
                "atomics.block_bucket_64way_retention_ratio",
                ret,
                "ratio",
                "S1",
                "64-bucket red.add.u32 / distributed red.add.u32",
                [
                    prefix
                    + "scenario3_collision_and_contention.intersm_hotspot_bucket_sweep[shared_hotspot_buckets=64]",
                    prefix + "scenario2_concurrent_non_colliding.red.add.u32." + field,
                ],
            )
        )
    rates = {}
    for dtype in ("u32", "f32"):
        rate = _positive(_obj(distributed.get("red.add." + dtype)).get(field))
        if rate:
            rates[dtype + "_global"] = rate
    scope_lut = {}
    ref = _positive(_obj(scopes.get("atom.relaxed.gpu")).get("uncontended_distributed_gops"))
    if ref:
        for key, item in scopes.items():
            parts = key.split(".")
            bw = _positive(_obj(item).get("uncontended_distributed_gops"))
            if len(parts) == 3 and parts[0] == "atom" and bw:
                scope_lut[parts[2] + "__" + parts[1]] = bw / ref
    return schema.ConsistencyAtomicsProfile(
        uncontended_atomic_gops_lut=rates or None,
        return_value_retention_ratio=_ratio(atom_rate, base),
        stride_cacheline_retention_ratio=_ratio(
            base, _positive(red.get("coalesced_same_line_distinct_word_gops"))
        ),
        block_bucket_64way_retention_ratio=ret,
        single_hotspot_gops=_positive(hotspots.get(1, {}).get("atom_add_u32_chipwide_gops")),
        scope_order_retention_lut=scope_lut or None,
        fence_cycles_by_scope=_obj(cons.get("fences_and_memory_orderings")).get("fence_and_barrier_latencies"),
    )
