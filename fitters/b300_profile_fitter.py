"""Fit HardwareProfile v2 from gpu_calibrator output, including partial suites.

Only raw probe sections and device metadata are inputs. In particular a summary
copied from one shard of a merged profile cannot supply missing measurements.
Full-grid timings and projections from per-SM rates are kept separate.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

# Retain module-level helpers imported by earlier callers in both execution modes.
if __package__:
    from ._b300 import schema
    from ._b300.atomics import _atomics
    from ._b300.compute import _compute_units, _overlap, fit_compute
    from ._b300.device import blackwell_metrics, fit_quota, projector
    from ._b300.memory import _fit_inflight, _memory
    from ._b300.numeric import _finite_input, _number, _obj, _peak, _positive, _ratio, _rows
    from ._b300.provenance import supplement as _supplement
    from ._b300.roofline import _fit_smooth_roofline_exponent, fit_hbm_curves
    from ._b300.transfers import _interconnect, _movement
else:
    from _b300 import schema
    from _b300.atomics import _atomics
    from _b300.compute import _compute_units, _overlap, fit_compute
    from _b300.device import blackwell_metrics, fit_quota, projector
    from _b300.memory import _fit_inflight, _memory
    from _b300.numeric import _finite_input, _number, _obj, _peak, _positive, _ratio, _rows
    from _b300.provenance import supplement as _supplement
    from _b300.roofline import _fit_smooth_roofline_exponent, fit_hbm_curves
    from _b300.transfers import _interconnect, _movement


def build_hardware_profile_from_calibrator_json(raw: Dict[str, Any]) -> schema.HardwareProfile:
    if not isinstance(raw, dict):
        raise ValueError("Expected a gpu_calibrator JSON object")
    raw = _finite_input(raw)
    meta = _obj(raw.get("device_meta"))
    env = _obj(raw.get("calibration_environment"))
    comp = _obj(raw.get("compute_subsystem"))
    mem = _obj(raw.get("memory_subsystem"))
    mov = _obj(raw.get("movement_subsystem"))
    ic = _obj(raw.get("interconnect_and_rdma"))
    cons = _obj(raw.get("consistency_and_atomics"))
    intra = _obj(mov.get("intra_sm_and_async_copy"))
    name, arch = meta.get("name"), meta.get("compute_capability")
    legacy = raw.get("schema_version") == "2.0.0-modular-hal"
    sm_count = _positive(meta.get("sm_count"))
    warp = _positive(meta.get("warp_size"))
    burst = _positive(env.get("max_observed_silicon_sm_clock_mhz"))
    sustained = _positive(env.get("median_sustained_silicon_sm_clock_mhz"))
    clock = _positive(meta.get("calibrated_sm_clock_mhz"), sustained, burst)
    records = []
    warnings = []
    if burst and sustained and burst < sustained:
        warnings.append("Maximum clock is below median. Suppressed burst projections.")
        burst = None
    if env.get("clock_stable") is False:
        warnings.append("Clock drift detected. Burst projections use the maximum observed clock.")

    # The order here also defines the order of the fitted records in the JSON file.
    project = projector(sm_count, burst, records, warnings)
    units, same, split = fit_compute(comp, intra, warp, project, legacy, warnings)
    roof = _obj(comp.get("empirical_roofline"))
    fits, exponent = fit_hbm_curves(roof, records)
    compute = schema.ComputeSubsystemProfile(
        units=units, co_issue_eta_same_wave=same, co_issue_eta_split_wave=split, roofline_lp_exponent=exponent
    )
    quota = fit_quota(meta, env, comp, mov, units, burst, sustained)
    memory = _memory(mem, roof, clock, project, records, legacy)
    movement = _movement(mov, intra, records)
    interconnect = _interconnect(ic, records)
    atomics = _atomics(cons, records)
    blackwell = blackwell_metrics(meta, intra, units, project, legacy, warnings)
    supplement = _supplement(raw, fits, blackwell, warnings)

    ident = "_".join(str(x).lower().replace(" ", "_").replace(".", "") for x in (name, arch) if x)
    return schema.HardwareProfile(
        "2.0.0",
        ident or "unknown",
        quota,
        compute,
        memory,
        movement,
        interconnect,
        atomics,
        records,
        supplement,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="gpu_calibrator raw JSON")
    parser.add_argument("--output", required=True, type=Path, help="HardwareProfile v2 JSON")
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("Input and output paths must differ")
    data = args.input.read_bytes()
    profile = build_hardware_profile_from_calibrator_json(json.loads(data))
    profile.supplement["input"].update(filename=args.input.name, sha256=hashlib.sha256(data).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    profile.save_json(args.output)
    print(f"[OK] Fitted HardwareProfile '{profile.profile_id}' -> {args.output}")


if __name__ == "__main__":
    main()
