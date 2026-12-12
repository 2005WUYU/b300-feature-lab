"""Fit the measured HBM curves and select a representative exponent."""

import statistics
from typing import Any, Dict, List, Optional, Tuple

from . import schema
from .numeric import _obj, _positive, _rows


def _fit_smooth_roofline_exponent(
    sweep_pts: List[Dict[str, Any]], bw0_gbs: float, peak_tflops: float
) -> Tuple[Optional[float], Optional[float]]:
    """Relative least squares. Reject unbracketed ridges and search-boundary estimates."""
    if not _positive(bw0_gbs) or not _positive(peak_tflops):
        return None, None
    points = []
    for pt in _rows(sweep_pts):
        ai = _positive(pt.get("arithmetic_intensity_ops_per_byte"))
        actual = _positive(pt.get("achieved_compute_tflops_or_tops"))
        if ai and actual:
            points.append((ai * bw0_gbs / 1000, actual))
    xs = {x for x, _ in points}
    if len(xs) < 3 or not min(xs) < peak_tflops < max(xs):
        return None, None

    def errors(p):
        for x, actual in points:
            low, high = sorted((x, peak_tflops))
            pred = low / (1 + (low / high) ** p) ** (1 / p)
            yield pred / actual - 1

    grid = range(130, 1201)
    best = min(grid, key=lambda i: sum(err * err for err in errors(i / 100)))
    if best in (grid[0], grid[-1]):
        return None, None
    p = best / 100
    return p, 100 * statistics.mean(abs(err) for err in errors(p))


def fit_hbm_curves(roof, records):
    """Retain every fitted curve and use a fixed preference order for the scalar."""
    fits = {}
    exponent = None
    hbm = _obj(roof.get("hbm_cold_tier"))
    for key, curve in hbm.items():
        if not isinstance(curve, dict):
            continue
        p, mape = _fit_smooth_roofline_exponent(
            curve.get("sweep_points"),
            curve.get("zero_compute_peak_bw_gbps"),
            curve.get("asymptotic_peak_tflops_or_tops"),
        )
        fits[key] = {"p": p, "fit_mape_pct": mape}
    for key in ("fp32_fma", "blackwell_tcgen05_bf16", "hopper_wgmma_bf16"):
        if fits.get(key, {}).get("p") is not None:
            exponent = fits[key]["p"]
            records.append(
                schema.FittedParameterRecord(
                    "compute.roofline_lp_exponent",
                    exponent,
                    "dimensionless",
                    "S1",
                    "Relative least squares on smooth Roofline with BW in TB/s and peak in TOPS",
                    ["compute_subsystem.empirical_roofline.hbm_cold_tier." + key],
                    fits[key]["fit_mape_pct"],
                )
            )
            break
    return fits, exponent
