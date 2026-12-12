"""Audit B300 memory runs. Accept either the original four dumps or one unified SASS file."""

import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd

PHASES = (("gpu{}_0", 85), ("gpu{}_1", 75), ("pairs{}", 96), ("direct{}", 40))
KEYS = ["gpu", "kind", "slots", "spread", "order"]


def check(condition, label):
    if not condition:
        raise ValueError(f"Inconsistent evidence in {label}")


def check_sass(root):
    merged = root / "memory.sass"
    rows = []
    for exe, fn in [
        ("span", "chase"),
        ("pairs", "chase"),
        ("direct", "chase"),
        ("placement", "replay"),
    ]:
        path = merged if merged.exists() else root / (exe + ".sass")
        symbols = path.read_text().split("Function : ")
        kernels = [s for s in symbols if s and fn in s.splitlines()[0]]
        check(len(kernels) == 1, path)
        k = kernels[0]
        op = "LDG.E.64.STRONG.GPU"
        windows = k.split("SR_CLOCKLO")
        check(len(windows) == 3 and windows[1].count(op) == 32 and k.count(op) == 32, path)
        rows.append(dict(executable=exe, kernel=fn, dependent_cg64=32))
    return rows


def load_phase(path, gpu):
    log = (path / "run.log").read_text()
    check("PASS" in log and f"gpu={gpu} " in log, path)
    data = pd.read_csv(path / "raw.csv")
    check((data[["cycles", "ns", "event_ms"]] > 0).all().all(), path)
    return log, data


def segment_ids(kind, slots, spread, base):
    # Reconstruct the set of touched 16 MiB regions before combining adjacent regions.
    z = np.arange(slots // 8)
    if kind in (1, 2) and spread:
        z = z * 15999 // (len(z) - 1)
    if kind in (3, 4):
        batch = {1: 1, 2: 2, 3: 2, 4: 4, 5: 3}[spread]
        z = (z // batch) * (batch * 2) + z % batch + (spread == 3)
    check(
        len(np.unique(z)) == len(z) and z.max() < 16000 and base % (16 << 20) == 0, "virtual layout"
    )
    return base // (16 << 20) + z


def measured_cases(root, gpu, template, expected):
    folder = template.format(gpu)
    path = root / folder
    log, x = load_phase(path, gpu)
    addr = int(re.search(r"allocation=(0x[0-9a-fA-F]+)", log)[1], 0)
    check(len(x) == expected * 6 and x.id.nunique() == expected, path)
    check(x["pass"].between(0, 5).all() and not x.duplicated(["id", "pass"]).any(), path)
    check(
        x.smid.eq(0).all() and x["last"].eq(((x.kind >= 3) & (x.spread == 3)) * 2097152).all(), path
    )
    check(
        x.nodes.eq(np.where(x.kind == 0, x.slots, 128000)).all() and x.nodes.mod(32).eq(0).all(),
        path,
    )
    x["freq"] = x.cycles * 1000 / x.ns
    x["ns_hop"] = x.ns / x.nodes
    x["cyc_hop"] = x.cycles / x.nodes
    gap = (x.groupby("id").event_ms.first() * 1e6 / x.groupby("id").ns.sum() - 1) * 100
    audit = dict(
        gpu=gpu,
        path=folder,
        passes=len(x),
        min_MHz=x.freq.min(),
        max_MHz=x.freq.max(),
        median_extra_pct=gap.median(),
        max_extra_pct=gap.max(),
    )
    runs = []
    for i, a in x.groupby("id"):
        a = a.sort_values("pass")
        r = a.iloc[0]
        k, s, sp = int(r.kind), int(r.slots), int(r.spread)
        z = segment_ids(k, s, sp, addr)
        warm = a[a["pass"] > 0]
        runs.append(
            dict(
                gpu=gpu,
                kind=k,
                id=i,
                slots=s,
                spread=sp,
                order=int(r.order),
                seed=int(r.seed),
                nodes=int(r.nodes),
                checksum=int(a["checksum"].iloc[0]),
                groups16=len(z),
                groups32=len(np.unique(z // 2)),
                groups64=len(np.unique(z // 4)),
                actual_span_GiB=(int(r.span_B) - int(r["last"]) * 8) / 2**30,
                cold_ns=a.ns_hop.iloc[0],
                warm_ns=warm.ns_hop.median(),
                warm_cyc=warm.cyc_hop.median(),
                warm_range=warm.ns_hop.max() - warm.ns_hop.min(),
            )
        )
    return audit, runs


def placement(root, gpu, archive):
    path = root / f"placement{gpu}"
    _, a = load_phase(path, gpu)
    check(len(a) == 4 * (16 + 19 * 4) and a["last"].eq(0).all(), path)
    check(a[a.want.ge(0)].smid.eq(a[a.want.ge(0)].want).all(), path)
    check(not a.duplicated(["slots", "want", "sample"]).any(), path)
    a["ns_hop"] = a.ns / a.slots
    for s, t in a[a["sample"] > 0].groupby("slots"):
        fixed = t[t.launch == 0].groupby("smid").ns_hop.median()
        nat = t[t.launch == 1]
        check(len(fixed) == 19 and len(nat) == 15, path)
        old_card = old_median = np.nan
        if archive is not None:
            old = archive[archive.pages_touched == s]
            check(sorted(old.gpu) == list(range(8)), f"archive at {s} slots")
            old_card = old[old.gpu == gpu].l2_hot_pchase_ns.iloc[0]
            old_median = old.l2_hot_pchase_ns.median()
            check(old_card > 0 and old_median > 0, "archive")
        yield dict(
            gpu=gpu,
            GiB=s / 512,
            natural_smid=",".join(map(str, nat.smid.unique())),
            old_card_ns=old_card,
            old_8card_ns=old_median,
            natural_ns=nat.ns_hop.median(),
            delta_pct=100 * (nat.ns_hop.median() / old_card - 1),
            fixed_SM_count=len(fixed),
            fastest_ns=fixed.min(),
            median_ns=fixed.median(),
            slowest_ns=fixed.max(),
        )


def compare_regions(summary):
    """Fit two dense points. Evaluate regional grouping on the separate layout sweeps."""
    errors = []
    predictions = []
    for gpu in (0, 1):
        card = summary[summary.gpu == gpu]
        for kind, cal in [(3, 2), (4, 1)]:
            r = card[(card.kind == cal) & (card.spread == 0) & (card.order == 0)].set_index("slots")
            baseline = r.loc[32768, "ns"]
            slope = 2 * (r.loc[65536, "ns"] - baseline)
            for region in (16, 32, 64):
                sub = card[card.kind == kind].copy()
                sub["predicted_ns"] = baseline + slope * np.maximum(
                    0, 1 - (65536 / region) / sub["groups" + str(region)]
                )
                sub["abs_error_ns"] = (sub.ns - sub.predicted_ns).abs()
                errors.append(
                    dict(
                        gpu=gpu,
                        kind=kind,
                        region_MiB=region,
                        base=baseline,
                        slope=slope,
                        n=len(sub),
                        MAE_ns=sub.abs_error_ns.mean(),
                        max_error_ns=sub.abs_error_ns.max(),
                    )
                )
                if region == 32:
                    predictions.append(sub)
    return pd.DataFrame(errors), pd.concat(predictions)


def analyze(root, archive):
    sass = check_sass(root)
    checked = []
    raw = []
    sm = []
    for gpu in (0, 1):
        for template, n in PHASES:
            audit, runs = measured_cases(root, gpu, template, n)
            checked.append(audit)
            raw.extend(runs)
        sm.extend(placement(root, gpu, archive))
    t = pd.DataFrame(raw)
    check(
        t[(t.kind > 0) & (t.order == 0)].groupby("seed").checksum.nunique().eq(1).all(),
        "chain order",
    )
    check(not t.duplicated(KEYS + ["seed"]).any(), "duplicate case")
    a = t.groupby(KEYS, as_index=False).agg(
        n=("id", "size"),
        groups16=("groups16", "first"),
        groups32=("groups32", "first"),
        groups64=("groups64", "first"),
        GiB=("actual_span_GiB", "median"),
        first_ns=("cold_ns", "median"),
        ns=("warm_ns", "median"),
        low_ns=("warm_ns", "min"),
        high_ns=("warm_ns", "max"),
        cycles=("warm_cyc", "median"),
    )
    errors, predictions = compare_regions(a)
    return dict(
        sass_check=sass,
        integrity=checked,
        placement=sm,
        runs=t,
        summary=a,
        model_check=errors,
        prediction=predictions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path, help="new directory for the summary tables")
    parser.add_argument(
        "--archive", type=Path, help="prior 8-card CSV, defaults to RESULTS/archive.csv if present"
    )
    args = parser.parse_args()
    archive = args.archive or args.results / "archive.csv"
    old = pd.read_csv(archive) if args.archive or archive.is_file() else None
    tables = analyze(args.results, old)
    args.output.mkdir()
    for name, data in tables.items():
        pd.DataFrame(data).to_csv(
            args.output / (name + ".csv"), index=False, float_format="%.10g", mode="x"
        )
    print(tables["model_check"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
