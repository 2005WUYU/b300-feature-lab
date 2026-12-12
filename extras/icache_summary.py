"""Recheck samples and disassembly. Place next to raw.csv and dense/raw.csv."""

from collections import defaultdict
import csv
from pathlib import Path
import re
import statistics as st

root = Path(__file__).resolve().parent
samples = defaultdict(list)
seen = set()
rows = []
for sweep, folder in (("base", root), ("dense", root / "dense")):
    table = {}
    for rec in csv.DictReader((folder / "loop_bytes.csv").open()):
        key = int(rec["nominal_kib"])
        begin, back = int(rec["begin"], 16), int(rec["backedge"], 16)
        expected = int(rec["ffma"])
        assert key not in table
        assert expected == 64 * key
        assert int(rec["hot_bytes"]) == back + 16 - begin == 1024 * key + 112
        target = folder / f"hot_{key:03d}"
        assert (
            "0 bytes spill stores, 0 bytes spill loads"
            in target.with_suffix(".ptxas.log").read_text()
        )
        sass = target.with_suffix(".sass").read_text()
        body = [
            m[2]
            for m in re.finditer(r"/\*([0-9a-f]+)\*/\s+([^\n;]+);", sass)
            if begin <= int(m[1], 16) <= back
        ]
        assert len(body) == expected + 7
        assert sum("FFMA " in op for op in body) == expected
        assert f"BRA {hex(begin)}" in body[-1]
        assert "SR_CLOCKLO" in body[1]
        assert sass.count("SR_CLOCKLO") == 2
        table[key] = rec
    by_launch = defaultdict(list)
    sms = defaultdict(set)
    for r in csv.DictReader((folder / "raw.csv").open()):
        kib, warps, trial, wid = map(int, (r["nominal_kib"], r["warps"], r["trial"], r["warp"]))
        assert r["errors"] == "0" and r["hot_bytes"] == table[kib]["hot_bytes"]
        assert r["ffma_per_iter"] == table[kib]["ffma"]
        assert (sweep, kib, warps, trial, wid) not in seen
        seen.add((sweep, kib, warps, trial, wid))
        assert 0 <= wid < warps and 0 <= trial < 15
        n = int(r["timed_iterations"]) * int(r["ffma_per_iter"])
        v = int(r["cycles"]) / n
        assert abs(v - float(r["cycles_per_warp_ffma"])) < 1e-8
        by_launch[kib, warps, trial].append(v)
        sms[kib, warps].add(int(r["smid"]))
    for kib in table:
        for warps in (1, 4, 8):
            for trial in range(15):
                group = by_launch[kib, warps, trial]
                assert len(group) == warps
                samples[sweep, kib, warps].append(st.median(group))
            data = samples[sweep, kib, warps]
            rows.append(
                [
                    sweep,
                    kib,
                    int(table[kib]["hot_bytes"]),
                    warps,
                    len(data),
                    min(data),
                    st.median(data),
                    max(data),
                    st.stdev(data) / st.mean(data) * 100,
                    "/".join(map(str, sorted(sms[kib, warps]))),
                ]
            )
assert len(rows) == 240 and len(seen) == 15600
with (root / "summary.csv").open("w") as out:
    writer = csv.writer(out)
    writer.writerow(
        [
            "sweep",
            "nominal_kib",
            "hot_bytes",
            "warps",
            "launches",
            "min_cycles_per_ffma",
            "median_cycles_per_ffma",
            "max_cycles_per_ffma",
            "cv_pct",
            "smids",
        ]
    )
    writer.writerows(rows)
all_sizes = sorted(set(kib for sweep, kib, w in samples))
overlap = [kib for kib in all_sizes if ("base", kib, 1) in samples and ("dense", kib, 1) in samples]
ratios = [
    abs(st.median(samples["dense", k, 1]) / st.median(samples["base", k, 1]) - 1) for k in overlap
]
print("distinct nominal sizes", len(all_sizes), "repeated", len(overlap))
print("largest single-warp median relative difference across repeated sizes", max(ratios))
print("warp samples", len(seen), "launches", len(rows) * 15, "errors", 0)
print("main sweep and exact-footprint checks passed")
