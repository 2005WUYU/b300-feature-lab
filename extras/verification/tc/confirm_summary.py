"""Compare the 19 confirmation cases per GPU with the historical timing slopes."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

d = Path(sys.argv[1])
p = d / "confirm"
prior = {(int(x["gpu"]), x["case"]): x for x in csv.DictReader((d / "prior_review.csv").open())}
summary = []
for g in (0, 1):
    raw = defaultdict(lambda: defaultdict(list))
    for row in csv.DictReader((p / f"gpu{g}.csv").open()):
        raw[row["case"]][int(row["count"])].append(row)
    checks = defaultdict(list)
    for row in csv.DictReader((p / f"gpu{g}_checks.csv").open()):
        assert int(row["errors"]) == 0 and int(row["alternative_errors"]) == 0
        checks[row["case"]].append(row)
    assert len(raw) == len(checks) == 19
    for name, groups in raw.items():
        assert len(checks[name]) == 10
        r = checks[name][0]
        op, n, k, fmt = map(int, [r[x] for x in ("op", "n", "k", "fmt")])
        typ = {1: "bf16_TS", 3: "e5m2_TS" if fmt else "e4m3_TS", 5: "nvfp4"}[op]
        pattern = r["mode"]
        if pattern == "unity_negative":
            typ += "_negative"
        old = typ + f"_g2_m256_n{n}_k{k}"
        review = prior.get((g, old), defaultdict(str))
        if (g, old) not in prior:
            old = ""
        for count, rows in groups.items():
            rows.sort(key=lambda x: int(x["trial"]))
            assert len(rows) == (21 if count >= 256 else 41)
            assert all(int(r["blocks"]) == (148 if count >= 256 else 2) for r in rows)

        def diff(lo, hi, key="complete"):
            return [
                (float(b[key]) - float(a[key])) / (hi - lo) for a, b in zip(groups[lo], groups[hi])
            ]

        ii = diff(256, 4096)
        tflops = [2 * 256 * n * k * 74 / x / 1e6 for x in diff(256, 4096, "event_us")]
        assert min(tflops) > 0
        summary.append(
            dict(
                gpu=g,
                old=old,
                case=name,
                mode=pattern,
                n=n,
                k=k,
                checked=sum(int(x["checked"]) for x in checks[name]),
                errors=0,
                prior_ii=review["prior_ii"],
                old_issue=review["old_issued_slope"],
                old_done_late=review["old_done_late"],
                old_drain_delta=review["drain_delta"],
                new32_64=median(diff(32, 64)),
                new64_128=median(diff(64, 128)),
                new256_4096=median(ii),
                min256_4096=min(ii),
                max256_4096=max(ii),
                new_issue=median(diff(256, 4096, "issue")),
                logical_tflops=median(tflops),
            )
        )
with open(p / "summary.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)
print(len(summary), sum(x["checked"] for x in summary))
for r in summary:
    print(
        r["gpu"],
        r["old"],
        r["mode"],
        r["new32_64"],
        r["new64_128"],
        r["new256_4096"],
        r["new_issue"],
    )
matches = {(r["gpu"], r["old"]): r for r in summary if r["mode"].startswith("unity_")}
assert len(matches) == 16
for key, v in prior.items():
    m = matches.get(key)
    if m:
        assert int(m["errors"]) == 0
        assert (
            abs(m["new256_4096"] - float(v["old_done_late"])) < 0.25
            and abs(m["new256_4096"] - float(v["old_issued_slope"])) < 0.25
        )
        assert abs(m["new_issue"] - m["new256_4096"]) < 0.25
        assert abs(float(v["prior_ii"]) - m["new256_4096"]) > 4
    else:
        assert abs(float(v["drain_delta"])) <= 11
    v.update(
        override=bool(m),
        recommended_ii=m["new256_4096"] if m else v["prior_ii"],
        confirm_case=m["case"] if m else "",
        confirm_t32_t64=m["new32_64"] if m else "",
        confirm_t64_t128=m["new64_128"] if m else "",
        confirm_t256_t4096=m["new256_4096"] if m else "",
        confirm_i256_i4096=m["new_issue"] if m else "",
        source="confirm/summary.csv" if m else "prior_summary_curves.csv",
    )
with open(d / "prior_review.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(next(iter(prior.values()))))
    w.writeheader()
    w.writerows(prior.values())
