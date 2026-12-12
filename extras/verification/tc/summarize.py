"""Audit kernel disassembly, numerical controls and timing windows."""

import collections
import csv
import re
import statistics as stat
import subprocess
import sys
from pathlib import Path

d = Path(sys.argv[1])


def load(p):
    return list(csv.DictReader(p.open()))


def save(name, rows):
    with open(d / name, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


old = {(int(r["gpu"]), r["case"]): r for r in load(d / "prior_summary_curves.csv")}
out = []
timings = []
controls = []
sass = []
fns = [
    "bf16",
    "bf16_TS",
    "e4m3",
    "e4m3_TS",
    "mx_e4m3",
    "nvfp4",
    "mx_fp4",
    "sp_bf16",
    "sp_e4m3",
    "sp_mx_e4m3",
    "sp_nvfp4",
    "sp_mx_fp4",
]
for wrap in [False, True]:
    p = d / "wrap" if wrap else d
    for section in (p / "verify.sass").read_text().split("Function : ")[1:]:
        name = section.splitlines()[0].strip()
        if not name.startswith("_Z4calc"):
            continue
        seq = [
            (int(pc, 16), op, arg)
            for pc, op, arg in re.findall(
                r"/\*([a-f0-9]+)\*/\s+(?:@\S+\s+)?([A-Z][.\w]*)\s+([^;\n]*);", section
            )
        ]
        reads = [pc for pc, op, arg in seq if "SR_CLOCK" in arg]
        mma = [(pc, op) for pc, op, arg in seq if op.startswith("UTC") and "MMA" in op]
        assert len(reads) == 3 and len(mma) == 10, (name, reads, len(mma))
        assert mma[0][0] < reads[0] < mma[1][0] < mma[-1][0] < reads[1] < reads[2]
        loops = [
            (int(v, 16), pc)
            for pc, op, arg in seq
            if op.startswith("BRA")
            for v in re.findall("0x[0-9a-f]+", arg)
            if reads[0] < int(v, 16) < pc < reads[1]
        ]
        nums = [sum(a <= i <= b for i, o in mma) for a, b in loops]
        assert 8 in nums and 1 in nums, (name, nums)
        sass.append(
            dict(
                wrap=wrap,
                kernel=name,
                opcode=mma[0][1],
                clock_pcs=list(map(hex, reads)),
                loop_mmas=nums,
                loops=loops,
            )
        )
    if wrap:
        assert len(sass) == 48
    for gpu in [0, 1]:
        records = collections.defaultdict(list)
        checks = collections.defaultdict(list)
        for r in load(p / f"gpu{gpu}.csv"):
            records[r["case"]].append(r)
        for r in load(p / f"gpu{gpu}_checks.csv"):
            checks[r["case"]].append(r)
        assert len(records) == len(checks) == (8 if wrap else 169)
        for case, blocks in records.items():
            check = checks[case]
            assert len(check) == 10 and len(blocks) == 190
            c = check[0]
            op, g, n, k, fmt, multi = map(int, (c[x] for x in "op group n k fmt multi".split()))
            m = g * 128
            assert all(
                int(x["checked"]) == m * n and not int(x["alternative_errors"]) for x in check
            )
            assert len({x["errors"] for x in check}) == 1
            errors = int(c["errors"])
            mode = c["mode"]
            corrupt = (wrap and "_p0_" not in case) or mode in [
                "vary_row",
                "vary_meta",
                "vary_sf",
                "vary_erase",
            ]
            assert bool(errors) == corrupt
            ident = dict(
                gpu=gpu,
                layout="wrap" if wrap else "start",
                case=case,
                op=op,
                m=m,
                n=n,
                k=k,
                group=g,
                multi=multi,
                fmt=fmt,
            )
            if mode != "all" or wrap:
                controls.append(
                    dict(
                        **ident,
                        elements=m * n,
                        mismatch_per_output=errors,
                        mismatch_alternative=0,
                        wrong_reference_fraction=errors / (m * n),
                        desc_a=blocks[0]["desc_a"],
                        desc_b=blocks[0]["desc_b"],
                    )
                )
            if mode != "all" or (wrap and corrupt):
                continue
            for x in blocks:
                idesc = int(x["idesc"], 16)
                assert (idesc >> 31) == int(k == 96) and ((idesc >> 2) & 1) == int(op >= 7)
                assert ((idesc >> 17) & 63) * 8 == n
                assert ((idesc >> 24) & 31) * 16 == m
                assert ((idesc >> 7) & 7) == ((idesc >> 10) & 7) == fmt
                for addr in ("desc_a", "desc_b"):
                    desc = int(x[addr], 16)
                    assert (desc >> 61) == 2 and ((desc >> 52) & 1) == int(k == 96)
                    if k == 96:
                        assert ((desc >> 16) & 16383) - (desc & 16383) == (-6 if wrap else 2)
            r = collections.defaultdict(list)
            for b in blocks:
                r[int(b["count"])].append(b)
            for t in r:
                r[t].sort(key=lambda x: int(x["trial"]))
                assert len(r[t]) == (11 if t >= 256 else 21)

            def col(t, key="complete"):
                return [float(x[key]) for x in r[t]]

            def diff(t, u, key="complete"):
                return [(v - w) / (t - u) for v, w in zip(col(t, key), col(u, key))]

            for t in r:
                timings.append(
                    dict(
                        **ident,
                        count=t,
                        blocks=int(r[t][0]["blocks"]),
                        samples=len(r[t]),
                        issue_median=stat.median(col(t, "issue")),
                        complete_median=stat.median(col(t)),
                        event_us=stat.median(col(t, "event_us")),
                    )
                )
            ops = 2 * m * n * k * (148 // g)
            rates = [ops / x / 1e6 for x in diff(4096, 256, "event_us")]
            assert min(rates) > 0
            rate = stat.median(rates)
            ii = stat.median(diff(128, 64))
            full = stat.median(diff(4096, 256))
            alias = fns[op]
            if op in [0, 1, 7] and fmt == 0:
                alias = alias.replace("bf16", "fp16")
            if op in [2, 3, 4, 8, 9] and fmt == 1:
                alias = alias.replace("e4m3", "e5m2")
            prior = alias + f"_g{g}_m{m}_n{n}_k{k}"
            prev = old.get((gpu, prior))
            out.append(
                dict(
                    **ident,
                    route=alias,
                    empty=stat.median(col(0)),
                    one=stat.median(col(1)),
                    ii32_64=stat.median(diff(64, 32)),
                    ii64_128=ii,
                    ii256_4096=full,
                    logical_tflops=rate,
                    nonzero_tflops=rate / (2 if op >= 7 else 1),
                    min_rate=min(rates),
                    max_rate=max(rates),
                    cv_pct=stat.stdev(rates) / stat.mean(rates) * 100,
                    effective_ghz=rate * 1e3 * full / ops,
                    old=prior if prev else "",
                    ii_minus_old=ii - float(prev["ii_32_to_64"]) if prev else "",
                    rate_delta_pct=(rate / float(prev["logical_tflops"]) - 1) * 100 if prev else "",
                )
            )
save("summary.csv", out)
save("controls.csv", controls)
save("timings.csv", timings)
save("sass.csv", sass)
main = [r for r in out if r["layout"] == "start" and not r["multi"] and r["old"]]
for k in ("ii_minus_old", "rate_delta_pct"):
    a = sorted(main, key=lambda r: abs(r[k]))
    print(
        k,
        len(a),
        stat.median([abs(x[k]) for x in a]),
        [(x["gpu"], x["case"], round(x[k], 3)) for x in a[-5:]],
    )
print(
    "main rows",
    len(out),
    "controls",
    len(controls),
    "elements",
    sum(x["m"] * x["n"] * 10 for x in out),
)
batches = {
    (int(r["gpu"]), r["case"], int(r["k_count"])): r for r in load(d / "prior_summary_batches.csv")
}
findings = []
for (gpu, name), row in old.items():

    def val(n, key):
        return float(batches[gpu, name, n][key + "_cycles"])

    i32, i64 = val(32, "issue"), val(64, "issue")
    t32, t48, t64 = map(lambda n: val(n, "complete"), (32, 48, 64))
    newer = next((r for r in main if r["gpu"] == gpu and r["old"] == name), None)
    findings.append(
        dict(
            gpu=gpu,
            case=name,
            prior_ii=float(row["ii_32_to_64"]),
            old_issued_slope=(i64 - i32) / 32,
            old_done_late=(t64 - t48) / 16,
            drain_delta=t64 - i64 - t32 + i32,
            new_grid_ii=newer["ii256_4096"] if newer else "",
            override=bool(newer and abs(newer["ii_minus_old"]) > 0.8),
        )
    )
save("prior_review.csv", findings)
print(
    "drain delta >24",
    [
        (r["case"], r["drain_delta"])
        for r in findings
        if abs(r["drain_delta"]) > 24 and not r["gpu"]
    ],
)
if (d / "confirm/gpu1_checks.csv").exists():
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("confirm_summary.py")), str(d)], check=True
    )
