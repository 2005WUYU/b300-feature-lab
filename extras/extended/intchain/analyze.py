from pathlib import Path
import csv, statistics as st, collections, re, math, json, sys

d = Path(sys.argv[1])
groups = collections.defaultdict(list)
for g in (0, 1):
    log = (d / f"gpu{g}.log").read_text()
    assert log.count("errors=0/2424832") == 144
    for r in csv.DictReader(open(d / f"gpu{g}.csv")):
        groups[g, int(r["bits"]), int(r["k"]), r["path"], r["format"], int(r["batch"])].append(
            float(r["us"])
        )
assert len(groups) == 312


def med(*key):
    return st.median(groups[key])


with open(d / "summary.csv", "w") as f, open(d / "ratios.csv", "w") as h:
    a, b = csv.writer(f), csv.writer(h)
    a.writerow(
        "gpu bits k path format batch n min_us p05_us p50_us p95_us max_us cv_pct tops_p50 tweights_s_p50".split()
    )
    b.writerow(
        "gpu bits k format batch online_us pre_us split_us imma_us online_div_pre online_div_split online_div_imma".split()
    )
    for key, s in sorted(groups.items()):
        g, x, k, path, fmt, batch = key
        p = med(*key)
        s.sort()
        assert len(s) == 31
        a.writerow(
            [
                *key,
                len(s),
                s[0],
                s[1],
                p,
                s[-2],
                s[-1],
                100 * st.stdev(s) / st.mean(s),
                2 * 148 * 128 * 128 * k / (p * 1e6) if path != "prepare" else "",
                148 * 128 * k / (p * 1e6),
            ]
        )
        if path == "online":
            t = [med(g, x, k, typ, fmt, batch) for typ in ("pre", "split")] + [
                med(g, x, k, "imma", "s32", 0)
            ]
            b.writerow([g, x, k, fmt, batch, p, *t, *[p / u for u in t]])
sass = {}
for seg in (d / "chain.sass").read_text().split("Function : ")[1:]:
    name = seg.splitlines()[0].strip()
    if not name.startswith(("_Z7consume", "_Z7integer", "_Z7prepare")):
        continue
    ops = [
        (int(pc, 16), op, arg)
        for pc, op, arg in re.findall(
            r"/\*([a-f0-9]+)\*/\s+(?:@\S+\s+)?([A-Z][.\w]*)\s+([^;\n]*);", seg
        )
    ]

    def cnt(prefix):
        return sum(op.startswith(prefix) for _, op, _ in ops)

    rec = sass[name] = {
        op: cnt(op)
        for op in (
            "LDG",
            "I2F",
            "FMUL",
            "F2FP",
            "STTM.x4",
            "LDTM.x4",
            "UTCHMMA",
            "UTCQMMA",
            "IMMA",
            "CALL",
        )
    }
    if "consume" in name:
        bits, fp8, online = map(int, re.findall("L[ib](.)E", name))
        assert cnt("F2FP") == online * (16 if fp8 else 8)
        assert cnt("STTM.x4") == 2 and cnt("UTCQMMA" if fp8 else "UTCHMMA") == 1
        lo = min(pc for pc, op, arg in ops if op.startswith(("LDG", "F2FP", "STTM")))
        hi = next(
            pc for pc, op, arg in ops if op in ("UTCQMMA", "UTCHMMA") and arg.count("tmem[") == 3
        )
        back = [
            (hex(int(v, 16)), hex(pc))
            for pc, op, arg in ops
            if op.startswith("BRA")
            for v in re.findall("0x[0-9a-f]+", arg)
            if int(v, 16) <= lo < hi < pc
        ]
        rec["loop_bounds"] = back
        assert back, (name, lo, hi)
    if "integer" in name:
        assert cnt("IMMA.16832.S8.S8") == (2 if "Li4E" in name else 1)
assert len(sass) == 14
(d / "instructions.json").write_text(json.dumps(sass, indent=2) + "\n")
