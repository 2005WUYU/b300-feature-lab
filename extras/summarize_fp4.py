"""Summarize GPU2 FP4 probes and check dynamic counts against loop SASS."""

import collections
import csv
import json
import pathlib
import re
import statistics
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out = {}
for f, keys in (("ultra_fp4_sweep", ("m", "n", "k")), ("round_fp4", ("warps", "ilp"))):
    by_metric = collections.defaultdict(list)
    with (root / (f + ".csv")).open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[c] for c in keys) + (row["metric"],)
            value = float(row["value"])
            if value <= 0:
                raise ValueError((f, key, value))
            by_metric[key].append(value)
    out[f] = []
    for key, samples in by_metric.items():
        result = dict(zip(keys, map(int, key[:-1])))
        result.update(
            metric=key[-1],
            n_samples=len(samples),
            median=statistics.median(samples),
            min=min(samples),
            max=max(samples),
            cv_pct=statistics.stdev(samples) / statistics.mean(samples) * 100,
        )
        out[f].append(result)
        print(*key, result["median"], round(result["cv_pct"], 4))
    checked = {}
    for part in (root / (f + ".sass")).read_text().split("Function : ")[1:]:
        symbol = part.splitlines()[0]
        mma = "mma_kernel" in symbol
        if not mma and "rs_kernel" not in symbol:
            continue
        if "ELb1ELi" in symbol:  # MMA verify-only specialization
            continue
        instructions = re.findall(
            r"/\*([0-9a-f]+)\*/\s+(?:@!?U?P\d+\s+)?([A-Z0-9_.a-z]+)\s+([^;\n]*)", part
        )
        ticks = [int(pc, 16) for pc, op, operands in instructions if "SR_CLOCKLO" in operands]
        if len(ticks) != 2:
            raise ValueError((symbol, ticks))
        counts = []
        for pc, op, args in instructions:
            if not op.startswith("BRA"):
                continue
            dst = args.split(",")[-1].strip()
            if not dst.startswith("0x") or int(dst, 16) >= int(pc, 16):
                continue
            if int(dst, 16) <= ticks[0] or int(pc, 16) >= ticks[1]:
                continue
            cnt = collections.Counter(
                m for addr, m, _ in instructions if int(dst, 16) <= int(addr, 16) < int(pc, 16)
            )
            hits = sum(
                n
                for m, n in cnt.items()
                if (
                    m.startswith("UTCOMMA.") if mma else m.startswith("F2FP.") and m.endswith(".RS")
                )
            )
            counts.append((hits, cnt["LOP3.LUT"]))
        hits, lop = max(counts)
        if hits != (32 if mma else 256):
            raise ValueError((symbol, hits))
        checked[symbol] = dict(target_sass_count=hits, lop3_count=lop)
    if len(checked) != (24 if f == "ultra_fp4_sweep" else 2):
        raise ValueError(list(checked))
    out[f + "_checked_sass_loops"] = checked
(root / "fp4_summary.json").write_text(json.dumps(out, indent=2) + "\n")
