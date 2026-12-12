"""Run in the directory containing int4.sass, run.log, imma.csv, overlap.csv."""

import re
from collections import Counter
from pathlib import Path
import json
import csv
import statistics


def kernel(txt):
    inst = {}
    for match in re.finditer(r"/\*([0-9a-f]+)\*/\s+(?:@\S+\s+)?([A-Z][.\w]*)\s+([^;\n]*);", txt):
        inst[int(match[1], 16)] = (match[2], match[3])
    return inst


def loop(inst, prefix, n):
    matches = []
    for pc, (op, args) in inst.items():
        if not op.startswith("BRA"):
            continue
        target = re.search(r"0x([a-f0-9]+)", args)
        if target is None:
            continue
        dest = int(target[1], 16)
        if dest >= pc:
            continue
        body = Counter(v for addr, (v, _) in inst.items() if dest <= addr <= pc)
        if sum(c for v, c in body.items() if v.startswith(prefix)) == n:
            matches.append((pc - dest, hex(dest), hex(pc), body))
    assert matches, (prefix, n)
    _, start, end, ops = min(matches)
    return dict(start=start, end=end, opcodes=ops)


reports = {}
for text in Path("int4.sass").read_text().split("Function : ")[1:]:
    name = text.splitlines()[0]
    if "s4_mma" in name:
        ins = kernel(text)
        record = loop(ins, "CALL", 16)
        dest = {int(a, 16) for v, a in ins.values() if v.startswith("CALL")}
        assert len(dest) == 1
        start = dest.pop()
        end = min(pc for pc, (v, _) in ins.items() if pc >= start and v.startswith("RET"))
        body = Counter(v for pc, (v, _) in ins.items() if start <= pc <= end)
        assert body["IMMA.16832.S8.S8"] == 2
        record["callee"] = dict(start=hex(start), end=hex(end), opcodes=body)
        reports[name] = record
    match = re.search("overlapILi([48])ELb([01])ELi([012])E", name)
    if not match:
        continue
    bits, fp8, mode = map(int, match.groups())
    ins = kernel(text)
    record = {}
    if mode != 1:
        record["mma"] = loop(ins, "UTCQMMA" if fp8 else "UTCHMMA", 16)
    if mode != 0:
        dec = loop(ins, "F2FP", 32)
        assert sum(c for v, c in dec["opcodes"].items() if v.startswith("I2F")) == 64
        assert dec["opcodes"]["FMUL"] == 64
        record["decode"] = dec
    reports[name] = record
assert len(reports) == 13


def stats(rows, key):
    x = [float(r[key]) for r in rows]
    assert len(x) == 21
    return dict(
        n=len(x),
        median=statistics.median(x),
        min=min(x),
        max=max(x),
        cv_pct=statistics.stdev(x) * 100 / statistics.mean(x),
    )


imma = list(csv.DictReader(open("imma.csv")))
overlap = list(csv.DictReader(open("overlap.csv")))
assert len(overlap) == 84
log = Path("run.log").read_text()
assert log.count("errors=0/262144") == 4 and log.count("errors=0/4736") == 12
assert log.count("match=75776 words") == 4 and "0 errors/2424832" in log
summary = {"imma_TOPS": stats(imma, "effective_TOPS")}
for bits in ("4", "8"):
    for kind in ("FP8", "BF16"):
        rows = [r for r in overlap if r["source_bits"] == bits and r["target"] == kind]
        summary["s" + bits + "_" + kind] = {k: stats(rows, k) for k in list(rows[0])[-5:]}
print(json.dumps(dict(summary=summary, sass=reports), indent=2))
