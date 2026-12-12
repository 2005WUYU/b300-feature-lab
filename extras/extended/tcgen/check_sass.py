"""Static checks on the exact tested executables, not performance validation."""

import re, sys, json, hashlib
from pathlib import Path
from collections import Counter

root = Path(sys.argv[1])
checks = {}
fail = []


def counts(op, prefix):
    return sum(v for k, v in op.items() if k.startswith(prefix))


def backedge(ins, op, n):
    scans = []
    for pc, (v, a) in ins.items():
        m = re.search("0x([a-f0-9]+)", a)
        if not v.startswith("BRA") or not m:
            continue
        lo = int(m[1], 16)
        if lo >= pc:
            continue
        c = Counter(x for p, (x, _) in ins.items() if lo <= p <= pc)
        if counts(c, op) == n:
            scans.append((pc - lo, lo, pc, c))
    if not scans:
        return None
    _, a, b, c = min(scans)
    return {"span": [hex(a), hex(b)], "opcodes": c}


def audit(group, text):
    sym = text.splitlines()[0]
    if sym.startswith("_ZN"):
        return
    args = list(map(int, re.findall("(?:L[ib]|L2Op)([0-9]+)E", sym)))
    ins = {
        int(a, 16): (b, c)
        for a, b, c in re.findall(
            r"/\*([0-9a-f]+)\*/\s+(?:@\S+\s+)?([A-Z][.\w]*)\s+([^;\n]*);", text
        )
    }
    whole = Counter(x for x, a in ins.values())
    clocks = [x for x, (v, a) in ins.items() if "SR_CLOCKLO" in a]
    sections = [
        Counter(v for addr, (v, a) in ins.items() if start < addr < end)
        for start, end in zip(clocks, clocks[1:])
    ]
    rec = {"clock_pcs": [hex(i) for i in clocks], "loops": []}

    def verify(ok, msg):
        if not ok:
            fail.append((sym, msg))

    def loop(op, n):
        record = backedge(ins, op, n)
        verify(record is not None, f"loop {op} count={n}")
        if record:
            rec["loops"].append(record)
            if clocks:
                verify(
                    int(record["span"][0], 16) > min(clocks)
                    and int(record["span"][1], 16) < max(clocks),
                    "clock range",
                )

    def batches(prefix, expected):
        seq = sorted([c for part in sections if (c := counts(part, prefix))])
        rec["timed_" + str(prefix)] = seq
        verify(seq == sorted(expected), f"batches={seq} expected {expected}")

    mma = ("UTCQMMA", "UTCHMMA", "UTCOMMA")
    if group == "curves":
        batches(mma, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 48, 64])
        rec["full_grid_loop"] = backedge(ins, mma, 32)
        verify(rec["full_grid_loop"] is not None, "grid loop 32")
        verify(counts(whole, mma) == 284, "static MMA count")
    if group == "width":
        n, p, w, d = args
        prefix = (
            ("STTM" if w else "LDTM")
            + (f".x{n}" if n > 1 else "")
            + ((".EXPAND16BIT" if w else ".PACK16BIT") if p else "")
        )
        loop(prefix, d)
    if group == "matrix":
        loop("STSM" if args[0] else "LDSM", 32)
    if group == "latency":
        if "roundtrip" in sym:
            loop("LDTM", 16)
            if args[0]:
                loop("STTM", 16)
        if "handoff" in sym:
            op = "UTCBAR.2CTA.MULTICAST" if args[0] == 2 else "UTCBAR"
            verify(counts(whole, op) > 0, op)
            if args[1]:
                verify(
                    any(counts(x, "LDTM") and counts(x, "STS") for x in sections),
                    "handoff load and consume",
                )
        if "allocation" in sym:
            verify(counts(whole, "UTCATOMSWS") > 0, "allocation")
        rec["opcodes"] = whole
    if group == "transfer":
        g, f, b = args
        if f:
            batches("UTCCP", [1, 16, 64])
        else:
            batches("UTCSHIFT", [1, 1, 16, 16, 64, 64])
            batches("UTCHMMA", [1, 1, 16, 16, 64, 64])
        rec["opcodes"] = {x: y for x, y in whole.items() if x.startswith("UTC")}
    if group == "regs":
        if "accuracy" in sym:
            return
        op, mode = args
        mul = 2 if op == 5 else 1
        prefix = [
            "CREDUX.MAXABS.F32",
            "CREDUX.MAXABS.F32.NAN",
            "F2FP.SATFINITE.E8",
            "F2FP.SATFINITE.E2M3",
            "F2FP.SATFINITE.E3M2",
            "F2FP.SATFINITE.E2M1",
        ][op]
        if "micro" in sym:
            loop(prefix, 128 * mul)
        elif "coissue" in sym:
            if mode != 0:
                loop(prefix, 64 * mul)
            if mode != 1:
                loop("UTCHMMA", 16)
    checks[sym] = rec


digests = {}
for group in ["curves", "width", "latency", "transfer", "matrix", "regs"]:
    digests[group] = hashlib.sha256((root / group).read_bytes()).hexdigest()
    assert digests[group] == (root / (group + ".sha256")).read_text().split()[0]
    for part in (root / (group + ".sass")).read_text().split("Function : ")[1:]:
        audit(group, part)
out = {
    "instances": len(checks),
    "errors": len(fail),
    "failures": fail,
    "hashes": digests,
    "instances_by_symbol": checks,
}
(root / "sass_audit.json").write_text(json.dumps(out, indent=2))
print(len(checks), len(fail), fail[:6])
if fail:
    sys.exit(1)
