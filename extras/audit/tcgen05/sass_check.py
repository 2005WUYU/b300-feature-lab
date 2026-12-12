import re, json, hashlib, sys, collections
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
report = {}
for sec in (root / "long.sass").read_text().split("Function : ")[1:]:
    sym = sec.splitlines()[0].strip()
    if not sym.startswith("_Z5bench"):
        continue
    op, g = map(int, re.findall("(?:L2Op|Li)([0-9]+)E", sym))
    seq = [
        (int(pc, 16), o, arg)
        for pc, o, arg in re.findall(
            r"/\*([a-f0-9]+)\*/\s+(?:@\S+\s+)?([A-Z][.\w]*)\s+([^;\n]*);", sec
        )
    ]
    marks = [pc for pc, o, arg in seq if "SR_CLOCKLO" in arg]
    x, y, z = marks
    mmas = [(pc, o) for pc, o, arg in seq if o.startswith(("UTCHMMA", "UTCQMMA", "UTCOMMA"))]
    assert len(mmas) == 33 and mmas[0][0] < x < mmas[1][0] < mmas[-1][0] < y < z
    assert all((".2CTA" in o) == (g == 2) for pc, o in mmas)
    loops = [
        (int(target, 16), pc)
        for pc, o, arg in seq
        if o.startswith("BRA")
        for target in re.findall("0x[0-9a-f]+", arg)
        if x < int(target, 16) <= mmas[1][0] < mmas[-1][0] < pc < y
    ]
    assert len(loops) == 1
    a, b = loops[0]
    counts = collections.Counter(o for pc, o, arg in seq if a <= pc <= b)
    assert not any(o.startswith(("LDL", "STL", "LDG", "STG", "UTCBAR")) for o in counts)
    commits = [pc for pc, o, arg in seq if y < pc < z and o.startswith("UTCBAR")]
    waits = [pc for pc, o, arg in seq if y < pc < z and "TRYWAIT" in o]
    assert len(commits) == len(waits) == 1 and commits[0] < waits[0]
    assert any(o.startswith("LDTM") and pc > z for pc, o, arg in seq)
    report[sym] = dict(
        op=op,
        cta_group=g,
        clocks=list(map(hex, marks)),
        loop_span=[hex(a), hex(b)],
        loop_ops=counts,
        commit=hex(commits[0]),
        wait=hex(waits[0]),
    )
assert len(report) == 24
(root / "sass_checks.json").write_text(json.dumps(report, indent=2) + "\n")
print("SASS pass", len(report))
