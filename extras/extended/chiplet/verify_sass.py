"""Check final disassembly, preserving static counts independently of dynamic loops."""

from pathlib import Path
import sys, csv, re

root = Path(sys.argv[1]).resolve()
checks = {
    "stream/locality.sass": {
        "flowILi0E": ("LDG.E.128.STRONG.GPU", 4),
        "flowILi1E": ("STG.E.128.STRONG.GPU", 4),
        "flowILi2E": ("LDG.E.128.STRONG.GPU", 4),
        "flowILi3E": ("LDG.E.128.STRONG.GPU", 4),
        "4bulkP": ("UBLKCP.S.G", 16),
        "4coldP": ("LDG.E.STRONG.GPU", 1),
    },
    "cache/locality.sass": {"5chaseP": ("LDG.E.STRONG.GPU", 31)},
    "mixed/locality.sass": {
        "tcILi96E": ("UTCOMMA.BLOCK16", 33),
        "tcILi96ELb1E": ("LDG.E.128.STRONG.GPU", 4),
    },
    "tensor/pure.sass": {
        "tcILi16E": ("UTCHMMA", 33),
        "tcILi32E": ("UTCQMMA", 33),
        "tcILi96E": ("UTCOMMA.BLOCK16", 33),
    },
}
with (root / "sass_validation.csv").open("w") as out:
    w = csv.writer(out)
    w.writerow(["file", "kernel", "opcode", "static_count"])
    for filename, patterns in checks.items():
        blocks = (root / filename).read_text().split("Function : ")[1:]
        for part, (opcode, expected) in patterns.items():
            (block,) = [b for b in blocks if part in b.split()[0]]
            count = len(re.findall(r"\s" + re.escape(opcode) + r"\s", block))
            assert count == expected, (filename, part, count, expected)
            w.writerow([filename, block.split()[0], opcode, count])
