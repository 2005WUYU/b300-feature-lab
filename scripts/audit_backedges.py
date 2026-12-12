"""Audit actual instructions within direct backwards branches in cuobjdump SASS.
This structural check does not prove runtime data dependence or execution count.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

FUNCTION = re.compile(r"Function\s*:\s*(\S+)")
INST = re.compile(r"\s*/\*([0-9a-fA-F]+)\*/\s+(?:@!?\w+\s+)?([A-Za-z0-9_.]+)\s*(.*?)\s*;")
DIRECT = re.compile(r"(?:!?U?P\w+\s*,\s*)?0x([0-9a-fA-F]+)")

# B300 sm_103a, CUDA 13.0. Each rule specifies a label, a kernel selector,
# an opcode pattern and an expected count in the largest matching loop.
RULES = [
    ("bank read", "shared_bank_conflict_kernelILi0E", r"LDS", 64),
    ("bank write", "shared_bank_conflict_kernelILi1E", r"STS", 64),
    ("vector read", "contiguous_width_kernelI5uint4Li0E", r"LDG\.E\.128.*", 4),
    ("TMEM load", "tmem_bw_kernelILi0E", r"LDTM\.x16", 16),
    ("TMEM store", "tmem_bw_kernelILi1E", r"STTM\.x4", 32),
    ("TMEM copy", "tmem_bw_kernelILi2E", r"UTCCP\.T\.S\.4x32dp128bit", 16),
    ("integer add", "isa_throughput_kernel.*IsaOpE10E", r"IADD3|IMAD\.IADD", 256),
    ("UDP", "udp_vs_vector_int32_kernelILb1E", r"ULOP3\.LUT", 128),
    ("vector bitwise", "udp_vs_vector_int32_kernelILb0E", r"LOP3\.LUT", 128),
    ("RCP", "sfu_latency_kernel.*SfuOpE6E", r"MUFU\.RCP", 256),
    ("EX2.f16", "sfu_latency_kernel.*SfuOpE9E", r"MUFU\.EX2\.F16x2", 256),
    ("EX2.bf16", "sfu_latency_kernel.*SfuOpE10E", r"MUFU\.EX2\.BF16x2", 256),
    ("atomic u32", "single_unit_atomic_kernel.*KindE0ELb1E", r"ATOMG\.E\.ADD.*", 32),
    ("atomic u32 mask", "single_unit_atomic_kernel.*KindE0ELb1E", r"LOP3\.LUT", 32),
    ("stress loads", "persistent_hbm_rw_stress_kernel", r"LDG\.E\.128.*", 8),
    ("stress stores", "persistent_hbm_rw_stress_kernel", r"STG.*\.128", 8),
]

CONVERSIONS = [r"F2FP\.F16.*", r"F2FP\.BF16.*", r"F2FP.*E4M3.*", r"F2I.*", r"F2FP.*E2M1.*"]
for index, opcode in enumerate(CONVERSIONS, 15):
    RULES.append((f"conversion {index}", f"isa_throughput_kernel.*IsaOpE{index}E", opcode, 256))


def iterations(path):
    """Yield instruction histograms for direct backwards edges within one symbol."""
    kernel = None
    code = {}
    with open(path, encoding="utf-8") as source:
        for line in source:
            symbol = FUNCTION.search(line)
            if symbol:
                kernel = symbol[1]
                code.clear()
                continue
            match = INST.match(line)
            if not kernel or not match:
                continue
            pc, opcode, operands = int(match[1], 16), match[2], match[3]
            code[pc] = opcode
            # BRX has a register-dependent target. Its immediate alone is insufficient.
            if opcode.partition(".")[0] != "BRA":
                continue
            target = DIRECT.fullmatch(operands)
            if not target:
                continue
            entry = int(target[1], 16)
            if entry >= pc or entry not in code:
                continue
            counts = Counter(op for addr, op in code.items() if entry <= addr <= pc)
            yield dict(kernel=kernel, entry=hex(entry), backedge=hex(pc), ops=dict(counts))


def check_rules(loops):
    passed = True
    for name, symbol, opcode, expected in RULES:
        matches = re.compile(symbol).search
        counts = re.compile(opcode).fullmatch
        candidates = (
            (sum(n for op, n in loop["ops"].items() if counts(op)), loop["entry"], loop["backedge"])
            for loop in loops
            if matches(loop["kernel"])
        )
        count, start, end = max(candidates, default=(0, None, None))
        passed &= count == expected
        print("PASS" if count == expected else "FAIL", name, start, end, count, "expected", expected)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sass", type=Path, help="cuobjdump --dump-sass text")
    parser.add_argument("output", type=Path, help="new JSON file of loop histograms")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"refusing to replace {args.output}")
    loops = list(iterations(args.sass))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(loops, stream, indent=1)
        stream.write("\n")
    return 0 if check_rules(loops) else 1


if __name__ == "__main__":
    raise SystemExit(main())
