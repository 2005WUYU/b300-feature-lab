"""Check B300 CUDA 13 compute probe opcode counts inside timed loop backedges.
Usage: python3 extras/check_compute_sass.py analysis/full.sass > analysis/compute_loops.json
"""

import collections
import json
import pathlib
import re
import sys

OPS = [
    "FADD",
    "FMUL",
    "FFMA",
    "FFMA.FTZ",
    "DADD",
    "DFMA",
    "HADD2|HFMA2",
    "HFMA2",
    "HADD2.BF16_V2|HFMA2.BF16_V2",
    "HFMA2.BF16_V2",
    "IADD3|IMAD.IADD",
    "IMAD",
    "IADD3",
    "LOP3.LUT",
    "SHF.L.W.U32.HI",
    "F2FP.F16.F32.PACK_AB",
    "F2FP.BF16.F32.PACK_AB",
    "F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C",
    "F2I.NTZ",
    "F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C",
]
SFU = [
    "EX2",
    "EX2",
    "SIN",
    "COS",
    "SQRT",
    "RSQ",
    "RCP",
    "TANH",
    "TANH.F16",
    "EX2.F16x2",
    "EX2.BF16x2",
    "TANH.BF16",
    "EX2.BF16x2",
]


def targets(name):
    if "IsaOpE" in name:
        code = int(re.search(r"IsaOpE(\d+)", name)[1])
        n = 128 if code >= 15 and "_latency_" in name else 256
        rule = {OPS[code]: n}
        if code == 12:
            rule["IADD3.X|IMAD.X"] = n
        return rule
    if "SfuOpE" in name:
        code = int(re.search(r"SfuOpE(\d+)", name)[1])
        count = 128 if code in (1, 12) else 512 if code in (8, 11) else 256
        rule = {"MUFU." + SFU[code]: count}
        if code == 1:
            rule["MUFU.LG2"] = 128
        if code in (6, 9, 10, 12):
            rule["LOP3.LUT"] = 128 if code in (10, 12) else 0
            rule["FFMA|FADD|FMUL"] = 0
        return rule
    if "probe_ilp_tlp_fp32" in name:
        return {"FFMA": 64 * int(re.search(r"ILi(\d+)", name)[1])}
    if "probe_udp_vs_vector" in name:
        return (
            {"UIADD3": 129, "ULOP3.LUT": 128}
            if "ILb1" in name
            else {"IMAD.IADD|IADD3": 128, "LOP3.LUT": 128}
        )
    if "WarpMmaKindE8E" in name:
        return {"DMMA.8x8x4": 32}
    if "CoissuePairE" in name:
        code, mode = map(int, re.search(r"CoissuePairE(\d+)ELi(\d+)", name).groups())
        cross = "cross_warp" in name
        rule = {}
        if mode != 1:
            rule["FFMA"] = 256 if cross or code == 1 else 128
        if mode != 0:
            op = ["IADD3|IMAD.IADD"] * 3 + [
                "IMAD",
                "LOP3.LUT",
                "MUFU.EX2",
                "LDS.128",
                "LDG.E.128.STRONG.GPU",
            ]
            n = (
                [256, 0, 0, 256, 256, 64, 64, 32]
                if cross
                else [128, 128, 256, 128, 128, 32, 64, 64]
            )[code]
            rule[op[code]] = n
        return rule
    if "Tcgen05OverlapAuxE" in name:
        code, mode = map(int, re.search(r"Tcgen05OverlapAuxE(\d+)ELi(\d+)", name).groups())
        rule = {}
        if mode != 1:
            rule["UTCHMMA"] = 16
        if mode != 0:
            op = ["MUFU.EX2", "MUFU.EX2.BF16x2", "FFMA", OPS[19], "LDTM.x4"]
            rule[op[code]] = [64, 64, 256, 128, 16][code]
        return rule
    return {}


def read_funcs(f):
    for part in pathlib.Path(f).read_text().split("Function : ")[1:]:
        name = part.split("\n", 1)[0]
        if "7compute" not in name or "probe_" not in name:
            continue
        rule = targets(name)
        if not rule:
            continue
        inst = [
            (int(a, 16), op, args)
            for a, op, args in re.findall(
                r"/\*([0-9a-f]+)\*/\s+(?:@!?U?P\d+\s+)?([A-Z0-9_.a-z]+)\s+([^;\n]*)", part
            )
        ]
        ticks = [a for a, op, args in inst if "SR_CLOCKLO" in args]
        loops = []
        if len(ticks) == 2:
            for a, op, args in inst:
                if not op.startswith("BRA"):
                    continue
                target = args.split(",")[-1].strip()
                if not target.startswith("0x"):
                    continue
                b = int(target, 16)
                if ticks[0] < b < a < ticks[1]:
                    loops.append((b, a))
        # Union across disjoint role loops, never double-count nested branches.
        counts = collections.Counter(
            op for addr, op, _ in inst if any(b <= addr < a for b, a in loops)
        )
        actual = {key: sum(counts[x] for x in key.split("|")) for key in rule}
        yield dict(
            symbol=name,
            clock_pcs=ticks,
            backedges=loops,
            opcodes=counts,
            expected=rule,
            observed=actual,
            passed=bool(loops) and actual == rule,
        )


rows = list(read_funcs(sys.argv[1]))
failures = [r for r in rows if not r["passed"]]
expected = 40 + 13 + 5 + 2 + 2 + 42 + 15
print(
    json.dumps(
        dict(expected_instances=expected, checked=len(rows), failed=len(failures), instances=rows),
        indent=2,
    )
)
for row in failures:
    print(
        row["symbol"].split("probe_")[-1],
        row["observed"],
        row["opcodes"].most_common(6),
        file=sys.stderr,
    )
print("checked", len(rows), "of", expected, "failed", len(failures), file=sys.stderr)
sys.exit(int(len(rows) != expected or bool(failures)))
