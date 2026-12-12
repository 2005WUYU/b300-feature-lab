"""Check every output against the old operand pattern and the injected scale values."""

from pathlib import Path

if not __debug__:
    raise SystemExit("Run without -O to enable reference checks")
import csv, numpy as np, sys

d = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
rows = []


def decode_legacy_operand(n):
    row = np.arange(n)[:, None]
    # Decode the 128-byte swizzle before unpacking E2M1 nibbles.
    word = np.arange(8)[None, :] ^ (4 * ((row % 8 + row // 8) % 8))
    word = 0x3C003C00 ^ (word & 15)
    nib = ((word[:, :, None] >> (4 * np.arange(8))) & 15).reshape(n, 64)
    tab = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    return tab[nib % 8] * np.where(nib < 8, 1, -1)


for gpu in (0, 1):
    ids = list(csv.DictReader((d / f"gpu{gpu}.csv").open()))
    buf = np.fromfile(d / f"gpu{gpu}.bin", dtype="<u4").reshape(-1, 272, 128)
    assert len(ids) == 384
    index = 0
    original = decode_legacy_operand(128) @ decode_legacy_operand(256).T
    for item in ids:
        g, n, a, b, patch, payload, reps, trial = map(int, item.values())
        x = buf[index : index + g]
        index += g
        for rank in range(g):
            guard = (a, b)[rank]
            sf = x[rank, 256:].reshape(2, 8, 128)
            low = int(np.count_nonzero(sf[:, :4] != 0x38383838))
            hi = {1: 0x38383838, 2: 0x40404040, 4: 0x48484848}[guard]
            sa = int(np.count_nonzero(sf[0, 4:] != hi))
            sb = int(np.count_nonzero(sf[1, 4:] != (0x38383838 if patch else hi)))
            actual = x[rank, :n].view("f4").T
            gold = (original[:, :n] if payload else np.full((128, n), 64)) * reps
            alt = gold.copy()
            if not patch:
                alt[:, 128:] *= guard
            rows.append(
                dict(
                    gpu=gpu,
                    **item,
                    rank=rank,
                    guard=guard,
                    low_wrong=low,
                    sa_tail_wrong=sa,
                    sb_tail_wrong=sb,
                    left_mismatch=int(np.count_nonzero(actual[:, :128] != gold[:, :128])),
                    right_mismatch=int(np.count_nonzero(actual[:, 128:] != gold[:, 128:])),
                    guard_reference_mismatch=int(np.count_nonzero(actual != alt)),
                    checked=n * 128,
                    first=float(actual[0, 0]),
                    right_first=float(actual[0, 128]) if n == 256 else "",
                    right_ref=float(gold[0, 128]) if n == 256 else "",
                )
            )
    assert index == len(buf)
with (d / "proof.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for g in ("1", "2"):
    for n in ("128", "256"):
        for p in ("0", "1"):
            for patch in ("0", "1"):
                sel = [
                    x
                    for x in rows
                    if x["g"] == g and x["n"] == n and x["payload"] == p and x["patch"] == patch
                ]
                print(
                    g,
                    n,
                    p,
                    patch,
                    len(sel),
                    *[
                        sum(x[k] for x in sel)
                        for k in (
                            "low_wrong",
                            "sa_tail_wrong",
                            "sb_tail_wrong",
                            "left_mismatch",
                            "right_mismatch",
                            "guard_reference_mismatch",
                            "checked",
                        )
                    ],
                )
print("rows", len(rows), "elements", sum(r["checked"] for r in rows))
assert len(rows) == 1248
for row in rows:
    for key in (
        "low_wrong",
        "sa_tail_wrong",
        "sb_tail_wrong",
        "left_mismatch",
        "guard_reference_mismatch",
    ):
        assert row[key] == 0, (row, key)
    damaged = row["patch"] == "0" and row["guard"] != 1 and row["n"] == "256"
    assert row["right_mismatch"] == (128 * 128 if damaged else 0)
print("expected affected outputs", sum(row["right_mismatch"] for row in rows))
