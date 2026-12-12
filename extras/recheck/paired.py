"""Exact one-element interventions on the same multicast binding. CPU-only decoder."""

import numpy as np
import csv
import sys
from pathlib import Path

specs = [
    ("e4m3", 1, 0x3A, 0x1C, 0x28, 0x40, 0x38, 0x30),
    ("e5m2", 1, 0x3E, 0x32, 0x38, 0x40, 0x3C, 0x34),
    ("bf16", 2, 0x3F82, 0x3BC0, 0x3E80, 0x4000, 0x3F80, 0x3F00),
    ("fp16", 2, 0x3C02, 0x1200, 0x3400, 0x4000, 0x3C00, 0x3800),
    ("fp32", 4, 0x3F800002, 0x33C00000, 0x3E800000, 0x40000000, 0x3F800000, 0x3F000000),
]
op = [
    (specs[i // 2], a)
    for i, a in enumerate(
        ["default", "f16", "default", "f16", "default", "f32", "default", "f32", "default"]
    )
]
d = Path(sys.argv[1])
n = int(sys.argv[2])
arr = np.zeros((9, 9, 2, 4096), "u1")
for k, ((fmt, size, base, inc, c1, c2, c3, c4), acc) in enumerate(op):
    x = arr[k].view("<u" + str(size))
    x[:, 0] = base
    x[:, 1] = inc
    for i, c in zip([1, 3, 5, 7], [c1, c2, c3, c4]):
        x[i, 1, 2048 // size + 1] = c
if sys.argv[3] == "prepare":
    arr.tofile(d / "input.bin")
    sys.exit()
assert (d / "input.bin").read_bytes() == arr.tobytes() == (d / "readback.bin").read_bytes()
v = list(csv.DictReader((d / "trace.csv").open()))
assert [(int(r["members"]), int(r["op"]), int(r["step"])) for r in v] == [
    (n, i, j) for i in range(9) for j in range(9)
]
for k in ["mc", "rank0", "rank1"]:
    assert len({x[k] for x in v}) == 1
q = np.fromfile(d / "result.bin", "u1").reshape(9, 9, n, 3, 4096)
assert np.array_equal(q[:, :, 0:1].repeat(n, axis=2), q)
assert np.all(q[:, ::2] == q[:, 0:1])
rows = []
for k, ((fmt, size, base, inc, c1, c2, c3, c4), acc) in enumerate(op):
    for w in range(3):
        x = arr[k].view("<u" + str(size))
        res = q[k, :, 0, w].view("<u" + str(size))
        ix = 2048 // size
        assert np.all(res[0] == res[0, 0])
        for j in (1, 3, 5, 7):
            assert (x[j] != x[0]).sum() == 1 and x[j, 1, ix + 1] != x[0, 1, ix + 1]
            z = np.flatnonzero(res[j] != res[0])
            dz = [int(h - ix) for h in z if h != ix + 1]
            rows.append(
                dict(
                    N=n,
                    fmt=fmt,
                    acc=acc,
                    width_bytes=4 << w,
                    step=j,
                    base=hex(base),
                    inc=hex(inc),
                    neighbor=hex(x[j, 1, ix + 1]),
                    lane0_before=hex(res[0, ix]),
                    lane0_after=hex(res[j, ix]),
                    lane0_restore=hex(res[j + 1, ix]),
                    lane0_changes=int(res[0, ix] != res[j, ix]),
                    other_changes=len(dz),
                    positions=" ".join(map(str, dz)),
                    outside_load=sum(t < 0 or t >= (4 << w) // size for t in dz),
                    outside_16=sum(t < 0 or t >= 16 // size for t in dz),
                    code_vs_single_rne_before=int(res[0, ix]) - base - 1,
                    changed_output=hex(res[j, ix + 1]),
                )
            )
with (d / "summary.csv").open("w") as f:
    t = csv.DictWriter(f, fieldnames=list(rows[0]))
    t.writeheader()
    t.writerows(rows)
print(n, len(rows), sum(t["lane0_changes"] for t in rows), sum(t["outside_load"] for t in rows))
