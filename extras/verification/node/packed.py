"""Minimal E4M3 reduction pair. Change only rank 1 inside each 16-byte vector.
Every other byte is identical across all test cases and the control."""

from pathlib import Path
import sys, csv, numpy as np

d = Path(sys.argv[1])
L = 1 << 18
rows = []
# Each of 16 vector positions is separately replaced. Include encodable smaller and larger changes.
for fmt, dt, base, incs in [
    (
        "e4m3",
        "u1",
        0x3A,
        [
            0x1C,
            0x00,
            0x20,
            0x24,
            0x26,
            0x27,
            0x28,
            0x29,
            0x30,
            0x38,
            0x40,
            0x48,
            0xA8,
            0xB8,
            0x80,
            0x1C,
        ],
    ),
    (
        "bf16",
        "<u2",
        0x3F82,
        [
            0x3BC0,
            0,
            0x3C00,
            0x3C40,
            0x3C60,
            0x3C70,
            0x3C80,
            0x3C90,
            0x3D00,
            0x3F80,
            0x4000,
            0x4080,
            0xBC80,
            0xBF80,
            0x8000,
            0x3BC0,
        ],
    ),
]:
    width = 16 // np.dtype(dt).itemsize
    count = L // width
    a = np.zeros((8, count, width), dtype=dt)
    a[0] = base
    a[1] = incs[0]
    i = np.arange(count)
    idx = np.random.default_rng(777).permutation(i)
    pos = idx % width
    change = (idx // width) % len(incs)
    a[1, i, pos] = np.asarray(incs, dtype=dt)[change]
    if sys.argv[2] == "prepare":
        a.tofile(d / (fmt + ".test"))
        continue
    assert np.array_equal(a, np.fromfile(d / (fmt + ".test"), dtype=dt).reshape(a.shape))
    q = np.fromfile(d / (fmt + ".res"), dtype=dt).reshape(a.shape)
    assert np.all(q == q[0])
    for j, v in enumerate(incs):
        for p in range(width):
            sel = (pos == p) & (change == j)
            assert np.any(sel)
            out = q[0, sel, :]
            assert np.all(out == out[0])
            diff = [k for k, b in enumerate(out[0]) if b != base and k != p]
            if v == incs[0]:
                assert len(diff) == 0 and out[0, p] == base
            rows.append(
                dict(
                    dtype=fmt,
                    trial=j,
                    rank0=hex(base),
                    rank1_default=hex(incs[0]),
                    rank1_replacement=hex(v),
                    index=p,
                    vectors=int(sel.sum()),
                    target0=hex(out[0, 0]),
                    other_changed=len(diff),
                    changed_lanes=" ".join(map(str, diff)),
                    output_hex=" ".join(hex(t) for t in out[0]),
                )
            )
if rows:
    with (d / "packed.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
