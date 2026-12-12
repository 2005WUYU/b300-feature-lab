"""Exercise increments, including exact one- and two-ULP controls; compare per-input vs final-rounding effects."""

import pathlib, numpy as np, sys, csv

d = pathlib.Path(sys.argv[1])
L = 1 << 18
rows = []
for fmt, dt in [("bf16", "<u2"), ("e4m3", "u1")]:
    step = 1 / (128 if fmt == "bf16" else 8)

    def enc(x):
        x = np.asarray(x, np.float32)
        if fmt == "bf16":
            assert not (x.view("<u4") & 65535).any()
            return (x.view("<u4") >> 16).astype(dt)
        a = np.arange(127, dtype="u1")
        lut = np.where(
            a < 8,
            a.astype(float) / 512.0,
            (1 + (a & 7) / 8.0) * np.exp2((a >> 3).astype(float) - 7),
        )
        v = np.searchsorted(lut, abs(x))
        assert (lut[v] == abs(x)).all()
        return (v + 128 * (x < 0)).astype(dt)

    def dec(x):
        if fmt == "bf16":
            return (x.astype("<u4") << 16).view("<f4").astype(float)
        a = x & 127
        return np.where(
            a < 8,
            a.astype(float) / 512.0,
            (1 + (a & 7) / 8.0) * np.exp2((a >> 3).astype(float) - 7),
        ) * np.where(x >= 128, -1, 1)

    i = np.arange(L)
    ind = np.random.default_rng(35).permutation(i)
    rot = ind % 8
    f = ind // 8 % 16
    neg = ind // 128 % 2
    case = ind // 256 % 4
    base = (1.0 + step * 2) * np.where(neg, -1.0, 1.0)
    # 2 ULP is included in one separate level instead of 13/8.
    incr = np.where(f == 13, 16, f) * step / 8 * np.where(neg, -1.0, 1.0)
    sign = np.where(case % 2, -1.0, 1.0)
    split = np.where(case >= 2, 2.0, 1.0)
    vals = np.zeros((8, L), dt)
    vals[rot, i] = enc(base)
    vals[(rot + 1) % 8, i] = enc(sign * incr / split)
    vals[(rot + 5) % 8, i] = enc(np.where(case >= 2, sign * incr / split, 0))
    assert np.array_equal(dec(vals).sum(0), base + sign * incr)
    if sys.argv[2] == "prepare":
        vals.tofile(d / (fmt + ".test"))
        continue
    assert np.array_equal(vals, np.fromfile(d / (fmt + ".test"), dtype=dt).reshape(8, L))
    q = dec(np.fromfile(d / (fmt + ".res"), dtype=dt).reshape(8, L))
    assert (q == q[0]).all()
    obs = (abs(q[0]) - abs(base)) / step
    for ca in range(4):
        for j in range(2):
            for g in range(16):
                sel = (neg == j) & (case == ca) & (f == g)
                dif = obs[sel]
                expected = (16 if g == 13 else g) * (-1 if ca % 2 else 1) / 8
                values, count = np.unique(dif, return_counts=True)
                rows.append(
                    [
                        fmt,
                        j,
                        int(ca >= 2),
                        expected,
                        sel.sum(),
                        round(expected),
                        ";".join(map(str, values)),
                        ";".join(map(str, count)),
                        int((dif != round(expected)).sum()),
                    ]
                )
if rows:
    with (d / "detail.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow("dtype negative split delta_ulp count RN observed frequency differs".split())
        w.writerows(rows)
