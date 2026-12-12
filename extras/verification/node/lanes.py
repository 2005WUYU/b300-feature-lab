"""Hold one lane constant while changing its neighbours. Test repeated payload at different positions."""

import pathlib, numpy as np, sys, csv

d = pathlib.Path(sys.argv[1])
L = 1 << 18
rows = []
for fmt, dt in [("bf16", "<u2"), ("e4m3", "u1")]:
    unit = 1 / (128 if fmt == "bf16" else 8)

    def encode(x):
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

    base = 1.0 + 2 * unit
    inc = unit * 6 / 8

    def pair():
        x = np.zeros((8, L), dt)
        x[0] = encode([base])
        x[1] = encode([inc])
        return x

    coded = np.fromfile(d.parent / "exact" / (fmt + ".test"), dtype=dt).reshape(8, L)
    baseline = None
    for case in ["identical", "zeros", "other", "one", "two", "four", "eight", "again"]:
        x = pair()
        idx = np.arange(L) % 16
        if case in ("other", "one", "two", "four", "eight"):
            pick = (
                idx != 0
                if case == "other"
                else idx == int(dict(one=1, two=2, four=4, eight=8)[case])
            )
            x[:, pick] = coded[:, pick]
        if case == "zeros":
            x[:, idx != 0] = 0
        path = d / case
        if sys.argv[2] == "prepare":
            path.mkdir(exist_ok=True)
            x.tofile(path / (fmt + ".test"))
            continue
        assert np.array_equal(x, np.fromfile(path / (fmt + ".test"), dtype=dt).reshape(8, L))
        q = np.fromfile(path / (fmt + ".res"), dtype=dt).reshape(8, L)
        assert (q == q[0]).all()
        got = q[0, ::16]
        if baseline is None:
            baseline = got.copy()
        lo = encode([base])[0]
        hi = encode([base + unit])[0]
        assert np.all((got == lo) | (got == hi))
        rows.append(
            [
                fmt,
                case,
                len(got),
                int((got == lo).sum()),
                int((got == hi).sum()),
                int((got != baseline).sum()),
            ]
        )
if rows:
    with (d / "changes.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow("dtype neighbors n base up changed_from_identical".split())
        w.writerows(rows)
