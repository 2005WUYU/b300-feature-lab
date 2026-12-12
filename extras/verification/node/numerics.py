"""Independent reference: exact binary64 sum for this bounded exponent range, then a single RN-even conversion."""

import numpy as np, csv, pathlib, sys

d = pathlib.Path(sys.argv[1])
L = 1 << 18


def read(a, fmt):
    if fmt == "e4m3":
        code = a & 127
        x = np.where(
            code < 8,
            code.astype(float) / 512.0,
            (1 + (code & 7) / 8.0) * np.exp2((code >> 3).astype(float) - 7),
        )
        return np.where(code == 127, np.nan, np.where(a >= 128, -x, x))
    if fmt == "bf16":
        return (a.astype("<u4") << 16).view("<f4").astype(float)
    return a.view("<f4").astype(float)


def rnd(x, fmt):
    if fmt == "e4m3":
        code = np.arange(127, dtype="u1")
        y = read(code, fmt)
        top = np.clip(np.searchsorted(y, abs(x)), 1, 126)
        bot = top - 1
        dt, db = y[top] - abs(x), abs(x) - y[bot]
        return np.sign(x) * y[np.where((dt < db) | ((dt == db) & (top % 2 == 0)), top, bot)]
    if fmt == "bf16":
        # Round from double without an intermediate FP32 conversion. All nonzero results here are normal.
        _, e = np.frexp(x)
        step = np.ldexp(np.ones_like(x), e - 8)
        return np.rint(x / step) * step
    return x.astype("<f4").astype(float)


out = []
for fmt, dt in [("e4m3", "u1"), ("bf16", "<u2"), ("f32", "<u4")]:
    inp = read(np.fromfile(d / (fmt + ".inputs.bin"), dtype=dt).reshape(8, L), fmt)
    y = read(np.fromfile(d / (fmt + ".outputs.bin"), dtype=dt).reshape(4, 3, 2, L), fmt)
    assert np.all(np.isfinite(inp)) and np.all(np.isfinite(y))
    assert (np.count_nonzero(inp[:, : L // 4], axis=0) == 1).all()
    s = inp.sum(axis=0)
    assert np.array_equal(s, inp.astype(np.longdouble).sum(axis=0))
    z = rnd(s, fmt)
    for i, rot in enumerate((0, 1, 3, 7)):
        for j, owner in enumerate((0, 3, 7)):
            a = y[i, j, 0]
            b = y[i, j, 1]
            scope = slice(L // 4, None)
            index_err = int(np.count_nonzero(a[: L // 4] != s[: L // 4]))
            assert index_err == 0, (fmt, owner, index_err)
            err = a[scope] - s[scope]
            diff = a[scope] - z[scope]
            fields = dict(
                dtype=fmt,
                offset=rot,
                issuer=owner,
                onehot_N=L // 4,
                onehot_errors=index_err,
                mixed_N=L - L // 4,
                nonfinite=int((~np.isfinite(a)).sum()),
                repeat_changes=int(np.count_nonzero(a != b)),
                diff_vs_single_RN=int(np.count_nonzero(diff)),
                relative_L2=float(np.linalg.norm(err) / np.linalg.norm(s[scope])),
                max_abs_vs_single_RN=float(np.max(abs(diff))),
                diff_vs_first_order=int(np.count_nonzero(a != y[0, j, 0])),
                diff_vs_first_issuer=int(np.count_nonzero(a != y[i, 0, 0])),
            )
            out.append(fields)
            if not i and not j:
                print(fields)
with (d / "precision.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
