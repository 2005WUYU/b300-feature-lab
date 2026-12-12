import pathlib, numpy as np, sys, csv

d = pathlib.Path(sys.argv[1])
L = 1 << 18
rows = []
for fmt, dt in [("bf16", "<u2"), ("e4m3", "u1")]:
    bf = fmt == "bf16"
    unit = 1 / (128 if bf else 8)
    if not bf:
        code = np.arange(127, dtype="u1")
        e = code >> 3
        lut = np.where(
            code < 8,
            code.astype(float) / 512.0,
            (1 + (code & 7) / 8.0) * np.exp2(e.astype(float) - 7),
        )

    def encode(x):
        x = np.asarray(x, np.float32)
        if bf:
            assert not (x.view("<u4") & 65535).any()
            return (x.view("<u4") >> 16).astype(dt)
        v = np.searchsorted(lut, abs(x))
        assert (lut[v] == abs(x)).all()
        return (v + 128 * (x < 0)).astype(dt)

    def decode(x):
        if bf:
            return (x.astype("<u4") << 16).view("<f4").astype(float)
        return lut[x & 127] * np.where(x >= 128, -1, 1)

    # 8 rank rotations, either even/odd base significand, signs, 8 fractions, mixed resident lanes.
    i = np.arange(L)
    rng = np.random.default_rng(5838)
    idx = rng.permutation(i)
    rot = idx % 8
    frac = (idx // 8) % 8
    odd = (idx // 64) % 2
    neg = (idx // 128) % 2
    a = np.where(neg, -1.0, 1.0) * (1.0 + odd * unit)
    b = np.where(neg, -1.0, 1.0) * (frac * unit / 8.0)
    x = np.zeros((8, L), dt)
    x[rot, i] = encode(a)
    x[(rot + 3) % 8, i] = encode(b)
    if sys.argv[2] == "prepare":
        x.tofile(d / (fmt + ".test"))
        continue
    assert np.array_equal(x, np.fromfile(d / (fmt + ".test"), dtype=dt).reshape(8, L))
    q = decode(np.fromfile(d / (fmt + ".res"), dtype=dt).reshape(8, L))
    assert (q == q[0]).all()
    v = (abs(q[0]) - abs(a)) / unit
    for j in range(2):
        for sign in range(2):
            for k in range(8):
                sel = (odd == j) & (neg == sign) & (frac == k)
                r = v[sel]
                assert ((r == 0) | (r == 1)).all() and (np.sign(q[0]) == np.sign(a)).all()
                expected = int(k > 4 or (k == 4 and j))
                rows.append(
                    dict(
                        format=fmt,
                        odd=j,
                        negative=sign,
                        fraction_8ths=k,
                        count=len(r),
                        up=int((r == 1).sum()),
                        expected_RNE_up=expected,
                        mismatch=int((r != expected).sum()),
                        distinct_issuers=8,
                    )
                )
if rows:
    with (d / "rounding.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
