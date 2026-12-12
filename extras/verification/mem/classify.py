"""Out-of-sample comparisons. Run with output directory as the sole argument."""

from pathlib import Path
import json, sys, numpy as np, pandas as pd

root = Path(sys.argv[1]).resolve()
bits = np.array([(int(x) & 0x1EF).bit_count() % 2 for x in range(512)])
out = []
anchors = []
for d in sorted(root.glob("class_gpu?")):
    if not (d / "run.log").exists() or "PASS" not in (d / "run.log").read_text():
        continue
    g = int(d.name[-1])
    t = pd.read_csv(d / "train.csv")
    a = pd.read_csv(d / "allocation.csv")
    v = pd.read_csv(d / "cas.csv")
    assert a.stage.tolist() == list(range(7))
    assert all(
        int(r.base, 16) % (2**21) == 0 and int(r.measured, 16) == int(r.base, 16) + r.shift_B
        for r in a.itertuples()
    )
    assert set(v.offset_B) == {124, 0, 4028} and not v.t0.eq(v.t1).any()
    assert len(t) == 7 * 148 * 256 and len(v) == 7 * 3 * 32768 and len(a) == 7
    assert (t.groupby(["stage", "stripe"])["last"].nunique() == 148).all()
    m = (
        t[["stage", "smid", "group"]]
        .drop_duplicates()
        .pivot(index="smid", columns="stage", values="group")
    )
    assert m.shape == (148, 7) and not m.isna().any().any()
    assert not v.duplicated(["stage", "stripe", "round"]).any()
    v = v.sort_values(["stage", "round", "stripe"])
    label = (v.t0 > v.t1).to_numpy().reshape(7, 3, 32768).astype(np.int8)
    for s in range(7):
        x = v[v.stage == s]
        assert (x.sm0.map(m[s]) == 0).all() and (x.sm1.map(m[s]) == 1).all()
    nominal = np.arange(32768)
    attr = label[0, 0]
    # Fit using just address 0, plus single set bits in the first page.
    fit = sum(int(attr[0] ^ attr[1 << b]) << b for b in range(9))
    learned = np.array([(int(z) & fit).bit_count() % 2 for z in range(512)])
    page_start = {s: label[s, 0, ::512] for s in (0, 3, 5)}
    for st, bases in page_start.items():
        for j, bit in enumerate(bases):
            anchors.append(dict(gpu=g, stage=st, page=j, group=int(bit)))
    fitmask = np.arange(32768) % 512 != 0
    fitmask[[1 << b for b in range(9)]] = False

    def handles(s):
        return v[(v.stage == s) & (v["round"] == 0)].handle.to_numpy()[::512]

    loc = handles(6)
    assert sorted(loc) == list(range(64))
    err = []
    aligned = 0
    total = 0
    for s in range(7):
        shift = int(a.loc[s, "shift_B"])
        source = 0 if s < 3 else 3 if s < 5 else 5
        for j, off in enumerate((124, 0, 4028)):
            index = nominal + (shift + off) // 4096
            keep = index < 32768
            base = page_start[source]
            if s == 6:
                base = base[loc]
            if s == 0 and j == 0:
                keep &= fitmask
            if s in (3, 5) and j == 0:
                keep &= (nominal % 512) != 0
            i = index[keep]
            pred = base[i // 512] ^ learned[i % 512]
            y = label[s, j, keep]
            naive = label[s, j, ::512][nominal[keep] // 512] ^ bits[nominal[keep] % 512]
            wrong = int(np.count_nonzero(y != pred))
            total += len(y)
            aligned += wrong
            err.append(
                dict(
                    gpu=g,
                    stage=s,
                    offset_B=off,
                    shift_B=shift,
                    n=len(y),
                    aligned_wrong=wrong,
                    relative_wrong=int(np.count_nonzero(y != naive)),
                )
            )
    eq = (label[6, 0] == label[5, 0]).mean()
    orig = label[5, 0].reshape(64, 512)[loc].ravel()
    match = (label[6, 0] == orig).mean()
    res = dict(
        gpu=g,
        pci=(d / "run.log").read_text().split("pci=")[1].split()[0],
        A=m.index[m[0] == 0].tolist(),
        B=m.index[m[0] == 1].tolist(),
        min_abs_corr=float(t.correlation.abs().min()),
        sm_disagreement=int((m.values != m.values[:, 0, None]).sum()),
        fit_mask=hex(fit),
        aligned_errors=aligned,
        n=total,
        remap_keep_slot=float(eq),
        remap_keep_handle=float(match),
        disagree_A_B_pages=int((page_start[0] != page_start[3]).sum()),
        comparisons=err,
    )
    print(
        g,
        len(res["A"]),
        len(res["B"]),
        res["sm_disagreement"],
        hex(fit),
        aligned,
        total,
        eq,
        match,
        [(e["stage"], e["offset_B"], e["relative_wrong"]) for e in err if e["relative_wrong"]][:8],
    )
    out.append(res)
assert out
(root / "group_check.json").write_text(json.dumps(out, indent=2) + "\n")
pd.DataFrame([x for v in out for x in v["comparisons"]]).to_csv(
    root / "group_tests.csv", index=False
)
pd.DataFrame(anchors).to_csv(root / "page_anchors.csv", index=False)
