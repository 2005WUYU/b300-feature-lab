"""Offline checks. Run against the top-level chiplet/ directory."""

from pathlib import Path
import itertools, json, sys
import numpy as np
import pandas as pd

root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent


def pct(x):
    return np.round(np.percentile(x, [5, 50, 95]), 5).tolist()


def flip(s):
    return (s & 0x1EF).bit_count() & 1


stripe_xor = np.array([flip(s) for s in range(512)])


def series(a, col, by):
    return a.groupby(by, as_index=False)[col].agg(
        n="size",
        p05=lambda x: x.quantile(0.05),
        median="median",
        p95=lambda x: x.quantile(0.95),
        mean="mean",
        sd="std",
    )


def write(v, name):
    v.to_csv(root / name, index=False, float_format="%.8g")


def record(v, name):
    (root / name).write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def check_map(folder):
    a = pd.read_csv(folder / "atom.csv")
    p = pd.read_csv(folder / "pages.csv")
    s = pd.read_csv(folder / "sm.csv")
    assert len(p) == p.page.nunique() == p.allocation_index.nunique() == 2048
    assert len(s) == s.smid.nunique() == 148 and s.agreement.min() > 0.95
    assert np.array_equal(p.page, np.arange(2048))
    smclass = s.set_index("smid").group.to_dict()
    base = p.group.to_numpy()
    assert len(a) == 4 * 2048 * 148 and not a.duplicated(["offset", "smid", "page"]).any()
    at = a.cycles_total.to_numpy() / 48
    first = a.loc[(a.offset == 0) & (a.smid == s.smid.min())].sort_values("cycles_total")
    threshold = first.cycles_total.iloc[[512, 1536]].mean() / 48
    same = a.smid.map(smclass).to_numpy() == (base[a.page] ^ stripe_xor[a.offset // 4096])
    train = a.offset == 0
    masks = a.offset == 1048576
    flip_rate = np.mean(
        (at[masks] < threshold) != (a.smid.map(smclass).to_numpy()[masks] == base[a.page[masks]])
    )
    assert not (a.return_value.add(1) % 54).any()
    assert a.groupby(["offset", "page"]).return_value.nunique().min() == 148
    dense = pd.read_csv(folder / "sectors.csv")
    assert (
        len(dense) == 16 * 16384 * 2
        and not dense.duplicated(["page", "reader", "offset_bytes"]).any()
    )
    actual = (
        (dense.cycles_total.to_numpy() / 48 >= threshold)
        ^ dense.reader.to_numpy()
        ^ base[dense.page]
    )
    dense_bad = (actual != stripe_xor[dense.offset_bytes // 4096]).sum()
    stripes = pd.read_csv(folder / "stripes.csv")
    assert len(stripes) == 1048576 and np.array_equal(stripes.stripe_id, np.arange(len(stripes)))
    pred = base[stripes.stripe_id // 512] ^ stripe_xor[stripes.stripe_id % 512]
    miss = np.where(
        pred == 0, stripes.cycles_a >= stripes.cycles_b, stripes.cycles_b >= stripes.cycles_a
    )
    c = pd.read_csv(folder / "cold.csv")
    assert (
        len(c) == 6 * 2 * 2 * 2048
        and not c.duplicated(["round", "reader", "page", "home"]).any()
        and not c["last"].any()
    )
    sel = c.home == c.reader
    mat = (
        c.assign(cycles=c.cycles_total / 32, remote=~sel)
        .groupby(["page", "home", "remote"])
        .cycles.median()
        .unstack()
    )
    pairs = [int(v) for v in s.groupby("group").size()]
    assert len(mat) == 4096
    if (folder / "assignment.csv").exists():
        t = pd.read_csv(folder / "assignment.csv")
        assert len(t) == t.page.nunique() == min(pairs) * 20
        assert np.array_equal(t.base_class, base[t.page])
        assert (t.groupby("pair").switch_at_pct.nunique() == 20).all()
        assert sorted(t.switch_at_pct.unique()) == list(range(5, 101, 5))
        # Enumerate both selectors for each ticket at each of the 256 pair positions.
        q = np.arange(256) * 2
        for home in (0, 1):
            row = base[t.page, None] ^ home
            idx = q + (stripe_xor[q] ^ row)
            assert np.all((stripe_xor[idx] ^ base[t.page, None]) == home)
            assert np.all(idx // 2 == q // 2)
    return dict(
        folder=str(folder.relative_to(root)),
        sm_groups=pairs,
        group_A=s.loc[s.group == 0, "smid"].tolist(),
        group_B=s.loc[s.group == 1, "smid"].tolist(),
        pages_each=p.groupby("group").size().tolist(),
        atomic_threshold=threshold,
        atom_near=pct(at[same]),
        atom_far=pct(at[~same]),
        atom_train_accuracy=float(np.mean((at[train] < threshold) == same[train])),
        atom_holdout_accuracy=float(np.mean((at[~train] < threshold) == same[~train])),
        plus_1MiB_flip_rate=float(flip_rate),
        dense_bad=int(dense_bad),
        dense_total=len(dense),
        stripe_bad=int(miss.sum()),
        stripes=len(miss),
        cold_near=pct(c.loc[sel, "cycles_total"] / 32),
        cold_far=pct(c.loc[~sel, "cycles_total"] / 32),
        cold_rank_correct=int((mat[False] < mat[True]).sum()),
        cold_pairs=len(mat),
    )


def maps():
    table = []
    for folder in sorted(root.glob("*/gpu?")):
        if (folder / "stripes.csv").exists() and "DONE" in (folder / "run.log").read_text():
            row = check_map(folder)
            table.append(row)
            print(
                row["folder"],
                row["stripe_bad"],
                row["cold_near"],
                row["cold_far"],
                row["cold_rank_correct"],
            )
    expected = {f"{x}/gpu{g}" for x in ["stream", "power"] for g in [2, 3]} | {
        "cache/gpu3",
        "focused/gpu3",
        "line64/gpu3",
        "mixed/gpu2",
    }
    assert expected <= {row["folder"] for row in table}
    record(table, "mapping_validation.json")


def bandwidth():
    data = []
    for g in (2, 3):
        v = pd.read_csv(root / f"stream/gpu{g}/bandwidth.csv")
        assert len(v) == 869 and (v.errors == 0).all() and v.seq.nunique() == 869
        assert np.array_equal(v["bytes"], v.sm_count * 20 * 2**20)
        assert np.allclose(v.GBps, v["bytes"] / v.ms / 1e6)
        assert (v.groupby(["scope", "mode", "remote_pct"]).size() == 11).all()
        data.append(v.assign(gpu=g))
    full = pd.concat(data, ignore_index=True)
    result = series(full, "GBps", ["gpu", "scope", "mode", "remote_pct"])
    result["other_group_GBps"] = result["median"] * result.remote_pct / 100
    write(result, "stream_summary.csv")


if __name__ == "__main__":
    maps()
    bandwidth()


def telemetry_metrics(t, gpu, start, end):
    z = t.loc[(t["index"] == gpu) & (t.unix_ns >= start) & (t.unix_ns <= end)]
    assert len(z) >= 2
    return dict(
        samples=len(z),
        observed_hz=(len(z) - 1) * 1e9 / (z.unix_ns.max() - z.unix_ns.min()),
        sm_p05=z.sm_mhz.quantile(0.05),
        sm_median=z.sm_mhz.median(),
        sm_p95=z.sm_mhz.quantile(0.95),
        sm_mean=z.sm_mhz.mean(),
        mem_median=z.mem_mhz.median(),
        temperature_C=z.temp_c.mean(),
        mean_sensor_w=z.power_mw.mean() / 1e3,
        gpu_busy_pct=z.gpu_pct.mean(),
        mem_busy_pct=z.mem_pct.mean(),
        power_cap_pct=100 * ((z.throttle_mask & 4) != 0).mean(),
        throttle_or=np.bitwise_or.reduce(z.throttle_mask.values),
    )


def energies(t):
    paired = []
    observed = []
    for g in (2, 3):
        d = pd.read_csv(root / f"power/gpu{g}/energy.csv")
        assert len(d) == 54 and (d.end_mj > d.start_mj).all()
        assert np.allclose(
            d.watts, (d.end_mj - d.start_mj) * 1e6 / (d.end_unix_ns - d.start_unix_ns)
        )
        assert np.allclose(d.GBps, d.bytes_per_pass * d.reps / (d.kernel_ms * 1e6))
        assert d.loc[d["mode"] == "write4", "checks"].eq(0).all()
        for _, r in d.iterrows():
            stats = telemetry_metrics(t, g, r.start_unix_ns, r.end_unix_ns)
            observed.append(dict(gpu=g, **r.to_dict(), **stats))
        for (block, mode, gb), v in d.groupby(["block", "mode", "target_GBps"]):
            y = v.set_index("remote_pct")
            assert sorted(y.index) == [0, 50, 100]
            paired.append(
                dict(
                    gpu=g,
                    block=block,
                    mode=mode,
                    target_GBps=gb,
                    speed_diff_pct=100 * (y.GBps.loc[100] / y.GBps.loc[0] - 1),
                    W0=y.watts.loc[0],
                    W50=y.watts.loc[50],
                    W100=y.watts.loc[100],
                    Wdiff=y.watts.loc[100] - y.watts.loc[0],
                    apparent_pJ_per_bit=(y.watts.loc[100] - y.watts.loc[0])
                    * 1000
                    / (8 * y.GBps.loc[100]),
                )
            )
    x = pd.DataFrame(paired)
    y = pd.DataFrame(observed)
    write(x, "energy_pairs.csv")
    write(y, "energy_windows.csv")
    w = series(x, "apparent_pJ_per_bit", ["gpu", "mode", "target_GBps"])
    v = series(y, "watts", ["gpu", "mode", "target_GBps", "remote_pct"])
    write(w, "apparent_bit_energy.csv")
    write(v, "watts_summary.csv")
    print(w.round(3).to_string(index=False))
    print("maximum absolute pair speed difference (%)", x.speed_diff_pct.abs().max())


def tensors(t):
    rows = []
    for k, name in [(16, "BF16"), (32, "FP8"), (96, "NVFP4")]:
        file = root / f"tensor/gpu2/pure_{k}.csv"
        if not file.exists() or file.stat().st_size == 0:
            continue
        d = pd.read_csv(file).iloc[0].to_dict()
        rows.append(dict(regime=name, **d))
    file = root / "mixed/gpu2/mixed.csv"
    if file.exists() and file.stat().st_size:
        mm = pd.read_csv(file)
        for _, d in mm.iterrows():
            rows.append(dict(regime="NVFP4_HBM_%d" % d.pct, **d.to_dict()))
    docs = []
    for row in rows:
        begin, end = int(row["start_unix_ns"]), int(row["end_unix_ns"])
        assert end - begin >= 30e9 and row["errors"] == 0
        assert np.isclose(row["watts"], (row["end_mj"] - row["start_mj"]) * 1e6 / (end - begin))
        for trim in [0, 5]:
            st = telemetry_metrics(t, 2, begin + trim * 10**9, end)
            docs.append(
                dict(
                    regime=row["regime"],
                    trim_seconds=trim,
                    duration_s=(end - begin) * 1.0e-9,
                    PF_per_s=row["PF_per_s"],
                    GBps=row.get("GBps", 0),
                    energy_mean_w_30s=row["watts"],
                    **st,
                )
            )
    assert len(docs) == 12
    if docs:
        df = pd.DataFrame(docs)
        write(df, "regimes.csv")
        print(df.query("trim_seconds==5").round(2).to_string(index=False))
    if file.exists() and file.stat().st_size and len(mm) == 3:
        v = pd.read_csv(root / "mixed/gpu2/overlap.csv")
        v = v[v.batch == 16]
        assert v["hash"].nunique() == 1
        y = (
            v.groupby("pct")
            .agg(
                batches=("ms", "size"),
                compute_ns=("math_ns_per_sm", "mean"),
                load_ns=("load_ns_per_sm", "mean"),
                overlap_ns=("concurrent_ns_per_pair", "mean"),
            )
            .reset_index()
        )
        y["overlap_fraction_of_load"] = y.overlap_ns / y.load_ns
        write(y, "overlap_summary.csv")
        print(y.round(4).to_string(index=False))


def rings():
    r = []
    for name, spacing in [("cache", 32), ("line64", 64), ("focused", 128)]:
        f = root / f"{name}/gpu3/rings.csv"
        if not f.exists() or f.stat().st_size == 0:
            continue
        v = pd.read_csv(f)
        assert (v.errors == 0).all()
        assert (v.nodes * spacing == v.MiB * 2**20).all()
        assert np.array_equal(v["last"], v["head"] | (v.epoch * 2**31))
        assert np.allclose(v.cycles / v.nodes, v.cycles_per_sector)
        r.append(
            v.assign(
                spacing=spacing, remote_home=v.home != v.reader, remote_writer=v.writer != v.reader
            )
        )
    assert len(r) == 3 and set(map(len, r)) == {504, 600, 360}
    v = pd.concat(r, ignore_index=True)
    x = series(
        v.query('test=="rewrite"'),
        "cycles_per_sector",
        ["spacing", "MiB", "remote_home", "remote_writer", "pass"],
    )
    write(x, "rewrite_summary.csv")
    print(
        x[x.MiB == 4]
        .pivot(index=["spacing", "remote_home", "remote_writer"], columns="pass", values="median")
        .round(3)
        .to_string()
    )
    z = (
        v.query('test=="footprint" or test=="disjoint"')
        .pivot_table(
            index=["test", "MiB", "home"],
            columns="pass",
            values="cycles_per_sector",
            aggfunc="median",
        )
        .reset_index()
    )
    z.columns = ["test", "MiB", "home", "first", "second", "third"]
    write(z, "footprint.csv")
    b = pd.read_csv(root / "cache/gpu3/post_bw.csv")
    assert len(b) == 3024 and (b.errors == 0).all()
    assert np.allclose(b.GBps, b.MiB * 2**20 / b.ms / 1.0e6)
    write(series(b, "GBps", ["MiB", "home", "reader", "writer", "phase"]), "post_bw_summary.csv")


if __name__ == "__main__":
    t = pd.read_csv(root.parent / "env/telemetry.csv")
    t = t.loc[t["index"].isin([2, 3])].dropna()
    t.throttle_mask = t.throttle_mask.astype(np.int64)
    energies(t)
    tensors(t)
    rings()
