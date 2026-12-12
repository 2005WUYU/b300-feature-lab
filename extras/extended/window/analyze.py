"""Offline analysis of persistent L2 stream pairs."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
import json

root = Path(sys.argv[1])
frames = []
checks = []
for run in ["refined", "zero"]:
    sass = (root / run / "window.sass").read_text()
    assert "LDG.E.128.STRONG.GPU" in sass and "STG.E.128" in sass
    for gpu in [2, 3]:
        d = root / run / f"gpu{gpu}"
        assert "PASS" in (d / "run.log").read_text()
        df = pd.read_csv(d / "raw.csv")
        train = pd.read_csv(d / "train.csv")
        addr = pd.read_csv(d / "address.csv")
        q = pd.read_csv(d / "placement.csv")
        assert len(df) == 1056 and df.seq.nunique() == 1056 and df.bad.max() == 0
        assert (df["hash"] == df.expected).all()
        assert (df[["count_a", "count_b"]].min(axis=1) >= 16).all()
        assert (df.quota_B == np.where((run == "zero") & (df.apw == 0), 0, 82903040)).all()
        assert (df.groupby(["MiB", "op", "other_pct", "apw"]).size() == 11).all()
        assert np.allclose(df.hot_GBps, df.passes * df.MiB * 2**20 / df.ms / 1.0e6)
        assert len(train) == 148 * 256 and train.groupby("stripe")["last"].nunique().min() == 148
        groups = train[["sm", "group"]].drop_duplicates().set_index("sm").group
        assert len(groups) == 148
        a = addr.pivot(index="stripe", columns="offset_B", values="fast_group")
        assert a.shape == (23040, 3) and (a.values == a.values[:, 0, None]).all()
        assert (a.values[::2, 0] != a.values[1::2, 0]).all()
        assert ((addr.cycles48_a > addr.cycles48_b) == addr.fast_group).all()
        assert (addr.sm_a.map(groups) == 0).all() and (addr.sm_b.map(groups) == 1).all()
        assert not q.duplicated(["seq", "sm"]).any()
        hot = q.query('role=="hot"').copy()
        assert (hot.assign(group=hot.sm.map(groups)).groupby(["seq", "group"]).size() == 16).all()
        bg = q.query('role=="bg"')
        assert (bg.groupby("seq").size() == 96).all() and len(bg) == 792 * 96
        assert bg.in_window.min() > 0
        v = df[df.op != 0].set_index("seq")
        assert np.array_equal(bg.groupby("seq").begin.max(), v.bg_latest_start)
        assert np.array_equal(bg.groupby("seq").end.min(), v.bg_earliest_end)
        assert (v.bg_latest_start <= v.t_begin).all() and (v.bg_earliest_end >= v.t_end).all()
        assert np.array_equal(
            bg.groupby("seq").in_window.sum() * 2**20 * (1 + (v.op == 3).astype(int)),
            v.bg_complete_bytes,
        )
        assert (v.bg_complete_bytes > 512 * 2**20).all()
        rec = dict(
            run=run,
            gpu=gpu,
            sm_groups=groups.value_counts().sort_index().tolist(),
            stripes=len(a),
            extra_offset_mismatches=int((a.values != a.values[:, 0, None]).sum()),
            hot_events=len(df),
            concurrent=len(v),
            minimum_concurrent_background_MiB=float(v.bg_complete_bytes.min() / 2**20),
            active_pairs=16,
            background_ctas=96,
            overlap_violations=0,
            hash_mismatch=0,
            write_or_copy_errors=0,
        )
        print(rec)
        checks.append(rec)
        frames.append(df.assign(gpu=gpu, run=run))
data = pd.concat(frames, ignore_index=True)
keys = ["run", "gpu", "MiB", "op", "other_pct", "rep"]
w = (
    data.pivot(index=keys, columns="apw", values="hot_GBps")
    .reset_index()
    .rename(columns={0: "off", 1: "on"})
)
w["gain"] = w["on"] / w.off
solo = (
    w[w.op == 0].drop(columns=["op", "gain"]).rename(columns={"on": "solo_on", "off": "solo_off"})
)
w = w.merge(solo, on=[k for k in keys if k != "op"], validate="many_to_one")
for name in ["on", "off"]:
    w["retained_" + name] = w[name] / w["solo_" + name]
w.to_csv(root / "paired.csv", index=False)
summary = w.groupby(keys[:-1]).agg(
    n=("gain", "size"),
    off=("off", "median"),
    on=("on", "median"),
    median_gain=("gain", "median"),
    gain_p05=("gain", lambda x: x.quantile(0.05)),
    gain_p95=("gain", lambda x: x.quantile(0.95)),
    retained_off=("retained_off", "median"),
    retained_on=("retained_on", "median"),
)
bg = (
    data.groupby(keys[:-1] + ["apw"])
    .bg_lower_GBps.median()
    .unstack()
    .rename(columns={0: "bg_lower_off", 1: "bg_lower_on"})
)
summary = summary.join(bg).reset_index()
summary.to_csv(root / "summary.csv", index=False, float_format="%.8f")
print(summary.query("op==3 and other_pct==50").round(3).to_string(index=False))
(root / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")
