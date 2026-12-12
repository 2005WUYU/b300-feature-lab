"""Offline integrity checks and statistics. python3 analyze.py RESULTS [EXTENDED_RUN]"""

import csv, io, json, sys
from pathlib import Path
import pandas as pd, numpy as np

root = Path(sys.argv[1])
groups = json.loads((root / "group_check.json").read_text())
assert len(groups) == 8 and sorted(x["gpu"] for x in groups) == list(range(8))
telpath = root.parent / "env/telemetry.csv"
tel = pd.read_csv(telpath) if telpath.exists() else None
N = 524288
payload = 2**31


def save(x, name):
    pd.DataFrame(x).to_csv(root / (name + ".csv"), index=False, float_format="%.9g")


def stats(s):
    return dict(
        n=len(s),
        low=s.min(),
        p05=s.quantile(0.05),
        median=s.median(),
        p95=s.quantile(0.95),
        high=s.max(),
    )


check = []
speed = []
energy = []
events = []
profs = []
allocs = []
for d in (
    list(sorted(root.glob("proof_0_gpu?")))
    + list(sorted(root.glob("steady_gpu?")))
    + [root / "dram"]
):
    gpu = 2 if d.name == "dram" else int(d.name[-1])
    log = (d / "run.log").read_text()
    assert groups[gpu]["pci"] in log and "PASS" in log
    if d.name == "dram":
        count = 6
    elif "steady" in d.name:
        count = 24
    else:
        count = 648
    t = pd.read_csv(d / "train.csv")
    ranks = t[["smid", "group"]].drop_duplicates().set_index("smid").group.to_dict()
    assert sorted(k for k, g in ranks.items() if not g) == groups[gpu]["A"]
    assert sorted(k for k, g in ranks.items() if g) == groups[gpu]["B"]
    assert (
        len(t) == 148 * 256
        and t.correlation.abs().min() > 0.75
        and (t.groupby("stripe")["last"].nunique() == 148).all()
    )
    x = pd.read_csv(d / "stripe.csv")
    assert len(x) == 3 * N and np.array_equal(x.stripe.to_numpy(), np.tile(np.arange(N), 3))
    assert np.array_equal(x.trial.to_numpy(), np.repeat(np.arange(3), N))
    assert x.sm0.map(ranks).eq(0).all() and x.sm1.map(ranks).eq(1).all()
    votes = x.t0.gt(x.t1).to_numpy().reshape(3, N).sum(axis=0)
    roles = votes >= 2
    assert roles.sum() == N // 2
    # The 2 GiB transfer kernel never uses the parity model. Test it after the fact.
    parity = np.array([(j & int(groups[gpu]["fit_mask"], 16)).bit_count() % 2 for j in range(512)])
    labels = x.t0.gt(x.t1).to_numpy().reshape(3, N // 512, 512)
    predicted = labels[0, :, :1] ^ parity
    independent_errors = (predicted[:, 1:] != labels[1:, :, 1:]).sum()
    a = pd.read_csv(d / "addresses.csv")
    assert len(a) == N // 2 * (2 if count == 648 else 1)
    for layout, part in a.groupby("routing"):
        assert np.array_equal(part.serial.to_numpy(), np.arange(N // 2))
        assert np.array_equal(np.sort(np.r_[part.a, part.b]), np.arange(N))
        assert not roles[part.a].any() and roles[part.b].all()
    s = pd.read_csv(d / "samples.csv")
    c = pd.read_csv(d / "ctas.csv")
    assert len(s) == count and not s.id.duplicated().any() and s.err.eq(0).all()
    assert len(c) == count * 128 and (c.groupby("id").smid.nunique() == 128).all()
    assert not c.duplicated(["id", "group", "pair"]).any()
    assert c.hash.eq(c.expected).all() and c.smid.map(ranks).eq(c.group).all()
    assert c.seen.eq(4096 * c.id.map(s.set_index("id").steps)).all()
    clocks = c.groupby("id").end.max() - c.groupby("id").start.min()
    assert s.globaltimer_ns.eq(s.id.map(clocks)).all()
    assert s.remote_stripes.eq(np.rint(s.requested_pct * 40.96) * 128).all()
    assert np.allclose(s.GBps, payload * s.steps / (1e6 * s.event_ms), atol=0.001, rtol=1e-6)
    delta = s.event_ms * 1.0e6 / s.globaltimer_ns - 1
    wall = (s.t_end - s.t_start) / 1e6
    check.append(
        dict(
            source=d.name,
            gpu=gpu,
            windows=len(s),
            ctas=len(c),
            min_correlation=t.correlation.abs().min(),
            posthoc_predictions=2 * (N - N // 512),
            posthoc_errors=int(independent_errors),
            ambiguous_stripes=int(((votes > 0) & (votes < 3)).sum()),
            ties=int(x.t0.eq(x.t1).sum()),
            near_cycles=np.minimum(x.t0, x.t1).median() / 32,
            far_cycles=np.maximum(x.t0, x.t1).median() / 32,
            event_over_inner_p50_pct=delta.median() * 100,
            event_over_inner_p95_pct=delta.quantile(0.95) * 100,
            host_over_event_p50_us=(wall - s.event_ms).median() * 1000,
            worst_remote_pct_error=(s.requested_pct - 100 * s.remote_stripes / N).abs().max(),
        )
    )
    if count == 648:
        for (op, layout, pct), r in s.groupby(["op", "routing", "requested_pct"]):
            assert len(r) == 9 and r.rep.nunique() == 9
            speed.append(
                dict(
                    gpu=gpu,
                    op=op,
                    layout=layout,
                    pct=pct,
                    actual_pct=r.remote_stripes.iloc[0] * 100 / N,
                    host_GBps=(payload / (1e6 * wall[r.index])).median(),
                    **stats(r.GBps)
                )
            )
    elif count == 24:
        assert np.allclose((s.mJ_end - s.mJ_begin) / wall, s.watts, rtol=1e-7)
        for (op, rep), rr in s.groupby(["op", "rep"]):
            r = rr.set_index("requested_pct")
            assert (
                len(r) == 3
                and r.intervals.nunique() == 1
                and (r.GBps / 3500 - 1).abs().max() < 0.01
            )
            energy.append(
                dict(
                    gpu=gpu,
                    op=op,
                    rep=rep,
                    intervals=r.intervals.iloc[0],
                    rate_match_pct=(r.GBps[100] / r.GBps[0] - 1) * 100,
                    GBps0=r.GBps[0],
                    GBps100=r.GBps[100],
                    W0=r.watts[0],
                    W50=r.watts[50],
                    W100=r.watts[100],
                    W50_residual=r.watts[50] - 0.5 * (r.watts[100] + r.watts[0]),
                    pJ_per_bit=1000 * (r.watts[100] - r.watts[0]) / (8 * r.GBps[100]),
                )
            )
        if tel is not None:
            for v in s.itertuples():
                rr = tel[(tel["index"] == gpu) & tel.unix_ns.between(v.t_start, v.t_end)]
                events.append(
                    dict(
                        gpu=gpu,
                        id=v.id,
                        pct=v.requested_pct,
                        op=v.op,
                        rep=v.rep,
                        n=len(rr),
                        temp_C=rr.temp_c.median(),
                        sm_MHz=rr.sm_mhz.median(),
                        mem_MHz=rr.mem_mhz.median(),
                        max_mask=rr.throttle_mask.max(),
                        W_sensor=rr.power_mw.mean() / 1e3,
                        W_integral=v.watts,
                    )
                )
    else:
        data = (d / "counters.csv").read_text()
        rows = list(csv.DictReader(io.StringIO(data[data.index('"ID","Process ID"') :])))
        assert len(rows) == 7 and rows[0]["dram__bytes_read.sum"] == "byte"
        for v, r in zip(s.itertuples(), rows[1:]):
            assert int(r["ID"]) == v.id - 1 and "transfer<%d>" % v.op in r["Kernel Name"]
            rd, wr = [
                int(r["dram__bytes_" + mode + ".sum"].replace(",", ""))
                for mode in ("read", "write")
            ]
            profs.append(
                dict(
                    id=v.id,
                    op=v.op,
                    pct=v.requested_pct,
                    request_B=payload,
                    read_B=rd,
                    write_B=wr,
                    primary_pct=(wr if v.op else rd) * 100 / payload,
                    delta_B=(wr if v.op else rd) - payload,
                )
            )
for name, rows in [
    ("proof_checks", check),
    ("throughput", speed),
    ("power_pairs", energy),
    ("dram_checks", profs),
]:
    save(rows, name)
if events:
    save(events, "steady_telemetry")
pw = pd.DataFrame(energy)
summary = []
for (gpu, op), r in pw.groupby(["gpu", "op"]):
    for split in (0, 1, 8):
        xx = r if not split else r[r.intervals == split]
        summary.append(
            dict(
                gpu=gpu,
                op=op,
                intervals=split,
                W0=xx.W0.median(),
                W50=xx.W50.median(),
                W100=xx.W100.median(),
                **stats(xx.pJ_per_bit)
            )
        )
save(summary, "apparent_pJ_per_bit")
print(
    "regions",
    sum(i["n"] for i in groups),
    "wrong",
    sum(i["aligned_errors"] for i in groups),
    "speed",
    len(speed),
    "energy_pairs",
    len(energy),
    "NCU",
    len(profs),
)
if len(sys.argv) > 2:
    base = Path(sys.argv[2])
    old = pd.read_csv(base / "chiplet/stream_summary.csv")
    f = old[(old.scope == -1) & (old["mode"].isin(["read4", "random4", "write4"]))].copy()
    f["op"] = f["mode"].eq("write4").astype(int)
    f["layout"] = f["mode"].eq("random4").astype(int)
    f = f.rename(columns={"remote_pct": "pct", "median": "old_GBps"})
    compare = pd.DataFrame(speed).merge(
        f[["gpu", "op", "layout", "pct", "old_GBps"]], on=["gpu", "op", "layout", "pct"]
    )
    compare["difference_pct"] = (compare["median"] / compare.old_GBps - 1) * 100
    save(compare, "old_vs_new")
    pairs = []
    for case in ("zero", "refined"):
        for g in (2, 3):
            d = base / "window" / case / ("gpu%d" % g)
            hot = pd.read_csv(d / "raw.csv")
            placements = pd.read_csv(d / "placement.csv")
            sets = {
                (seq, role): set(x.sm) for (seq, role), x in placements.groupby(["seq", "role"])
            }
            assert len(hot) == 1056 and hot.bad.eq(0).all() and hot.hash.eq(hot.expected).all()
            for (mb, op, pct, rep), r in hot.groupby(["MiB", "op", "other_pct", "rep"]):
                a, b = r.sort_values("apw").itertuples(index=False)
                assert a.apw == 0 and b.apw == 1
                sa, sb = sets[a.seq, "hot"], sets[b.seq, "hot"]
                assert len(sa) == len(sb) == 32
                overlap = 0
                if op:
                    u, v = sets[a.seq, "bg"], sets[b.seq, "bg"]
                    assert len(u) == len(v) == 96 and u.isdisjoint(sa) and v.isdisjoint(sb)
                    overlap = len(u & v)
                    for w in (a, b):
                        assert w.bg_latest_start <= w.t_begin < w.t_end <= w.bg_earliest_end
                pairs.append(
                    dict(
                        case=case,
                        gpu=g,
                        MiB=mb,
                        op=op,
                        other_pct=pct,
                        rep=rep,
                        off_first=int(a.seq < b.seq),
                        common_SM=len(sa & sb),
                        common_bg_SM=overlap,
                        speedup=b.hot_GBps / a.hot_GBps,
                        pressure_ratio=b.bg_lower_GBps / a.bg_lower_GBps if op else np.nan,
                    )
                )
    save(pairs, "window_placement")
    ws = pd.DataFrame(pairs)
    out = []
    for (case, g, mb, op, pct), r in ws.groupby(["case", "gpu", "MiB", "op", "other_pct"]):
        out.append(
            dict(
                case=case,
                gpu=g,
                MiB=mb,
                op=op,
                other_pct=pct,
                n=len(r),
                identical_hot_SM=r.common_SM.eq(32).sum(),
                identical_bg_SM=r.common_bg_SM.eq(96).sum(),
                off_first=r[r.off_first == 1].speedup.median(),
                on_first=r[r.off_first == 0].speedup.median(),
                ratio=r.speedup.median(),
                bg_relative=r.pressure_ratio.median() if op else np.nan,
            )
        )
    save(out, "window_order")
    print("old_speed", len(compare), "paired_windows", len(ws))
