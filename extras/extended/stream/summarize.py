"""Offline-only reconstruction and integrity checks for the B300 stream package."""

import csv, hashlib, json, math, pathlib, re, sys
import pandas as pd
import numpy as np
from scipy.optimize import minimize_scalar

root = pathlib.Path(sys.argv[1]).resolve()
out = root / (sys.argv[2] if len(sys.argv) > 2 else "summary")
out.mkdir()


def save(x, name):
    x.to_csv(out / (name + ".csv"), index=False, float_format="%.10g")
    return x


def table(path):
    return pd.read_csv(root / path)


def stats(x, keys, fields):
    y = x.groupby(keys)[fields].agg(
        ["count", "min", lambda a: a.quantile(0.25), "median", lambda a: a.quantile(0.75), "max"]
    )
    y.columns = [
        f"{k}_{op}".replace("<lambda_0>", "q1").replace("<lambda_1>", "q3") for k, op in y.columns
    ]
    return y.reset_index()


def complete(folder, count, nn=15):
    assert (root / folder / "COMPLETE").is_file(), folder
    df = table(folder + "/samples.csv")
    assert len(df) == count and df.trial.min() == 0 and df.trial.max() == nn - 1
    return df


def hash_(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


details = []
sweep = []
audit = []
for name, num in [
    ("nv16", 22),
    ("mx", 16),
    ("nv16_gpu5", 22),
    ("mx_gpu4", 16),
    ("nv_edge", 12),
    ("mx_edge", 8),
]:
    ncase = num * (60 if name.endswith("edge") else 88)
    f = complete(name, ncase * 30)
    chk = table(name + "/checks.csv")
    env = json.loads((root / name / "environment.json").read_text())
    assert len(chk) == ncase and not chk.bad.any() and (chk.max_abs_diff == 0).all()
    assert np.allclose(f.tflops, 2.0 * f.m * f.n * f.k / (f.us * 1e6))
    keys = [
        "kernel",
        "m",
        "n",
        "k",
        "vec",
        "ab_stages",
        "prep",
        "logical_input_bytes",
        "output_bytes",
    ]
    df = (
        f.groupby(keys)
        .agg(
            us=("us", "median"),
            tflops=("tflops", "median"),
            min_us=("us", "min"),
            max_us=("us", "max"),
            cv=("us", lambda y: y.std() / y.mean()),
            nobs=("trial", "nunique"),
        )
        .reset_index()
    )
    assert (df.nobs == 15).all() and len(df) == 2 * ncase
    df["run"] = name
    df["gpu"] = int(env["gpu"])
    df[["inst", "group", "tile_n", "mult", "cap"]] = df.kernel.str.extract(
        r"k(\d+)_g(\d+)_n(\d+)_mult(\d+)_cap(\d+)"
    ).astype(int)
    for row in df.drop_duplicates("kernel").itertuples():
        folder = root / name / row.kernel
        rep = json.loads((folder / "audit.json").read_text())
        assert hash_(next(folder.glob("*.cubin"))) == rep["cubin_sha256"]
        assert hash_(next(folder.glob("*.ptx"))) == rep["ptx_sha256"]
        sass = (folder / "kernel.sass").read_text()
        opcode = "UTCOMMA" if row.inst != 16 else "UTCHMMA"
        count = sum(n for k, n in rep["opcode_counts"].items() if k.startswith(opcode))
        desc = None
        if row.inst != 16:
            desc = (
                (row.group << 27)
                | ((row.tile_n >> 3) << 17)
                | (int(row.vec == 32) << 23)
                | (int(row.inst == 96) << 31)
                | 0x480
            )
            assert hex(desc) in sass, (folder, hex(desc))
            assert count == ({96: 8, 64: 4}[row.inst]), (folder, count)
        audit.append(
            dict(
                folder=f"{name}/{row.kernel}",
                opcode=opcode,
                n=count,
                expected_idesc=hex(desc) if desc else None,
            )
        )
    sweep.append(df)
f = save(pd.concat(sweep), "gemm")
save(pd.DataFrame(audit), "gemm_sass")
f0 = f[f.inst != 16]
idx = ["run", "gpu", "vec", "m", "n", "k", "group", "tile_n", "mult", "cap", "prep"]
win = (
    f0.pivot(index=idx, columns="inst", values="us")
    .reset_index()
    .rename(columns={64: "k64_us", 96: "k96_us"})
)
win["k96_speedup"] = win.k64_us / win.k96_us
save(win, "crossover")
ev = f[f.prep == "evicted"]
peak = save(ev.loc[ev.groupby(["run", "inst"]).tflops.transform("max") == ev.tflops], "peak")
print("gemm", len(f) // 2, "checks", len(f) * 15, "observations")
print(peak[["run", "kernel", "m", "n", "k", "tflops"]].to_string(index=False))
r = table("verified/roof.csv")
assert len(r) == 3360 and (root / "verified/roof.log").read_text().strip().endswith("verified")
r["delta_us"] = r.hi_us - r.lo_us
r["ai"] = r.repeats * np.where(r.dtype == "bf16", 64, 256)
r["effective_GBps"] = r.grid * 32768 * (r.hi_panels - r.lo_panels) / (r.delta_us * 1.0e3)
r["tflops"] = r.ai * r.effective_GBps / 1000
assert (r.delta_us > 0).all()
gp = ["dtype", "tier", "depth"]
r = save(stats(r, gp + ["repeats", "ai"], ["delta_us", "effective_GBps", "tflops"]), "roofline")


def fit(ai, perf, bw, peak):
    def pred(p):
        return np.exp(-np.logaddexp(-p * np.log(ai * bw), -p * np.log(peak)) / p)

    def fit_slice(mask):
        def fn(p):
            return np.mean(np.log(pred(p)[mask] / perf[mask]) ** 2)

        return minimize_scalar(fn, bounds=(0.1, 100.0), method="bounded").x

    p = fit_slice(np.ones(len(ai), dtype=bool))
    vals = pred(p)
    cv = [pred(fit_slice(np.arange(len(ai)) != i))[i] for i in range(len(ai))]
    return p, float(100 * np.mean(abs(vals / perf - 1))), float(100 * np.mean(abs(cv / perf - 1)))


fits = []
for key, t in r.groupby(gp):
    assert len(t) == 14
    bw = t.iloc[0].effective_GBps_median / 1e3
    peak = t.tflops_median.max()
    px = t.ai.iloc[1:].to_numpy()
    py = t.tflops_median.iloc[1:].to_numpy()
    p, mape, loo = fit(px, py, bw, peak)
    ridge = peak / bw
    near = np.argmin(np.abs(px - ridge))
    fits.append(
        dict(
            zip(gp, key),
            bw0_TBps=bw,
            peak_tflops=peak,
            ridge_ai=ridge,
            nearest_ai=px[near],
            nearest_vs_hard_roof=py[near] / min(bw * px[near], peak),
            p=p,
            mape_pct=mape,
            held_point_mape_pct_fixed_anchors=loo,
            boundary=p < 0.101 or p > 99.99,
        )
    )
fit_df = save(pd.DataFrame(fits), "roof_fit")
print(fit_df[fit_df.tier == "stream"].round(4).to_string(index=False))
conditions = ["cta_group", "threads", "grid", "panel_bytes", "panels", "depth"]
st = table("verified/stamps.csv")
t = table("verified/panel.csv")
nat = table("verified/native.csv")
assert len(st) == 169344 and len(t) == 3024 and len(nat) == 620
assert (root / "verified/panel.log").read_text().strip().endswith("verified")
st["first_ready_us"] = st.first_ready_ns / 1e3
st["all_us"] = st.all_ns / 1e3
save(
    stats(
        st, conditions + ["prep"], ["first_ready_ticks", "first_ready_us", "all_ticks", "all_us"]
    ),
    "stamps",
)
save(stats(t, conditions + ["prep"], ["us"]), "panel")
ds = st.pivot(index=conditions + ["trial", "leader"], columns="prep", values="first_ready_us")
dt = t.pivot(index=conditions + ["trial"], columns="prep", values="us")
for z in [ds, dt]:
    assert z.notna().all(axis=None)
ds["evicted_minus_pre_read_first_ready_us"] = ds.evicted - ds.pre_read
dt["evicted_minus_pre_read_body_us"] = dt.evicted - dt.pre_read
save(ds.reset_index(), "ready_deltas")
save(dt.reset_index(), "body_deltas")
p = stats(ds.reset_index(), conditions, ["evicted_minus_pre_read_first_ready_us"]).merge(
    stats(dt.reset_index(), conditions, ["evicted_minus_pre_read_body_us"]), on=conditions
)
p["cold_first_ready_increment_us"] = None
save(p, "panel_handoff")
for name in ["write", "copy", "shuffle"]:
    nat[name + "_minus_empty_us"] = nat[name + "_us"] - nat.empty_us
save(
    stats(nat, ["threads", "grid", "batch"], [k for k in nat.columns if k.endswith("_us")]),
    "native_activity",
)
dual = []
for name in ("nv", "mx"):
    a = table("dual_pair/" + name + ".csv")
    a["type"] = name
    assert (
        len(a) == 1800
        and (root / "dual_pair" / (name + ".log")).read_text().count("verified") == 10
    )
    assert np.allclose(
        a.tflops, 2.0 * a["group"] * a.sm_count * 128 * 128 * a.total_k / (a.us * 1e6)
    )
    dual.append(a)
dual = save(
    stats(pd.concat(dual), ["type", "group", "tile_k", "total_k", "depth"], ["us", "tflops"]),
    "dual",
)
print("K=49152 best by depth")
v = dual[dual.total_k == 49152]
print(
    v[v.groupby(["type", "group", "tile_k"]).tflops_median.transform("max") == v.tflops_median][
        ["type", "group", "tile_k", "depth", "tflops_median"]
    ].to_string(index=False)
)
report = []
for path, pattern, expected in [
    ("verified/pipeline.sass", "pipe_kernelI", 14),
    ("dual_pair/split.sass", "streamI", 12),
]:
    parts = [
        p
        for p in (root / path).read_text().split("Function : ")[1:]
        if pattern in p.splitlines()[0]
    ]
    assert len(parts) == expected
    for part in parts:
        k = part.splitlines()[0].strip()
        ops = re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z]\w*(?:\.[\w]+)*)", part)
        counts = {
            t: sum(op.startswith(t) for op in ops)
            for t in ["UTCHMMA", "UTCOMMA", "UTMALDG", "LDTM", "UTCBAR", "STG"]
        }
        assert counts["UTMALDG"] and counts["LDTM"] and counts["STG"] and counts["UTCBAR"]
        assert counts["UTCHMMA"] + counts["UTCOMMA"] > 0
        if pattern == "streamI":
            tile = int(re.search(r"ILi(\d+)", k)[1])
            assert (
                counts["UTCOMMA"] == (8 if tile == 768 else 4) and counts["UTMALDG"] == tile // 128
            )
        report.append(dict(kernel=k, path=path, **counts))
save(pd.DataFrame(report), "cpp_sass")
fa = []
attn_audit = []
for name in ("fa_bf16", "fa_clc"):
    df = complete(name, 900)
    df["run"] = name
    fa.append(df)
    checks = [json.loads(t) for t in (root / name / "checks.jsonl").read_text().splitlines()]
    assert len(checks) == 30 and max(z["relative_l2"] for z in checks) < 0.009
    print(name, "worst relative L2", max(z["relative_l2"] for z in checks))
    for fn in (root / name).glob("*/audit.json"):
        audit = json.loads(fn.read_text())
        txt = (fn.parent / "kernel.ptx").read_text()
        alloc = all(
            re.search(r"mov\.b32\s+" + re.escape(l.split()[-1].rstrip(";")) + r", 512;", txt)
            is not None
            for l in audit["tmem_alloc"]
        )
        attn_audit.append(
            dict(
                run=name,
                cubin=fn.parent.name,
                cta_group=2 if "UTCHMMA.2CTA" in audit["ops"] else 1,
                ts_mma=audit["tmem_source_mma_count"],
                alloc_512=bool(audit["tmem_alloc"]) and alloc,
                clc_try="clusterlaunchcontrol.try_cancel" in txt,
            )
        )
save(pd.DataFrame(attn_audit), "fa4_sass")
fa = save(
    stats(
        pd.concat(fa),
        ["run", "seq", "heads", "kvheads", "d", "causal", "prep"],
        ["us", "useful_tflops"],
    ),
    "fa4",
)
print("FA4", fa.groupby(["run", "prep"]).useful_tflops_median.max().to_dict())
clc = complete("clc_aligned", 2700)
assert not clc.bad.any()
clc = clc.pivot_table(index=["m", "n", "k"], columns="name", values="us", aggfunc="median")
for g in [1, 2]:
    clc[f"clc_g{g}_speedup"] = clc[f"static_g{g}"] / clc[f"clc_g{g}"]
save(clc.reset_index(), "clc_gemm")
print("median CLC speedup", clc.median().to_dict())
expert = []
for name in ["expert_static", "expert_dynamic"]:
    df = complete(name, 682, 31)
    x = stats(df, ["tokens", "path"], ["device_us"])
    tests = [json.loads(t) for t in (root / name / "checks.jsonl").read_text().splitlines()]
    assert len(tests) == 11
    for t in tests:
        sub = t["vs_dequantized_w4a4_w1_w3_w2"]
        a = max(v["relative_l2"] for v in sub)
        assert a < 0.015
        sel = x[x.tokens == t["tokens"]].set_index("path")
        expert.append(
            dict(
                run=name,
                tokens=t["tokens"],
                max_layer_l2=a,
                chain_l2_vs_emulated=t["vs_w4a4_emulated_chain"]["relative_l2"],
                chain_l2_vs_w4a16=t["vs_w4a16"]["relative_l2"],
                cosine_vs_w4a16=t["vs_w4a16"]["cosine"],
                gate_above_range=sub[0]["fraction_above_codebook"],
                us_w4a4=sel.loc["w4a4", "device_us_median"],
                us_bf16=sel.loc["w4a16_predecoded", "device_us_median"],
            )
        )
e = save(pd.DataFrame(expert), "expert")
print(e[e.tokens.isin([1, 128, 4096])].round(5).to_string(index=False))
print("Completed validation")
