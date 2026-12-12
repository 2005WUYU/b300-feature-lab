"""Offline consistency checks and per-quartet summaries. No raw files are changed."""

from pathlib import Path
import pandas as pd
import numpy as np
import sys, json, hashlib

root = Path(sys.argv[1])
out = root / "summary"
out.mkdir()


def save(df, name):
    df.to_csv(out / (name + ".csv"), float_format="%.11g", index=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


prior = json.loads((root / "prior.json").read_text())
matched = root / "matched"
stress = root / "isolated"
cards = ["gpu4", "gpu5"]
for label in cards:
    assert (matched / label / "COMPLETE").is_file()
    for v in (16, 32):
        assert (stress / label / f"v{v}" / "COMPLETE").is_file()
checks = pd.concat([pd.read_json(matched / g / "checks.jsonl", lines=True) for g in cards])
# In the raw check log the metrics() dictionary overwrites n with the output element count.
# Recover width and verify the resulting keys against both input and sample metadata.
checks.rename(columns={"n": "numel"}, inplace=True)
assert (checks.numel % checks.m == 0).all()
checks["n"] = checks.numel // checks.m
inputs = pd.concat([pd.read_json(matched / g / "inputs.jsonl", lines=True) for g in cards])
data = pd.concat([pd.read_csv(matched / g / "samples.csv") for g in cards])
shape = ["gpu", "round", "source", "seed", "m", "n", "k", "vec"]
key = shape + ["group", "tile_n", "cluster_n"]


def keyset(df, keys):
    return set(map(tuple, df[keys].values))


assert len(inputs) == 126 and len(checks) == 312
assert keyset(checks, shape) == keyset(inputs, shape) == keyset(data, shape)
assert keyset(checks, key + ["inst"]) == keyset(data, key + ["inst"])
assert (
    checks.bad.sum() == 0
    and checks.rel_l2.max() < 0.01
    and inputs.fp32_vs_fp64_sample_rel_l2.max() < 0.0001
)
assert checks.loc[checks.source == "control", "mismatch_vs_rounded_fp32"].sum() == 0
save(checks, "accuracy")
for k in ["A", "B"]:
    for label in ["packed_sha256", "scale_sha256"]:
        inputs[k + "_" + label] = inputs[k].map(lambda a: a[label])
        assert inputs.groupby(shape[1:])[k + "_" + label].nunique().max() == 1
    for label in ["nibble_histogram", "scale_histogram"]:
        inputs[k + "_" + label + "_unique"] = inputs[k].map(lambda a: np.count_nonzero(a[label]))
save(inputs.drop(columns=["A", "B"]), "inputs")
proofs = []
for path, base in prior["kernels"].items():
    here = matched / path
    report = json.loads((here / "proof.json").read_text())
    (cube,) = here.glob("*.cubin")
    assert sha(cube) == report["cubin_sha256"]
    same = sha(cube) == base["cubin_sha256"]
    same_sass = sha(here / "kernel.sass") == base["sass_sha256"]
    stress_match = None
    if "_g2_n256_cl1/" in path:
        copy = (
            stress
            / path.split("/")[0]
            / ("v%d" % report["vec"])
            / ("v%d_k%d" % (report["vec"], report["inst"]))
        )
        (stress_cube,) = copy.glob("*.cubin")
        stress_match = sha(stress_cube) == sha(cube)
    proofs.append(
        dict(
            path=path,
            descriptor=report["descriptor"],
            count=len(report["mma"]),
            same_cubin=same,
            same_sass=same_sass,
            stress_match=stress_match,
            **base,
        )
    )
save(pd.DataFrame(proofs), "binaries")
idcol = key + ["trial", "prep", "first", "reps"]
assert (data.device_us > 0).all()
assert data.groupby(idcol).size().eq(4).all()
assert (data.inst == np.where(data.position.isin([0, 3]), data["first"], 160 - data["first"])).all()
parts = data.groupby(idcol + ["inst"]).device_us.mean().unstack()
parts.columns = ["us64", "us96"]
parts = parts.join(
    data.groupby(idcol).agg(
        start_ns=("begin_ns", "min"),
        end_ns=("end_ns", "max"),
        min_sm=("after_sm_mhz", "min"),
        max_sm=("after_sm_mhz", "max"),
        power_mW=("after_power_mW", "median"),
    )
).reset_index()
parts["ratio"] = parts.us64 / parts.us96
parts["clock_range_mhz"] = parts.max_sm - parts.min_sm
parts["starts64"] = parts.ratio.where(parts["first"] == 64)
parts["starts96"] = parts.ratio.where(parts["first"] == 96)
parts["small_clock_change"] = parts.ratio.where(parts.clock_range_mhz <= 15)
save(parts, "quartets")


def summarize(keys):
    q = (
        parts.groupby(keys)
        .agg(
            q=("ratio", "size"),
            r=("ratio", "median"),
            p05=("ratio", lambda x: x.quantile(0.05)),
            p95=("ratio", lambda x: x.quantile(0.95)),
            wins96=("ratio", lambda x: (x > 1).sum()),
            us64=("us64", "median"),
            us96=("us96", "median"),
            first64=("starts64", "median"),
            first96=("starts96", "median"),
            stable_n=("small_clock_change", "count"),
            stable_r=("small_clock_change", "median"),
            mhz_low=("min_sm", "median"),
            mhz_high=("max_sm", "median"),
            mw=("power_mW", "median"),
        )
        .reset_index()
    )
    q["tflops64"] = 2 * q.m * q.n * q.k / (1.0e6 * q.us64)
    q["tflops96"] = 2 * q.m * q.n * q.k / (1.0e6 * q.us96)
    return q


save(summarize(key + ["prep"]), "rounds")
summary = summarize([k for k in key if k not in ("round", "seed")] + ["prep"])
save(summary, "matched")
headline = summary[
    (summary.m == 8192)
    & (summary.n == 16384)
    & (summary.k == 12288)
    & (summary.group == 2)
    & (summary.tile_n == 256)
    & (summary.cluster_n == 1)
]
save(headline, "headline")
print(
    "timings",
    len(data),
    "quartets",
    len(parts),
    "inputs",
    len(inputs),
    "checks",
    len(checks),
    flush=True,
)
print(
    headline[
        [
            "gpu",
            "source",
            "vec",
            "prep",
            "r",
            "p05",
            "p95",
            "wins96",
            "us64",
            "us96",
            "first64",
            "first96",
            "stable_n",
            "stable_r",
        ]
    ]
    .round(4)
    .to_string(index=False)
)
print(pd.DataFrame(proofs)[["same_cubin", "same_sass", "stress_match"]].sum())
print(
    checks.groupby(["source", "vec"])[
        ["rel_l2", "pair_mismatch", "pair_rel_l2", "rel_l2_vs_sample_fp64"]
    ]
    .max()
    .to_string()
)
sd = pd.concat([pd.read_csv(stress / g / f"v{v}" / "stress.csv") for g in cards for v in [16, 32]])
assert len(sd) == 2048 and (sd.reps == 64).all() and (sd.us > 0).all()
# Take the second half of each epoch for analysis, leaving every warm-in record in the log.
records = []
for (gpu, v, epoch, k), group in sd.groupby(["gpu", "vec", "epoch", "inst"]):
    assert group.block.tolist() == list(range(64))
    p = group.iloc[32:]
    start = group.iloc[31]
    end = p.iloc[-1]
    power = (end.energy_mj - start.energy_mj) * 1e6 / (end.end_ns - start.end_ns)
    records.append(
        dict(
            gpu=gpu,
            vec=v,
            epoch=epoch,
            inst=k,
            us=p.us.median(),
            initial_us=group.iloc[:16].us.median(),
            us05=p.us.quantile(0.05),
            us95=p.us.quantile(0.95),
            mhz=p.sm_mhz.median(),
            energy_watts=power,
            sensor_watts=p.power_mw.median() / 1000,
            temperature=p.temp.median(),
            throttled=(p.throttle != 0).mean(),
            tflops=2 * 8192 * 16384 * 12288 / (1e6 * p.us.median()),
            begin_ns=int(p.start_ns.min()),
            end_ns=int(p.end_ns.max()),
        )
    )
epochs = pd.DataFrame(records)
save(epochs, "stress_epochs")
steady = (
    epochs.groupby(["gpu", "vec", "inst"])[
        ["us", "mhz", "energy_watts", "temperature", "throttled", "tflops"]
    ]
    .median()
    .reset_index()
)
save(steady, "stress")
print(steady.round(2).to_string(index=False))
print("stress ratios", steady[steady.inst == 64].us.values / steady[steady.inst == 96].us.values)
