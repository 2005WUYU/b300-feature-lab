"""Align historical and new headline rows with nearest NVML samples; never use these as per-kernel clocks."""

from pathlib import Path
import sys, hashlib, json
import pandas as pd
import numpy as np

old, folder = map(Path, sys.argv[1:3])
result = folder / "compare"
result.mkdir(exist_ok=True)
assert not any(result.iterdir())
refs = json.loads((folder / "prior.json").read_text())
allrows = []
meta = {}
for run in ["old", "matched"]:
    telemetry_path = (old if run == "old" else folder.parent) / "env/telemetry.csv"
    telemetry = pd.read_csv(telemetry_path, on_bad_lines="skip").dropna(
        subset=["unix_ns", "index", "sm_mhz", "power_mw"]
    )
    for gpu, vec, name in [
        (4, 16, "nv16"),
        (4, 32, "mx_gpu4"),
        (5, 16, "nv16_gpu5"),
        (5, 32, "mx"),
    ]:
        file = (
            old / "stream" / name if run == "old" else folder / "matched" / f"gpu{gpu}"
        ) / "samples.csv"
        meta[str(file.relative_to(old if run == "old" else folder))] = hashlib.sha256(
            file.read_bytes()
        ).hexdigest()
        df = pd.read_csv(file)
        if run == "old":
            df["end_ns"] = df.unix_ns
            df["us_raw"] = df.us
            df["inst"] = df.kernel.str.extract(r"k(\d+)_").astype(int)
            df["prev_kernel"] = df.kernel.shift()
            df["prev_prep"] = df.prep.shift()
            df["prev_gap_us"] = df.end_ns.diff() / 1000
            df = df[
                (df.kernel.isin(["k64_g2_n256_mult1_cap0", "k96_g2_n256_mult1_cap0"]))
                & (df.prep == "evicted")
            ]
        else:
            df["us_raw"] = df.device_us
            df["prev_kernel"] = df.inst.shift().map("k{}".format)
            df["prev_prep"] = df.prep.shift()
            df["prev_gap_us"] = df.end_ns.diff() / 1000
            df = df[
                (df.source == "control")
                & (df.prep == "evict")
                & (df.group == 2)
                & (df.tile_n == 256)
                & (df.cluster_n == 1)
                & (df.vec == vec)
            ]
        df = df[(df.m == 8192) & (df.n == 16384) & (df.k == 12288)].copy()
        df["gpu"] = gpu
        df["run"] = run
        picked = telemetry[telemetry["index"] == gpu].sort_values("unix_ns")
        k = [
            "gpu",
            "vec",
            "run",
            "inst",
            "trial",
            "end_ns",
            "us_raw",
            "prev_kernel",
            "prev_prep",
            "prev_gap_us",
        ]
        matched = pd.merge_asof(
            df[k].sort_values("end_ns"),
            picked,
            left_on="end_ns",
            right_on="unix_ns",
            direction="nearest",
        )
        matched["offset_ms"] = (matched.unix_ns - matched.end_ns) / 1e6
        matched["near"] = matched.offset_ms.abs() <= 30
        matched.loc[~matched.near, ["sm_mhz", "temp_c", "power_mw", "gpu_pct", "throttle_mask"]] = (
            np.nan
        )
        matched["sensor_id"] = matched.unix_ns.where(matched.near)
        allrows.append(matched)
df = pd.concat(allrows)
df.to_csv(result / "telemetry_matches.csv", index=False)
(result / "hashes.json").write_text(json.dumps(meta, indent=2))
s = (
    df.groupby(["gpu", "vec", "run", "inst"])
    .agg(
        n=("inst", "size"),
        near=("near", "sum"),
        events=("sensor_id", "nunique"),
        time_median_us=("us_raw", "median"),
        p05_us=("us_raw", lambda x: x.quantile(0.05)),
        p95_us=("us_raw", lambda x: x.quantile(0.95)),
        mhz=("sm_mhz", "median"),
        mhz_min=("sm_mhz", "min"),
        mhz_max=("sm_mhz", "max"),
        temperature=("temp_c", "median"),
        power_mw=("power_mw", "median"),
        gpu_pct=("gpu_pct", "median"),
        throttle=("throttle_mask", "median"),
        max_offset_ms=("offset_ms", lambda x: x.abs().max()),
        median_offset_ms=("offset_ms", lambda x: x.abs().median()),
        prev_gap_us=("prev_gap_us", "median"),
    )
    .reset_index()
)
print(s.round(2).to_string(index=False))
s.to_csv(result / "ambient.csv", index=False)
for row in refs["timings"]:
    if (row["prep"], row["group"], row["tile_n"], row["mult"]) != ("evicted", "2", "256", "1"):
        continue
    t = s[(s.gpu == int(row["gpu"])) & (s.vec == int(row["vec"])) & (s.run == "old")].set_index(
        "inst"
    )
    for i in [64, 96]:
        assert np.isclose(float(row[f"k{i}_us"]), t.loc[i, "time_median_us"])
