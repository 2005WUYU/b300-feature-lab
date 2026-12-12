"""Associate each S2 point with a same-GPU, same-MMA S1 reference, if archived."""

from pathlib import Path
import json, sys, tarfile, re
import pandas as pd

d = Path(sys.argv[1])
s = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else d.parent / "baseline" / "b300_retest_20261212_0547.tar.gz"
)
records = []
with tarfile.open(s, "r:gz") as t:
    for g in (4, 5):
        base = s.name.removesuffix(".tar.gz") + "/isolated/"
        name = f"{base}fp4_gpu{g}.csv"
        fp = pd.read_csv(t.extractfile(name))
        for (m, n, k), v in fp[fp.metric == "chip_tflops"].groupby(["m", "n", "k"]):
            records.append((g, m // 128, n, k, v.value.median(), name))
        name = f"{base}compute/gpu{g}_compute.json"
        j = json.load(t.extractfile(name))["compute_subsystem"]["tensor_core"]["blackwell_tcgen05"]
        for key, value in j.items():
            m = re.fullmatch(r"(\d)sm_m\d+n(\d+)k16.f32.bf16.bf16", key)
            if m:
                records.append(
                    (
                        g,
                        int(m[1]),
                        int(m[2]),
                        16,
                        value["full_chip_sustained_tflops_or_tops"],
                        name + "#" + key,
                    )
                )
df = pd.read_csv(d / "summary" / "gemm.csv")
ref = pd.DataFrame(
    records, columns=["gpu", "group", "tile_n", "inst", "s1_tflops", "archive_member"]
)
z = df[(df.vec == 16) & (df.prep == "evicted")].merge(
    ref, how="left", on=["gpu", "group", "tile_n", "inst"], validate="many_to_one"
)
z["s2_vs_s1"] = z.tflops / z.s1_tflops
z.to_csv(d / "s1_reference.csv", index=False, mode="x")
print(z.groupby(["gpu", "inst"]).s2_vs_s1.agg(["max", "count", "size"]))
