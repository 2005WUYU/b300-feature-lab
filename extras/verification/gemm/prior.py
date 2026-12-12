"""Optional, read-only baseline extraction for the reference rows and binary identities."""

from pathlib import Path
import csv, json, hashlib, sys

src, dst = map(Path, sys.argv[1:3])
reports = {}
with (src / "summary" / "crossover.csv").open() as f:
    rows = list(csv.DictReader(f))
main = ["8192", "16384", "12288"]
keep = []
for r in rows:
    if [r[k] for k in ("m", "n", "k")] != main or r["cap"] != "0":
        continue
    if r["run"] not in ("nv16", "nv16_gpu5", "mx", "mx_gpu4"):
        continue
    if (r["group"], r["tile_n"], r["mult"]) not in [
        ("2", "256", "1"),
        ("1", "128", "1"),
        ("2", "128", "1"),
        ("2", "256", "2"),
    ]:
        continue
    for inst in [64, 96]:
        folder = src / r["run"] / f"k{inst}_g{r['group']}_n{r['tile_n']}_mult{r['mult']}_cap0"
        (cube,) = folder.glob("*.cubin")
        key = f"gpu{r['gpu']}/v{r['vec']}_g{r['group']}_n{r['tile_n']}_cl{r['mult']}/k{inst}"
        reports[key] = dict(
            source=folder.relative_to(src).as_posix(),
            cubin_sha256=hashlib.sha256(cube.read_bytes()).hexdigest(),
            sass_sha256=hashlib.sha256((folder / "kernel.sass").read_bytes()).hexdigest(),
        )
    keep.append(r)
assert len(reports) == 32 and len(keep) == 32
with (dst / "prior.json").open("x") as f:
    json.dump(
        dict(
            source=src.parent.name + "/" + src.name,
            crossover_sha256=hashlib.sha256(
                (src / "summary" / "crossover.csv").read_bytes()
            ).hexdigest(),
            timings=keep,
            kernels=reports,
        ),
        f,
        indent=2,
    )
