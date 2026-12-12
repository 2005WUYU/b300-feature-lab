"""Reconstruct paired timings without copying a prediction from another GPU."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
from struct import Struct

# Each group reports these three uint32 fields in order to the host.
RECORD = Struct("<III")
TRIALS = 21
COUNTS = {32, 64, 256, 2048, 4096, 8192}


def cases(path):
    result = {}
    for line in path.read_text().splitlines():
        name, op, group, m, n, k, *_ = line.split()
        if name in result:
            raise ValueError(f"Duplicate case {name}")
        result[name] = tuple(map(int, (op, group, m, n, k)))
    if not result:
        raise ValueError("Empty case list")
    return result


def read_gpu(directory, gpu, expected):
    batches = defaultdict(dict)
    with (directory / f"gpu{gpu}.bin").open("rb") as binary, (
        directory / f"gpu{gpu}.csv"
    ).open() as f:
        for r in csv.DictReader(f):
            case = r["case"]
            op, group, m, n, k = expected[case]
            trial, count, groups = (int(r[key]) for key in ("trial", "count", "groups"))
            key = trial, count
            if key in batches[case] or not 0 <= trial < TRIALS or count not in COUNTS:
                raise ValueError(f"GPU {gpu} {case} invalid sample {key}")
            if (
                groups * group != 148
                or int(r["seen"]) != m * n * groups
                or int(r["bad"])
                or int(r["fail"])
            ):
                raise ValueError(f"GPU {gpu} {case} invalid output or launch size at {key}")
            buf = binary.read(RECORD.size * groups)
            first = tuple(int(r[field]) for field in ("issue", "complete", "smid"))
            if len(buf) != groups * RECORD.size or RECORD.unpack_from(buf) != first:
                raise ValueError(f"GPU {gpu} {case} corrupt group record at {key}")
            batches[case][key] = first[1], float(r["event_us"])
        if binary.read(1):
            raise ValueError(f"GPU {gpu} has extra clock records")
    for case, shape in expected.items():
        samples = batches[case]
        if len(samples) != TRIALS * len(COUNTS):
            raise ValueError(f"GPU {gpu} {case} missing trials")
        yield summarize(gpu, case, shape, samples)


def summarize(gpu, case, shape, samples):
    op, group, m, n, k = shape
    intervals, rates = [], []
    repeats = 4096 - 256
    work = 2 * m * n * k * (148 // group) * repeats
    for trial in range(TRIALS):
        start, us1 = samples[trial, 256]
        end, us2 = samples[trial, 4096]
        if end <= start or not 0 < us2 - us1 < float("inf"):
            raise ValueError(f"GPU {gpu} {case} invalid timing in trial {trial}")
        intervals.append((end - start) / repeats)
        rates.append(work / (us2 - us1) / 1e6)
    rate = median(rates)
    return dict(
        gpu=gpu,
        case=case,
        long_ii=median(intervals),
        logical_tflops=rate,
        nonzero_tflops=rate / 2 if op >= 7 else rate,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("gpus", nargs="+", type=int)
    args = parser.parse_args()
    expected = cases(args.directory / "cases.txt")
    rows = [row for gpu in args.gpus for row in read_gpu(args.directory, gpu, expected)]
    with (args.directory / "long.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} cases with {TRIALS} paired trials per case")


if __name__ == "__main__":
    main()
