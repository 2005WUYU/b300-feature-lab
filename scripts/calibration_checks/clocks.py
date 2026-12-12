"""Independent replay of paired CTA-clock and event estimates using the standard library."""
from collections import namedtuple
import math
from statistics import median
import struct

from .files import number, require


COUNTS = (32, 64, 256, 4096, 2048, 8192)
CLOCK = struct.Struct("<III")
Sample = namedtuple("Sample", "issue complete event_us group_median")


def paired(samples, low, high, work):
    """Pair within a trial, then take order statistics over trials."""
    cycles, issue, groups, rates = [], [], [], []
    for trial in range(21):
        a, b = samples[trial, low], samples[trial, high]
        delta = high - low
        require(b.event_us > a.event_us, f"第 {trial} 轮 {low}→{high} 事件耗时差非正")
        cycles.append((b.complete - a.complete) / delta)
        issue.append((b.issue - a.issue) / delta)
        groups.append((b.group_median - a.group_median) / delta)
        rates.append(work * delta / (b.event_us - a.event_us) / 1e6)
    return sorted(cycles), median(issue), median(groups), median(rates)


def compare(samples, record):
    work = 2 * record["m"] * record["n"] * record["k"] * (148 // record["cta_group"])
    primary, issue, groups, rate = paired(samples, 256, 4096, work)
    extra, extra_issue, _, extra_rate = paired(samples, 2048, 8192, work)
    ii = record["initiation_interval_cycles"]
    require([ii["p05"], *ii["median_ci95_conditional"], ii["median"], ii["p95"]]
            == [primary[i] for i in (1, 5, 15, 10, 19)], f"{record['case']} 时钟分位数不符")
    expected = {
        "issue_ii": issue, "all_group_ii": groups, "extra_ii": extra[10],
        "extra_issue_ii": extra_issue, "logical_tflops": rate,
        "nonzero_tflops": rate / (2 if record["structured_sparse"] else 1),
        "extra_logical_tflops": extra_rate,
    }
    for name, value in expected.items():
        require(math.isclose(record["long_observation"][name], value, rel_tol=1e-12),
                f"{record['case']} {name} 复算不一致")


def read_sample(binary, row, rec, label):
    groups = int(row["groups"])
    require(groups * rec["cta_group"] == 148 and rec["cta_group"] in (1, 2),
            f"{label} CTA 组数不符")
    require(int(row["bad"]) == int(row["fail"]) == 0
            and int(row["seen"]) == groups * rec["m"] * rec["n"]
            and number(row["first"]) == number(row["expected"]), f"{label} 数值校验异常")
    data = binary.read(groups * CLOCK.size)
    require(len(data) == groups * CLOCK.size, f"{label} 二进制时钟被截断")
    issue, complete, smid = CLOCK.unpack_from(data)
    require((issue, complete, smid) == tuple(int(row[k]) for k in ("issue", "complete", "smid"))
            and smid == rec["issuer_smid"], f"{label} CSV 与二进制时钟不一致")
    times = []
    for start, end, _ in CLOCK.iter_unpack(data):
        if not 0 < start < end:
            raise ValueError(f"{label} 非法发射或完成时钟")
        times.append(end)
    event = number(row["event_us"])
    require(event > 0, f"{label} 非正 CUDA event 耗时")
    return Sample(issue, complete, event, median(times))


def check_clocks(run, gpu, cases, csv_sha):
    folder = "baseline/tc" if gpu < 2 else "tc"
    digest = "tc/reference_hashes.json" if gpu < 2 else "tc/validation.json"
    hashes = run.json(digest)["hashes"]
    stem = f"gpu{gpu}"
    require(hashes[stem + ".csv"] == csv_sha, "原始时钟 CSV 的两个哈希声明不同")
    for ext in (".bin", ".csv"):
        run.verify(f"{folder}/{stem}{ext}", hashes[stem + ext])
    rows = run.rows(f"{folder}/{stem}.csv")
    seen = set()
    with run.path(f"{folder}/{stem}.bin").open("rb") as binary:
        for _ in range(245):
            samples = {}
            key = None
            for trial in range(21):
                for pos in range(6):
                    row = next(rows, None)
                    require(row is not None, f"{stem}.csv 少于 30870 行")
                    if key is None:
                        key = row["case"]
                        require(key in cases and key not in seen, f"{key} 未知或重复时序")
                        seen.add(key)
                    count = COUNTS[pos ^ (trial % 2)]
                    label = f"{key} 轮次 {trial} 批量 {count}"
                    require(row["case"] == key and int(row["trial"]) == trial
                            and int(row["pos"]) == pos and int(row["count"]) == count,
                            f"{label} 配对顺序错误")
                    samples[trial, count] = read_sample(binary, row, cases[key], label)
            compare(samples, cases[key])
        require(next(rows, None) is None and not binary.read(1), "CSV 或二进制时钟含额外数据")
