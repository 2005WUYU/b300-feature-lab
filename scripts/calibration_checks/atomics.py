"""Check unique-address operation counts, rates and derived atomic model fields."""
from collections import defaultdict
import math
from statistics import median

from .files import number, require


def sample_medians(rows, gpu):
    samples = defaultdict(dict)
    for line, row in enumerate(rows, start=2):
        name = row["case_name"]
        key = f"profiles/gpu{gpu}.csv 行 {line} {name}"
        trial = int(row["trial"])
        require(int(row["gpu"]) == gpu and int(row["errors"]) == int(row["return_errors"]) == 0,
                f"{key} GPU 或结果校验失败")
        require(trial in range(-3, 21) and trial not in samples[name], f"{key} 轮次错误或重复")
        n = int(row["ops"])
        words = {"hot1_atom": 1, "buckets64_red": 64}.get(name, n)
        require(n == math.prod(int(row[k]) for k in ("blocks", "threads", "loops"))
                and int(row["unique_words"]) == words, f"{key} 操作数或独占字数不符")
        ms, rate = number(row["ms"]), number(row["Gops"])
        require(ms > 0 and rate > 0 and math.isclose(rate, n / (1e6 * ms), rel_tol=2e-6),
                f"{key} 耗时与 Gops 单位不符")
        samples[name][trial] = rate
    require(len(samples) == 23 and all(len(s) == 24 for s in samples.values()),
            "原子表应含 23 项，各有 3 次预热及 21 个正式样本")
    return {k: median(series[t] for t in range(21)) for k, series in samples.items()}


def check_atomics(profile, spec, raw):
    gpu = spec["gpu"]
    data = profile["supplement"]["address_audit_1051"]
    source = f"profiles/gpu{gpu}.csv"
    require(data["gpu"] == gpu and data["source"] == source and data["trial_count"] == 21,
            "原子来源或样本数异常")
    rates = data["median_Gops"]
    hot = data["hot1_aggregated"]
    require(len(rates) == 22 and "hot1_atom" not in rates and hot["physical_Gops"] is None,
            "单热点聚合控制项不能作为物理原子吞吐")
    if raw:
        raw.verify(source, data["sha256"])
        log = raw.path(f"profiles/gpu{gpu}.log").read_text(encoding="utf-8").splitlines()
        require(log == [f"gpu={gpu},uuid={spec['uuid']},sm=148,l2=132644864", "PASS"],
                "原子日志的卡号、UUID 或测试状态异常")
        measured = sample_medians(raw.rows(source), gpu)
        require(measured.pop("hot1_atom") == hot["logical_Gops"] and measured == rates,
                "原子中位数与原始样本不一致")
    d = rates["dist_red"]
    scope = {}
    for name, value in rates.items():
        if name.startswith("atom."):
            _, order, domain = name.split(".")
            scope[f"{domain}__{order}"] = value / rates["atom.relaxed.gpu"]
    expected = {
        "uncontended_atomic_gops_lut": {"u32_global": d, "f32_global": rates["dist_red_f32"]},
        "return_value_retention_ratio": rates["dist_atom"] / d,
        "stride_cacheline_retention_ratio": d / rates["coalesced_red"],
        "block_bucket_64way_retention_ratio": rates["buckets64_red"] / d,
        "scope_order_retention_lut": scope,
    }
    for key, value in expected.items():
        require(profile["atomics"][key] == value, f"atomics.{key} 与原子中位数不符")
    require(data["matched_grid_64bucket_vs_distributed"] == rates["buckets64_red"] / rates["dist_small_red"],
            "同网格 64 桶保持率错误")
