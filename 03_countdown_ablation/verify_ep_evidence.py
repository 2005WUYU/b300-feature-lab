"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：EP4公开样本包含四卡计时、两版路由、逐核计数和一份带流号的时间线。
前因：只读汇总中位数容易忽略负载差异、混用分片或把同流时间戳重叠当作双流并行。
过程：在CPU核对文件摘要、输出约束、图节点和归约覆盖，独立复算逐轮最大值与跨流交集。
后果：无需GPU、权重或本机私有包，即可核查公开结论的统计过程。
"""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent / "profiling/2026-12-12-ep4/evidence"


def cross_stream(rows: list[dict]) -> int:
    """背景：CUDA图中同一流编号下的核时间戳也可能有小段重叠。
    前因：把时间戳有交集直接视作双流并发会引入假阳性。
    过程：在所有起止点切分时间轴，每段核对不同计算流编号的个数。
    后果：跨流区间只计一次，剔除归约、屏障和复制。
    """
    ops = [v for v in rows if not v["name"].startswith(("barrier_kernel", "reduce_tp4", "reduce_ep4", "nccl"))]
    points = sorted({v["start_ns"] + d for v in ops for d in (0, v["duration_ns"])})
    total = 0
    for left, right in zip(points, points[1:]):
        active = {v["stream"] for v in ops if v["start_ns"] <= left < v["start_ns"] + v["duration_ns"]}
        if len(active) >= 2:
            total += right - left
    return total


def audit_run(run: dict, native: dict, route: dict, balance: bool) -> dict:
    """背景：每个候选有40组独立的四卡事件。
    前因：先分卡取中位数再取最大值与先取慢卡再取中位数含义不同。
    过程：逐项核对轮数、卡号、输入摘要和输出误差，再从原始样本重算统计量。
    后果：返回同一轮可比的时间，供计算各阶段缩短百分比。
    """
    assert run["reference"] == native["sha256"] and run["route_sha256"] == route["sha256"], "输入摘要不对应"
    assert (run["repeats"], run["warm"], run["rounds"]) == (32, 12, 40), "运行轮次错误"
    assert [r["rank"] for r in run["ranks"]] == list(range(4)), "缺失分片"
    assert len(run["timing"]) == (30 if balance else 21), "实验数量不符"
    data = {}
    for key, metric in run["timing"].items():
        samples = [rank["samples_us"][key] for rank in run["ranks"]]
        assert list(map(statistics.median, samples)) == metric["rank_medians_us"], "分片时间不符"
        worst = sorted(max(v) for v in zip(*samples, strict=True))
        assert len(worst) == 40 and worst[0] > 0, "轮次不足或计时异常"
        assert metric["p90_us"] == worst[35] and metric["median_us"] == statistics.median(worst), "整体统计不符"
        data[key] = statistics.median(worst)
    checks = [r["checks"] for r in run["ranks"]]
    if balance:
        for mode in checks[0]:
            cursor = 0
            for item in checks:
                p = item[mode]
                a, b = p["interval"]
                assert cursor == a <= b and p["shared"]["unequal"] == 0, "共享专家行序或输出错误"
                assert p["switch"]["restored"] and p["switch"]["errors"]["relative_l2"] < 0.005, "换批复原失败"
                assert max(p[m]["relative_l2"] for m in ("nccl", "mc")) < 0.004, "整层误差超出记录"
                cursor = b
            assert cursor == route["tokens"], "共享专家未覆盖全部词"
    else:
        for rank, p in enumerate(checks):
            assert p["rows"] == sum(route["counts"][64 * rank:64 * (rank + 1)]), "路由分片不符"
            assert p["switch_input"]["restored"] and p["top8"]["warp_value_and_index_exact"], "路由或恢复不符"
            assert p["boundaries"] == 5 and all(v["unequal"] == 0 for v in p["local"].values()), "本地结果不符"
            assert all(v["relative_l2"] < 0.004 for v in p["full"].values()), "整层误差超出记录"
    return data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("复核需启用断言")
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        sha, path = line.split("  ", 1)
        target = (ROOT / path).resolve()
        assert target.is_relative_to(ROOT) and hashlib.sha256(target.read_bytes()).hexdigest() == sha, f"摘要错误{path}"
    batches = set()
    for model in ("q35", "q36"):
        folder = ROOT / model
        route = json.loads((folder / "route.json").read_text())
        native = json.loads((folder / "native.json").read_text())
        batches.add(route["ids_sha256"])
        assert native["ids_sha256"] == route["ids_sha256"] and native["route_sha256"] == route["sha256"], "批次不同"
        assert native["checks"]["errors"]["independent"]["unequal"] == 0, "逐专家对照不符"
        local = json.loads((folder / "local.json").read_text())
        with (folder / "counters.csv").open() as f:
            assert Counter(row["scope"] for row in csv.DictReader(f)) == local["kernels"], "计数器与图节点不符"
        for phase in ("first", "repeat"):
            t = audit_run(json.loads((folder / f"{phase}.json").read_text()), native, route, False)
            b = audit_run(json.loads((folder / f"balance-{phase}.json").read_text()), native, route, True)
            print(model, phase, "向量版到多播缩短", f'{1 - t["warp-mc"] / t["vector-nccl"]:.2%}',
                  "共享专家分工缩短", f'{1 - b["biased_fused_async-mc"] / b["single-mc"]:.2%}')
    assert len(batches) == 1, "两批提示不相同"
    timeline = json.loads((ROOT / "q35/trace.json").read_text())
    for name, group in timeline["groups"].items():
        assert group["nodes"] == len(group["kernels"]), "时间线核数不符"
        ns = cross_stream(group["kernels"])
        assert 0 <= ns <= group["compute_overlap_ns"], "跨流重叠超出时间线范围"
        if name.startswith(("biased", "equal")):
            print(name, "跨流重叠纳秒", ns)
