"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：4B要区分生成长度和训练轨迹，35B要区分训练分配与全设备显存。
前因：跨不同更新版本直接比较文本或用瞬时功率乘以累计核时长都会误导。
过程：只对相同初始策略核对逐题前缀，再按单调时钟分段汇总八张卡的累计能量差值。
后果：输出不含题目、回答、主机路径或设备标识的CSV及JSON。
"""

import argparse
from bisect import bisect_left
import csv
import itertools
import json
import os
from pathlib import Path
import statistics
import tempfile

from ablation import DENSE, MOE
from audit_grpo import export_table
from prepare_assets import LAB, check_storage


def read(folder: Path) -> tuple[dict, list]:
    """背景：每个运行目录都有最终报告和逐批原文。
    前因：异常中断的采集可能只有部分批次。
    过程：校验完成标志、记录条数和版本。
    后果：仅接受完整前后测。
    """
    info = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(s) for s in (folder / "batches.jsonl").read_text().splitlines()]
    assert info["completed"] and sum(r["phase"] == "train" for r in rows) == info["steps"], "训练批数错误"
    assert rows[0]["phase"] == "before" and rows[-1]["phase"] == "after" and rows[-1]["version"] == info["updates"], "缺评估"
    return info, rows


def lengths(runs: list[Path]) -> dict:
    """背景：三轮使用相同提示和相同权重先做贪心测试，再独立采样与训练。
    前因：只看32词的极低正确率无法区分未形成答案和截断。
    过程：逐题按原索引检查短文本与长文本的前缀关系，再统计96词内首次完成正确回答的位置。
    后果：候选长度的回放仅限初始策略，独立更新后的得分另看各轮评估。
    """
    groups, result, settings = {}, {}, set()
    for folder in runs:
        info, rows = read(folder)
        cap = info["generated"]
        assert info["model"] == DENSE and info["equations"] and info["projections"] == "off", "只对照BF16等式提示"
        settings.add((info["model_revision"], info["task_revision"], info["seed"], info["prefill_mode"]))
        before = [x for r in rows if r["phase"] == "before" for x in r["items"]]
        groups[cap] = {x["index"]: x for x in before}
        assert len(before) == len(groups[cap]) == 1024, "评估索引重复或缺失"
    assert len(settings) == 1 and set(groups) == {32, 64, 96}, "长度或初始设置不匹配"
    full = groups[96]
    for cap, examples in groups.items():
        assert examples.keys() == full.keys(), "评估样本变化"
        matched = sum(full[i]["text"].startswith(x["text"]) for i, x in examples.items())
        identical = sum(full[i]["text"] == x["text"] for i, x in examples.items())
        assert matched == 1024, "初始贪心输出出现非前缀差异"
        result[cap] = dict(prefix=matched, identical=identical, correct=sum(x["reward"] == 1 for x in examples.values()),
                           capped=sum(x["length"] == cap and "</answer>" not in x["text"] for x in examples.values()))
    completed = {n: sum(x["reward"] == 1 and x["length"] <= n for x in full.values()) for n in (32, 40, 48, 56, 64, 96)}
    assert all(completed[n] == result[n]["correct"] for n in groups), "长度回放不同于实跑"
    return dict(observed=result, completed=completed)


def segment(samples: list[dict], left: int, right: int) -> dict:
    """背景：NVML在不同卡上的实际采样时间略有不同。
    前因：按行号对应会把一个阶段的能耗计入下一个阶段。
    过程：取不早于起止点的第一笔读数，按实际间隔计算每卡能量差、平均功率和覆盖频率。
    后果：阶段边缘最多偏移一个实际采样间隔，采样峰值是显存占用的下界。
    """
    times = [s["ns"] for s in samples]
    start, end = bisect_left(times, left), bisect_left(times, right)
    assert 0 < start < end < len(times), "采样未覆盖完整窗口"
    points = samples[start:end + 1]
    dt = [(b["ns"] - a["ns"]) / 1e6 for a, b in itertools.pairwise(points)]
    assert min(dt) > 0 and all(a["mj"] <= b["mj"] for a, b in itertools.pairwise(points)), "采样或能耗计数器回退"
    seconds = (times[end] - times[start]) / 1e9
    joules = (points[-1]["mj"] - points[0]["mj"]) / 1000
    return dict(intervals=len(dt), seconds=seconds, hz=len(dt) / seconds, max_gap_ms=max(dt),
                start_lag_ms=(times[start] - left) / 1e6, end_lag_ms=(times[end] - right) / 1e6,
                joules=joules, mean_w=joules / seconds, sampled_max_w=max(x["mw"] for x in points) / 1000,
                peak_bytes=max(x["memory_bytes"] for x in points), max_c=max(x["c"] for x in points),
                median_mhz=statistics.median(x["sm_mhz"] for x in points))


def devices(run: Path, csv_path: Path, steady: bool = False) -> list[dict]:
    """背景：独立测试会把训练分成多段，且包含图准备与同步等待。
    前因：按平均训练步估算的能耗忽略了阶段内的空隙与首次编译。
    过程：按第0卡时间窗口把连续相同阶段合并，另外计算首批至末批窗口。
    后果：整窗包含阶段之间的开销，不应与各段相加。
    """
    info, rows = read(run)
    assert info["model"] in (DENSE, MOE), "需要4B或35B的八卡训练数据"
    groups = {i: [] for i in range(8)}
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            groups[int(r["gpu"])].append({key: int(v) for key, v in r.items()})
    phases = [("window", rows)]
    for phase, items in itertools.groupby(rows, key=lambda row: row["phase"]):
        phases.append((phase, list(items)))
    if steady:
        assert info["steps"] == info["updates"] == 32, "稳态窗口要求短测32次实际更新"
        indexes = [i for i, row in enumerate(rows) if row["phase"] == "train" and row["setup_ms"] == 0]
        assert len(indexes) == 28 and indexes == list(range(indexes[0], indexes[-1]+1)), "应有28个连续无需设置的批次"
        assert rows[indexes[0]]["version"] == 4 and rows[indexes[-1]]["version"] == 31, "稳态版本范围不符"
        phases.append(("steady", rows[indexes[0]:indexes[-1]+1]))
    results = []
    for idx, (phase, subset) in enumerate(phases):
        for gpu, samples in groups.items():
            values = segment(samples, subset[0]["start_ns"], subset[-1]["end_ns"])
            entry = dict(segment=idx, phase=phase, gpu=gpu, batches=len(subset))
            entry.update(values)
            results.append(entry)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", type=Path, nargs=3)
    parser.add_argument("--steady", action="store_true", help="另计35B短测第5至32批的连续能耗")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--nvml", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 32 << 20)
    folder = Path(tempfile.mkdtemp(prefix="mesh-audit-", dir=LAB / "runs"))
    print(folder)
    if args.lengths:
        (folder / "lengths.json").write_text(json.dumps(lengths(args.lengths), allow_nan=False, indent=2))
    export_table(folder / "devices.csv", devices(args.run, args.nvml, args.steady))
