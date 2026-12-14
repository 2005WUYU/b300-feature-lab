"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：白盒引擎产出summary.json与batches.jsonl，slime输出训练日志与独立devices.csv。
前因：不同框架日志格式差异大，直接肉眼比对容易混淆首批预热与稳态口径。
过程：按统一稳态口径提取整步、采样、训练、权同步耗时，8卡能耗、显存及1024题准确率。
后果：在纯CPU端输出可复核的JSON与Markdown横评对比表，便于直接归档入报告。
"""

import argparse
import csv
import json
from pathlib import Path
import re
import statistics


def parse_nvml(devices_csv: Path, start_ns: int = 0, end_ns: int = 0, steps: int = 1) -> dict:
    """背景：白盒watch_mesh与slime脚本共用相同格式的20Hz NVML采样表。
    前因：整段能量需除以稳态步数才可比，显存则取8卡分组峰值。
    过程：筛选指定时间窗内的8卡读数，按能量差求和并分别统计训练组与采样组显存。
    后果：返回每步能耗与两组峰值显存GiB，空文件返回空字典。
    """
    if not devices_csv.is_file():
        return {}
    per_gpu: dict[int, list[tuple[int, int, int]]] = {g: [] for g in range(8)}
    with devices_csv.open() as f:
        for row in csv.DictReader(f):
            ns = int(row["ns"])
            if start_ns and ns < start_ns:
                continue
            if end_ns and ns > end_ns:
                continue
            per_gpu[int(row["gpu"])].append((ns, int(row["mj"]), int(row["memory_bytes"])))
    energy_j = sum((v[-1][1] - v[0][1]) / 1000.0 for v in per_gpu.values() if len(v) >= 2)
    g03 = [x[2] for g in range(4) for x in per_gpu[g]]
    g47 = [x[2] for g in range(4, 8) for x in per_gpu[g]]
    return dict(
        energy_j_per_step=round(energy_j / max(1, steps), 2),
        gpu0_3_nvml_gib=round(max(g03) / (1024**3), 2) if g03 else 0.0,
        gpu4_7_nvml_gib=round(max(g47) / (1024**3), 2) if g47 else 0.0,
    )


def parse_whitebox(run_dir: Path, dev_dir: Path | None) -> dict:
    """背景：白盒32步与300步实验均在batches.jsonl记录每批精确分阶段毫秒耗时。
    前因：前4批包含4种提示长度的图捕获与预热，不能混入稳态中位数。
    过程：跳过前4个训练批，统计稳态中位数耗时、奖励均值、漂移与独立评估得分。
    后果：输出结构化白盒指标字典。
    """
    meta = json.loads((run_dir / "summary.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "batches.jsonl").read_text().splitlines() if line.strip()]
    train = [r for r in rows if r.get("phase") == "train"]
    assert len(train) > 4, f"白盒训练批数不足{len(train)}"
    steady = train[4:]
    out = dict(
        source=run_dir.name,
        steps=len(train),
        updates=meta.get("updates", 0),
        steady_total_ms=round(statistics.median(r["total_ms"] for r in steady), 2),
        steady_rollout_ms=round(statistics.median(r["rollout_ms"] for r in steady), 2),
        steady_train_ms=round(statistics.median(r["train_ms"] for r in steady), 2),
        steady_sync_ms=round(statistics.median(r["refresh_ms"] + r["verify_ms"] for r in steady), 2),
        reward_mean=round(statistics.mean(r["reward"] for r in train), 4),
        drift_mean=round(statistics.mean(r["drift_mean"] for r in steady), 4),
        evaluation=meta.get("evaluation", {}),
    )
    if dev_dir is not None:
        out.update(parse_nvml(dev_dir / "devices.csv", steady[0]["start_ns"], steady[-1]["end_ns"], len(steady)))
    return out


def parse_slime(slime_dir: Path) -> dict:
    """背景：slime在标准日志中以perf/键打印每步rollout、train与update_weights秒数。
    前因：Ray驱动日志常混杂其他输出，需用严格正则提取每步计时与评估奖励。
    过程：逐行提取perf计时字典与eval奖励，去除前4步预热后取稳态中位数并换算毫秒。
    后果：输出与白盒口径一致的slime指标字典。
    """
    text = (slime_dir / "slime.log").read_text(errors="replace")
    keys = ("rollout_time", "train_time", "update_weights_time", "step_time")
    series: dict[str, list[float]] = {k: [] for k in keys}
    for k in keys:
        pat = re.compile(rf"['\"]perf/{k}['\"]\s*:\s*([0-9]+(?:\.[0-9]+)?)")
        series[k] = [float(m.group(1)) * 1000.0 for m in pat.finditer(text)]
    rewards = [float(m.group(1)) for m in re.finditer(r"['\"]rollout/raw_reward['\"]\s*:\s*([0-9]+(?:\.[0-9]+)?)", text)]
    evals = [float(m.group(1)) for m in re.finditer(r"['\"]eval/countdown['\"]\s*:\s*([0-9]+(?:\.[0-9]+)?)", text)]
    skip = 4 if max(map(len, series.values())) > 8 else 1
    out = dict(
        source=slime_dir.name,
        steps=max(len(series["rollout_time"]), len(series["train_time"])),
        steady_rollout_ms=round(statistics.median(series["rollout_time"][skip:]), 2) if len(series["rollout_time"]) > skip else None,
        steady_train_ms=round(statistics.median(series["train_time"][skip:]), 2) if len(series["train_time"]) > skip else None,
        steady_sync_ms=round(statistics.median(series["update_weights_time"][skip:]), 2) if len(series["update_weights_time"]) > skip else None,
        steady_total_ms=round(statistics.median(series["step_time"][skip:]), 2) if len(series["step_time"]) > skip else None,
        reward_mean=round(statistics.mean(rewards), 4) if rewards else None,
        eval_countdown=evals,
    )
    out.update(parse_nvml(slime_dir / "devices.csv", steps=max(1, out["steps"])))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="白盒引擎与slime横向对比汇总解析器")
    parser.add_argument("--whitebox", type=Path, action="append", default=[], help="白盒运行目录，可传多个")
    parser.add_argument("--whitebox-dev", type=Path, action="append", default=[], help="对应白盒devices目录")
    parser.add_argument("--slime", type=Path, action="append", default=[], help="slime运行目录，可传多个")
    args = parser.parse_args()
    results = []
    for i, run_dir in enumerate(args.whitebox):
        dev = args.whitebox_dev[i] if i < len(args.whitebox_dev) else None
        results.append(parse_whitebox(run_dir, dev))
    for s_dir in args.slime:
        results.append(parse_slime(s_dir))
    print(json.dumps(results, indent=2, ensure_ascii=False))
