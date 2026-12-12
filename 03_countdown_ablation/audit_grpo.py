"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：采样批数与更新次数不同，全测试集还含训练等价题。
前因：只看摘要无法验证跳步、答案截断、测试分母或两次运行的题序是否相同。
过程：用只读数据逐条重判已保存的回答，重建组、版本与等价题集合，按批输出脱敏数据。
后果：仅输出聚合计数、时间和摘要，原始文本及行号留在本机。
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import pyarrow.parquet as pq

from prepare_assets import DATA, LAB, check_storage
from rewards import COUNTDOWN, TEST, TRAIN, countdown


def batch_stats(row: dict, state: int, number: int, seen: set[int]) -> dict:
    """背景：同题8条相邻，训练奖励可能相同，跳步也有采样和同步成本。
    前因：全批奖励有差异不能保证任意组内部有差异。
    过程：按题统计不同文本数和非同分组数，根据非同分组数独立重建更新与否。
    后果：原采样版本、优化器步号和有效词计数都必须对得上。
    """
    items = row["items"]
    assert len(items) == 64 and row["version"] == state, "训练批大小或策略版本不符"
    ids, varied, distinct = [], 0, 0
    for i in range(0, len(items), 8):
        group = items[i:i + 8]
        index = group[0]["index"]
        assert all(x["index"] == index for x in group) and 0 <= index < TRAIN and index not in seen, "训练题号错误"
        seen.add(index)
        ids.append(index)
        varied += int(len({x["reward"] for x in group}) > 1)
        distinct += len({x["text"] for x in group})
    assert row["updated"] == bool(varied) and row["optimizer_step"] == state + int(bool(varied)), "同分跳步错误"
    assert sum(x["length"] for x in items) == row["active"], "有效长度不符"
    cost = sum(row[name + "_ms"] for name in ("rollout", "judge", "train", "refresh", "verify", "repack"))
    assert abs(cost - row["total_ms"]) < 0.001, "整步时延拆分错误"
    counts = Counter(x["reward"] for x in items)
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    stats = dict(batch=number, questions_sha256=digest, varied=varied, distinct=distinct,
                 zero=counts[0], legal_wrong=counts[0.1], correct=counts[1])
    stats.update({k: v for k, v in row.items() if k not in ("items", "phase", "start_ns", "end_ns")})
    return stats


def score(phases: dict[str, list], versions: dict[str, int]) -> list[dict]:
    """背景：同一轮的每个测试点都复用相同的1024题。
    前因：净命中数变化掩盖原先答对又答错的题，等价题也可能抬高成绩。
    过程：逐点与本次运行的初始正确集合配对，同时记录排除训练等价题后的统计。
    后果：每一个命中净增都能从答对和答错的两向变化重建。
    """
    table = []
    if not phases:
        return table
    start = {x["index"] for x in phases["before"] if x["reward"] == 1}
    for phase, points in phases.items():
        assert sorted(x["index"] for x in points) == list(range(TRAIN, TRAIN + TEST)), "测试行号缺失或重复"
        for subset in ("all", "novel"):
            keep = {x["index"] for x in points if subset == "all" or not x["overlap"]}
            correct = {x["index"] for x in points if x["reward"] == 1} & keep
            table.append(dict(phase=phase, version=versions[phase], subset=subset, total=len(keep), correct=len(correct),
                              gained=len(correct - start), lost=len((start & keep) - correct)))
    return table


def audit(path: Path, data: list[dict], limit: int = 32) -> tuple[list[dict], list[dict]]:
    """背景：原始日志按时间混合训练和评估，末尾也可能没有完成目标。
    前因：失败轮没有summary.json，重判不能依赖成功退出。
    过程：从本地固定切分构造等价集合，复用规则判分器核对文本，逐批推进版本。
    后果：评测只接受全部1024题的完整切分，失败轮只公布已完成的评测点。
    """
    assert len(data) == TRAIN + TEST, "缺少固定切分"
    known = {(r["target"], tuple(sorted(r["nums"]))) for r in data[:TRAIN]}
    steps, phases, versions, seen = [], {}, {}, set()
    state = 0
    with path.open() as log:
        for line in log:
            row = json.loads(line)
            phase = row["phase"]
            assert row["version"] == state, "采样未读取上轮版本"
            for item in row["items"]:
                r = data[item["index"]]
                assert 0 < item["length"] <= limit, "回答长度越界"
                assert item["reward"] == countdown(item["text"], r["nums"], r["target"]), "重判不同"
                if phase != "train":
                    same = (r["target"], tuple(sorted(r["nums"]))) in known
                    assert item["overlap"] == same, "训练等价题标记不符"
            if phase == "train":
                step = batch_stats(row, state, len(steps) + 1, seen)
                steps.append(step)
                state = step["optimizer_step"]
            else:
                assert versions.setdefault(phase, state) == state, "测试期间策略发生更新"
                phases.setdefault(phase, []).extend(row["items"])
    return steps, score(phases, versions)


def export_table(path: Path, rows: list[dict]) -> None:
    """背景：逐步记录保留原始浮点数，不先取整。
    前因：提前取整会掩盖同步与核时间的微小差别。
    过程：按字段出现顺序写出独立CSV文件，统一换行。
    后果：公开结果可以直接与本机重建数据逐字节比较。
    """
    if rows:
        with path.open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path, help="本地batches.jsonl")
    parser.add_argument("--countdown-dir", type=Path, default=LAB / "datasets" / Path(COUNTDOWN).name)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请通过run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 8 << 20)
    folder = Path(tempfile.mkdtemp(prefix="audit-grpo-", dir=LAB / "runs"))
    source = args.countdown_dir / next(iter(DATA[COUNTDOWN]))
    records = pq.read_table(source, columns=["nums", "target"]).slice(0, TRAIN + TEST).to_pylist()
    summary = args.log.with_name("summary.json")
    limit = json.loads(summary.read_text())["generated"] if summary.exists() else 32
    assert limit in (32, 64, 96), "不支持的生成长度"
    steps, tests = audit(args.log, records, limit)
    export_table(folder / "steps.csv", steps)
    export_table(folder / "eval.csv", tests)
    print(folder)
