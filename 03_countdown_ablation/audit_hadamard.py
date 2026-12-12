"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：量化和截断会改变回答及跳步，不能仅按相同批号比较评测得分。
前因：两个方法答对题数接近时，答对的题目集合仍可能大幅变化。
过程：先重判每条回答，再按实际更新号和原始题号配对，另按时间窗核对八卡能耗。
后果：输出只有统计量的CSV，原始题目、回答和主机信息留在本机。
"""

import argparse
from collections import Counter
import itertools
import json
import os
from pathlib import Path
import sqlite3
import statistics
import tempfile

import pyarrow.parquet as pq

from ablation import DENSE
from audit_grpo import audit, export_table
from audit_mesh import devices
from prepare_assets import DATA, LAB, check_storage
from rewards import COUNTDOWN, TRAIN, TEST


def checkpoints(run: Path) -> dict:
    """背景：每个测试版本都应在固定的1024题上各生成一次回答。
    前因：按文件行号配对会因跳步或测试分批方式不同而错位。
    过程：只提取测试条目，按实际版本号和数据集下标建立索引并拒绝重复。
    后果：后续既能统计得分，也能比较相同策略是否生成相同文本。
    """
    data = {step: {} for step in (0, 100, 200, 300)}
    with (run / "batches.jsonl").open() as file:
        for line in file:
            row = json.loads(line)
            if row["phase"] == "train":
                continue
            items = data[row["version"]]
            for point in row["items"]:
                idx = point["index"]
                assert idx not in items, "评估题目重复"
                items[idx] = point
    assert all(sorted(v) == list(range(TRAIN, TRAIN + TEST)) for v in data.values()), "测试不完整"
    return data


def paired_tests(groups: dict) -> list[dict]:
    """背景：同题比较能区分净变化与单题翻转。
    前因：将来自两组的相同题目视作独立测试会丢失成败配对关系。
    过程：对全部题与排除等价题后两个集合分别统计四格表及逐字相同数。
    后果：能从两边独有正确数重建净差，无需公开文本或答案。
    """
    rows = []
    for left, right in itertools.combinations(groups, 2):
        for step, a in groups[left].items():
            b = groups[right][step]
            assert a.keys() == b.keys() and all(a[i]["overlap"] == b[i]["overlap"] for i in a), "测试题目集合不同"
            for subset in ("all", "novel"):
                keep = [k for k in a if subset == "all" or not a[k]["overlap"]]
                values = Counter((a[k]["reward"] == 1, b[k]["reward"] == 1) for k in keep)
                rows.append(dict(left=left, right=right, version=step, subset=subset, both=values[True, True],
                                 left_only=values[True, False], right_only=values[False, True], neither=values[False, False],
                                 identical=sum(a[k]["text"] == b[k]["text"] for k in keep)))
    return rows


def rollout_pairs(paths: dict[str, Path]) -> list[dict]:
    """背景：相同种子的训练在第一次更新后也可能走向不同的采样轨迹。
    前因：初始评估使用贪心，训练使用随机采样。前者相同不能证明后者相同。
    过程：逐位置核对共同前缀的题序，找出最先出现不同文本的训练批次和回答序号。
    后果：首批损失与首批漂移是否相同单独记录，不据此判断分叉原因。
    """
    values, output = {}, []
    for name, path in paths.items():
        with (path / "batches.jsonl").open() as file:
            rows = [json.loads(line) for line in file]
        train = [row for row in rows if row["phase"] == "train"]
        texts = [(x["index"], x["text"]) for row in train for x in row["items"]]
        assert len(texts) == 64 * len(train), "训练批不完整"
        values[name] = (texts, train[0]["loss"], train[0]["drift_mean"])
    for a, b in itertools.combinations(values, 2):
        x, loss, gap = values[a]
        y, other_loss, other_gap = values[b]
        n = min(len(x), len(y))
        assert all(x[i][0] == y[i][0] for i in range(n)), "共同前缀题号不符"
        diff = [i for i in range(n) if x[i][1] != y[i][1]]
        output.append(dict(left=a, right=b, compared=n, same=n-len(diff), prefix=diff[0] if diff else n,
                           first_batch=1+diff[0]//64 if diff else 0, first_item=1+diff[0]%64 if diff else 0,
                           same_first_loss=loss == other_loss, same_first_drift=gap == other_gap))
    return output


def longest(folder: Path) -> dict:
    """背景：两卡时间线包含通信同步，少数长等待可能支配整段核时间。
    前因：只看NCCL时间之和容易把晚到和传输带宽混为一谈。
    过程：从只读SQLite按NVTX范围找训练和采样最长的通信核，保留同类数量与中位数。
    后果：单卡可定位异常位置，不能单凭这个窗口推断其他卡慢的原因。
    """
    summary = {}
    for role, phase in (("trainer", "train"), ("sampler", "rollout")):
        uri = (folder / f"{role}.sqlite").as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True)
        try:
            (left, right), = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=?", (phase,))
            rows = db.execute("""SELECT k.start,k.end-k.start,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON k.shortName=s.id WHERE k.start>=? AND k.end<=?
                AND lower(s.value) LIKE '%nccl%' ORDER BY k.end-k.start DESC""", (left, right)).fetchall()
        finally:
            db.close()
        assert rows, "缺少通信核"
        start, duration, name = rows[0]
        same = [v for _, v, label in rows if label == name]
        summary[role] = dict(scope_ns=right-left, count=len(rows), sum_ns=sum(v for _, v, _ in rows),
                             longest_ns=duration, symbol=name, offset_ns=start-left,
                             same_count=len(same), same_median_ns=statistics.median(same))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", nargs=3, action="append", required=True, metavar=("NAME", "RUN", "NVML"))
    parser.add_argument("--trace", nargs=2, action="append", default=[], metavar=("NAME", "NSYS"))
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 64 << 20)
    folder = Path(tempfile.mkdtemp(prefix="audit-rht-", dir=LAB / "runs"))
    print(folder, flush=True)
    for name, path in args.trace:
        raw = Path(path).resolve()
        assert raw.is_relative_to(LAB / "runs") and name.isidentifier(), "仅接受本仓库的时间线"
        (folder / f"{name}.json").write_text(json.dumps(longest(raw), indent=2))
    source = LAB / "datasets" / Path(COUNTDOWN).name / next(iter(DATA[COUNTDOWN]))
    records = pq.read_table(source, columns=["nums", "target"]).slice(0, TRAIN+TEST).to_pylist()
    groups, reference, inputs = {}, set(), {}
    for name, path, csv_path in args.group:
        assert name.isidentifier() and name not in groups, "需唯一组名"
        run = Path(path).resolve()
        assert run.is_relative_to(LAB / "runs"), "仅重判本仓库的日志"
        info = json.loads((run / "summary.json").read_text())
        assert info["completed"] and info["model"] == DENSE and info["generated"] == 32, "仅支持4B短答"
        reference.add((info["model_revision"], info["task_revision"], info["seed"], info["learning_rate"]))
        assert len(reference) == 1, "模型、题库、种子或学习率不同"
        steps, scores = audit(run / "batches.jsonl", records, 32)
        out = folder / name
        out.mkdir()
        export_table(out / "steps.csv", steps)
        export_table(out / "eval.csv", scores)
        if csv_path != "-":
            trace = Path(csv_path).resolve()
            assert trace.is_relative_to(LAB / "runs"), "仅接受本仓库的设备数据"
            export_table(out / "devices.csv", devices(run, trace))
        inputs[name] = run
        groups[name] = checkpoints(run)
    export_table(folder / "paired.csv", paired_tests(groups))
    export_table(folder / "rollouts.csv", rollout_pairs(inputs))
