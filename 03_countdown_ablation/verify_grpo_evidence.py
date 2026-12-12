"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：训练有跳步、编译和分长度预热，不能从总时长反推一次完整更新的成本。
前因：固定完成更新数和固定训练题目是两个不同口径，评估还需排除训练等价题。
过程：在CPU按相同批次筛选已预热且各组都发生更新的交集，复算曲线、漂移与各阶段时延。
后果：公开证据可离线审阅。原始文本的重判另由audit_grpo.py在本机进行。
"""

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent / "profiling/2026-12-12-grpo/evidence"
GROUPS = ("base", "sr", "native", "reuse")
STAGES = ("rollout", "judge", "train", "refresh", "verify", "repack")


def warmed_rows(rows: list[dict], info: dict, outside: bool) -> set[int]:
    """背景：采样版本必须与上一次实际更新号一致，连续同分不能计为新更新。
    前因：新长度会录图，新训练矩阵形状可能首次编译，均需显式标注。
    过程：重算版本、奖励与整步时长，排除首次按宽度准备和首次更新的补齐形状。
    后果：返回可用于交集的行号。失败轮另按已记录的停止点核对。
    """
    warmed, usable = set(), set()
    version = 0
    for i, row in enumerate(rows):
        assert int(row["batch"]) == i + 1 and int(row["version"]) == version, "版本不连续"
        updated = row["updated"] == "True"
        assert (int(row["varied"]) > 0) == updated and 8 <= int(row["distinct"]) <= 64, "同分跳步或多样性不符"
        counts = [int(row[k]) for k in ("zero", "legal_wrong", "correct")]
        assert sum(counts) == 64 and math.isclose(64 * float(row["reward"]), counts[1] * 0.1 + counts[2]), "奖励不符"
        assert 0 < int(row["active"]) <= 2048, "有效词数量错误"
        if outside:
            assert 0 <= int(row["outside"]) <= int(row["active"]), "越界词数量错误"
        total = sum(float(row[k + "_ms"]) for k in STAGES)
        assert abs(total - float(row["total_ms"])) < 0.001, "整步时延拆分不符"
        if updated:
            version += 1
            padded = (int(row["width"]) + 31 + 3) // 4 * 256
            if float(row["setup_ms"]) == 0 and padded in warmed:
                usable.add(i)
            warmed.add(padded)
        assert int(row["optimizer_step"]) == version, "更新次数不符"
    assert info["steps"] == len(rows) and info["updates"] == version, "停止位置错误"
    return usable


def verify_rows(tag: str, rows: list[dict], info: dict) -> set[int]:
    """背景：最早的学习率反例缺少截断区间统计。
    前因：后续同形状实验沿用逐批判定，量化路径和预算各有约束。
    过程：先取已预热的更新批号，再按本轮组别核对后台与终止条件。
    后果：原始四组与失败样本保留各自的数据要求。
    """
    usable = warmed_rows(rows, info, tag != "bf")
    version = info["updates"]
    if tag == "bf":
        assert not info["completed"] and (len(rows), version) == (512, 258), "首轮未完成样例丢失"
    else:
        assert info["completed"] and version == 300 and info["learning_rate"] == 2e-7, "正式轮未满足预算"
        assert info["shard_bytes"] == 2103142528 and info["ipc_verified"] and info["seed"] == 2026, "同步或种子不符"
        assert info["prefill_mode"] == "shared" and not info["tis"] and not info["multimem"], "计算路径不符"
        assert info["projections"] == ("off" if tag == "base" else "sr"), "大投影模式不符"
        assert info["backend"] == ("native" if tag == "native" else "cute"), "后端不符"
        assert not info.get("pow2_activation") and bool(info.get("reuse_pack")) == (tag == "reuse"), "激活规则混淆"
        trainer = dict(y=200 * len(rows), dx=200 * version, dw=200 * version)
        sampler = dict(refresh=1 + len(rows), verified=2)
        expected = [{}] * 8 if tag == "base" else [trainer] * 4 + [sampler] * 4
        assert info["projection_counts"] == expected, "训练三向计算或采样权重刷新次数不符"
    return usable


def scores(tag: str, info: dict, root: Path = ROOT) -> dict:
    """背景：测试窗口按实际更新触发，标准集与排除等价题后的集合分母固定。
    前因：同一个问题可能在某一评测点由对变错。
    过程：校验相对初始版本的双向变化与每次计数，交叉检查运行日志的摘要。
    后果：只展示真实存在的检查点，未跑到的终值不插值。
    """
    with (root / tag / "eval.csv").open() as file:
        results = list(csv.DictReader(file))
    report = {}
    for subset, size in (("all", 1024), ("novel", 917)):
        points = [r for r in results if r["subset"] == subset]
        versions = [0, 100, 200] if tag == "bf" else [0, 100, 200, 300]
        assert [int(r["version"]) for r in points] == versions, "评估版本缺失"
        values = []
        for row in points:
            current = int(row["correct"])
            assert int(row["total"]) == size and 0 <= current <= size, "分母或分子错误"
            assert int(points[0]["correct"]) + int(row["gained"]) - int(row["lost"]) == current, "配对净变化错误"
            if tag != "bf":
                raw = info["evaluation"][row["phase"]]
                assert raw["version"] == int(row["version"]), "评测版本与原始记录不符"
                assert raw["correct" if subset == "all" else "novel_correct"] == current, "重判与原始日志不符"
            values.append(current)
        report[subset] = values
    return report


def drift(rows: list[dict]) -> dict:
    """背景：每条回答从首词到结束符的有效长度不同。
    前因：先求批均值再平均会使短批中单个词的权重放大。
    过程：使用有效词数加权各批平均绝对对数概率差，统计采训概率比在区间外的数量。
    后果：分开报告平均和极端差异，不把短答上的漂移直接解释为长期收敛。
    """
    active = sum(int(r["active"]) for r in rows)
    total = sum(float(r["drift_mean"]) * int(r["active"]) for r in rows)
    outside = sum(int(r["outside"]) for r in rows) if "outside" in rows[0] else None
    return dict(active=active, outside=outside, mean=total / active,
                peak=max(float(r["drift_max"]) for r in rows))


def compare(groups: dict, keep: dict, names: tuple[str, ...]) -> dict:
    """背景：首轮编译、不同跳步分布以及尾部题号变化容易干扰耗时比较。
    前因：仅固定种子不代表每轮更新发生在相同的训练题上。
    过程：逐批核对共同前缀题序摘要与宽度，取各组均已预热且更新的交集，按阶段求均值。
    后果：时延对照固定题目，生成答案、有效长度与策略版本仍可能不同。
    """
    common = min(len(groups[t]) for t in names)
    for i in range(common):
        checks = {(groups[t][i]["questions_sha256"], groups[t][i]["width"]) for t in names}
        assert len(checks) == 1, "训练题序或宽度不同"
    selected = sorted(set.intersection(*(keep[t] for t in names)))
    assert selected and max(selected) < common, "没有有效交集"
    result = dict(prefix=common, matched=len(selected))
    for tag in names:
        group = [groups[tag][i] for i in selected]
        times = {}
        for key in (*STAGES, "prefill", "decode", "total"):
            times[key] = statistics.mean(float(r[key + "_ms"]) for r in group)
        result[tag] = dict(ms=times, drift=drift(group))
    return result


def kernels() -> dict:
    """背景：白盒单算子的三向结果可独立对照原生库，正式长跑还会出现其它矩阵尺寸。
    前因：指令静态计数和一次真实执行的核节点数不能互相替代。
    过程：核对真实权重的六种形状、随机流对照、指数增益边界、两类CTA和时间线。
    后果：硬件核对与实验时延分别复核，分析器时延不进入交集表。
    """
    test = json.loads((ROOT / "test/checks.json").read_text())
    assert test["replay"] and len(test["cases"]) == 18, "六种分片或权重重放缺失"
    errors = []
    for key, case in test["cases"].items():
        assert set(case) == {"y", "dx", "dw"}, "前向或反传缺失"
        for action, metrics in case.items():
            assert metrics["native_unequal"] == 0, "合成激活与原生乘法不一致"
            expected = key.endswith("-sr") and action != "y"
            assert bool(metrics["random_changed"]) == expected, "梯度随机流错误"
            errors.append(metrics["decoded_relative_l2"])
    assert max(errors) < 0.003, "解码量化值的FP32参考偏差过大"
    scale = test["scale"]
    assert scale["pow2"]["changed"] == scale["pow2"]["transposed"] == 0, "指数增益普通块不稳定"
    assert scale["underflow"] == 16 and scale["peak"]["changed"] > 0, "缺少峰值影响或下溢反例"
    shapes = {}
    for role in ("rank0", "rank4"):
        src = json.loads((ROOT / "sr" / f"{role}.json").read_text())
        data = src["packing"]
        assert sorted(v["rs"] for v in data.values()) == [0, 0, 0, 16, 16], "随机转换特化不符"
        assert all(v["ldg256"] for v in data.values()), "缺少256位加载"
        for name, metrics in src["shapes"].items():
            op = "UTCOMMA.BLOCK16" if name.endswith("cta1") else "UTCOMMA.2CTA.BLOCK16"
            assert metrics["ops"][op] > 0, "缺少预期TensorCore指令"
        shapes[role] = len(src["shapes"])
    return dict(compiled=shapes, relative_l2=max(errors), boundary=scale)


def fixed() -> dict:
    """背景：同一批BF16轨迹回放时，预填充、首个解码和整段各有200个真实投影。
    前因：若分别让两种后端从上层重算输入，浮点误差会累积，局部差异失去可比性。
    过程：枚举4个分片和两种增益，按阶段汇总两种后端读取相同打包字节后的不同元素数量。
    后果：公开表包含每层的投影差异，独立执行整模型之后另报概率差。
    """
    with (ROOT / "fixed/projections.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 4800, "4卡两种增益三个阶段每次200个投影"
    output = {}
    for mode in ("cute", "power"):
        for stage in ("prefill", "decode", "full"):
            part = [r for r in rows if r["path"] == mode and r["stage"] == stage]
            named = {(int(r["rank"]), r["projection"]) for r in part}
            assert len(part) == len(named) == 800 and {k[0] for k in named} == set(range(4)), "缺少投影或分片"
            peak = max(float(r["relative_l2"]) for r in part)
            assert peak < 0.003, "局部相对误差越界"
            output[mode + "-" + stage] = dict(peak=peak, different=sum(int(r["different"]) for r in part),
                                               elements=sum(int(r["elements"]) for r in part))
    info = json.loads((ROOT / "fixed/summary.json").read_text())
    assert info["replay"]["peak"] < 0.001, "BF16回放偏移"
    assert info["paths"]["cute"] == info["paths"]["reuse"], "复用改变概率统计"
    return dict(projections=output, scores=info["paths"], backends=info["backends"])


def timeline(name: str) -> dict:
    """背景：静态机器码命中不能证明相同数量的乘法与打包核在图里执行。
    前因：一种原生接口可在不同投影上选用不同内核，按单一厂商符号筛选会漏项。
    过程：按角色检查两条时间线、三种打包特化、图重放和传输字节，统计每个后端的真实发射数。
    后果：复用策略应减少激活打包，而保持6400次采样乘法和600次训练乘法。
    """
    trace = json.loads((ROOT / f"{name}.json").read_text())
    assert trace["step"] == 5 and trace["width"] == 145 and trace["active"] > 0, "不是同一采集窗口"
    reuse = name == "trace_reuse"
    assert trace["reuse_pack"] == reuse and (name == "trace_native") == (trace["backend"] == "native"), "路径错误"
    train = trace["trainer"]["train"]["counts"]
    sampler = trace["sampler"]
    sample = sampler["rollout"]["counts"]
    for role in ("trainer", "sampler"):
        copies = trace[role]["ipc"]["copies"]
        assert sum(n for _, size, n in copies if size == 2103142528) == 1, "分片数据不全"
    assert train["train_gain"] == 600 and sample["train_gain"] == 32 * (128 if reuse else 200), "增益归约数不符"
    assert sampler["repack"]["counts"]["train_gain"] == 200, "采样权重刷新不全"
    assert sum(n for k, n in sampler["rollout"]["api"].items() if "GraphLaunch" in k) == 32, "采样图重放次数错误"
    assert sum(n for k, n in train.items() if k.startswith("train_pair<")) == 600, "训练打包数错误"
    assert train["train_pair<(bool)0, (bool)1, (bool)1>"] == 200, "随机梯度特化未命中"
    assert sum(n for k, n in sample.items() if k.startswith("train_pair<")) == sample["train_gain"], "采样打包数错误"
    if name != "trace_native":
        assert sample["white-cta1"] == 6200 and sample["white-cta2"] == 200, "解码或提示投影缺失"
        assert train["white-cta2"] == 600, "训练三向投影不全"
    else:
        assert sum(n for k, n in train.items() if k.startswith(("cutlass3x_", "nvjet_sm103_"))) == 600, "原生训练漏数"
        assert sum(n for k, n in sample.items() if k.startswith(("cutlass3x_", "nvjet_sm103_"))) == 6400, "原生采样漏数"
    return dict(pack=sample["train_gain"], sample_kernels=sampler["rollout"]["kernels"],
                train_kernels=trace["trainer"]["train"]["kernels"])


def paired_test(groups: dict) -> None:
    """背景：两种推理引擎即使只差几道题，也可能答对了完全不同的题目。
    前因：按题配对能区分一侧独有的命中与两侧共同命中。
    过程：核对4个测试点上所有路径对的四格计数与各自边际总数。
    后果：同一检查点和分母下可以解释净差以及改变判定的题数。
    """
    with (ROOT / "paired.csv").open() as file:
        rows = list(csv.DictReader(file))
    seen = set()
    for r in rows:
        a, b, subset = r["run1"], r["run2"], r["subset"]
        i = int(r["update"]) // 100
        assert a != b and a in GROUPS and b in GROUPS and 0 <= i < 4, "未知对照"
        size = {"all": 1024, "novel": 917}[subset]
        both, left, right, neither = (int(r[k]) for k in ("both", "only1", "only2", "neither"))
        assert both + left + right + neither == size and int(r["identical_text"]) <= both + neither, "配对分母不符"
        assert both + left == groups[a]["scores"][subset][i], "第一组边际数不符"
        assert both + right == groups[b]["scores"][subset][i], "第二组边际数不符"
        seen.add((frozenset((a, b)), subset, i))
    assert len(seen) == len(rows) == 48, "缺少评估路径配对"


def page(groups: dict, stats: dict) -> None:
    """背景：离线回放内嵌逐批数值，浏览器不读取原始训练文件。
    前因：修改公开表以后页面可能仍展示之前的数字。
    过程：抽取页面的JSON数据，逐行核对版本、判分、概率、时延和独立评测点。
    后果：读取公开证据时也能发现展示页面遗漏批次或数值过期。
    """
    text = (ROOT.parent / "report.html").read_text()
    raw = text.partition('<script id="records" type="application/json">')[2].partition('</script>')[0]
    records = json.loads(raw)
    raw_traces = text.partition('<script id="timelines" type="application/json">')[2].partition('</script>')[0]
    traces = json.loads(raw_traces)
    for tag in ("trace", "trace_reuse", "trace_native"):
        assert traces[tag] == json.loads((ROOT / f"{tag}.json").read_text()), "页面时间线与证据不符"
    assert records.keys() == groups.keys(), "回放运行不完整"
    fields = ("version", "optimizer_step", "width", "varied", "correct", "legal_wrong", "active", "drift_mean", "outside",
              "prefill_ms", "decode_ms", "setup_ms", "total_ms", *(k + "_ms" for k in STAGES))
    for tag, group in records.items():
        for a, b in zip(groups[tag], group["rows"], strict=True):
            for key, value in zip(fields, b, strict=True):
                if key not in a:
                    assert tag == "bf" and key == "outside" and value is None, "缺少本应存在的统计"
                else:
                    assert round(float(a[key]), 9 if key == "drift_mean" else 4) == value, "回放数值与CSV不符"
        for subset in ("all", "novel"):
            actual = [r[0] for r in group[subset]]
            assert actual == stats[tag]["scores"][subset], "回放评测点错误"


def replay_pairs() -> dict:
    """背景：两张解码图在同一批提示上按相反次序交替执行。
    前因：把最快卡的时间当作TP4时延会漏掉其他分片。
    过程：核对词号、概率与试验顺序，分别对每轮预填充、解码、全程取四卡最大值。
    后果：输出各段中位数，以及每对节约时间的中位数和胜出次数。
    """
    study = json.loads((ROOT / "fixed/paired-replay.json").read_text())
    rows = study["measurements"]
    assert len(rows) == study["repeats"] == 12 and study["tokens"] == 2048 and study["warmup"] == 2, "配对数量错误"
    paths = ["separate", "shared"]
    times = {k: [] for k in paths}
    for i, r in enumerate(rows):
        assert r["trial"] == i and r["first"] == paths[i % 2], "路径先后没有交替"
        assert r["same_ids"] and r["same_logp"], "概率或词号不再相同"
        for path in paths:
            events = r["ms"][path]
            assert len(events) == 4 and all(abs(a + b - c) < 0.001 for a, b, c in events), "缺少分片或事件时间不符"
            times[path].append([max(e[k] for e in events) for k in range(3)])
    diff = [a[2] - b[2] for a, b in zip(times["separate"], times["shared"], strict=True)]
    result = {k: [statistics.median(values) for values in zip(*times[k], strict=True)] for k in paths}
    return dict(median_ms=result, paired_saving_ms=statistics.median(diff), wins=sum(d > 0 for d in diff))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("复核需要保留断言")
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, f"{name}摘要不符"
    runs, masks, summaries = {}, {}, {}
    for tag in ("bf", *GROUPS):
        with (ROOT / tag / "steps.csv").open() as file:
            rows = list(csv.DictReader(file))
        meta = json.loads((ROOT / tag / "metadata.json").read_text())
        runs[tag] = rows
        masks[tag] = verify_rows(tag, rows, meta)
        summaries[tag] = dict(steps=len(rows), updates=meta["updates"], scores=scores(tag, meta),
                              first64=drift(rows[:64]), all=drift(rows),
                              timed_seconds=sum(float(r["total_ms"]) for r in rows) / 1000)
    paired_test(summaries)
    page(runs, summaries)
    summaries["same_questions"] = compare(runs, masks, GROUPS)
    summaries["backends"] = compare(runs, masks, ("sr", "native"))
    summaries["paired_reuse"] = compare(runs, masks, ("sr", "reuse"))
    summaries["fixed"] = fixed()
    summaries["paired_replay"] = replay_pairs()
    summaries["gpu_checks"] = kernels()
    summaries["traces"] = {name: timeline(name) for name in ("trace", "trace_native", "trace_reuse")}
    print(json.dumps(summaries, indent=2, allow_nan=False))
