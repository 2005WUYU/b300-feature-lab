"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：同一概率布局可能在孤立算子、40层回放与独立训练中产生不同结论。
前因：只检查主表数字会漏掉批次错位、不同输入、失效候选及不完整原件。
过程：离线核对公开摘要、编译和指令、独立误差、事件、四卡回放以及八卡训练评估。
后果：无需CUDA或权重也可复算速度比和能耗，原始报告在本地另验SHA256。
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import statistics

FOLDER = Path(__file__).parent / "profiling/2026-12-13-attention/evidence"
MODES = ("sdpa", "shared", "tmem", "ex2")


def read(name: str) -> dict | list:
    """背景：各层报告从相同证据目录加载。
    前因：Python解析器可接受非有限浮点扩展。
    过程：读入后按严格JSON再编码，确保数值可公开复核。
    后果：缺失或有非有限值立刻失败。
    """
    value = json.loads((FOLDER / name).read_text())
    json.dumps(value, allow_nan=False)
    return value


def kernels() -> dict:
    """背景：256维头的正式版和诊断版共享软硬件开关。
    前因：诊断额外写回概率，误用会改变带宽和寄存器压力。
    过程：逐例验证共享与驻留的机器码、分块边界和两种布局下的误差上界。
    后果：返回正式库摘要与舍入前最坏偏差。
    """
    info = read("accuracy.json")
    link = read("rebuild.json")
    assert link["original_library"] == info["library"] and link["tested_source"] == info["source"], "重编译来源不符"
    assert link["original_sass"] == link["rebuilt_sass"] and link["original_checks"] == link["rebuilt_checks"], "重构改变了机器码或数值"
    variants = set()
    for row in info["sass"]:
        mode, d, n, probe = (row[k] for k in ("mode", "dim", "cols", "probe"))
        variants.add((mode, d, n, probe))
        ops = row["ops"]
        assert ops["UTCHMMA "] == (d + n) // 16 and ops["UTMALDG.4D"] == 3 * d // 64, "矩阵乘或TMA次数错误"
        assert ops["UTCHMMA tmem["] == (0 if mode == "shared" else n // 16), "概率来源错误"
        assert bool(ops["MUFU.EX2"]) == (mode == "ex2") and row["spills"] == 0, "指数或寄存器溢出"
        assert probe or ops["STG."] == ops["STG.E.ENL2.256"] > 0, "正式版有额外写回"
    assert variants == {(m, d, n, p) for m in MODES[1:] for d in (128, 256) for n in (128, 192, 256)
                        for p in (0, 1) if m != "shared" or not p}, "缺少编译实例"
    lengths = {2, 127, 128, 129, 141, 173, 192, 193, 255, 256}
    assert info["rejected"] == 8 and len(info["checks"]) == 40, "缺少边界或拒绝用例"
    assert all("0 errors" in info["sanitizer"][s] for s in ("memcheck", "synccheck")), "内存或同步检查失败"
    cases = set()
    for item in info["checks"]:
        cases.add((item["dim"], item["compact"], item["length"]))
        stats = item["stats"]
        assert all(stats[m]["rel_l2"] < 0.005 for m in MODES), "输出偏差过大"
        assert stats["shared"]["rel_l2"] == stats["tmem"]["rel_l2"], "驻留改变结果"
        assert all(stats[m]["row_sum_max"] < 1e-6 for m in MODES[2:]), "概率和错误"
        assert stats["tmem"]["p_max"] < 0.0003 and stats["ex2"]["p_max"] < 1e-5, "概率偏差超界"
    assert cases == {(d, b, t) for d in (128, 256) for b in (False, True) for t in lengths}, "边界组合重复"
    return dict(library=info["library"], p_max={m: max(v["stats"][m]["p_max"] for v in info["checks"]) for m in MODES[2:]})


def events(library: str) -> dict:
    """背景：最快后端随形状变化，选择范围必须一致且通过精度检查。
    前因：混合不支持的候选、错步长数据或不同首层输入会夸大速度比。
    过程：交叉核对输入摘要、样本长度、精度和中位数，逐形状筛出最快可用对照。
    后果：保留两轮独立结果，同时给出单变量速度比。
    """
    direct, signatures = {}, {}
    for index in (1, 2):
        trial = read(f"events{index}.json")
        prepared = read(f"prepared{index}.json")
        assert prepared["prepared"] and prepared["library"] == library, "上界对照来源异常"
        assert trial["library"] == library and trial["seed"] == 2025 + index, "事件来源错误"
        assert set(trial["cases"]) == {"128", "256", "model64", "model8"}, "缺失形状"
        direct[index] = {}
        for name, data in trial["cases"].items():
            sig = data["fp32_sha256"], data["shape"], data["strides"]
            assert signatures.setdefault(name, sig) == sig, "不同运行的输入或布局不一致"
            packed = prepared["cases"][name]
            assert packed["fp32_sha256"] == data["fp32_sha256"], "布局变换改变了元素"
            for impl, v in packed["timing"].items():
                assert len(v["us"]) == 48 and statistics.median(v["us"]) == v["median_us"], "连续输入事件缺失"
                assert packed["stats"][impl]["rel_l2"] < 0.01, "连续输入精度不符"
            ranks = {}
            for key, timing in data["timing"].items():
                values = timing["us"]
                assert len(values) == 48 and min(values) > 0, "缺少正式事件"
                assert statistics.median(values) == timing["median_us"], "事件中位数不符"
                assert data["stats"][key]["rel_l2"] < 0.01, "精度不合格的候选被计入"
                ranks[key] = timing["median_us"]
            assert not (data["skipped"].keys() & ranks.keys()), "失败路径重复计数"
            assert {*MODES, "fa4", "flash"} <= ranks.keys(), "关键对照缺失"
            fastest = min(ranks.keys() - set(MODES[1:]), key=ranks.get)
            direct[index][name] = dict(best=fastest, best_us=ranks[fastest], ex2_us=ranks["ex2"],
                                       vs_tmem=ranks["tmem"] / ranks["ex2"], vs_best=ranks[fastest] / ranks["ex2"])
    layout = read("layout.json")
    assert len(layout["calls"]) == 5 and all(x["stats"]["rel_l2"] < 0.01 for x in layout["calls"] if x["copy"]), "布局对照异常"
    return direct


def counters() -> dict:
    """背景：调试输出和分析器重放可能使表面时延增大。
    前因：用采集时长替代无分析器事件会混淆访存与计时。
    过程：先复核16倍写扇区差异，再验证TMA、动态指令与指数对应关系。
    后果：单列真实形状上的原生和手写核数，保留额外重排与归并。
    """
    raw = read("ncu.json")
    store = "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"
    loads = "sm__inst_executed_pipe_tma.sum"
    count = "smsp__inst_executed.sum"
    for before, after in zip(raw["early"], raw["packed"], strict=True):
        assert before["metrics"][store] == after["metrics"][store] * 16 == 11337728, "窄写计数不符"
    assert raw["mask"][-1]["metrics"][loads] == 0 and raw["tma"][-1]["metrics"][loads] == 6144, "TMA未生效"
    assert len(read("development.json")) == 12, "探索记录缺失"
    for label, kernels in (("d128", 5), ("d256", 5), ("real64", 6), ("real8", 7)):
        rows = raw[label]
        assert len(rows) == kernels, "原生或布局转换核缺失"
        for index, flags in enumerate(("0, 0, 0>", "1, 0, 0>", "1, 1, 0>")):
            assert flags in rows[-3 + index]["kernel"], "未按顺序采集三个正式核"
        assert rows[-1]["metrics"][count] < rows[-2]["metrics"][count], "硬件指数动态指令未下降"
    trace = read("timeline.json")
    for mode in MODES:
        nodes = trace[mode]
        assert len(nodes) == 10 and all(row["duration_ns"] > 0 for row in nodes), "预填充完整注意力层数不符"
    optimized = read("gate-timeline.json")
    for m in MODES:
        for j, (initial, new) in enumerate(zip(trace[m], optimized[m], strict=True)):
            assert initial["layer"] == new["layer"] == 4 * j + 3, "层号错误"
            assert bool(initial["copy_ns"]) == (m == "sdpa") and new["copy_ns"] == 0, "额外复制核不符"
    return {key: raw[key][-1]["metrics"][count] for key in ("mask", "tma", "d256")}


def replay(library: str, gate: bool = False) -> dict:
    """背景：反转构建次序后仍须在相同强制前缀下测量。
    前因：训练中的共享题目会重复8次，不能当作64个独立分布。
    过程：核对每轮四种实现、两次前缀摘要、全词表以及强制输入下的最高分词。
    后果：单列首位和完整32位中位时间，不把解码计入注意力单核速度比。
    """
    records, identity = {}, {}
    for i in (1, 2):
        info = read(f"gate{i}.json" if gate else f"tp{i}.json")
        assert info.get("gate_first", False) == gate, "门乘顺序不符"
        assert info["library"] == library and info["reverse"] == (i == 2), "图构建顺序错误"
        for b in ("64", "8"):
            case = info[b]
            signature = case["forced_sha256"], info["reference"]["prompt_sha256"]
            if gate:
                baseline = read(f"tp{i}.json")[b]
                assert baseline["forced_sha256"] == signature[0] and baseline["scores"] == case["scores"], "门乘顺序改变预测"
            assert identity.setdefault(b, signature) == signature, "固定前缀变化"
            assert case["scores"]["shared"] == case["scores"]["tmem"], "全词表漂移不一致"
            rows = case["samples"]
            pairs = {(x["round"], x["mode"]) for x in rows}
            assert len(rows) == 64 and pairs == {(j, m) for j in range(1, 17) for m in MODES}, "轮转不完整"
            results = {}
            for m in MODES:
                assert 0 <= case["scores"][m]["top1"] <= int(b), "独立首位预测计数越界"
                selected = [x for x in rows if x["mode"] == m]
                assert all(0 < x["prefill_ms"] < x["total_ms"] and 0 <= x["top1"] <= 2048 for x in selected), "时延或位置数不符"
                assert m != "sdpa" or all(x["top1"] == 2048 for x in selected), "基准输入漂移"
                results[m] = [statistics.median(x[k] for x in selected) for k in ("prefill_ms", "total_ms", "top1")]
            records[f"{i}-{b}"] = results
    return records

def table(name: str) -> list:
    """背景：训练时延、准确率和设备采样分别来自三个记录源。
    前因：各表行数与单位不同。
    过程：按有名列读取原始CSV，保留小数精度。
    后果：各项检查显式转换类型。
    """
    with (FOLDER / "training" / name).open() as f:
        return list(csv.DictReader(f))


def training() -> dict:
    """背景：八卡独立启动，首轮评估、稳态训练和末轮评估不能混用。
    前因：训练前的采样差异会传递到优化器，题序或真实更新数不同更不能直接比较。
    过程：核对每一批的问题摘要、组内奖励、状态、步号、稳态能耗和独立评估分母。
    后果：报告28批中位数，并复核逐条重判后的轨迹差异。
    """
    common = None
    results = {}
    for mode in MODES:
        summary = read(f"training/{mode}/summary.json")
        assert summary["completed"] and summary["ipc_verified"] and summary["prefill_attention"] == mode, "运行未完成"
        assert summary["steps"] == summary["updates"] == 32 and summary["seed"] == 2026, "预算或种子错误"
        assert summary["mesh"]["decode_reduce"] == "multicast" and summary["mesh"]["train_norm"], "基础路径不符"
        assert summary["sources"]["attention.cu"] == read("accuracy.json")["source"], "训练和单测源码不符"
        rows = table(f"{mode}/steps.csv")
        identity = [(r["questions_sha256"], r["width"], r["version"]) for r in rows]
        if common is None:
            common = identity
        assert identity == common and len(rows) == 32, "对照题序或版本不一致"
        for i, r in enumerate(rows):
            assert int(r["version"]) == i and int(r["optimizer_step"]) == i + 1 and int(r["varied"]) > 0, "缺少实际更新"
            assert (float(r["setup_ms"]) > 0) == (i < 4) and r["updated"] == "True", "稳态区间不符"
            cost = sum(float(r[k + "_ms"]) for k in ("rollout", "judge", "train", "refresh", "verify", "repack"))
            assert math.isclose(cost, float(r["total_ms"]), abs_tol=0.001), "批耗时不守恒"
        for row in table(f"{mode}/eval.csv"):
            info = summary["evaluation"][row["phase"]]
            novel = row["subset"] == "novel"
            assert int(row["total"]) == (917 if novel else 1024), "分母错误"
            assert int(row["correct"]) == info["novel_correct" if novel else "correct"], "重判与汇总不同"
        power = [x for x in table(f"{mode}/devices.csv") if x["phase"] == "steady"]
        assert {int(v["gpu"]) for v in power} == set(range(8)) and len(power) == 8, "稳态八卡能耗不全"
        results[mode] = {k: statistics.median(float(r[k]) for r in rows[4:]) for k in ("prefill_ms", "decode_ms", "total_ms")}
        results[mode]["kj"] = sum(float(v["joules"]) for v in power) / 1000
    compared = read("trajectories.json")["shared-tmem"]
    assert sum(x["text_same"] for x in compared if x["phase"] == "before") == 1024, "初始回答不一致"
    sampled = [x for x in compared if x["phase"] == "train"]
    assert sampled[0]["text_same"] == 64 and sampled[1]["text_same"] == 52, "首次轨迹分歧不符"
    return results


def inspect_timeline(path: Path, optimized: bool) -> dict:
    """背景：时间线只跟踪第0秩的四次完整预填充图。
    前因：仅看整段时长会把输出门、重排和张量乘混在一起。
    过程：按NVTX分区，识别每层注意力和紧随其后的逐元素核，核对下一次投影边界。
    后果：从本机只读SQLite复建公开表，拒绝未知符号或节点错位。
    """
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    report = {}
    spans = db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'attention/1/%' ORDER BY start")
    for left, right, label in spans:
        name = label.rpartition("/")[2]
        assert name in MODES and name not in report, "时间线区间不唯一"
        rows = list(db.execute("""SELECT k.start,k.end,t.value,n.value,k.graphNodeId,k.gridX,k.gridY,k.gridZ
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds t ON t.id=k.shortName JOIN StringIds n ON n.id=k.demangledName
            WHERE k.start>=? AND k.end<=? ORDER BY k.start""", (left, right)))
        records = []
        for i, (start, stop, short, symbol, node, x, y, z) in enumerate(rows):
            if short not in ("attention", "flash_fwd_kernel"):
                continue
            assert node and (short == "flash_fwd_kernel") == (name == "sdpa"), "图节点或内核错误"
            sig, mul, nxt = rows[i + 1:i + 4]
            assert "sigmoid" in sig[3].lower() and "MulFunctor" in mul[3], "无法识别门控"
            copied = "direct_copy_kernel" in nxt[3]
            assert copied == (name == "sdpa" and not optimized), "实际重排与预测不同"
            assert rows[i + 3 + copied][2].startswith("nvjet"), "输出投影边界错误"
            records.append(dict(layer=len(records) * 4 + 3, offset_ns=start - left, grid=[x, y, z], kernel=symbol[:92],
                                duration_ns=stop - start, sigmoid_ns=sig[1] - sig[0], mul_ns=mul[1] - mul[0],
                                mul=mul[2], copy_ns=nxt[1] - nxt[0] if copied else 0))
        assert len(records) == 10, "完整注意力层不全"
        report[name] = records
    db.close()
    assert set(report) == set(MODES), "四组图缺失"
    return report


def page(results: dict) -> None:
    """背景：交互报告允许切换进程、布局、批量和门控顺序。
    前因：只验证默认页面数值会遗漏隐藏分支和过期内嵌数据。
    过程：对照逐样本复算结果、时间线节点以及重判表逐项核对。
    后果：任何图表数据错位都使离线验收失败。
    """
    html = (FOLDER.parent / "report.html").read_text()
    data = json.loads(html.partition('id="data">')[2].partition('</script>')[0])
    for i in ("1", "2"):
        for prefix in ("events", "prepared"):
            for k, case in read(prefix + i + ".json")["cases"].items():
                actual = data[prefix + i][k]
                assert actual["us"] == {m: r["median_us"] for m, r in case["timing"].items()}, "单核图错误"
                assert actual["p"] == [case["stats"][m]["p_max"] for m in MODES[2:]], "概率图错误"
        for b in ("64", "8"):
            assert data["tp" + i][b] == results["replay"][i + "-" + b], "整步回放图错误"
            assert data["gate" + i][b] == results["gate"][i + "-" + b], "门控对照图错误"
    for name in ("timeline", "gate-timeline"):
        for mode, rows in read(name + ".json").items():
            values = [sum(r[k + "_ns"] for r in rows) / 1000 for k in ("duration", "sigmoid", "mul", "copy")]
            assert values == data[name][mode], "时间线合计错误"
    for mode in MODES:
        row = results["training"][mode]
        evaluation = read(f"training/{mode}/summary.json")["evaluation"]
        score = str(evaluation["before"]["correct"]) + " → " + str(evaluation["after"]["correct"])
        assert data["train"][mode] == [round(row["total_ms"], 2), round(row["kj"], 2), score], "训练图错误"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("不能关闭断言")
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeline", type=Path, nargs=2, help="核对归档原始顺序和门优先两份时间线的SQLite导出")
    args = parser.parse_args()
    if args.timeline:
        for optimized, path in enumerate(args.timeline):
            expected = read("gate-timeline.json" if optimized else "timeline.json")
            assert inspect_timeline(path, bool(optimized)) == expected, "时间线原件与摘要不符"
    hashes = {}
    for line in (FOLDER / "SHA256SUMS").read_text().splitlines():
        digest, name = line.partition("  ")[::2]
        hashes[name] = digest
    actual = {str(f.relative_to(FOLDER)): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in FOLDER.rglob("*") if f.is_file() and f.name != "SHA256SUMS"}
    assert hashes == actual, "公开证据缺失或摘要不符"
    results = kernels()
    results.update(events=events(results["library"]), instructions=counters(), training=training())
    results.update(replay=replay(results["library"]), gate=replay(results["library"], True))
    dense = read("dense.json")
    assert {r["rank"] for r in dense} == set(range(4)) and len(dense) == 4, "4B四卡结果缺失"
    for row in dense:
        assert row["grads"] == 426 and max(row["attention"].values()) < 0.02, "4B梯度数量或预填充异常"
        assert row["attention"]["shared"] == row["attention"]["tmem"], "4B概率位置改变了偏差"
    page(results)
    print(json.dumps(results, allow_nan=False))
