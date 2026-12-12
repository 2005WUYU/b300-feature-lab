"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：一次残差优化跨越原生库、指令、整模前向、训练反向和八卡策略更新。
前因：若只归档胜出数字，无法判断是否丢过精度、跳步或混入采集器开销。
过程：从公开文件重新匹配硬件变体、位置、轮号、题目摘要、策略版本和能耗窗口。
后果：只需标准库即可重算，不要求安装CUDA、下载权重或访问回答文本。
"""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent / "profiling/2026-12-12-fusion/evidence"
SHARD = 17372518816
TRIALS = ("base", "fused", "train")
MODES = ("off", "tile", "auto", "phase", "gates", "both", "tile_all", "all")


def read(name: str) -> dict:
    """背景：公开证据名相对固定目录解析。
    前因：在其他工作目录启动也要读取同一组记录。
    过程：读取一份JSON。
    后果：证据缺失立即报错。
    """
    return json.loads((ROOT / f"{name}.json").read_text())


def table(name: str) -> list:
    """背景：原始计时保留浮点数字和批次摘要。
    前因：靠列号取数容易在增加指标后发生错位。
    过程：按首行字段名加载CSV。
    后果：各层校验显式执行数值转换。
    """
    with (ROOT / f"{name}.csv").open() as file:
        return list(csv.DictReader(file))


def paired(samples: list, names: tuple, n: int, key: str) -> dict:
    """背景：原生与候选须在每一轮各有一个样本。
    前因：按顺序切片会把随机轮转后的另一种配置当作对照。
    过程：按轮号与配置重建完整矩阵，要求所有时间为正且有限。
    后果：每个中位数的样本数已核对。
    """
    data = {(r["round"], r["mode"]): r[key] for r in samples}
    assert len(samples) == len(data) == n * len(names), "记录重复或轮数错误"
    assert all(v > 0 and math.isfinite(v) for v in data.values()), "计时非法"
    return {name: median(data[r, name] for r in range(1, n + 1)) for name in names}


def kernels(sass: dict) -> dict:
    """背景：窄读、内联PTX、共享布局与训练显式导数各有不同证据。
    前因：异序方案可能在64行偶然相等，更大形状却已经改变舍入。
    过程：比对库摘要、反汇编、计数器和三次前向微测，再逐形状核对首中末层梯度。
    后果：报告比较元素数与微秒中位数，保留不支持采用的变体。
    """
    assert sass["v2b"]["sass"] == sass["final"]["sass"], "提取训练共用头文件后采样指令发生变化"
    norms = sass["final"]["kernels"]
    assert norms["narrow"]["opcodes"]["LDG.E.128"] == 6, "窄读指令数错误"
    for name in ("tile", "stripe", "ptx"):
        assert norms[name]["opcodes"]["LDG.E.ENL2.256"] == 3, "未生成256位输入加载"
    counters = table("counters")
    assert len(counters) == 55, "计数器缺行"
    index = {"counters": "warp", "v2ncu": "v2b", "gradncu": "grad", "swncu": "sw"}
    bank = {}
    for r in counters:
        k = sass[index[r["run"]]]["kernels"][r["mode"]]
        assert int(r["launch__registers_per_thread"]) == k["registers"] and not k["spill_bytes"], "寄存器不符"
        if r["run"] == "swncu" and r["rows"] == "64":
            bank[r["mode"]] = int(r["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"])
    assert bank["stripe"] == 4096 and bank["swizzle"] == 0, "冲突对照缺失"
    result = {}
    for tag, build, size in (("micro", "warp", 12), ("finalnorm", "final", 16), ("swnorm", "sw", 17)):
        tests = read(tag)
        assert tests["library"] == sass[build]["library"] and tests["calls"] == 16, "微测库或发射数不符"
        assert set(tests["shapes"]) == {"64", "1160", "9024"}, "缺少采样形状"
        for rows, entry in tests["shapes"].items():
            cases = entry["checks"]
            assert len(cases) == size and cases["cute"]["rounded"]["changed"] > 0, "原生对照缺失"
            if rows != "64":
                assert cases["relaxed"]["rounded"]["changed"] > 0, "缺异序反例"
            for name in set(cases) & set(sass[build]["kernels"]) - {"relaxed"}:
                assert cases[name]["rounded"]["changed"] == 0, "保序输出偏离"
            times = paired(entry["samples"], tuple(cases), 24, "us")
            if tag == "finalnorm":
                result[rows] = times["stripe" if rows == "64" else "tile"]
    grad = read("finalgrad")
    assert grad["library"] == sass["grad"]["library"] and len(grad["shapes"]) == 5, "训练入口或形状缺失"
    count = 0
    for rows, entry in grad["shapes"].items():
        times = paired(entry["samples"], ("torch", "learn"), 24, "us")
        if rows == "11008":
            result["gradient_us"] = times
        assert set(entry["checks"]) == {"first", "middle", "last"}, "缺层位置"
        for case, fields in entry["checks"].items():
            expected = {"residual", "norm", "dx", "dw"} | (set() if case == "first" else {"dy"})
            assert set(fields) == expected, "梯度分支缺失"
            for name, diff in fields.items():
                assert not diff["bits_changed"] and not diff["maximum"], "输出或梯度改变"
                assert diff["elements"] == (2048 if name == "dw" else int(rows)*2048), "梯度比较范围错误"
                count += diff["elements"]
    result["checked"] = count
    return result


def model(suffix: str, sass: dict) -> dict:
    """背景：两套权重分别有相同前缀下的四个位置和32词元整批计时。
    前因：容忍异序核仅因单次贪心输出不变，会漏掉状态差异。
    过程：要求六个保序选项全分片无差异，反例重算Top1，核对整批计时矩阵。
    后果：输出固定前缀的中位时间和逐轮胜出次数。
    """
    check, trial = read("verify" + suffix), read("time" + suffix)
    assert check["reference"] == trial["reference"], "精度与计时参考不一致"
    for item in (check, trial):
        assert item["library"] in (sass["v2b"]["library"], sass["final"]["library"]), "采样库未知"
    assert check["scalars_per_rank"] == 403603456 and check["tensors_per_rank"] == 252, "检查范围不符"
    cases = check["cases"]
    assert set(cases) == set(MODES) - {"off", "tile"} | {"relaxed"}, "精度方案缺失"
    for name, reports in cases.items():
        assert len(reports) == 4 and all(bool(row) == (name == "relaxed") for row in reports), "分片精度不符"
    neg = check["relaxed"]
    assert len(neg["positions"]) == 4 and sum(r["top1"] for r in neg["positions"]) == neg["same"] < 256, "反例错误"
    samples = trial["samples"]
    assert all(r["top1"] == 2048 for r in samples), "计时中词元改变"
    med = paired(samples, MODES, 16, "total_ms")
    values = {(r["round"], r["mode"]): r["total_ms"] for r in samples}
    wins = sum(values[i, "all"] < values[i, "off"] for i in range(1, 17))
    return dict(ms=med, wins=wins, rejected_top1=neg["same"])


def timeline() -> dict:
    """背景：独立采集的第5批可能有不同数量的有效回答词。
    前因：单看GPU耗时无法区分新核是否生效、路由是否改变与原生乘法是否保留。
    过程：检查两个角色的调用数、分组矩阵乘法符号和点对点复制。
    后果：返回图节点和核次数，时延只用另外的无分析器跑次。
    """
    counts = {}
    for tag, on in (("control", 0), ("trace", 1)):
        tr = read(tag)
        assert tr["step"] == 5 and tr["width"] == 145 and tr["mesh"]["direct_ipc"], "时间线条件错误"
        sample, train = tr["sampler"]["rollout"], tr["trainer"]["train"]
        for role, stage in (("sampler", sample), ("trainer", train)):
            assert sum(stage["counts"].values()) == stage["kernels"], "遗漏核"
            assert stage["kernel_union_ns"] <= stage["scope_ns"], "核时间并集错误"
            copies = sum(n for _, size, n in tr[role]["ipc"]["copies"] if size == SHARD)
            assert copies == int(role == "sampler"), "直接导出复制次数错误"
            grouped = list(stage["grouped"].values())
            assert sum(r["count"] for r in grouped) == stage["counts"]["grouped_setup"], "乘法计数错误"
            for r in grouped:
                assert ("2x1SM" in r["mma"]) == ("2SM" in r["tma"]) and r["cluster_x"] == 2, "簇与乘法符号错误"
        a, b = sample["counts"], train["counts"]
        assert a["grouped_1sm"] == 2480 and a["grouped_2sm"] == 80 and b["grouped_2sm"] == 240, "专家路径变更"
        assert a.get("tile_norm", 0) == 2592*on and a.get("head_phase", 0) == 320*on, "采样融合次数错误"
        assert a.get("delta_gates", 0) == 960*on and b.get("rms_grad", 0) == b.get("tile_norm", 0) == 81*on, "反传错误"
        counts[tag] = [sample["graph_nodes"], a["elementwise"], b["elementwise"]]
    return counts


def run(tag: str) -> tuple:
    """背景：同分批可跳过更新，评估按实际权重版本进行。
    前因：忽略跳步、设置和版本会改变训练对照的分母。
    过程：交叉核实更新数、奖励、分段耗时、独立评估、卡数与能耗。
    后果：返回逐批记录和可检索的整窗指标。
    """
    info, rows = read(tag + "/summary"), table(tag + "/steps")
    mesh = info["mesh"]
    assert mesh["fusion"] == ("off" if tag == "base" else "all"), "采样模式错误"
    assert mesh.get("train_norm", False) == (tag in ("train", "long")), "训练模式错误"
    return check_run(info, rows, table(tag + "/eval"), table(tag + "/devices"), tag == "long")


def check_run(info: dict, rows: list, tests: list, devices: list, long_run: bool) -> tuple:
    """背景：融合与通信两轮共用相同的题库、分片和评测规则。
    前因：把选项判断写进通用计数会使后续通信消融误用旧路径。
    过程：调用方验证选项，此处核对批次、真实版本、题目、设备及能耗。
    后果：同一套完整性检查覆盖不同来源的短测和长测。
    """
    assert info["completed"] and info["ipc_verified"] and info["shard_bytes"] == SHARD, "传输或训练不完整"
    assert info["seed"] == 2026 and info["prefill_mode"] == "shared" and info["learning_rate"] == 2e-7, "训练配置不符"
    assert info["width"] == 64 and info["generated"] == 32 and info["trace_batch"] == 0, "批量、长度或采集冲突"
    mesh = info["mesh"]
    assert mesh["route"] == "warp" and mesh["transport"] == "nccl" and mesh["direct_ipc"], "通信或路由配置不符"
    assert mesh["end_replicas"]["tp4"]["tensors"] == 171 and mesh["end_replicas"]["kv2"]["tensors"] == 20, "副本检查缺失"
    state = 0
    for i, r in enumerate(rows, 1):
        assert int(r["batch"]) == i and int(r["version"]) == state, "策略版本断裂"
        assert int(r["zero"]) + int(r["legal_wrong"]) + int(r["correct"]) == 64, "奖励计数错误"
        change = int(r["varied"]) > 0
        state += int(change)
        assert r["updated"] == str(change) and int(r["optimizer_step"]) == state, "同分跳步错误"
        parts = ("rollout", "judge", "train", "refresh", "verify", "repack")
        assert abs(sum(float(r[k + "_ms"]) for k in parts) - float(r["total_ms"])) < 0.001, "批时长拆分错误"
        assert all(math.isfinite(float(r[k])) for k in ("drift_max", "drift_mean", "loss")), "出现非有限数"
    assert len(rows) == info["steps"] and state == info["updates"] == (300 if long_run else 32), "实际更新数错误"
    evaluation = info["evaluation"]
    versions = [0, 100, 200, 300] if long_run else [0, 32]
    assert [p["version"] for p in evaluation.values()] == versions, "评估版本错误"
    assert len(tests) == len(evaluation) * 2, "评估缺失"
    for r in tests:
        meta, novel = evaluation[r["phase"]], r["subset"] == "novel"
        assert int(r["total"]) == (917 if novel else 1024) and int(r["version"]) == meta["version"], "评估口径错误"
        assert int(r["correct"]) == meta["novel_correct" if novel else "correct"], "重判数不符"
        assert (174 if novel else 217) + int(r["gained"]) - int(r["lost"]) == int(r["correct"]), "增减题数错误"
    power = [r for r in devices if r["phase"] == "window"]
    assert sorted(int(r["gpu"]) for r in power) == list(range(8)), "缺少卡"
    for r in power:
        assert abs(float(r["mean_w"]) * float(r["seconds"]) - float(r["joules"])) < 1e-4, "能耗口径错误"
    return rows, dict(kj=sum(float(r["joules"]) for r in power)/1000, peak=max(int(r["peak_bytes"]) for r in power),
                      correct=[r["correct"] for r in evaluation.values()], steps=len(rows))


def score() -> dict:
    """背景：三组短测按同一题目顺序开跑，独立更新后的回答允许不同。
    前因：图准备及首次编译的开销不能代表稳态。
    过程：仅纳入同批题相同提示宽、三组都更新且均无图准备的批次。
    后果：长跑单列，整窗能耗包含前后评估与准备。
    """
    data = {}
    metrics = {}
    for tag in (*TRIALS, "long"):
        data[tag], metrics[tag] = run(tag)
    common = []
    for group in zip(*(data[t] for t in TRIALS), strict=True):
        assert len({(r["questions_sha256"], r["width"]) for r in group}) == 1, "短测题序变化"
        if all(r["updated"] == "True" and float(r["setup_ms"]) == 0 for r in group):
            common.append(group)
    assert len(common) == 28, "配对数量不符"
    for i, tag in enumerate(TRIALS):
        for key in ("train_ms", "rollout_ms", "total_ms"):
            metrics[tag][key] = median(float(batch[i][key]) for batch in common)
    return metrics


def replay(metrics: dict, sass: dict) -> None:
    """背景：离线回放不向本地服务器请求数据。
    前因：嵌入页面的数组可能沿用旧跑次或缺少某一列。
    过程：从HTML提取原始数据，核对每批、每一测试点及可选的推理与微测数据。
    后果：页面和可下载表格共同接受离线回归。
    """
    text = (ROOT.parent / "report.html").read_text()
    data = json.loads(text.partition("const data=")[2].partition(";\nconst el=")[0])
    fields = ("version", "optimizer_step", "varied", "correct", "legal_wrong", "active", "drift_mean", "rollout_ms",
              "train_ms", "refresh_ms", "verify_ms", "total_ms", "setup_ms")
    assert data["steps"] == [[round(float(r[k]), 5) for k in fields] for r in table("long/steps")], "逐步回放不符"
    assert data["tests"] == table("long/eval"), "测试点不一致"
    for tag, trial in zip(TRIALS, data["trials"], strict=True):
        assert trial == metrics[tag] | {"peak": metrics[tag]["peak"] / 2**30}, "短测指标不一致"
    for suffix in ("35", "36"):
        assert data["models"][suffix] == model(suffix, sass), "模型中位数不一致"
    for rows, test in read("finalnorm")["shapes"].items():
        assert data["micro"][rows]["us"] == paired(test["samples"], tuple(test["checks"]), 24, "us"), "计时不一致"
        changed = {k: x["rounded"]["changed"] for k, x in test["checks"].items()}
        assert data["micro"][rows]["changed"] == changed, "误差不一致"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请保留断言")
    hashes = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        hashes[name] = digest
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in ROOT.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
    assert files == hashes, "公开归档摘要或文件列表不符"
    sass = read("sass")
    summary = dict(kernels=kernels(sass), q35=model("35", sass), q36=model("36", sass), trace=timeline(), loop=score())
    replay(summary["loop"], sass)
    print(json.dumps(summary, allow_nan=False))
