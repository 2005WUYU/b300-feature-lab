"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：B300权重梯度正交变换有指令、量化、矩阵乘和整轮更新四层证据。
前因：硬件计数器、CUDA图事件、单次时间线与训练得分的分母互不相同。
过程：从公开原值核对符号、误差、同题交集、逐题翻转和八卡累计能量。
后果：无需模型或GPU即可复算，回答原文与采集原件仅在本机归档。
"""

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

from verify_grpo_evidence import ROOT as OLD
from verify_grpo_evidence import compare, drift, scores, verify_rows, warmed_rows

ROOT = Path(__file__).resolve().parent / "profiling/2026-12-12-hadamard/evidence"
HISTORY = ("base", "reuse")
GROUPS = ("rn", "block", "sr", "rht", "tis")
PROBES = ("bench", "xor", "plain", "dual", "divide", "both")
HOT = ("hot",)
COUNTERS = ("ncu1", "ncu2", "ncu3")


def read(name: str) -> dict:
    """背景：原始记录保留完整精度。
    前因：报告表格按可读性取整。
    过程：从证据目录读取单份JSON。
    后果：所有统计基于未四舍五入的记录。
    """
    return json.loads((ROOT / name).read_text())


def projections(tag: str, info: dict) -> dict:
    """背景：所有长跑共享采样打包复用与双CTA训练。
    前因：同分批次只有前向，未必存在反向或权重更新。
    过程：按角色核对四个训练分片与四个采样分片，枚举全部形状的机器指令。
    后果：将离线指令覆盖和实际投影次数分开校验。
    """
    rht = tag in ("rht", "tis")
    assert info["projections"] == ("rht" if rht else tag) and info["tis"] == (tag == "tis"), "训练开关错误"
    assert info["backend"] == "cute" and info["prefill_mode"] == "shared" and info["reuse_pack"], "后端或复用开关错误"
    assert not info["pow2_activation"] and not info["multimem"] and not info["mlp_step"], "混入其他优化"
    assert info["completed"] and info["requested_updates"] == info["updates"] == 300, "未完成实际更新"
    assert info["generated"] == 32 and info["learning_rate"] == 2e-7 and info["seed"] == 2026, "训练预算不同"
    assert info["shard_bytes"] == 2103142528 and info["ipc_verified"], "权重同步未经核验"
    trainer = dict(y=200 * info["steps"], dx=60000, dw=60000)
    if rht:
        trainer["rht"] = 60000
    sampler = dict(refresh=1 + info["steps"], verified=2)
    assert info["projection_counts"] == [trainer] * 4 + [sampler] * 4, "角色或投影次数错误"
    stats = {}
    for rank, data in read(tag + "/kernels.json").items():
        assert all(v["ldg256"] for v in data["packing"].values()), "打包缺少256位读取"
        if rht:
            assert sum(v["add2"] for v in data["packing"].values()) == 48, "缺少两套双路加减特化"
            assert sum(v["rs"] for v in data["packing"].values()) == 64, "缺少随机舍入特化"
        for name, metrics in data["shapes"].items():
            two = name.endswith("cta2")
            assert two or rank == "rank4", "训练主投影应为双CTA"
            mma = "UTCOMMA.2CTA.BLOCK16" if two else "UTCOMMA.BLOCK16"
            assert metrics["ops"][mma] > 0 and len(metrics["sha256"]) == 64, "缺失块缩放指令或二进制摘要"
        stats[rank] = len(data["shapes"])
    assert set(stats) == {"rank0", "rank4"}, "缺少训练或采样形状"
    return stats


def power(tag: str, steps: int) -> dict:
    """背景：每批时延与全窗能量的时间范围不同。
    前因：跳步、贪心评估与编译都计入首批到末批的累计用电。
    过程：按段核对设备编号、采样间隔及累计能量差，再取完整窗口。
    后果：同一设备不同时间段不重复累加，另报峰值显存。
    """
    with (ROOT / tag / "devices.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 64, "整窗和七个阶段都需要八张卡"
    for i in range(8):
        group = rows[8*i:8*i+8]
        assert {int(r["gpu"]) for r in group} == set(range(8)), "设备编号缺失"
        assert len({r["phase"] for r in group}) == 1 and all(int(r["segment"]) == i for r in group), "窗口错位"
        for r in group:
            seconds, joules = float(r["seconds"]), float(r["joules"])
            assert 0 < float(r["hz"]) <= 21 and joules > 0, "采样或能量无效"
            assert math.isclose(seconds * float(r["mean_w"]), joules), "平均功率与能量不符"
    whole = rows[:8]
    assert all(r["phase"] == "window" and int(r["batches"]) == steps+92 for r in whole), "整窗未含四轮评估"
    return dict(joules=sum(float(r["joules"]) for r in whole), peak=max(int(r["peak_bytes"]) for r in whole),
                min_hz=min(float(r["hz"]) for r in whole), max_gap_ms=max(float(r["max_gap_ms"]) for r in whole))


def flips(stats: dict) -> None:
    """背景：总分接近可能掩盖两侧的大量翻转。
    前因：只对照最终命中数不会发现错位的评估版本或分母。
    过程：枚举组对、四个更新号和两个题集，核对逐题四格表的行列和。
    后果：每组每个评测点均与独立重判的计数一致。
    """
    with (ROOT / "paired.csv").open() as file:
        pairs = list(csv.DictReader(file))
    names = (*HISTORY, *GROUPS)
    with (ROOT / "rollouts.csv").open() as file:
        rollouts = list(csv.DictReader(file))
    for row, (a, b) in zip(rollouts, itertools.combinations(names, 2), strict=True):
        n, same, prefix = [int(row[k]) for k in ("compared", "same", "prefix")]
        assert n == 64 * min(stats[a]["steps"], stats[b]["steps"]) and 0 <= prefix <= same <= n, "回答数错误"
        assert (row["left"], row["right"]) == (a, b), "训练配对组别缺失"
        batch, item = (prefix//64 + 1, prefix%64 + 1) if prefix < n else (0, 0)
        assert (batch, item) == (int(row["first_batch"]), int(row["first_item"])), "首处分叉的批号错误"
    for row, key in zip(pairs, itertools.product(itertools.combinations(names, 2), range(4), ("all", "novel")), strict=True):
        (a, b), step, subset = key
        assert (row["left"], row["right"], row["subset"]) == (a, b, subset), "组对缺失"
        assert int(row["version"]) == step * 100, "测试版本不符"
        total = 1024 if subset == "all" else 917
        both, left, right, neither = [int(row[k]) for k in ("both", "left_only", "right_only", "neither")]
        assert min(both, left, right, neither) >= 0 and both + left + right + neither == total, "配对分母错误"
        assert both + left == stats[a]["scores"][subset][step], "左侧得分不符"
        assert both + right == stats[b]["scores"][subset][step], "右侧得分不符"
        assert 0 <= int(row["identical"]) <= both + neither, "相同回答不能有不同得分"


def training() -> dict:
    """背景：旧BF16与旧随机舍入组仅作为历史参照。
    前因：训练轨迹会分叉，未预热、同分与题序不同的批次不可混合计时。
    过程：对照原有验证函数取各组共同题序和预热后的更新交集。
    后果：同时输出全部有效词的漂移、相同题号的时延和配对得分。
    """
    logs, masks, stats, revisions = {}, {}, {}, set()
    for tag in (*HISTORY, *GROUPS):
        folder = OLD if tag in HISTORY else ROOT
        info = json.loads((folder / tag / ("metadata.json" if tag in HISTORY else "summary.json")).read_text())
        with (folder / tag / "steps.csv").open() as file:
            rows = list(csv.DictReader(file))
        revisions.add((info["model_revision"], info["task_revision"]))
        masks[tag] = verify_rows(tag, rows, info) if tag in HISTORY else warmed_rows(rows, info, True)
        logs[tag] = rows
        data = dict(steps=len(rows), scores=scores(tag, info, folder), all=drift(rows), late=drift(rows[-64:]))
        if tag in GROUPS:
            data.update(shapes=projections(tag, info), power=power(tag, len(rows)))
        stats[tag] = data
    assert len(revisions) == 1, "模型与任务修订不一致"
    flips(stats)
    stats["common"] = compare(logs, masks, GROUPS)
    stats["control"] = compare(logs, masks, ("base", *GROUPS))
    stats["rotation"] = compare(logs, masks, ("sr", "rht"))
    stats["correction"] = compare(logs, masks, ("rht", "tis"))
    return stats

def probes() -> dict:
    """背景：同一激活与梯度分别由洗牌和寄存器两套实现处理。
    前因：单次误差不能代表跨密钥平均后仍残留的偏差。
    过程：核对相同批次、两实现数值、32次抽样与80轮事件，独立复算平均误差。
    后果：固定输入下的重复量化实验与优化器更新明确分开。
    """
    cases = read("verify/checks.json")
    assert cases == read("finalverify/checks.json"), "合并变换前后测试发生变化"
    assert cases["replay"] and len(cases["cases"]) == 24, "缺少真实形状测试"
    for name, triplet in cases["cases"].items():
        for tag, metrics in triplet.items():
            assert metrics["native_unequal"] == 0 and metrics["decoded_relative_l2"] < 0.003, "乘法输出不符"
            random = name.endswith(("-sr", "-rht")) and tag != "y"
            assert random == bool(metrics["random_changed"]), "舍入随机流越界"
    ref = read("plain/numbers.json")
    assert ref["spike"]["target_peak"] < 30 and ref["spike"]["error_plain"] < ref["spike"]["error_restored"], "尖峰反例失效"
    assert ref["matched"] < 1e-4 and ref["mismatched"] > 0.5, "正交或反例失效"
    assert ref["products"]["shuffle"] == ref["products"]["register"], "两种变换输出不同"
    for path in ("y", "dx"):
        assert ref["products"]["sr"][path] == ref["products"]["register"][path], "原向输出有变"
    seeds = ref["seeds"]
    assert [s["seed"] for s in seeds] == list(range(2026, 2058)), "抽样不连续"
    results = dict(single={}, cumulative=seeds[-1], medians={})
    for key in ("sr", "fixed", "register"):
        values = [v[key] for v in seeds]
        results["single"][key] = dict(mean=statistics.mean(values), stdev=statistics.stdev(values))
    for tag in PROBES:
        info = read(tag + "/numbers.json")
        assert info["sha256"] == ref["sha256"] and info["products"] == ref["products"], "非同批次或结果变化"
        for row, target in zip(info["seeds"], seeds, strict=True):
            assert all(target[k] == v for k, v in row.items()), "抽样轨迹不同"
        for key, row in read(tag + "/sass.json").items():
            assert row["LDG.E.ENL2.256"] and row["spill"] == 0, "缺少向量加载或寄存器溢出"
            assert row["SHFL.BFLY"] == 64 * ("ELi1EE" in key), "洗牌次数错误"
            assert row["FADD2"] == 24 * ("ELi2EE" in key and info["wide"]), "双路运算次数错误"
        times = read(tag + "/events_us.json")
        assert len(times) == 10 and all(len(v) == 80 and min(v) > 0 for v in times.values()), "缺少CUDA图事件"
        results["medians"][tag] = {k: statistics.median(v) for k, v in times.items()}
    for tag in ("duel1", "duel2"):
        times = read(tag + "/duel_us.json")
        assert len(times) == 16 and all(len(v) == 80 and min(v) > 0 for v in times.values()), "缺少同进程对照"
        results["medians"][tag] = {k: statistics.median(v) for k, v in times.items()}
    return results


def counters() -> dict:
    """背景：计数器重放改变缓存状态。
    前因：计数器耗时不能代替无分析器的CUDA事件。
    过程：按原向、洗牌和寄存器三个核对逐项检查，累计写扇区与冲突。
    后果：同一矩阵不同布局可以按访问量横向比较。
    """
    results = {}
    for tag in COUNTERS:
        data = read(tag + "/counters.json")
        assert data["passes"] == 6 and len(data["kernels"]) == 6, "缺少六个打包核的完整采集"
        results[tag] = {}
        for i, mode in enumerate(("sr", "shuffle", "register")):
            rows = data["kernels"][2*i:2*i+2]
            assert [r["input"] for r in rows] == ["x", "dy"] and all(r["mode"] == mode for r in rows), "内核错位"
            metrics = [r["metrics"] for r in rows]
            keys = ("l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
                    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", "smsp__inst_executed.sum")
            results[tag][mode] = {k: sum(m[k] for m in metrics) for k in keys}
    return results

def native() -> dict:
    """背景：原生后端也要筛选算法和库版本。
    前因：只取首个推荐项可能高估白盒收益。
    过程：逐项复算事件中位数并检查所有计时图的数值参考。
    后果：分别给出每份打包输入上最快的原生与白盒乘法。
    """
    results = {}
    for tag in HOT:
        meta = read(tag + "/metadata.json")
        assert meta["input_sha256"] == read("plain/numbers.json")["sha256"], "热测批次不同"
        assert meta["cublas_lt"] == [130101, 131100], "两套原生库加载错误"
        for mode in ("sr", "register"):
            prefix = tag + "/" + mode + "/"
            result = read(prefix + "result.json")
            ticks = read(prefix + "timing.json")["us"]
            assert set(ticks) == set(result["time"]) == set(result["checks"]), "缺少实测路径"
            medians = {}
            for name, values in ticks.items():
                assert len(values) == result["rounds"] and min(values) > 0, "计时轮次错误"
                medians[name] = statistics.median(values)
                assert math.isclose(medians[name], result["time"][name]["median_us"]), "中位数错误"
                assert result["checks"][name]["relative_l2"] < 0.003, "热乘法结果有偏差"
            best = min((t, k) for k, t in medians.items() if k.startswith("lt"))
            results[tag + "-" + mode] = dict(best=best, k96=medians["k96_cta2"], k64=medians["k64_cta2"])
    return results


def trace(tag: str) -> dict:
    """背景：时间线只记录第5批的训练卡0和采样卡4。
    前因：静态指令不代表实际投影是否进入对应特化。
    过程：按模板参数检查原向、转置、激活和随机梯度，核对双CTA乘法与采样复用。
    后果：只报告核时间之和，避免与无分析器的整步耗时混用。
    """
    data = read(tag + "/trace.json")
    train = data["trainer"]["train"]
    sample = data["sampler"]["rollout"]["counts"]
    rotate = 2 * (tag == "trace_rht")
    assert data["step"] == 5 and data["reuse_pack"] and data["backend"] == "cute", "采集配置不同"
    assert train["counts"]["white-cta2"] == train["counts"]["train_gain"] == 600, "主投影或归约核不符"
    assert sample["white-cta2"] == 200 and sample["white-cta1"] == 6200 and sample["train_gain"] == 4096, "采样未复用"
    assert not any(k.endswith("(int)2>") and k.startswith("train_pair<") for k in sample), "采样误用变换"
    longest = read(tag + "/longest.json")
    for role, phase in (("trainer", "train"), ("sampler", "rollout")):
        event = longest[role]
        assert event["count"] == data[role][phase]["counts"]["nccl"], "通信核计数不符"
        assert event["sum_ns"] == data[role][phase]["sum_ns"]["nccl"], "通信总时长不符"
        assert event["longest_ns"] + event["offset_ns"] <= event["scope_ns"], "最长通信核超出采集区间"
    times = {}
    for mode in range(2):
        key = f"train_pair<(bool)0, (bool){mode}, (bool){mode}, (int){rotate}>"
        assert train["counts"][key] == 200, "激活或梯度变换次数不同"
        times["dy" if mode else "x"] = train["sum_ns"][key] / 1e6
    return times


def sources() -> None:
    """背景：一维基线启动于改动前，后续测试的源码以各自启动时的快照为准。
    前因：提交号相同但工作树可能不同，单凭提交号无法证明三组训练只改运行参数。
    过程：从私有包公开清单重建每组的源码摘要，对照选定训练与推理文件。
    后果：限定随机舍入、变换与截断三组使用相同模型实现，另查旧打包的逐字节回放。
    """
    files = {}
    for line in (ROOT / "archive-files.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        files[name] = digest
    targets = ("train_fp4.cu", "b300_linear.py", "b300_fp4_train.py", "b300_train.py", "b300_mlp.py",
               "b300_rollout.py", "b300_infer.py", "b300_prefill.py", "countdown_loop.py", "grpo_log.py")
    for tag in GROUPS:
        prefix = tag + "/sources/"
        rows = sorted((name.removeprefix(prefix), value) for name, value in files.items() if name.startswith(prefix))
        digest = hashlib.sha256("".join(f"{v}  {n}\n" for n, v in rows).encode()).hexdigest()
        info = read(tag + "/summary.json")
        assert digest == info["sources_sha256"] and files[tag + "/batches.jsonl"] == info["batches_sha256"], "源码或批次摘要不符"
    for name in targets:
        assert len({files[tag + "/sources/" + name] for tag in ("sr", "rht", "tis")}) == 1, "三组训练核心代码不同"
    old = read("equivalence.json")
    assert old["seed"] == 2026 and len(old["matched"]) == 9, "历史打包对照不全"
    paths = ("rn/rank0", "block/rank0", "finalverify")
    assert old["libs"] == [files[d + "/train_fp4.so"] for d in paths], "旧版或新版库摘要不同"


def page(report: dict) -> None:
    """背景：交互报告离线内嵌数据。
    前因：修改公开证据后，旧页面仍可能渲染出过期的图表。
    过程：重新读取数据块，与本脚本从原始CSV和计时重算的结果核对。
    后果：页面的手动交互另做浏览器检查。
    """
    html = (ROOT.parent / "report.html").read_text()
    data = json.loads(html.split('id="series">')[1].split("</script>")[0])
    assert data["stats"] == report["training"] and data["medians"] == report["probes"]["medians"], "图表与指标不符"
    assert data["errors"] == read("plain/numbers.json")["seeds"], "抽样图数据过期"
    assert data["hardware"] == json.loads(json.dumps(report["native"]["hot-register"])), "原生对照过期"
    with (ROOT / "paired.csv").open() as file:
        for row, shown in zip(csv.DictReader(file), data["paired"], strict=True):
            first = [row["left"], row["right"], int(row["version"])//100, row["subset"]]
            last = [int(row[k]) for k in ("both", "left_only", "right_only", "identical")]
            assert first + last == shown, "配对结果过期"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请保留断言")
    manifest = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        manifest[name] = digest
    actual = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in ROOT.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
    assert actual == manifest, "公开文件缺失或摘要不一致"
    report = dict(probes=probes(), counters=counters(), native=native(), training=training(),
                  trace={t: trace(t) for t in ("trace_sr", "trace_rht")})
    sources()
    page(report)
    print(json.dumps(report, indent=2, allow_nan=False))
