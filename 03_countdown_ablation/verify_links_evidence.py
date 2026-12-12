"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：通信优化既改变专家间重叠，也会改变每步归约的指令和舍入顺序。
前因：单卡的核时长无法区分晚到和传输，六套图共存时基线还出现了偏移。
过程：从公开证据复算四卡时序、机器码、位差、独立进程计时和八卡更新。
后果：标准库即可复核表中数据和离线时间线，不需要模型或GPU。
"""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from verify_fusion_evidence import check_run, paired

ROOT = Path(__file__).parent / "profiling/2026-12-12-links/evidence"
TAGS = ("serial", "parallel", "quick")
MODES = ("serial", "parallel", "unicast", "both", "multicast", "both_mc")
TRIALS = ("base", "side", "fast")


def read(name: str) -> dict:
    """背景：小表以结构化文本发布。
    前因：公开目录只包含可复算的摘要与逐次读数。
    过程：相对于脚本定位表。
    后果：不同工作目录可得到相同证据。
    """
    return json.loads((ROOT / f"{name}.json").read_text())


def table(name: str) -> list:
    """背景：长表以列名标记各字段。
    前因：时序和批次的字段单位不同。
    过程：按表头载入记录。
    后果：在复算各指标时转换相应单位。
    """
    with (ROOT / f"{name}.csv").open() as file:
        return list(csv.DictReader(file))


def kernels() -> dict:
    """背景：先做粗筛，后做原生库、执行图和错峰延迟压力对照。
    前因：单一输入可能掩盖错误代号或异序加法。
    过程：核对四次编译、栈、强读、组内每张卡的差异数与24轮计时。
    后果：精度与速度分别呈现，最快的非等价基线也保留。
    """
    for tag in ("chain", "tree"):
        order = read(tag+"/order")
        assert order["trials"] == 19 and order["unmatched"] == 0 and len(order["counts"]) == 64, "顺序探针缺失"
        assert len(order["chains"]) == 12 and len(order["trees"]) == 3, "未遍历候选加法树"
        assert all(len(r) == 15 and r.count(2048) == 1 for r in order["counts"]), "整行加法次序有歧义"
        match = all(row[(7, 10, 4, 0)[i % 4]] == 2048 for i, row in enumerate(order["counts"]))
        assert match == order["accepted"] == (tag == "chain"), "组内预检不符"
    data, builds = read("micro/timing"), read("tuning")
    assert data["library"] == builds["current"]["library"] and data["calls"] == 16, "计时库或调用数错误"
    assert [len(v["kernels"]) for v in builds.values()] == [8, 8, 14, 18], "编译矩阵不完整"
    old = builds["first"]["kernels"]["mc_fence1"]
    assert old["stack"] == 32 and old["ops"]["LDL.64"] and old["ops"]["STL.64"], "首轮栈证据缺失"
    custom = builds["current"]["kernels"]
    assert all(k["stack"] == k["spill_load"] == k["spill_store"] == 0 for k in custom.values()), "发生局部访存"
    ops = custom["mc_parallel64"]["ops"]
    assert ops["LDG.E.64.STRONG.SYS"] == 3 and ops["STG.E.64.STRONG.SYS"] == 1, "通信访存不符"
    stress = data["stress"]
    assert stress["calls"] == 15 and stress["replays"] == 33 and stress["delayed_cycles"] == 90000, "错峰覆盖不足"
    assert stress["changed"] == dict.fromkeys(custom, 0), "错峰重放不一致"
    checks = data["checks"]
    assert len(checks) == 32 and set(custom) < set(checks), "原生或自定义路径缺失"
    for name, rows in checks.items():
        assert len(rows) == 4 and all(r == rows[0] for r in rows), "四卡统计不符"
        assert (rows[0]["nccl"] == 0) == (name == "nccl" or name in custom), "与原生差异记录不符"
    assert checks["trt_one_pdl_fp32"][0]["fp32"] == 0, "高精度对照缺失"
    return paired(data["samples"], tuple(checks), 24, "us")


def timeline(tag: str) -> list:
    """背景：真实时间线含词嵌入、预填充和单步解码。
    前因：只看专家核的耗时会把不同卡的进入顺序误当成链路时延。
    过程：对齐四份记录，按词和层复算进入差、共同区间、退出差与末到卡。
    后果：逐条核验表中数值，并把稳态解码的相对时间交给页面比对。
    """
    trace, stats, spans = read(tag + "/trace"), read(tag + "/analysis"), table(tag + "/spans")
    mesh = trace["mesh"]
    assert trace["width"] == 145 and trace["step"] == 5 and len(spans) == 2592, "采集位置不符"
    assert mesh.get("parallel_shared", False) == (tag != "serial"), "共享分支设置不符"
    assert mesh.get("decode_reduce", "nccl") == ("multicast" if tag == "quick" else "nccl"), "归约设置不符"
    assert trace["trainer"]["train"]["counts"]["rms_grad"] == 81, "缺少训练融合"
    for key in ("sampler", "sampler1", "sampler2", "sampler3"):
        counts = trace[key]["rollout"]["counts"]
        assert counts.get("parallel_sum", 0) == (2480 if tag == "quick" else 0), "通信核调用数不符"
        assert counts["grouped_1sm"] == 2480 and counts["grouped_2sm"] == 80, "专家乘法路径不符"
    groups, page = {}, []
    for seq, row in enumerate(spans):
        token, pos = divmod(seq, 81)
        kind = "embed" if not pos else "expert" if pos % 2 == 0 else "attn"
        layer = (pos-1)//2
        assert (int(row["token"]), int(row["layer"]), row["kind"]) == (token, layer, kind), "层序不符"
        peer = tag == "quick" and token and pos
        assert row["kernel"] == ("parallel_sum" if peer else "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"), "通信位置错误"
        start = [int(row[f"in{i}"]) for i in range(4)]
        stop = [int(row[f"out{i}"]) for i in range(4)]
        assert min(start) == 0 and all(a < b for a, b in zip(start, stop)), "核区间非法"
        last, owner = max(start), layer % 4 if kind == "expert" else -1
        assert int(row["owner"]) == owner and int(row["latest"]) == start.index(last), "末到卡或共享卡不符"
        vals = dict(gap_ns=last, tail_ns=max(stop)-last, common_ns=min(stop)-last, finish_ns=max(stop)-min(stop))
        assert all(int(row[k]) == v for k, v in vals.items()), "时间差错误"
        if pos:
            groups.setdefault(("decode_" if token else "prefill_")+kind, []).append(row)
        if token and pos:
            page.append(start + stop + [int(row["overlap_ns"])])
    assert set(groups) == set(stats), "分组不符"
    for name, group in groups.items():
        s = stats[name]
        assert len(group) == s["count"] and s["negative"] == sum(int(r["common_ns"]) < 0 for r in group), "计数错误"
        assert s["owner_last"] == sum(r["latest"] == r["owner"] for r in group), "末到次数错误"
        for key, value in s["medians"].items():
            assert median(int(r[key]) for r in group) == value, "时间统计不符"
    return page


def model(suffix: str) -> dict:
    """背景：每个模型都做六组同进程对照和另起进程的独立对照。
    前因：只在进程内核对无法排除两次独立执行采用不同前缀。
    过程：交叉检查模型版本、分片报告、固定前缀及独立运行的对数概率摘要。
    后果：只返回独立测量中位数，保留同进程数据供检查偏移。
    """
    ref = read("final"+suffix+"/precision")
    joint = read("final"+suffix+"/timing")
    isolated = ("serial", "parallel", "both", "both_mc") if suffix == "35" else ("serial", "both_mc")
    scores, times = set(), {}
    for variant in ("all", *isolated):
        tag = "final"+suffix if variant == "all" else suffix+"-"+variant
        modes = MODES if variant == "all" else (variant,)
        info, timing = read(tag+"/precision"), read(tag+"/timing")
        assert info["library"] == read("micro/timing")["library"] and info["fusion"] == ref["fusion"], "二进制变更"
        assert info["reference"] == ref["reference"] and timing["forced_sha256"] == joint["forced_sha256"], "前缀变更"
        assert info["scalars_per_rank"] == 403603456 and info["tensors_per_rank"] == 252, "全层检查范围不符"
        assert info["cases"] == dict.fromkeys(modes, [{}, {}, {}, {}]), "全层或缓存不一致"
        assert all(len(info["sentinel_ms"][k]) == 3 for k in modes), "基线复测缺失"
        assert all(r["top1"] == 2048 and r["logp_equal"] for r in timing["samples"]), "生成词或概率改变"
        med = paired(timing["samples"], modes, 16, "total_ms")
        if variant != "all":
            scores.add(timing["logp_sha256"])
            times.update(med)
    assert len(scores) == 1, "独立运行的概率不一致"
    return times


def loop() -> dict:
    """背景：短测按同题、同宽、同训练版本配对。
    前因：采集器、设置和跳步会破坏时间比较。
    过程：先逐组核验真实更新和评测记录，再取各组都无需准备的批次。
    后果：保留评估及窗口能耗，单列稳态训练和采样。
    """
    data, metrics = {}, {}
    for tag in (*TRIALS, "long"):
        info = read(tag+"/summary")
        mesh = info["mesh"]
        assert mesh["fusion"] == "all" and mesh["train_norm"] and mesh["parallel_shared"] == (tag != "base"), "模式不符"
        assert mesh["decode_reduce"] == ("multicast" if tag in ("fast", "long") else "nccl"), "解码归约不符"
        power = table(tag+"/devices")
        data[tag], metrics[tag] = check_run(info, table(tag+"/steps"), table(tag+"/eval"), power, tag == "long")
        if tag == "long":
            continue
        steady = [r for r in power if r["phase"] == "steady"]
        assert sorted(int(r["gpu"]) for r in steady) == list(range(8)), "稳态卡数不符"
        for r in steady:
            assert r["batches"] == "28" and float(r["max_gap_ms"]) < 100, "稳态覆盖不足"
            assert math.isclose(float(r["mean_w"])*float(r["seconds"]), float(r["joules"])), "能耗计算错误"
        metrics[tag]["steady_kj"] = sum(float(r["joules"]) for r in steady)/1000
    pairs = read("paired")
    for phase, n in (("before", 1024), ("train", 2048), ("after", 1024)):
        for tag in TRIALS:
            digest = pairs[phase][tag]
            assert 0 <= digest["prefix"] <= digest["same"] <= digest["compared"] == n, "配对统计无效"
            equal = digest["sha256"] == pairs[phase]["base"]["sha256"]
            assert equal == (digest["same"] == n) and (equal or phase != "before"), "初始回答不符"
    common = []
    for group in zip(*(data[t] for t in TRIALS), strict=True):
        assert len({(r["questions_sha256"], r["width"], r["version"]) for r in group}) == 1, "配对不符"
        if all(r["updated"] == "True" and float(r["setup_ms"]) == 0 for r in group):
            common.append(group)
    assert [int(g[0]["batch"]) for g in common] == list(range(5, 33)), "稳态区间错误"
    for i, tag in enumerate(TRIALS):
        for key in ("decode_ms", "rollout_ms", "train_ms", "total_ms"):
            metrics[tag][key] = median(float(batch[i][key]) for batch in common)
    margins = [float(b[0]["total_ms"])-float(b[2]["total_ms"]) for b in common]
    metrics["paired"] = dict(faster=sum(x > 0 for x in margins), median_ms=median(margins))
    return metrics


def archive() -> None:
    """背景：原始报告、编译产物和训练问答保留在本机，公开清单按文件记录内容摘要。
    前因：只检查当前源码无法判断测量时用过哪一版动态库。
    过程：在清单中按方案找回五个分析报告、关键二进制和当次源码集合。
    后果：即使不下载压缩包也可检查索引是否覆盖当前声明的实验。
    """
    listing = (ROOT / "archive-files.sha256").read_text().splitlines()
    files = {k: h for h, k in (line.split("  ") for line in listing)}
    assert len(files) == len(listing), "私有索引重复"
    reports = {f"{t}/{r}.nsys-rep" for t in TAGS for r in ("trainer", "sampler", "sampler1", "sampler2", "sampler3")}
    assert {k for k in files if k.endswith(".nsys-rep")} == reports, "缺少原始时间线条目"
    for stage, item in read("tuning").items():
        assert files[f"lab/{stage}/peer_sum.so"] == item["library"], "编译版本错配"
    for tag in (*TRIALS, "long"):
        info = read(tag+"/summary")
        assert files[tag+"/batches.jsonl"] == info["batches_sha256"], "逐条回答摘要不符"
        prefix = tag+"/sources/"
        source = "".join(f"{files[k]}  {k[len(prefix):]}\n" for k in sorted(files) if k.startswith(prefix))
        assert hashlib.sha256(source.encode()).hexdigest() == info["sources_sha256"], "源码快照摘要不符"


def page(html: str, metrics: dict) -> None:
    """背景：离线页面同时展示采集器计时、独立八卡短测与长跑评估。
    前因：页面数据内嵌，人工改图时可与底表产生分歧。
    过程：从长表重新生成各阶段时间和两套评估范围，逐个核对页面的原始值。
    后果：选取任何一层或更新批次时，浏览器都使用同一份实测数值。
    """
    raw = html.split('id="series">')[1].split("</script>")[0]
    assert json.loads(raw) == [timeline(tag) for tag in TAGS], "网页与逐卡时间线不符"
    trials = json.loads(html.split('id="trials">')[1].split("</script>")[0])
    assert trials["energy"] == [metrics[tag]["steady_kj"] for tag in TRIALS], "稳态能耗不符"
    for tag, records in zip(TRIALS, trials["short"], strict=True):
        for row, values in zip(table(tag+"/steps")[4:], records, strict=True):
            times = [float(row[k+"_ms"]) for k in ("rollout", "judge", "train", "refresh", "verify", "total")]
            times[4] += float(row["repack_ms"])
            assert times == values, "整步耗时不符"
    assert trials["long"]["count"] == metrics["long"]["steps"], "训练批数不符"
    for scope in ("all", "novel"):
        items = [r for r in table("long/eval") if r["subset"] == scope]
        expected = [[int(r[k]) for k in ("version", "correct", "total")] for r in items]
        assert trials["long"][scope] == expected, "评估分数不符"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请保留断言")
    hashes = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        hashes[name] = digest
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in ROOT.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
    assert files == hashes, "公开证据摘要或文件列表不符"
    archive()
    metrics = loop()
    page((ROOT.parent / "timeline.html").read_text(), metrics)
    print(json.dumps(dict(us=kernels(), q35=model("35"), q36=model("36"), loop=metrics), allow_nan=False))
