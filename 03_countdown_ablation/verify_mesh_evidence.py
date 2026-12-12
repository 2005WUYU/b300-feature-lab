"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：公开证据保留逐批指标、前向对照、空专家反向、能耗和两组时间线。
前因：只看平均分无法排除跳步计数重复、未配对的计时或把采集开销算作加速。
过程：先校验公开文件摘要，再逐条检查版本、总时长、通信字节和核次数。
后果：仅需Python标准库，原始题目、回答和时间线不必公开。
"""

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).parent / "profiling/2026-12-12-mesh/evidence"
SHARD = 17372518816


def loop(tag: str) -> tuple:
    """背景：同分批仍有推理、前向和通信，真实更新次数却不变。
    前因：只从最终版本推断训练批数会低估整轮成本。
    过程：逐行核实批次、题目类型计数、策略版本及各部分时长，交叉比对最终评估。
    后果：返回全部步骤，供三种回答长度的共同批次核验。
    """
    info = json.loads((ROOT / tag / "summary.json").read_text())
    assert info["completed"] and info["ipc_verified"] and info["prefill_mode"] == "shared", "运行不完整"
    assert info["seed"] == 2026 and info["width"] == 64 and info["projections"] == "off", "运行规格不符"
    with (ROOT / tag / "steps.csv").open() as f:
        rows = list(csv.DictReader(f))
    state = 0
    for i, r in enumerate(rows, 1):
        assert int(r["batch"]) == i and int(r["version"]) == state, "版本或批次断裂"
        assert int(r["zero"]) + int(r["legal_wrong"]) + int(r["correct"]) == 64, "奖励计数错误"
        changed = int(r["varied"]) > 0
        assert r["updated"] == str(changed), "同分跳步错误"
        state += int(changed)
        assert int(r["optimizer_step"]) == state and 0 < int(r["active"]) <= 64 * info["generated"], "更新或有效词数不符"
        parts = ("rollout", "judge", "train", "refresh", "verify", "repack")
        cost = sum(float(r[k + "_ms"]) for k in parts)
        assert abs(cost - float(r["total_ms"])) < 0.001, "逐批时长拆分不符"
        assert math.isfinite(float(r["loss"])) and math.isfinite(float(r["drift_max"])), "出现非有限训练结果"
    assert len(rows) == info["steps"] and state == info["updates"], "更新累计不符"
    if tag in ("long", "direct", "hybrid"):
        assert info["shard_bytes"] == SHARD and info["mesh"].get("direct_ipc", False) == (tag != "long"), "传输方式偏差"
        replica = info["mesh"]["end_replicas"]
        assert replica["tp4"]["tensors"] == 171 and replica["kv2"]["tensors"] == 20, "复制权重未核验"
    if tag != "direct":
        with (ROOT / tag / "eval.csv").open() as f:
            tests = list(csv.DictReader(f))
        assert len(tests) == len(info["evaluation"]) * 2, "评估点缺失"
        if tag == "long":
            assert [v["version"] for v in info["evaluation"].values()] == [0, 100, 200, 300], "四个评估点缺失"
        initial = {}
        for r in tests:
            group = r["subset"]
            meta = info["evaluation"][r["phase"]]
            assert int(r["version"]) == meta["version"] and int(r["total"]) == {"all": 1024, "novel": 917}[group], "评估口径错误"
            correct = int(r["correct"])
            assert correct == meta["correct" if group == "all" else "novel_correct"], "重判与汇总不一致"
            initial.setdefault(group, correct)
            assert initial[group] + int(r["gained"]) - int(r["lost"]) == correct, "增减题数不符"
    return rows, info


def precision() -> dict:
    """背景：硬件残差归约改变舍入，路由器替换要求更严格。
    前因：只查胜出词会掩盖数千万分数上的潜在差距。
    过程：核对每个位置的全词表元素、两类缓存对照和四个专家分片的梯度误差。
    后果：保留整模未消除的偏差，禁止把Warp等价扩展到所有计算路径。
    """
    result = {}
    for n in ("35", "36"):
        data = json.loads((ROOT / f"ctrl{n}.json").read_text())
        assert data["shard_bytes"] == SHARD and data["tensors"] == 573, "分片容量错误"
        assert len(data["controls"]) == 3 and all(len(v) == 4 for v in data["controls"].values()), "缺缓存对照"
        for mode in ("native_topk", "warp", "mc"):
            path = data["results"][mode]
            assert len(path["layers"]) == 41 and path["layers"][0]["different"] == 0, "缺层或嵌入不同"
            assert len(path["predictions"]) == len(path["vs_cached"]) == len(path["vs_tp4"]) == 4, "强制前缀数错误"
            assert all(math.isfinite(r["kl"]) for r in path["predictions"]), "分布异常"
        warp = data["results"]["warp"]
        assert all(r["different"] == 0 for r in warp["vs_tp4"]), "替换Top8改变分数"
        result[n] = sum(r["top1"] for r in warp["predictions"])
    grads = json.loads((ROOT / "grad.json").read_text())
    assert sorted((r["rank"], r["rows"]) for r in grads) == [(i, n) for i in range(4) for n in (23, 257)], "梯度对照缺配置"
    assert any(row["empty"] for row in grads), "未覆盖空段"
    result["worst_gradient"] = max(v for r in grads for v in r["relative"].values())
    assert result["worst_gradient"] < 0.02, "专家误差超界"
    return result


def timings() -> dict:
    """背景：叠加原生Top8、Warp和多播时，每次应只改变对应的因素。
    前因：把时间线的GPU核耗时相加会重复计时，未配对的比较还会受样本影响。
    过程：按轮配对、核对图输出和两笔分析器记录中的传输次数，另查NVML窗口。
    后果：输出独立计时和仪器证据，可复核原始汇总。
    """
    report = json.loads((ROOT / "time35.json").read_text())
    samples = report["samples"]
    modes = ("native", "warp", "prefill_mc", "all_mc")
    assert len(samples) == 48 and all(r["total_ms"] > 0 for r in samples), "缺整模计时"
    totals = {}
    for m in modes:
        rows = [r for r in samples if r["mode"] == m]
        assert [r["round"] for r in rows] == list(range(1, 13)), "模式缺轮次"
        for i in (0, 16, 32):
            order = [r["mode"] for r in samples[i:i + 16]]
            assert all(sorted(order[j::4]) == sorted(modes) for j in range(4)), "四个顺位未轮转"
        if m in ("native", "warp"):
            assert all(r["top1"] == 2048 for r in rows), "贪心词改变"
        totals[m] = statistics.median(r["total_ms"] for r in rows)
    for tag in ("stagedTrace", "directTrace"):
        tr = json.loads((ROOT / f"{tag}.json").read_text())
        assert tr["mesh"]["direct_ipc"] == (tag == "directTrace") and tr["step"] == 5, "时间线参数偏差"
        counts = tr["sampler"]["rollout"]["counts"]
        assert all(counts[k] == 1280 for k in ("select_ep8", "histogram", "place", "dispatch", "activate", "combine")), "采样专家节点缺失"
        train = tr["trainer"]["train"]["counts"]
        assert train["histogram"] == train["place"] == train["gatherTopK"] == 40, "训练层数错误"
        assert counts["grouped_1sm"] == 2480 and counts["grouped_2sm"] == 80 and counts["grouped_setup"] == 2560, "采样乘法计数偏差"
        assert train["grouped_2sm"] == train["grouped_setup"] == 240, "训练乘法计数偏差"
        for role, phase in (("sampler", "rollout"), ("trainer", "train")):
            op = tr[role][phase]
            grouped = list(op["grouped"].values())
            assert sum(r["count"] for r in grouped) == op["counts"]["grouped_setup"], "指针准备与实际乘法不符"
            for g in grouped:
                assert ("2x1SM" in g["mma"]) == ("2SM" in g["tma"]) and g["cluster_x"] == 2, "MMA与TMA符号不匹配"
        for role in ("sampler", "trainer"):
            transfers = sum(n for _, size, n in tr[role]["ipc"]["copies"] if size == SHARD)
            assert transfers == int(role == "sampler" or tag == "stagedTrace"), "权重复制次数错误"
    with (ROOT / "long/devices.csv").open() as file:
        power = [r for r in csv.DictReader(file) if r["phase"] == "window"]
    assert sorted(int(r["gpu"]) for r in power) == list(range(8)), "缺少设备记录"
    for r in power:
        assert abs(float(r["mean_w"]) * float(r["seconds"]) - float(r["joules"])) < 1e-5, "能量与窗口不符"
    totals["window_kwh"] = sum(float(r["joules"]) for r in power) / 3600000
    return totals


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请保留断言")
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, f"{name}摘要不符"
    lengths = json.loads((ROOT / "lengths.json").read_text())
    assert lengths["completed"] == {"32": 1, "40": 223, "48": 225, "56": 278, "64": 278, "96": 278}, "完成位置统计错误"
    groups = []
    for limit in (32, 64, 96):
        group, meta = loop(f"e{limit}")
        assert meta["generated"] == limit and meta["equations"], "回答长度或提示不匹配"
        stats = lengths["observed"][str(limit)]
        assert stats["prefix"] == 1024 and stats["correct"] == meta["evaluation"]["before"]["correct"], "前缀核验失败"
        groups.append(group)
    common = []
    for batch in zip(*groups, strict=True):
        assert len({r["questions_sha256"] for r in batch}) == 1, "长度对照未配对"
        if all(r["updated"] == "True" and float(r["setup_ms"]) == 0 for r in batch):
            common.append(batch)
    means = [statistics.mean(float(batch[i]["total_ms"]) for batch in common) for i in range(3)]
    train, summary = loop("long")
    html = (ROOT.parent / "report.html").read_text()
    payload = json.loads(html.split("const {steps,tests}=", 1)[1].split(",el=id=>", 1)[0])
    fields = ("version", "optimizer_step", "varied", "correct", "legal_wrong", "active", "drift_mean", "prefill_ms", "decode_ms",
              "rollout_ms", "judge_ms", "train_ms", "refresh_ms", "verify_ms", "total_ms", "setup_ms")
    assert payload["steps"] == [[round(float(r[k]), 5) for k in fields] for r in train], "回放步数据与逐批证据不符"
    with (ROOT / "long/eval.csv").open() as f:
        assert payload["tests"] == list(csv.DictReader(f)), "回放评估数据不符"
    hybrid, rerun = loop("hybrid")
    assert rerun["mesh"]["transport"] == "hybrid" and len(hybrid) == 16, "缺多播短轮"
    direct, test = loop("direct")
    with (ROOT / "hybrid/devices.csv").open() as f:
        parallel = [float(r["hz"]) for r in csv.DictReader(f) if r["phase"] == "window"]
    assert len(parallel) == 8 and min(parallel) > 19, "并行NVML未达预期"
    pairs = test["ipc_pairs_ms"]
    assert len(pairs) == 20 and all(min(r.values()) > 0 for r in pairs), "IPC交替计时错误"
    ipc = {k: statistics.median(r[k] for r in pairs) for k in pairs[0]}
    print(json.dumps(dict(precision=precision(), timings=timings(), ipc=ipc, paired_means=means,
                          batches=len(train), updates=summary["updates"]), indent=2))
