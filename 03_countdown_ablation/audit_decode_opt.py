"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：35B采样要分清单词图、预填充图、自由采样训练和固定输入推理。
前因：NVTX的完整采样窗包含非解码操作，单看核短名也无法隔离注意力内部的逐元素核。
过程：由图编号取31步，逐层核对旋转到输出投影的序列，复核配对批次与同前缀数值。
后果：无需GPU即可从原始计时、逐张量统计和两卡SQLite重建汇总。
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3
from statistics import mean, median

from audit_train_opt import steady, trace


def device_code(folder: Path) -> dict:
    """背景：不同分片有不同的寄存器压力。前因：单看CUDA向量类型无法证明机器码访问宽度。
    过程：解析真实架构、全部模板的寄存器数、栈和宽读写。后果：若有局部溢出则停止。
    """
    result = {}
    for name in ("decode_delta", "decode_attn", "decode_ab"):
        text = (folder/f"{name}.sass").read_text()
        log = (folder/f"{name}.ptxas.log").read_text()
        assert set(re.findall(r"arch = (\w+)", text)) == {"sm_103a"}, "需要本机机器码"
        regs = re.findall(r"Used (\d+) registers", log)
        no_spill = "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
        assert len(regs) == sum(line.strip() == no_spill for line in log.splitlines()) == text.count("Function : ") > 0, "寄存器溢出或核数异常"
        ops = ("LDG.E.ENL2.256", "STG.E.ENL2.256", "MUFU.EX2")
        counts = {chunk.partition("\n")[0]: [chunk.count(op) for op in ops] for chunk in text.split("Function : ")[1:]}
        assert any(row[0] for row in counts.values()), "未找到256位读取"
        result[name] = dict(regs=regs, ops=ops, counts=counts)
    return result


def summary(rows: list) -> dict:
    """背景：发射计数与核累计时间是两种量。前因：同一算子可能被拆为多个核。
    过程：保存精确纳秒及每次核的均值。后果：可按实际层数另算层时延。
    """
    ns = sum(row[1]-row[0] for row in rows)
    return dict(count=len(rows), ns=ns, us=ns/1000/max(len(rows), 1))


def attention(rows: list, fused: bool) -> dict:
    """背景：每次完整注意力在head_phase后写KV，在parallel_sum前先做输出投影。
    前因：通用短名会在解码的其它位置重复出现。
    过程：逐层截取同一条流上的完整区间，单列去掉首尾投影边界后的内核。
    后果：可区分28个核的统计口径与实际被替换的26个核。
    """
    blocks, core = [], []
    for index, row in enumerate(rows):
        if row[2] != "head_phase":
            continue
        group = rows[index:index+30]
        end = next(i for i, r in enumerate(group) if r[2] == "parallel_sum")
        assert end == (4 if fused else 28) and group[end-1][2].startswith("nvjet_"), "注意力投影边界变化"
        assert len({r[3] for r in group[:end]}) == 1, "注意力区间混入其它流的核"
        blocks.extend(group[:end])
        core.extend(group[1:end-1])
    assert len(blocks) == (4 if fused else 28)*310, "完整注意力层数异常"
    size = 2 if fused else 26
    slots = [summary(core[p::size]) for p in range(size)]
    assert all(item["count"] == 310 for item in slots), "存在层内核缺失"
    assert all(len({item[2] for item in core[p::size]}) == 1 for p in range(size)), "同一槽位的核符号改变"
    return dict(blocks=summary(blocks), core=summary(core), ops=Counter(r[2] for r in core), slots=slots,
                first=[(r[2], r[1]-r[0]) for r in blocks[:4 if fused else 28]])


def linear(rows: list, fused: bool) -> dict:
    """背景：每步30次线性注意力，递推之前还要做卷积和小投影。
    前因：输出门投影仅调整了顺序，须从融合收益中排除。
    过程：逐层按卷积与跨卡求和划界，分离小投影和递推的执行核。
    后果：单列原版V连续化与投影开销，D2D拷贝仍由复制表计算。
    """
    projections, recurrent, boundaries, spans = [], [], [], []
    for index, row in enumerate(rows):
        if row[2] != "causal_conv1d_update_kernel":
            continue
        group = rows[index:index+12]
        end = next(i for i, r in enumerate(group) if r[2] == "parallel_sum")
        assert end == (5 if fused else 11) and group[end-1][2].startswith("nvjet_"), "线性门控投影边界变化"
        assert len({r[3] for r in group[:end]}) == 1, "递推区间混入其它流的核"
        ab = group[1:2] if fused else group[1:5]
        core = group[3:4] if fused else group[5:8]+group[9:10]
        if fused:
            assert ab[0][2] == "decode_ab_kernel" and core[0][2] == "decode_delta_kernel", "解码核顺序改变"
        else:
            assert ab[1][2] == ab[3][2] == "splitKreduce_kernel", "小投影路径改变"
            assert core[0][2] == "delta_gates" and core[3][2] == "layer_norm_gated_fwd_kernel", "门控边界改变"
        projections.extend(ab)
        recurrent.extend(core)
        boundaries.extend(group[:end])
        spans.append(group[end-1][1]-row[0])
    assert len(spans) == 930, "线性注意力层数不符"
    return dict(projections=summary(projections), recurrent=summary(recurrent), blocks=summary(boundaries),
                spans_ns=sum(spans), ops={op: summary([r for r in recurrent if r[2] == op])
                                         for op in sorted({r[2] for r in recurrent})})


def sampler(path: Path, fused: bool, width: int) -> dict:
    """背景：单步解码会重放31次同一张图。前因：预填充也会执行门控与完整注意力。
    过程：按旋转核计数定位解码图，按设备时间窗查32MiB的D2D拷贝，单列核时长。
    后果：只按必要的状态读写和有效KV读取报告等效带宽，不将其解释为物理计数器。
    """
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    left, right = db.execute("select start,end from NVTX_EVENTS where text='rollout'").fetchone()
    full = list(db.execute("""select k.start,k.end,s.value,k.streamId,k.graphId from CUPTI_ACTIVITY_KIND_KERNEL k
           join StringIds s on k.shortName=s.id where k.start>=? and k.end<=? order by k.start""", (left, right)))
    graphs = Counter(r[4] for r in full if r[2] == "head_phase")
    graph, repeats = graphs.most_common(1)[0]
    assert graph and repeats == 310 and sum(graphs.values()) == 320, "解码图或预填充计数错误"
    rows = [r for r in full if r[4] == graph]
    a, b = rows[0][0], max(r[1] for r in rows)
    copies = list(db.execute("""select start,end from CUPTI_ACTIVITY_KIND_MEMCPY
         where copyKind=8 and bytes=33554432 and start>=? and end<=?""", (a, b)))
    db.close()
    assert len(copies) == (0 if fused else 930), "状态复制数不符"
    attn = attention(rows, fused)
    ops = {op: summary([r for r in rows if r[2] == op]) for op in sorted({r[2] for r in rows})}
    record = dict(rollout_ns=right-left, rollout_count=len(full), graph=graph, decode_ns=b-a,
                  count=len(rows), state_copy=summary(copies), attention=attn, linear=linear(rows, fused), ops=ops)
    if fused:
        assert attn["ops"] == {"decode_attn_kernel": 310, "decode_combine_kernel": 310}, "仍有通用注意力"
        for key in ("decode_ab_kernel", "decode_delta_kernel"):
            assert ops[key]["count"] == 930, "线性注意力发射不完整"
        kv = 64*(width+16)*256*2*2
        rates = dict(state=2*2**25/1000/ops["decode_delta_kernel"]["us"],
                     kv=kv/1000/ops["decode_attn_kernel"]["us"], kv_combined=kv*310/attn["core"]["ns"])
        assert all(0 < speed <= 6100 for speed in rates.values()), "等效带宽异常"
        record.update(gb_s=rates, sol_pct={k: v/61 for k, v in rates.items()})
    return record


def state_summary(folder: Path, prefix: str, count: int) -> dict:
    """背景：252张量的短回放与1456张量的长回放各含一份最终缓存。
    前因：各分片的词表和状态不同。过程：逐卡核对提示位差并合并平方和。
    后果：统计会包含四份复制的隐藏状态和四份不同的本地词表。
    """
    states = []
    for rank in range(4):
        data = json.loads((folder/f"{prefix}-{rank}.json").read_text())
        assert len(data) == count, "缺失分片状态"
        assert all(not v["bit_diff"] for k, v in data.items() if k.startswith(("layer.0.", "hidden.0", "logits.0"))), "提示输出改变"
        states.extend(data.values())
    total = {key: sum(s[key] for s in states) for key in ("bit_diff", "elements", "err_sq", "ref_sq")}
    total.update(max_abs=max(s["max_abs"] for s in states), max_rel=max(s["rel_l2"] for s in states),
                 rel_l2=(total["err_sq"]/total["ref_sq"])**0.5, changed=sum(s["bit_diff"]>0 for s in states))
    return total


def model(folder: Path, baseline: dict) -> dict:
    """背景：固定前缀有2048个预测，状态另按每卡252个张量复查。
    前因：平均逐张量相对误差会改变小张量权重。
    过程：汇总各卡平方和及最大绝对差，逐位置重算胜出词匹配数。
    后果：保留每步的命中和概率误差，不用全局均值掩盖分叉。
    """
    result = json.loads((folder/"timing.json").read_text())
    assert result["forced_sha256"] == baseline["forced_sha256"], "前缀不一致"
    assert len(result["samples_ms"]) == 16 and len(result["steps"]) == 32, "缺少回放时间或逐步记录"
    hits = [sum(x == y for x, y in zip(a, b, strict=True))
            for a, b in zip(result["words"], baseline["words"], strict=True)]
    assert hits == [s["top1"] for s in result["steps"]] and hits[0] == 64, "逐步命中数或预填充异常"
    assert sum(hits) == result["top1"], "匹配数错误"
    total = state_summary(folder, "states", 252)
    if not result["flags"]:
        assert not total["bit_diff"] and sum(hits) == 2048 and not result["max_abs"], "参考不稳定"
    keys = ("medians_ms", "flags", "top1", "steps", "max_abs", "rel_l2", "matched_max")
    details = {k: result[k] for k in keys}
    details["states"] = total
    if (folder/"distribution.json").exists():
        long = json.loads((folder/"distribution.json").read_text())
        assert [s["top1"] for s in long["steps"]] == hits, "全词表与原始预测不符"
        details["long"] = state_summary(folder, "long", 1456)
        details["distribution"] = {k: v for k, v in long.items() if k != "steps"}
    return details


def compare(root: Path, names: list[str]) -> dict:
    """背景：八卡稳态对照需要相同批序与更新。前因：预热、跳步或速率采样界限不同会影响解释。
    过程：复用训练审计的配对规则和能量积分，补齐预填充与解码时间。
    后果：各项保留均值和中位数，能耗来自同一段28批。
    """
    results = {}
    alignment = None
    for name in names:
        folder = root/name
        pair, row = steady(folder)
        assert alignment is None or pair == alignment, "题目、宽度或版本未配对"
        alignment = pair
        metadata = json.loads((folder/"summary.json").read_text())
        assert metadata["model"] == "Qwen/Qwen3.5-35B-A3B-Base" and metadata["prefill_mode"] == "shared", "模型或提示不同"
        assert metadata["seed"] == 2026 and metadata["learning_rate"] == 2e-7, "种子或学习率不同"
        mesh = metadata["mesh"]
        keys = ("fast_optim", "fast_moe", "train_norm", "parallel_shared", "direct_ipc")
        assert all(mesh[k] for k in keys) and mesh["fusion"] == "all" and mesh["decode_reduce"] == "multicast", "V1配置不符"
        replicas = mesh["end_replicas"]
        assert replicas["tp4"]["tensors"] == 171 and replicas["kv2"]["tensors"] == 20, "副本检查不完整"
        variant = name.partition("_r2")[0].partition("_r3")[0]
        delta = variant in ("v2_delta", "v2_both", "v2_all")
        attn = variant in ("v2_attn", "v2_both", "v2_all")
        assert mesh.get("decode_delta", "off") == ("warp8" if delta else "off"), "递推开关错误"
        assert mesh.get("decode_attn", "off") == ("split2" if attn else "off"), "注意力开关错误"
        assert mesh.get("decode_ab_fuse", False) == (variant in ("v2_ab", "v2_all")), "小投影开关错误"
        batches = [json.loads(line) for line in (folder/"batches.jsonl").read_text().splitlines()]
        for key in ("prefill_ms", "decode_ms"):
            values = [r[key] for r in batches[4:]]
            row["means"][key], row["medians"][key] = mean(values), median(values)
        row.update(j_per_step=row["total_joules"]/28, peak_gib=max(dev["peak_gib"] for dev in row["devices"]))
        if name == "v1_repeat":
            baseline = batches
        if name.startswith("v2") and "v1_repeat" in results:
            row["paired"] = {}
            for metric in ("decode_ms", "rollout_ms", "total_ms"):
                gain = [b[metric]-c[metric] for b, c in zip(baseline[4:], batches[4:], strict=True)]
                row["paired"][metric] = dict(faster=sum(x > 0 for x in gain), delta_ms=median(gain), raw_ms=gain)
            row["first_text_differences"] = sum(a["text"] != b["text"] for a, b in
                                               zip(baseline[0]["items"], batches[0]["items"], strict=True))
        results[name] = row
    return results


def validate(root: Path, stats: dict) -> dict:
    """背景：单项试验与归档验收共享离线入口。前因：目录缺少某一轮时局部计算仍可能成功。
    过程：核对六个候选、两套权重、复测轮次、全部原始微测与追踪文件。
    后果：完整模式拒绝缺证据的目录，保留每个重复样本的稳态汇总。
    """
    for model_name in ("35", "36"):
        for plan in ("base", "attn", "delta", "ab", "both", "all"):
            info = stats["four"][f"{model_name}-{plan}"]
            assert plan == "base" or ("distribution" in info and "long" in info), "缺少逐步词表复核"
        links = json.loads((root/f"links-{model_name}"/"precision.json").read_text())
        assert links["tensors_per_rank"] == 252 and links["cases"]["both_mc"] == [{}, {}, {}, {}], "通信复核未通过"
        assert links["decode"] == stats["four"][f"{model_name}-all"]["flags"], "通信复核开关不一致"
    runs = {"v1_repeat", "v2_delta", "v2_attn", "v2_both", "v2_all", "v2_ab", "v2_all_r2", "v2_both_r2", "v2_all_r3"}
    assert runs.issubset(stats["eight"]), "缺少八卡独立进程"
    assert {"trace-base", "trace-v2"}.issubset(stats["traces"]), "缺少时间线"
    for name in stats["traces"]:
        for role in ("sampler", "trainer"):
            assert (root/name/f"{role}.nsys-rep").stat().st_size > 0, "原始报告为空"
    micro = root/"micro"
    attention_test = json.loads((micro/"attn.json").read_text())
    for plan, cases in attention_test["accuracy"].items():
        assert len(cases) == 9 and all(v["rel_l2"] < 0.002 and v["max_abs"] < 0.01 for v in cases.values()), "注意力精度错误"
        for row in attention_test["us_per_layer"].values():
            assert len(row["samples"][plan]) == 12, "注意力交错样本缺失"
            assert round(median(row["samples"][plan]), 3) == row["medians"][plan], "注意力计时不符"
    for mode in ("delta", "delta-v1"):
        data = json.loads((micro/f"{mode}.json").read_text())
        assert data.get("v1", False) == (mode == "delta-v1"), "门控基准开关不一致"
        assert len(data["accuracy"]) == 4, "缺少递推精度检查"
        for r in data["accuracy"]:
            assert max(r["out_l2"], r["state_l2"]) < 0.001 and max(r["out_max"], r["state_max"]) < 0.002, "递推误差超限"
        for key, values in data["bench"]["samples"].items():
            assert len(values) == 24 and round(median(values), 3) == data["bench"]["medians"][key]["median_us"], "递推计时不符"
    for row in json.loads((micro/"ab.json").read_text()).values():
        assert len(row["samples"]) == 40 and median(row["samples"]) == row["median_us"], "小投影原始计时不符"
    pooled = {}
    for base, names in (("both", ("v2_both", "v2_both_r2")), ("all", ("v2_all", "v2_all_r2", "v2_all_r3"))):
        records = []
        for name in names:
            records.extend(json.loads(s) for s in (root/name/"batches.jsonl").read_text().splitlines()[4:])
        keys = ("prefill_ms", "decode_ms", "rollout_ms", "train_ms", "refresh_ms", "total_ms")
        pooled[base] = dict(samples=len(records), medians={k: median(r[k] for r in records) for k in keys},
                            means={k: mean(r[k] for r in records) for k in keys},
                            j_per_step=mean(stats["eight"][name]["j_per_step"] for name in names))
    independent = []
    for name in ("v2_all", "v2_all_r3"):
        independent.extend(json.loads(s) for s in (root/name/"batches.jsonl").read_text().splitlines()[4:])
    pooled["first_third"] = dict(samples=len(independent), medians={k: median(r[k] for r in independent) for k in keys})
    return pooled


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--complete", action="store_true", help="要求完整证据并复算多轮统计")
    args = parser.parse_args()
    root = args.root
    result = dict(sass=device_code(root/"lib"), four={}, traces={})
    for path in sorted((root/"four").glob("*/timing.json")):
        base = root/"four"/(path.parent.name[:2]+"-base")/"timing.json"
        result["four"][path.parent.name] = model(path.parent, json.loads(base.read_text()))
    for path in sorted(root.glob("trace-*/sampler.sqlite")):
        info = json.loads((path.parent/"trace.json").read_text())
        assert info["step"] == 5, "未采集第5批"
        sample = sampler(path, path.parent.name == "trace-v2", info["width"])
        result["traces"][path.parent.name] = dict(sampler=sample, trainer=trace(path.parent/"trainer.sqlite"))
    result["eight"] = compare(root, sorted(p.parent.name for p in root.glob("v[12]_*/steps.csv")))
    if args.complete:
        result["pooled"] = validate(root, result)
    print(json.dumps(result, indent=2, allow_nan=False))
