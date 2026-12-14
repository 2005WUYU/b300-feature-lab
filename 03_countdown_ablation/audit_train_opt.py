"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：35B训练有4段异步发射，阶段NVTX边界由CPU记录。
前因：按CPU边界直接截断GPU核会将反向末段计入梯度准备。
过程：按发射关联号分组，独立计算核并集、跨流重叠及主机同步总时长。
后果：不把重叠的累计时长当墙钟，独立核对无分析器的逐步记录。
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sqlite3
from statistics import mean, median

from audit_links import concurrent
from audit_mesh import segment

KEYS = ("train_ms", "rollout_ms", "refresh_ms", "judge_ms", "verify_ms", "total_ms")
OPS = ("ordered_merge", "AllReduce", "indexFuncLargeIndex", "gatherTopK", "multi_tensor_apply_kernel", "combine_bwd", "activate_bwd",
       "dispatch_bwd", "select_ep8", "norm_sq", "pack_grad", "adam_wire", "histogram", "place", "dispatch",
       "combine", "activate", "device_kernel", "NormTwoOps", "direct_copy", "bfloat16_copy")


def sass(folder: Path) -> dict:
    """背景：通过参数表取指针曾生成两次通用128位加载。
    前因：编译成功不能说明实际使用了256位读写。
    过程：按函数提取宽访问指令地址及后向分支，另查不支持的矩阵和双精度指令。
    后果：静态命中和实测发射数分别保存，展开代码不虚构循环。
    """
    results = {}
    for file in ("optim_b300", "ep_grad", "ep_route", "multimem"):
        text = (folder/f"{file}.sass").read_text()
        assert set(re.findall(r"arch = (\w+)", text)) == {"sm_103a"}, "非本机机器码"
        for section in text.split("Function : ")[1:]:
            symbol = section.partition("\n")[0].strip()
            lines = re.findall(r"/\*([0-9a-f]+)\*/\s+([^;]+);", section)
            loops = []
            ops = Counter()
            wide = {}
            for addr, command in lines:
                pc = int(addr, 16)
                op = re.split(r"\s+", command.strip())[0]
                if op.startswith("@"):
                    op = re.split(r"\s+", command.strip())[1]
                ops[op] += 1
                if op in ("LDG.E.ENL2.256", "STG.E.ENL2.256"):
                    wide[addr] = op
                jump = re.search(r"BRA 0x([0-9a-f]+)", command)
                if jump and int(jump[1], 16) < pc:
                    loops.append([int(jump[1], 16), pc])
            inside = Counter(op for a, op in wide.items() if any(lo <= int(a,16) <= hi for lo, hi in loops))
            bad = {k: n for k, n in ops.items() if k.startswith(("HGMMA","IMMA","DMMA","DADD","DMUL","DFMA"))}
            assert not bad, "发现禁用计算指令"
            atomic = sum(n for k, n in ops.items() if k.startswith(("ATOM", "RED.")))
            if file == "ep_grad":
                assert not atomic and wide, "路由梯度必须无原子并命中宽访存"
            if "adam_wire" in symbol:
                assert len(inside) == 2, "更新循环未命中宽读写"
            if "norm_sq" in symbol:
                assert inside["LDG.E.ENL2.256"], "梯度检查循环未命中宽读取"
            results[symbol] = dict(file=file, wide=wide, loop_hits=inside, back_edges=loops, forbidden=bad,
                                   atomics=atomic, multimem=sum(n for k,n in ops.items() if k.startswith("LDGMC")))
    return results


def kernel_stats(rows: list, calls: list, span: tuple) -> dict:
    """背景：同一张卡可同时执行多条流。前因：直接累加会重复计时。
    过程：从左至右合并核区间，主机同步独立统计，按短名归并核。
    后果：保留通信算法名称与绝对起止时间，便于重算阶段边界。
    """
    counts, ns = Counter(), Counter()
    right, union = 0, 0
    for a, b, op, stream, launch in rows:
        union += max(0, b-max(a, right))
        right = max(right, b)
        counts[op] += 1
        ns[op] += b-a
        if "AllReduce" in op:
            counts["AllReduce"] += 1
            ns["AllReduce"] += b-a
    sync = [b-a for a, b, op in calls if "cudaStreamSynchronize" in op]
    events = [r[:4] for r in rows]
    ops = sorted(set(OPS) | {op for op in counts if "AllReduce" in op})
    return dict(cpu_ms=(span[1]-span[0])/1e6, kernel_span_ms=(right-rows[0][0])/1e6,
                first_ns=rows[0][0], last_ns=right, kernels=len(rows), union_ms=union/1e6,
                multi_stream_ms=concurrent(events)/1e6, sync_count=len(sync), sync_cpu_ms=sum(sync)/1e6,
                ops={k: [counts[k], ns[k]/1e6] for k in ops},
                streams=dict(Counter(r[3] for r in rows)))


def trace(path: Path) -> dict:
    """背景：第5批在训练卡上仅采集一次。
    前因：旧时间线只有train，新时间线增加4个嵌套区间。
    过程：先在完整train内按设备时间取核，再按关联的运行时调用归属各段。
    后果：按上一段末核切分连续时间，另列返回统计值所用区间外核。
    """
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    windows = {k: (a, b) for k, a, b in db.execute(
        "select text,start,end from NVTX_EVENTS where text in ('train','P1','P2','P3','P4')")}
    left, right = windows["train"]
    # 通用逐元素核共用短名，按完整符号区分准备阶段的升精度和写回阶段的降精度。
    rows = list(db.execute("""select k.start,k.end,case
       when instr(d.value,'NormTwoOps') then 'NormTwoOps'
       when instr(d.value,'direct_copy_kernel_cuda') then 'direct_copy'
       when instr(d.value,'bfloat16_copy_kernel_cuda') then 'bfloat16_copy'
       else s.value end,k.streamId,r.start
       from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id
       join StringIds d on k.demangledName=d.id
       left join CUPTI_ACTIVITY_KIND_RUNTIME r using(correlationId)
       where k.start>=? and k.end<=? order by k.start""", (left, right)))
    calls = list(db.execute("""select r.start,r.end,s.value from CUPTI_ACTIVITY_KIND_RUNTIME r
        join StringIds s on r.nameId=s.id where r.start>=? and r.end<=?""", (left, right)))
    db.close()
    stats = kernel_stats(rows, calls, (left, right))
    stats["idle_ms"] = stats["cpu_ms"]-stats["union_ms"]
    if "P1" not in windows:
        return stats
    stages, cursor = {}, left
    for name in ("P1", "P2", "P3", "P4"):
        a, b = windows[name]
        selected = [r for r in rows if a <= r[4] < b]
        group = [r for r in calls if a <= r[0] < b]
        block = kernel_stats(selected, group, (a, b))
        boundary = right if name == "P4" else block["last_ns"]
        block["wall_ms"] = (boundary-cursor)/1e6
        cursor = boundary
        stages[name] = block
    extra = [r for r in rows if not any(windows[p][0] <= r[4] < windows[p][1] for p in stages)]
    stats["outside"] = dict(Counter(r[2] for r in extra))
    assert len(extra)+sum(v["kernels"] for v in stages.values()) == len(rows), "核发射归属重复"
    return dict(stats, stages=stages)


def steady(folder: Path) -> tuple:
    """背景：前4批为4种提示宽度初始化，稳态采用后28批。
    前因：全同分跳过反向会改变训练耗时，显存峰值又包含框架之外的导出区。
    过程：核对每批题目和实际更新，按首末单调时间截取八卡NVML样本。
    后果：框架峰值与设备采样峰值分列，裸时延和功率按共同窗口报告。
    """
    summary = json.loads((folder/"summary.json").read_text())
    with (folder/"steps.csv").open() as stream:
        table = list(csv.DictReader(stream))
    raw = [json.loads(line) for line in (folder/"batches.jsonl").read_text().splitlines()]
    assert summary["completed"] and summary["ipc_verified"], "训练或IPC核验不完整"
    assert len(raw) == len(table) == summary["updates"] == 32, "需要32次实际更新"
    assert [i for i, r in enumerate(raw) if not r["setup_ms"]] == list(range(4, 32)), "预热范围改变"
    pair = [(r["questions_sha256"], r["width"], r["version"]) for r in table]
    times = {k: [r[k] for r in raw[4:]] for k in KEYS}
    groups = [[] for _ in range(8)]
    left, right = raw[4]["start_ns"], raw[-1]["end_ns"]
    with (folder/"nvml.csv").open() as stream:
        for s in csv.DictReader(stream):
            groups[int(s["gpu"])].append({k: int(v) for k, v in s.items()})
    devices = [segment(points, left, right) for points in groups]
    for dev, points in zip(devices, groups):
        dev["mean_mhz"] = mean(p["sm_mhz"] for p in points if left <= p["ns"] < right)
        dev["peak_gib"] = max(p["memory_bytes"] for p in points)/2**30
    keys = ["loss", "grad_norm", "global_l2", "drift_max", "drift_mean", "active"]
    return pair, dict(medians={k: median(v) for k,v in times.items()}, means={k: mean(v) for k,v in times.items()},
                      peak_allocated_gib=[v/2**30 for v in summary["peak_bytes"]], devices=devices,
                      total_joules=sum(d["joules"] for d in devices), mesh=summary["mesh"],
                      numerics=[{k: r[k] for k in keys} for r in raw])


def optimizer_samples(folder: Path, ranks: int) -> dict:
    """背景：ABBA的每段有2次预热和6次实测，每个配置共12个样本。
    前因：单卡异常延迟或不同卡的峰值可能被先取均值掩盖。
    过程：先在相同事件序号取最慢卡，再合并两段并计算中位数。
    后果：可复核全部主权重误差和导出差异，保留异常点。
    """
    runs = [json.loads((folder/f"optim-{ranks}-{r}.json").read_text()) for r in range(ranks)]
    for run in runs:
        assert [t["fast"] for t in run] == [False, True, True, False], "缺少完整ABBA"
        for i in (1, 3):
            assert run[i]["master_max"] < 1e-6 and not run[i]["wire_diff"], "合成梯度更新误差过大"
        for section in run:
            assert len(set(section["grad_norm"])) == 1, "固定梯度被反复原地归约"
            if ranks == 4:
                copies = section["replicas"]
                assert copies["tp4"]["tensors"] == 171 and copies["kv2"]["tensors"] == 20, "副本数量错误"
    result = {}
    for mode, pair in (("base", (0, 3)), ("adam", (1, 2))):
        slow = [max(t) for i in pair for t in list(zip(*(run[i]["times_ms"] for run in runs), strict=True))[2:]]
        ms = median(slow)
        speed = runs[0][pair[0]]["bytes"]/ms/1e6
        sol = speed/7672.32
        assert len(slow) == 12 and 0 < sol <= 1, "更新样本数或带宽异常"
        result[mode] = dict(ms=ms, gb_s=speed, sol_pct=100*sol, slowest_ms=slow)
    return result


def reductions(folder: Path) -> dict:
    """背景：每轮按正序和逆序各测三种算法。
    前因：只读取第0卡汇总值不能复查对称执行次序和跨卡最大延迟。
    过程：从4份原始时间按列取最大，分别合并镜像位置。
    后果：保留原位和带复制的两组有效带宽及精度。
    """
    runs = [json.loads((folder/f"reduce-{i}.json").read_text()) for i in range(4)]
    assert all(r["bytes"] == 45088768 for r in runs), "训练有效载荷不符"
    result = {}
    for staged in ("False", "True"):
        rows = [r["samples_us"][staged] for r in runs]
        slow = [list(map(max, zip(*group, strict=True))) for group in zip(*rows, strict=True)]
        for i, mode in enumerate(("nccl", "mc", "mc4")):
            us = median([r[j] for r in slow for j in (i, 5-i)])
            key = f"{mode}_{staged}"
            assert all(abs(us-r["medians"][key]["us"]) < 1e-4 for r in runs), "归约中位数不符"
            assert all(r["checks"][mode]["vs_fp32"] < 0.01 for r in runs), "归约精度超限"
            result[key] = dict(us=us, gb_s=runs[0]["bytes"]/us/1000, rounds=len(slow))
    return result


def audit_micro(folder: Path) -> dict:
    """背景：合成梯度、逐专家对照和全模型回放覆盖不同误差来源。
    前因：仅报告独立运行的损失无法隔离采样分叉。
    过程：逐一复查尾行污染、局部梯度、固定首批梯度和同梯度更新。
    后果：任意一片出错均拒绝输出通过结论。
    """
    tests, ordered = folder/"micro", folder/"ordered"
    tail = [json.loads(s) for s in (tests/"tail.jsonl").read_text().splitlines()]
    assert len(tail) == 6 and all(not any(t["max_abs"]) and not t["empty_nonzero"] for t in tail), "尾行污染"
    cases = [json.loads(s) for s in (ordered/"grad.jsonl").read_text().splitlines()]
    assert [(c["rank"], c["rows"]) for c in cases] == [(i, n) for i in range(4) for n in (23, 257)], "分片缺失"
    error = max(max(c["relative"].values()) for c in cases)
    assert error < 0.02 and all(c["fast"] and c["relative"]["gate.weight"] == 0 for c in cases), "分片误差"
    layer = json.loads((ordered/"micro.json").read_text())
    assert len(layer["route_exact"]) == 4 and all(layer["route_exact"]), "路由器独立对照失败"
    replay = [json.loads((ordered/f"replay-rank{r}.json").read_text()) for r in range(4)]
    for run in replay:
        opt = run["optimizer"]
        assert opt["rejected"] == ["zero", "inf", "nan"] and opt["wire_diff"] == 0, "异常保护或导出失败"
        assert opt["master_max"] < 1e-6, "真实更新误差超限"
        assert all(item["relative"] < 0.02 for item in run["side"].values()), "固定首批首轮梯度误差超限"
    return dict(single=optimizer_samples(tests, 1), four=optimizer_samples(tests, 4), reduce=reductions(tests),
                max_relative=error, min_cosine=min(min(c["cos"].values()) for c in cases),
                empty=sum(c["empty"] for c in cases), layer={k: layer[k]["medians"] for k in ("serial", "side")},
                master_max=max(r["optimizer"]["master_max"] for r in replay), first=replay[0]["side"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, default=[])
    parser.add_argument("--traces", nargs="+", type=Path, default=[])
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--micro", type=Path)
    args = parser.parse_args()
    results, pairs = {}, None
    if args.micro:
        results["micro"] = audit_micro(args.micro)
    if args.lib:
        results["sass"] = sass(args.lib)
    for folder in args.runs:
        alignment, results[folder.name] = steady(folder)
        assert pairs is None or alignment == pairs, "题目、宽度或版本未配对"
        pairs = alignment
    for path in args.traces:
        results[path.parent.name] = trace(path)
    print(json.dumps(results, indent=2, allow_nan=False))
