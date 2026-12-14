"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：35B量化改变了采样策略、专家计算和权重传输。
前因：单层冷缓存加速不能代表真实整步，用核时间相加也会重复计算流水重叠。
过程：分别重算八卡传输、四卡同前缀、训练稳态、双卡时间线与硬件计数器。
后果：解包后可离线重建全部汇总，未把不同策略的奖励差异解释成收敛性。
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sqlite3
from statistics import mean, median

from audit_decode_opt import summary
from audit_train_opt import steady, trace

BF16, COMPACT = 17372518816, 5796260352
CONFIGS = ("v2_all", "v3_original", "v3_nvfp4", "v3_tis", "v3_bulk", "v3_local", "v2_repeat", "v3_repeat", "v3_ballot")


def read(path: Path) -> dict | list:
    """背景：证据含数组和映射。前因：文件按实验归档。过程：保留全部原始字段。后果：缺失会直接失败。"""
    return json.loads(path.read_text())


def transfer(folder: Path) -> dict:
    """背景：四对进程独立同步后才可开始重放。前因：按单卡中位数会低估屏障尾部。
    过程：对齐每次版本、校验和镜像顺序，剔除两轮预热后取每次八卡最大耗时。
    后果：每档保留20次延时及其均值和中位数。
    """
    modes = ("bf16", "bulk", "push4", "push8")
    ranks = [read(folder/f"ipc-{r}.json") for r in range(8)]
    assert all(len(t) == 96 for t in ranks), "八卡ABBA轮数不齐"
    result = {m: {} for m in modes}
    for i, rows in enumerate(zip(*ranks, strict=True)):
        idx, slot = divmod(i, 8)
        mode = (modes+modes[::-1])[slot]
        assert all((r["round"], r["mode"], r["version"], r["verified"]) == (idx-2, mode, i+1, True)
                   for r in rows), "传输版本、顺序或逐字节核验异常"
        if idx >= 2:
            for k in ("refresh_ms", "check_and_sync_ms"):
                result[mode].setdefault(k, []).append(max(r[k] for r in rows))
    for mode, data in result.items():
        data["median"] = {k: median(vals) for k, vals in data.items()}
        data["mean"] = {k: mean(data[k]) for k in data["median"]}
        data["gb_s"] = (BF16 if mode == "bf16" else COMPACT)/data["median"]["refresh_ms"]/1e6
    return result


def inference(folder: Path) -> dict:
    """背景：64路同前缀可能集中命中热门专家。前因：单层均匀输入看不到长尾。
    过程：检查调度改动前后的词号、胜出词得分及1456个状态误差，按层统计最热专家。
    后果：独立给出固定V2词号的对数概率误差及全词表KL。
    """
    results, states, peaks, active = {}, [], [], []
    for variant in ("bf16", "original", "ballot", "nvfp4"):
        t = read(folder/variant/"timing.json")
        if variant == "bf16":
            base = t
        else:
            assert t["forced_sha256"] == base["forced_sha256"] and t["reference"] == base["reference"], "输入前缀不同"
            matches = sum(a == b for x, y in zip(t["words"], base["words"], strict=True) for a, b in zip(x, y, strict=True))
            assert matches == t["top1"], "胜出词计数不符"
        if variant == "original":
            prev = t
        if variant in ("nvfp4","ballot"):
            assert t["words"] == prev["words"] and t["logp"] == prev["logp"], "调度改变数值"
        assert t["wire_bytes"] == (BF16 if variant == "bf16" else COMPACT), "推理分片大小异常"
        assert t["medians_ms"] == [median(values) for values in zip(*t["samples_ms"], strict=True)], "推理中位数不符"
        results[variant] = {k: v for k, v in t.items() if k not in ("words", "logp")}
    for rank in range(4):
        name = f"long-{rank}.json"
        s = read(folder/"nvfp4"/name)
        assert len(s) == 1456 and s == read(folder/"original"/name), "长程状态误差改变"
        assert s == read(folder/"ballot"/name), "表决调度分片不符"
        states.extend(s.values())
        ends = read(folder/"nvfp4"/f"ends-{rank}.json")
        assert len(ends) == 1280, "路由层数不符"
        for row in ends[40:]:
            counts = [y-x for x, y in zip([0]+row[:-1], row, strict=True)]
            assert len(row) == 64 and 0 <= min(counts) <= max(counts) <= 64, "专家负载越界"
            peaks.append(max(counts))
            active.append(sum(x > 0 for x in counts))
    dist = read(folder/"nvfp4/distribution.json")
    assert len(dist["changed"]) == 2048-t["top1"] and len(dist["steps"]) == 32, "分叉记录错误"
    rel = (sum(s["err_sq"] for s in states)/sum(s["ref_sq"] for s in states))**0.5
    results.update(state_rel_l2=rel, state_max_abs=max(s["max_abs"] for s in states),
                   hot64=peaks.count(64), hot_gt8=sum(x>8 for x in peaks), mean_active=mean(active),
                   positions=len(peaks), distribution={k: v for k, v in dist.items() if k != "steps"})
    return results


def quality(rows: list) -> dict:
    """背景：批间有效词数不同。前因：直接平均批均值会改变词权重。
    过程：按有效词累计漂移和越界数，按回答统计满分。后果：报告全部32批与稳态28批两种口径。
    """
    tokens = sum(r["active"] for r in rows)
    answers = [item["reward"] for r in rows for item in r["items"]]
    assert len(answers) == len(rows)*64, "回答数量不符"
    return dict(drift_mean=sum(r["drift_mean"]*r["active"] for r in rows)/tokens,
                drift_max=max(r["drift_max"] for r in rows), outside=sum(r["outside"] for r in rows),
                active=tokens, correct=answers.count(1.0), responses=len(answers), reward=mean(answers))


def training(root: Path, configs: list) -> dict:
    """背景：训练继续使用BF16。前因：需区分量化、传输方向和TIS带来的变化。
    过程：逐批核对题目、宽度、优化器、版本与配置，积分同一稳态窗口的NVML能量。
    后果：分角色列出包含预热的峰值及稳态峰值，单独记录NCCL计时。
    """
    result, alignment = {}, None
    for name in configs:
        folder = root/name
        pair, row = steady(folder)
        assert alignment is None or pair == alignment, "题目、宽度或策略版本未配对"
        alignment = pair
        s = read(folder/"summary.json")
        m = row["mesh"]
        compact = "off" if name.startswith("v2") or name == "v3_local" else "bulk" if name == "v3_bulk" else "pipelined"
        assert s["model"] == "Qwen/Qwen3.5-35B-A3B-Base" and s["prefill_mode"] == "shared", "模型或提示不同"
        assert s["seed"] == 2026 and s["learning_rate"] == 2e-7 and s["tis"] == (name == "v3_tis"), "训练配置不符"
        assert m.get("ep_nvfp4", False) == name.startswith("v3") and m.get("compact_ipc","off") == compact, "量化配置错误"
        assert compact != "pipelined" or m["ipc_chunk"] == 8, "流水分块改变"
        assert (m["decode_delta"], m["decode_attn"], m["decode_reduce"]) == ("warp8", "split2", "multicast"), "解码配置错误"
        keys = ("fast_optim", "fast_moe", "train_norm", "parallel_shared", "direct_ipc", "decode_ab_fuse")
        assert all(m[k] for k in keys) and m["fusion"] == "all", "融合配置错误"
        assert [m["end_replicas"][k]["tensors"] for k in ("tp4","kv2")] == [171,20], "副本检查不完整"
        rows = [json.loads(line) for line in (folder/"batches.jsonl").read_text().splitlines()]
        assert all(r["updated"] and r["optimizer_step"] == i+1 for i,r in enumerate(rows)), "缺更新"
        if name == "v2_all":
            base = rows
        for key in ("prefill_ms", "decode_ms", "repack_ms", "nccl_verify_ms"):
            if key == "nccl_verify_ms" and compact == "off":
                continue
            values = [r[key] for r in rows[4:]]
            row["means"][key], row["medians"][key] = mean(values), median(values)
        peaks = [d["peak_gib"] for d in row["devices"]]
        window = [0]*8
        with (folder/"nvml.csv").open() as nvml:
            for p in csv.DictReader(nvml):
                if rows[4]["start_ns"] <= int(p["ns"]) <= rows[-1]["end_ns"]:
                    gpu = int(p["gpu"])
                    window[gpu] = max(window[gpu], int(p["memory_bytes"])/2**30)
        gains = [a["total_ms"]-b["total_ms"] for a,b in zip(base[4:], rows[4:], strict=True)]
        row.update(j_per_step=row["total_joules"]/28, train_gib=max(peaks[:4]), sampler_gib=max(peaks[4:]),
                   steady_train_gib=max(window[:4]), steady_sampler_gib=max(window[4:]), tis=s["tis"],
                   quality=quality(rows[4:]), all_batches=quality(rows), first=quality(rows[:1]),
                   paired_gain_ms=median(gains), faster=sum(x>0 for x in gains))
        result[name] = row
    return result


def ipc_trace(path: Path) -> dict:
    """背景：整块拉取在采样卡发起，直推在训练卡发起。前因：量化与跨卡DMA位于两条独立流。
    过程：在IPC区间截取P2P副本与两阶段量化核，对实际交集求和。
    后果：保留每次副本的大小和时长，排除校验路径的单字节返回。
    """
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    left, right = db.execute("select start,end from NVTX_EVENTS where text='ipc'").fetchone()
    copies = list(db.execute("""select start,end,bytes from CUPTI_ACTIVITY_KIND_MEMCPY
             where copyKind=10 and start>=? and end<=? order by start""", (left,right)))
    quant = list(db.execute("""select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k
            join StringIds s on k.shortName=s.id where s.value in ('quant_p1','quant_p2')
            and k.start>=? and k.end<=? order by k.start""", (left,right)))
    db.close()
    for events in (copies,quant):
        assert all(a[1] <= b[0] for a,b in zip(events, events[1:])), "同类操作有重叠"
    overlap = sum(max(0,min(b,y)-max(a,x)) for a,b,_ in copies for x,y,_ in quant)
    return dict(wall_ms=(right-left)/1e6, overlap_ms=overlap/1e6, dma_ms=summary(copies)["ns"]/1e6,
                bytes=sum(r[2] for r in copies), copies=[(r[2],(r[1]-r[0])/1e6) for r in copies],
                quant_ms=summary(quant)["ns"]/1e6, quant_kernels=dict(Counter(r[2] for r in quant)))


def timeline(folder: Path, nvfp4: bool) -> dict:
    """背景：预填充也会运行40层专家。前因：只看整个采样范围会多算80次矩阵核。
    过程：按旋转位置核定位含31步的图，核验解码与完整采样的专家发射数和传输字节。
    后果：两张卡的核时长、重叠区间和训练分段完整保留。
    """
    meta = read(folder/"trace.json")
    assert meta["step"] == 5 and meta["backend"] == "mesh", "采集批次不符"
    db = sqlite3.connect((folder/"sampler.sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    left, right = db.execute("select start,end from NVTX_EVENTS where text='rollout'").fetchone()
    full = list(db.execute("""select k.start,k.end,s.value,k.graphId from CUPTI_ACTIVITY_KIND_KERNEL k
           join StringIds s on k.shortName=s.id where k.start>=? and k.end<=? order by k.start""", (left,right)))
    db.close()
    heads = Counter(r[3] for r in full if r[2] == "head_phase")
    graph, repeats = heads.most_common(1)[0]
    assert graph and repeats == 310 and sum(heads.values()) == 320, "采样图计数错误"
    keys = ("device_kernel", "prepare_grouped_gemm_data", "activate", "gemv_mma", "parallel_sum")
    result = {}
    for name, rows, n in (("decode", [r for r in full if r[3] == graph], 1240), ("rollout",full,1280)):
        ops = {key: summary([r for r in rows if r[2] == key]) for key in keys}
        expect = (0,0,0,2*n) if nvfp4 else (2*n,2*n,n,0)
        assert tuple(ops[key]["count"] for key in keys[:4]) == expect, "专家核未按预期替换"
        expert_ms = sum(ops[key]["ns"] for key in keys[:4])/1e6
        result[name] = dict(ops=ops, count=len(rows), expert_ms=expert_ms, span_ms=(max(r[1] for r in rows)-rows[0][0])/1e6)
    tx, rx = (ipc_trace(folder/f"{role}.sqlite") for role in ("trainer","sampler"))
    assert tx["bytes"]+rx["bytes"] == (COMPACT if nvfp4 else BF16), "跨卡字节数不符"
    if nvfp4:
        push = meta["mesh"]["compact_ipc"] == "pipelined"
        assert tx["bytes"] == COMPACT*push and rx["bytes"] == COMPACT*(not push), "传输发起方向不符"
    assert not nvfp4 or tx["quant_kernels"] == {"quant_p1":80, "quant_p2":80}, "量化层数不符"
    result.update(ipc_train=tx, ipc_sampler=rx, train=trace(folder/"trainer.sqlite"), rollout_ms=(right-left)/1e6)
    return result


def counters(path: Path, waves: int) -> dict:
    """背景：原始计数中每波BF16有6核，NVFP4有2核。前因：命中率缺少分母不能跨核平均。
    过程：分别计算整波字节、上下投影字节和两核各自的L2命中率。
    后果：保留应用重放的波次和口径，区分热层复用与单波投影。
    """
    with path.open() as stream:
        rows = list(csv.DictReader(stream))[1:]
    assert len(rows) == 8*waves, "NCU波数错误"
    result = {}
    for mode, start, size in (("bf16",0,6), ("nvfp4",waves*6,2)):
        values = []
        for idx in range(waves):
            i = start+idx*size
            part = rows[i:i+size]
            proj = [part[1],part[5]] if size == 6 else part
            assert all(("gemv_mma" if size == 2 else "device_kernel") in r["Kernel Name"] for r in proj), "计数器核名异常"
            fields = dict(hit_pct=[float(r["lts__t_sector_hit_rate.pct"]) for r in proj])
            for kind in ("read","write"):
                for label, records in (("wave",part),("proj",proj)):
                    fields[label+"_"+kind] = sum(int(r["dram__bytes_"+kind+".sum"].replace(",","")) for r in records)
            values.append(fields)
        result[mode] = values
    return result


def code(folder: Path) -> dict:
    """背景：源码中的转换不一定映射为原生指令。前因：溢出也会改变缓存压力。
    过程：核对反汇编目标、原生解包、矩阵指令与八个模板或入口的资源日志。
    后果：输出静态指令数，不当作运行时发射数。
    """
    sass = (folder/"ep_nvfp4.sass").read_text()
    log = (folder/"ptxas.log").read_text()
    assert set(re.findall(r"arch = (\w+)", sass)) == {"sm_103a"}, "架构不符"
    regs = re.findall(r"Used (\d+) registers",log)
    ok = "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
    assert len(regs) == sum(s.strip() == ok for s in log.splitlines()) == 8, "寄存器溢出或发射入口异常"
    ops = ("F2FP.F16.E2M1.UNPACK_B","F2FP.F16.E4M3.UNPACK_B","HMMA.16816.F32","HMUL2","LDG.E.ENL2.256")
    counts = {key: sass.count(key) for key in ops}
    assert min(counts.values()) > 0, "原生指令缺失"
    return dict(regs=regs,counts=counts)


def micro(folder: Path, complete: bool) -> dict:
    """背景：单层复核覆盖调度与解包两个独立变量。前因：仅比较末次结果可能忽略空段和尾行。
    过程：核验图重放、真实分布回放、全部候选的交错时延及两种长度的比较开销。
    后果：额外分配器快照独立归档，不与32批计时相混。
    """
    layer = read(folder/"layer-final.json")
    assert layer["skew_active"] == {"8":[0,512,296],"32":[0,512,296]}, "缺少分块边界覆盖"
    for key in ("verify_t64","verify_t512"):
        t = layer[key]
        assert t["nan_tail_isolated"] and t["fused_bit_exact"], "激活尾部或融合结果错误"
        assert max(t["dequant_up_rel_l2"],t["dequant_down_rel_l2"]) < 0.002, "反量化投影异常"
    variants = {}
    for name, row in read(folder/"variants.json").items():
        values = {k:median(vals) for k,vals in row["samples_us"].items()}
        assert row["exact"] and row["median_us"] == values, "异构指令交错实测异常"
        variants[name] = values
    mem = [json.loads(line) for line in (folder/"memory.jsonl").read_text().splitlines()]
    assert [r["bytes"] for r in mem] == [BF16,COMPACT], "比较缓冲大小错误"
    probes = {}
    for model in ("v2","v3"):
        path = folder/f"alloc-{model}.json"
        if complete or path.exists():
            rows = read(path)
            if complete:
                assert len(rows) == 6, "初始化和五次更新的分配快照不完整"
            probes[model] = rows
    return dict(layer=layer, variants=variants, memory=mem, probes=probes)


def audit(root: Path, complete: bool) -> dict:
    """背景：各组测试会依次结束。前因：完整审计不能静默省略任何一组。
    过程：归档前要求全部配对与四条时间线。后果：同一入口可在解包后重算汇总。
    """
    names = [n for n in CONFIGS if complete or (root/n/"steps.csv").exists()]
    timelines = {n: timeline(root/n,n!="trace-v2") for n in ("trace-v2","trace-original","trace-v3")}
    if complete or (root/"trace-bulk/trainer.sqlite").exists():
        timelines["trace-bulk"] = timeline(root/"trace-bulk",True)
    ncu = root/"ncu_l2"
    return dict(ipc=transfer(root/"micro"), four=inference(root/"four"), train=training(root,names),
                timelines=timelines, ncu256=counters(ncu/"metrics_t256.csv",5),
                ncu64=counters(ncu/"metrics_t64_app.csv",4), code=code(root/"lib"), micro=micro(root/"micro",complete),
                final64=counters(root/"ncu_final/metrics_t64.csv",4), final256=counters(root/"ncu_final/metrics_t256.csv",5))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--complete", action="store_true")
    args = cli.parse_args()
    print(json.dumps(audit(args.root, args.complete), ensure_ascii=False, allow_nan=False, indent=2))
