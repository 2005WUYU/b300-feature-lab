"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：单卡集合通信耗时既可能包括传输，又可能包括对端尚未开始的时间。
前因：不同进程启动采集的时间不同，直接对齐各报告的第一个CUDA事件会抹去真正的到达差。
过程：用同机系统时钟换算各自的核起止时间，再按词、层、归约位置配对四卡。
后果：保留相对纳秒值。最后到达到全体完成仍含同步和计算，不能当作纯链路时延。
"""

import argparse
from collections import Counter
import csv
import itertools
import json
import os
from pathlib import Path
import sqlite3
from statistics import median
import tempfile

from prepare_assets import LAB, check_storage

SAMPLERS = ("sampler", "sampler1", "sampler2", "sampler3")
PEER = ("tagged_sum", "parallel_sum")


def concurrent(events: list) -> int:
    """背景：CUDA图可能重排流编号，单看流数无法证明并发。
    前因：同流内的分块乘法也可能同时有两个核。
    过程：扫描时间端点，仅当至少两条不同流有核执行时累加一次。
    后果：给出实际交叠时间的并集，避免把多个同时运行的核重复求和。
    """
    changes = [(a, stream, 1) for a, b, _, stream in events] + [(b, stream, -1) for a, b, _, stream in events]
    active, elapsed, previous = Counter(), 0, 0
    for time, stream, step in sorted(changes):
        if len(active) > 1:
            elapsed += time - previous
        active[stream] += step
        if not active[stream]:
            del active[stream]
        previous = time
    assert not active, "时序未闭合"
    return elapsed


def read(path: Path, peer: bool) -> list:
    """背景：每词先做词嵌入归约，随后四十层各做两次归约。
    前因：只统计名称含NCCL的核会混入广播和词表收集，也会漏掉对端发布。
    过程：逐个进程换算为单机系统时间。用合并核核验奇偶位置，记录专家段流交叠。
    后果：每个进程恰好有2592个按相同模型位置标记的时间段。
    """
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        epoch, = db.execute("SELECT systemClockNs FROM TARGET_INFO_SESSION_START_TIME").fetchall()
        window, = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='rollout'").fetchall()
        rows = list(db.execute("""SELECT k.start,k.end,s.value,k.streamId FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName=s.id WHERE k.start>=? AND k.end<=? ORDER BY k.start""", window))
    finally:
        db.close()
    offsets = [i for i, (_, _, name, _) in enumerate(rows)
               if name in PEER or "AllReduce_Sum_bf16" in name]
    assert len(offsets) == 32*81, "采样消息计数不符"
    result = []
    for seq, idx in enumerate(offsets):
        left, right, name, _ = rows[idx]
        token, loc = divmod(seq, 81)
        assert (name in PEER) == bool(peer and token and loc), "通信核位置不符"
        overlap = 0
        if loc and loc % 2 == 0:
            region = rows[offsets[seq-1]+1:idx]
            assert sum(k == "combine" for _, _, k, _ in region) == 1, "专家归约前缺少合并"
            overlap = concurrent(region)
        result.append((epoch[0]+left, epoch[0]+right, name, overlap))
    return result


def align(streams: list) -> list:
    """背景：四卡各自执行的归约区间通常只部分交叠。
    前因：单张代表卡轮流承担共享专家，无法代表每轮的首末到达者。
    过程：以每组消息最早起点为零，保存四个起点和终点，计算末到至末出与共享卡次序。
    后果：每条记录均可由相对值复算。保留启动期嵌入数据，稳态统计单列解码。
    """
    records = []
    for seq, spans in enumerate(zip(*streams, strict=True)):
        token, loc = divmod(seq, 81)
        kind = "embed" if not loc else "attn" if loc % 2 else "expert"
        layer = (loc - 1) // 2
        starts, stops, names, overlap = zip(*spans, strict=True)
        assert len(set(names)) == 1 and all(a < b for a, b in zip(starts, stops)), "四卡归约没有配对"
        first, last = min(starts), max(starts)
        owner = layer % 4 if kind == "expert" else -1
        row = dict(token=token, layer=layer, kind=kind, kernel=names[0], owner=owner, latest=starts.index(last),
                   gap_ns=last-first, tail_ns=max(stops)-last, common_ns=min(stops)-last,
                   finish_ns=max(stops)-min(stops), overlap_ns=overlap[owner] if owner >= 0 else 0)
        for rank in range(4):
            row[f"in{rank}"] = starts[rank] - first
            row[f"out{rank}"] = stops[rank] - first
        records.append(row)
    return records


def report(records: list) -> dict:
    """背景：首次采集的嵌入核受分析器启动顺序影响。
    前因：把一次预填充与31次解码混合会掩盖两种消息尺寸差异。
    过程：分开汇总代表位置的到达差、末到至末出、重叠、同一核的四卡结束差。
    后果：单独标记四卡共同区间为负的异常记录。
    """
    summary = {}
    fields = ("gap_ns", "tail_ns", "common_ns", "finish_ns", "overlap_ns")
    for mode, kind in itertools.product(("prefill", "decode"), ("expert", "attn")):
        group = [r for r in records if r["kind"] == kind and (r["token"] == 0) == (mode == "prefill")]
        assert len(group) == (40 if mode == "prefill" else 1240), "层计数不符"
        summary[mode + "_" + kind] = dict(count=len(group), negative=sum(r["common_ns"] < 0 for r in group),
            medians={k: median(r[k] for r in group) for k in fields}, owner_last=sum(r["owner"] == r["latest"] for r in group))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 1 << 24)
    root = args.trace.resolve()
    assert root.parent == LAB / "runs", "只读本仓库的报告"
    meta = json.loads((root / "trace.json").read_text())
    assert meta["backend"] == "mesh" and meta["width"] == 145 and meta["step"] == 5, "需35B第5批"
    peer = meta["mesh"].get("decode_reduce", "nccl") != "nccl"
    group = [read(root / f"{name}.sqlite", peer) for name in SAMPLERS]
    events = align(group)
    folder = Path(tempfile.mkdtemp(prefix="align-links-", dir=LAB / "runs"))
    print(folder, flush=True)
    with (folder / "spans.csv").open("x") as file:
        writer = csv.DictWriter(file, fieldnames=list(events[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(events)
    (folder / "analysis.json").write_text(json.dumps(report(events), indent=2))
