"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：4B的八卡闭环必须确认数量不同的采样投影、训练三向乘法和同步后重打包。
前因：静态机器码与Python调用次数不能证明图重放实际执行了这些核。
过程：选择重复长度的第5批，在第0和4卡分别采集一轮，核对预期发射量。
后果：保留独立时间线、CUDA节点与计数，含采集器的墙钟不参与性能排序。
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

from prepare_assets import LAB, ROOT, check_storage

LOOP = ROOT / "03_countdown_ablation/countdown_loop.py"
ROLES = {0: "trainer", 4: "sampler"}


def launch(folder: Path, rank: int, backend: str, reuse: bool) -> None:
    """背景：每个TP4组只需一个进程留时间线，另6个进程仍需参与通信。
    前因：直接把启动器放进分析器将收集所有卡，重复追踪还会放大时间线。
    过程：各进程透传相同参数，仅在指定卡启用Nsight的CUDA图节点追踪。
    后果：前4批完成初始化，第5批采集，第6批再次使用更新后的模型。
    """
    assert folder.resolve().parent == LAB / "runs" and int(os.environ["WORLD_SIZE"]) == 8, "需本仓库独立目录和8卡"
    cmd = [sys.executable, "-u", str(LOOP), "--steps", "6", "--trace-batch", "5", "--prefill", "shared",
           "--projections", "sr", "--backend", backend, "--lr", "2e-7", "--seed", "2026"]
    if reuse:
        cmd.append("--reuse-pack")
    if rank in ROLES:
        cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
               "--capture-range-end=stop", "--sample=none", "--cpuctxsw=none", "-o", str(folder / ROLES[rank]), *cmd]
    os.execvp(cmd[0], cmd)


def profile_stage(db: sqlite3.Connection, stage: str) -> dict:
    """背景：同一次训练中计算核与通信核的时间戳可能交叠。
    前因：直接相加既会放大总用时，也无法区分单CTA解码和双CTA提示。
    过程：按NVTX时间窗筛出核、复制与主机API，计算核区间并集，按符号归类。
    后果：指令级信息另由对应cubin的反汇编核对。
    """
    spans = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=?", (stage,)))
    assert len(spans) == 1, f"{stage}区间缺失或重复"
    left, right = spans[0]
    rows = list(db.execute("""SELECT k.start,k.end,s.value,k.clusterX,k.graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.demangledName=s.id WHERE k.start>=? AND k.end<=? ORDER BY k.start""", (left, right)))
    names = Counter()
    durations = Counter()
    end, union, in_graph = left, 0, 0
    for start, stop, symbol, cluster, node in rows:
        union += max(0, stop - max(start, end))
        end = max(stop, end)
        in_graph += int(bool(node))
        if "kernel_cutlass_blackwell" in symbol:
            label = f"white-cta{cluster or 1}"
        elif "train_pair" in symbol:
            label = "train_pair<" + symbol.partition("train_pair<")[2].partition(">")[0] + ">"
        elif symbol.startswith("nvjet_sm103_") and "Avec16UE4M3_Bvec16UE4M3" in symbol:
            label = symbol
        elif symbol.startswith("cutlass3x_") and "ue4m3xf4_ue4m3xf4" in symbol:
            label = symbol
        elif "train_gain" in symbol:
            label = "train_gain"
        elif "nccl" in symbol.lower():
            label = "nccl"
        elif "adam" in symbol.lower():
            label = "optimizer"
        else:
            label = "other"
        names[label] += 1
        durations[label] += stop - start
    copies = list(db.execute("""SELECT copyKind,bytes,count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start>=? AND end<=? GROUP BY copyKind,bytes""", (left, right)))
    api = dict(db.execute("""SELECT s.value,count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON r.nameId=s.id WHERE r.start>=? AND r.end<=? GROUP BY s.value""", (left, right)))
    return dict(scope_ns=right - left, kernel_union_ns=union, kernels=len(rows), graph_nodes=in_graph,
                counts=dict(names), sum_ns=dict(durations), copies=copies, api=api)


def analyze(folder: Path, backend: str) -> dict:
    """背景：第5批采样由一次预填充和31次解码组成，更新批有前向与两路反传。
    前因：同分跳步或漏掉一个投影会使计数失去可比性。
    过程：核对第5批使用过的长度与更新状态，比较两个进程的实际执行核数和打包量。
    后果：按实测的原生块刻度符号与白盒簇维度分别核对6400和600个乘法核。
    """
    logs = (folder / "profiler.log").read_text().splitlines()
    run = next(Path(s) for s in logs if s.startswith(str(LAB / "runs/4b-loop-")))
    batches = [json.loads(line) for line in (run / "batches.jsonl").read_text().splitlines()]
    step = batches[4]
    assert step["updated"] and step["width"] in [b["width"] for b in batches[:4]], "需要有更新且已预热的第5批"
    reuse = json.loads((run / "summary.json").read_text())["reuse_pack"]
    info = dict(backend=backend, reuse_pack=reuse, directory=run.name, step=5, width=step["width"], active=step["active"],
                nsys=subprocess.check_output(["nsys", "--version"], text=True).strip(),
                sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), LOOP)})
    for role in ROLES.values():
        db = sqlite3.connect((folder / f"{role}.sqlite").as_uri() + "?mode=ro", uri=True)
        try:
            phases = ("rollout", "train", "ipc", "repack") if role == "trainer" else ("rollout", "ipc", "repack")
            info[role] = {s: profile_stage(db, s) for s in phases}
        finally:
            db.close()
    (folder / "trace.json").write_text(json.dumps(info, indent=2))
    train = info["trainer"]["train"]["counts"]
    sample = info["sampler"]["rollout"]["counts"]
    assert train["train_gain"] == 600 and sample["train_gain"] == 32 * (128 if reuse else 200), "训练或生成打包数不符"
    assert info["sampler"]["repack"]["counts"]["train_gain"] == 200, "同步后未刷新200个权重"
    if backend == "cute":
        assert train["white-cta2"] == 600, "应执行200组双CTA前向与反向"
        assert sample["white-cta2"] == 200 and sample["white-cta1"] == 6200, "提示双CTA，31次解码单CTA"
    else:
        prefixes = ("nvjet_sm103_", "cutlass3x_")
        assert sum(n for k, n in train.items() if k.startswith(prefixes)) == 600, "原生训练投影核数不符"
        assert sum(n for k, n in sample.items() if k.startswith(prefixes)) == 6400, "原生生成投影核数不符"
    for role in ROLES.values():
        copies = info[role]["ipc"]["copies"]
        assert sum(n for _, size, n in copies if size == 2103142528) == 1, "每卡应有一次完整IPC分片复制"
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--backend", choices=("cute", "native"), default="cute")
    cli.add_argument("--reuse-pack", action="store_true")
    cli.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 5 << 30)
    if args.worker:
        launch(args.worker, int(os.environ["LOCAL_RANK"]), args.backend, args.reuse_pack)
    folder = Path(tempfile.mkdtemp(prefix="trace-grpo-", dir=LAB / "runs"))
    print(folder, flush=True)
    cmd = ["torchrun", "--standalone", "--nproc-per-node=8", __file__, "--worker", str(folder), "--backend", args.backend]
    if args.reuse_pack:
        cmd.append("--reuse-pack")
    with (folder / "profiler.log").open("x") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=900)
        for role in ROLES.values():
            subprocess.run(["nsys", "export", "-t", "sqlite", "-o", str(folder / f"{role}.sqlite"),
                            str(folder / f"{role}.nsys-rep")], check=True, stdout=log, stderr=subprocess.STDOUT)
    report = analyze(folder, args.backend)
    print(report["trainer"]["train"]["counts"], report["sampler"]["rollout"]["counts"])
