"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：一次64路解码每层需要2次NVFP4激活打包，训练后还需更新96个MLP权重。
前因：仅看矩阵乘SASS无法定位转换、求峰值和缩放交错带来的启动开销。
过程：逐字节比对两条路径，交错重放计时，再另启NsightSystems采图节点。
后果：同一目录保留失败标记或正式记录、CUDA事件、功耗、输入摘要与时间线。
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

from cuda.bindings import runtime as rt
import pynvml as nv
import torch

from ablation import DENSE
from b300_mlp import create, pack
from compare_gemm import REPEATS, SEED, measure, projection
from nvfp4 import LIBRARY
from prepare_assets import LAB, ROOT, check_storage
from b300_micro_rl import cuda_result


@torch.no_grad()
def graphs(model: Path, copies: int) -> tuple:
    """背景：64个解码词补到128行，141×64个提示词补到9216行。
    前因：同一个物理形状可能含补零，真实权重又与随机激活分布不同。
    过程：用两组带补零的激活与第0层down的第0个TP分片，计时图放64次，独立核对图放1次。
    后果：保留原始输入和最终输出，重放后验证数据、缩放表与增益完全相等。
    """
    weight, origin = projection(model, 9216)
    decode = torch.randn((128, 2560), device="cuda", dtype=torch.bfloat16)  # [M,K | 128,2560 | bf16 | 行主序]
    prefill = torch.randn((9216, 2560), device="cuda", dtype=torch.bfloat16)  # [M,K | 9216,2560 | bf16 | 行主序]
    decode[64:].zero_()
    prefill[9024:].zero_()
    inputs = {"decode": decode, "prefill": prefill, "weight": weight[:, :2304].contiguous()}
    plans = {"original": create(96), "fused": create(96, True)}
    captured, outputs = {}, {}
    for phase, x in inputs.items():
        role = "weight" if phase == "weight" else "activation"
        for name, plan in plans.items():
            pack(x, role, plan)
            key = f"{phase}-{name}"
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                for _ in range(copies):
                    out = pack(x, role, plan)
            graph.replay()
            captured[key] = graph
            outputs[key] = out
        reference = outputs[f"{phase}-original"]
        result = outputs[f"{phase}-fused"]
        assert all(torch.equal(a, b) for a, b in zip(reference, result, strict=True)), f"{phase}融合前后字节不一致"
    return captured, origin, inputs, outputs, plans


def count_kernels(graph: torch.cuda.CUDAGraph) -> int:
    """背景：每个计时图有64次调用，可能同时含内核与内存操作。
    前因：只拿图节点总数会把拷贝或清零误算作内核发射。
    过程：从原生CUDA图读取各节点类型，仅累计内核。
    后果：可分别与独立单次图及直接发射的时间线交叉验证。
    """
    handle = graph.raw_cuda_graph()
    _, size = cuda_result(rt.cudaGraphGetNodes(handle, numNodes=0))
    nodes, actual = cuda_result(rt.cudaGraphGetNodes(handle, numNodes=size))
    assert actual == size and size > 0, "图节点数量异常"
    kinds = [cuda_result(rt.cudaGraphNodeGetType(n))[0] for n in nodes]
    return kinds.count(rt.cudaGraphNodeType.cudaGraphNodeTypeKernel)


def inspect_trace(folder: Path, labels: list[dict]) -> list[str]:
    """背景：每种形状各有2个NVTX范围，每个范围只执行1次直接打包。
    前因：CPU返回时GPU未必完成，不能用CPU范围的时间戳筛选GPU工作。
    过程：按线程、NVTX范围和CUDA关联号找到GPU内核，与计时图的内核节点数对账。
    后果：只用无分析器计时做排名，动态内核数单列。
    """
    path = folder / "timeline.sqlite"
    with (folder / "profiler.log").open("a") as log:
        subprocess.run(["nsys", "export", "-t", "sqlite", "-o", str(path), str(folder / "timeline.nsys-rep")],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        counts = dict(db.execute("""SELECT n.text, count(*) FROM NVTX_EVENTS n
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.start BETWEEN n.start AND n.end AND n.globalTid=r.globalTid
            JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId=r.correlationId GROUP BY n.text"""))
    finally:
        db.close()
    lines = ["|范围|中位数/μs|P90/μs|计时图内核数|直接发射内核数|", "|---|---:|---:|---:|---:|"]
    for label in labels:
        key = label["scope"]
        assert counts[key] * REPEATS == label["kernels"], f"{key}时间线与图内核数不一致"
        lines.append(f"|{key}|{label['us']:.3f}|{label['p90']:.3f}|{label['kernels']}|{counts[key]}|")
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="4B前向打包的独立计时和CUDA图节点记录")
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--trace", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请使用run_local.sh且启用断言")
    check_storage(LAB / "runs", 2 << 30)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(SEED)
    props = torch.cuda.get_device_properties(0)
    stamp = datetime.now(timezone.utc).isoformat()
    folder = args.trace or Path(tempfile.mkdtemp(prefix="profile-pack-", dir=LAB / "runs"))
    assert folder.resolve(strict=True).parent == LAB / "runs", "记录只能保存在本仓库数据盘"
    record = folder / "record.md"
    version = subprocess.check_output(["nsys", "--version"], text=True).strip()
    notes = ["# 4B的1D16前向打包", "", f"{stamp}，{props.name}，{version}，CUDA{torch.version.cuda}。",
             f"种子{SEED}，计时图{REPEATS}次，独立采集1次直接发射，分别测128×2560、9216×2560和第0层down的2560×2304分片。",
             "正式耗时为无分析器的单次中位数，另按节点类型统计图内核数。环境和输入见run.json，原始计时见timing.json。",
             "采集范围仅含直接打包，时间线见timeline.nsys-rep与timeline.sqlite。", ""]
    if not args.trace:
        print(folder, flush=True)
        record.write_text("\n".join(notes + ["采集未完成。\n"]))
    captured, origin, inputs, outputs, plans = graphs(args.model_dir, 1 if args.trace else REPEATS)
    if args.trace:
        config = json.loads((folder / "run.json").read_text())
        assert config["input"] == origin and props.name == config["gpu"], "两轮权重或设备不同"
        for label in config["labels"]:
            assert count_kernels(captured[label["scope"]]) * REPEATS == label["kernels"], "两次图捕获不一致"
        torch.cuda.synchronize()
        with torch.cuda.profiler.profile():
            for key in captured:
                phase, _, kind = key.partition("-")
                with torch.cuda.nvtx.range(key):
                    pack(inputs[phase], "weight" if phase == "weight" else "activation", plans[kind])
            torch.cuda.synchronize()
    else:
        nv.nvmlInit()
        try:
            handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(props.uuid))
            stats = measure(captured, handle, folder, 0, props.multi_processor_count)
            driver = nv.nvmlSystemGetDriverVersion()
        finally:
            nv.nvmlShutdown()
        labels = [dict(scope=k, us=v["median_us"], p90=v["p90_us"], kernels=count_kernels(captured[k]))
                  for k, v in stats["time"].items()]
        cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
               "--sample=none", "--cpuctxsw=none", "-o", str(folder / "timeline"),
               sys.executable, __file__, "--model-dir", str(args.model_dir), "--trace", str(folder)]
        sources = [Path(__file__), ROOT / "02_whitebox_engine/b300_mlp.py", ROOT / "01_kernels_cute_ptx/round_fp4.cu", LIBRARY]
        config = dict(utc=stamp, gpu=props.name, command=cmd, nsys=version, cuda=torch.version.cuda, torch=torch.__version__,
                      driver=str(driver), input=origin, seed=SEED, stats=stats, repeat=REPEATS, trace_repeat=1, labels=labels,
                      commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
                      sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
        (folder / "run.json").write_text(json.dumps(config, indent=2))
        with (folder / "profiler.log").open("x") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
        rows = inspect_trace(folder, labels)
        record.write_text("\n".join(notes + rows) + "\n")
        print(record.read_text())
