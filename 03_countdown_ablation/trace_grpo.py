"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：4B和35B八卡闭环需要检查采样投影、专家调度、训练反向和跨卡同步。
前因：静态机器码与Python调用次数不能证明图重放实际执行了这些核。
过程：选择重复长度的第5批，采集训练代表卡与采样代表卡或全部采样卡，核对预期发射量。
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

from ablation import MOE
import b300_decode
from countdown_options import publish_arguments, publish_flags
import b300_nvfp4_sync as nvfp4
from b300_ipc_nvfp4 import COMPACT_BYTES, EXPERT_OFFSET, LAYER_NVFP4_BYTES
from b300_peer import MODES as PEER_MODES
from prepare_assets import LAB, ROOT, check_storage

LOOP = ROOT / "03_countdown_ablation/countdown_loop.py"
ROLES = {0: "trainer", 4: "sampler"}
EP_KERNELS = ("select_ep8", "histogram", "place", "dispatch", "activate", "combine", "reduce_tp4")


def launch(folder: Path, rank: int, backend: str, rht: bool, flags: list[str]) -> None:
    """背景：常规采集每组保留一张卡的时间线。定位晚到时保留全部采样卡的时间线。
    前因：直接把启动器放进分析器将收集所有卡，重复追踪还会放大时间线。
    过程：各进程透传相同参数，仅在指定卡启用Nsight的CUDA图节点追踪。
    后果：前4批完成初始化，第5批采集，第6批再次使用更新后的模型。
    """
    assert folder.resolve().parent == LAB / "runs" and int(os.environ["WORLD_SIZE"]) == 8, "需本仓库独立目录和8卡"
    cmd = [sys.executable, "-u", str(LOOP), "--steps", "6", "--trace-batch", "5", "--prefill", "shared",
           "--lr", "2e-7", "--seed", "2026"]
    cmd.extend(flags)
    if backend == "mesh":
        cmd.extend(["--model", MOE])
    else:
        cmd.extend(["--projections", "rht" if rht else "sr", "--backend", backend])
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
    # 末段量化或复制可跨越两个主机区间，按首尾时间一次查询，避免漏计或重复。
    phases = ("train", "ipc") if stage == "train_ipc" else (stage,)
    spans = [list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=?", (p,))) for p in phases]
    assert all(len(rows) == 1 for rows in spans), f"{stage}区间缺失或重复"
    left, right = spans[0][0][0], spans[-1][0][1]
    rows = list(db.execute("""SELECT k.start,k.end,s.value,k.clusterX,k.graphNodeId,t.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.demangledName=s.id JOIN StringIds t ON k.shortName=t.id WHERE k.start>=? AND k.end<=? ORDER BY k.start""", (left, right)))
    names = Counter()
    durations = Counter()
    grouped = {}
    end, union, in_graph = left, 0, 0
    for start, stop, symbol, cluster, node, short in rows:
        union += max(0, stop - max(start, end))
        end = max(stop, end)
        in_graph += int(bool(node))
        if short in ("decode_attn_kernel", "decode_combine_kernel", "decode_delta_kernel", "decode_ab_kernel",
                     "route_decode_dsmem", "online_row_stats", "fused_grad_bf16", "train_reduce",
                     "decode_ar_norm_tagged", "fused_conv1d_decode_delta", "router_ordered_pdl",
                     "shared_up_swiglu_ordered", "shared_down_gate_ordered"):
            label = short
        elif short in EP_KERNELS + ("project_v9", "combine_v9", "prepare_v9", "gemv_mma", "quant_p1", "quant_p2") + ("warp_norm", "tile_norm", "head_phase", "delta_gates", "rms_grad", "tagged_sum", "parallel_sum"):
            label = short
        elif "prepare_grouped_gemm_data" in symbol:
            label = "grouped_setup"
        elif "GroupProblemShape" in symbol and "cutlass::device_kernel" in symbol:
            two = "SM100_MMA_F16BF16_2x1SM_SS" in symbol
            label = "grouped_2sm" if two else "grouped_1sm"
            mma = "SM100_MMA_F16BF16_2x1SM_SS" if two else "SM100_MMA_F16BF16_SS"
            tma = "SM100_TMA_2SM_LOAD" if two else "SM90_TMA_LOAD_MULTICAST"
            assert mma in symbol and tma in symbol, "未知分组乘法实现"
            key = hashlib.sha256(symbol.encode()).hexdigest()
            row = grouped.setdefault(key, dict(mma=mma, tma=tma, cluster_x=cluster, count=0, sum_ns=0))
            row["count"] += 1
            row["sum_ns"] += stop - start
        elif short in ("elementwise_kernel", "vectorized_elementwise_kernel", "unrolled_elementwise_kernel"):
            label = "elementwise"
        elif short in ("gatherTopK", "indexFuncLargeIndex", "dispatch_bwd", "activate_bwd", "combine_bwd",
                       "pack_grad", "norm_sq", "adam_wire", "adam_wire_range", "ordered_merge"):
            label = short
        elif "kernel_cutlass_blackwell" in symbol:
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
                counts=dict(names), sum_ns=dict(durations), copies=copies, api=api, grouped=grouped)


def check_decode(mesh: dict, sample: dict, train: dict, steps: int) -> None:
    """背景：35B的首词由多词预填充给出，其余每个词各需30层递推与10层完整注意力。
    前因：解码核未执行或误入训练都会改变工作量。
    过程：按实际开关核对门控、更新、分片归约与小投影的发射数。
    后果：即使训练或预填充保持原路径也能发现解码回退。
    """
    fused = mesh.get("fusion", "off") == "all"
    delta_mode = mesh.get("decode_delta", "off")
    conv_delta = delta_mode == "conv_l2"
    delta = delta_mode != "off" and not conv_delta
    mode = mesh.get("decode_attn", "off")
    fused_peer = mesh.get("decode_reduce", "nccl") in ("fused_mc", "fused_uc")
    d = steps - 1
    expected = dict(tile_norm=(81 + d*(1 if fused_peer else 81)) * fused, head_phase=10*steps*fused,
                    delta_gates=(30 if (delta or conv_delta) else 30*steps) * fused,
                    decode_delta_kernel=30*d * delta, fused_conv1d_decode_delta=30*d * conv_delta,
                    decode_attn_kernel=10*d * (mode != "off"), decode_combine_kernel=10*d * mode.startswith("split"),
                    decode_ab_kernel=30*d * mesh.get("decode_ab_fuse", False),
                    router_ordered_pdl=40*d * mesh.get("decode_route_gemm", False),
                    shared_up_swiglu_ordered=10*d * mesh.get("decode_shared_fuse", False),
                    shared_down_gate_ordered=10*d * mesh.get("decode_shared_fuse", False))
    for symbol, count in expected.items():
        assert sample.get(symbol, 0) == count, f"{symbol}发射数异常"
        if symbol.startswith(("decode_", "fused_conv1d", "router_ordered", "shared_")):
            assert not train.get(symbol), "采样核意外进入训练"


def check_experts(meta: dict, info: dict, sample: dict, train: dict) -> None:
    """背景：每轮单步和预填充各80次路由投影。前因：V9仅替换单步。
    过程：分别核对两卡分组核次数、原始复制长度、量化次数与单次传输总量。
    后果：仅在模型图真正使用压缩权重且训练保持BF16时通过。
    """
    mesh, steps = meta["mesh"], meta["generated"]
    packed = mesh.get("ep_nvfp4", False)
    dsmem = mesh.get("decode_route_dsmem", False) or mesh.get("decode_route_gemm", False)
    decode = 40 * (steps - 1)
    v9 = decode if mesh.get("decode_ep_v9", False) else 0
    assert not v9 or packed, "V9仅允许压缩采样"
    routed, legacy = (40 if dsmem else 40 * steps), 40 * steps - v9
    expected_ep = dict(select_ep8=routed, histogram=routed, place=routed, dispatch=legacy, combine=legacy,
                       activate=0 if packed else legacy, route_decode_dsmem=decode * dsmem, gemv_mma=2 * legacy * packed,
                       project_v9=2 * v9, combine_v9=v9, prepare_v9=0 if dsmem else v9)
    for symbol, count in expected_ep.items():
        assert sample.get(symbol, 0) == count, f"{symbol}发射数量错误"
        if symbol.endswith("_v9") or symbol == "gemv_mma":
            assert not train.get(symbol), f"{symbol}误入训练"
    for key, n in (("grouped_1sm", 80*(steps-1)), ("grouped_2sm", 80), ("grouped_setup", 80*steps)):
        assert sample.get(key, 0) == n*int(not packed), "采样分组乘法未按模式发射"
    assert train["grouped_2sm"] == train["grouped_setup"] == 240*info["microbatches"], "训练乘法或指针准备数错误"
    mode = mesh.get("compact_ipc", "off")
    for role in ROLES.values():
        overlap = role == "trainer" and mesh.get("publish_schedule") == "adam-chunk8"
        ipc = info[role]["train_ipc" if overlap else "ipc"]
        if mode == "off":
            expected = int(role.startswith("sampler") or not mesh["direct_ipc"])
            assert sum(n for _, size, n in ipc["copies"] if size == meta["shard_bytes"]) == expected, "IPC整片复制次数不符"
            continue
        assert packed and meta["shard_bytes"] == COMPACT_BYTES, "压缩布局或长度不符"
        for op in ("quant_p1", "quant_p2"):
            assert ipc["counts"].get(op, 0) == (80 if role == "trainer" else 0), "压缩量化发射次数错误"
        chunk = mesh["ipc_chunk"]
        expected = Counter({EXPERT_OFFSET: 1, chunk*LAYER_NVFP4_BYTES: 40//chunk}) if mode == "pipelined" else Counter({COMPACT_BYTES: 1})
        actual = Counter()
        for kind, size, count in ipc["copies"]:
            # 跨训练区间时仅统计CUPTI编号10的对等复制。
            if size >= LAYER_NVFP4_BYTES and (not overlap or kind == 10):
                actual[size] += count
        copier = (role == "trainer") == (mode == "pipelined")
        assert actual == (expected if copier else Counter()), f"{role}压缩传输记录不符{actual}"


def check_optimizer(mesh: dict, train: dict) -> None:
    """背景：分段更新只替换P4。前因：按一次写回核判断会误报六段更新。
    过程：独立核对P3与两类写回核的次数。后果：重复发射或回退均会失败。
    """
    if mesh.get("fast_optim"):
        overlap = mesh.get("publish_schedule") == "adam-chunk8"
        assert train["pack_grad"] == train["norm_sq"] == 1, "梯度检查应只执行一次"
        actual = (train.get("adam_wire", 0), train.get("adam_wire_range", 0))
        assert actual == ((0, 6) if overlap else (1, 0)), "更新分段发射次数错误"
        assert not train.get("optimizer"), "融合优化器意外回退"
    else:
        assert train.get("optimizer"), "缺少原生优化器"


def analyze(folder: Path, backend: str) -> dict:
    """背景：第5批采样由一次预填充和多次解码组成，更新批有前向与两路反传。
    前因：同分跳步或漏掉一个投影会使计数失去可比性。
    过程：核对第5批使用过的长度与更新状态，比较两个进程的实际执行核数和打包量。
    后果：按实测的原生块刻度符号与白盒簇维度分别核对6400和600个乘法核。
    """
    logs = (folder / "profiler.log").read_text().splitlines()
    prefix = "35b-loop-" if backend == "mesh" else "4b-loop-"
    run = next(Path(s) for s in logs if s.startswith(str(LAB / "runs" / prefix)))
    batches = [json.loads(line) for line in (run / "batches.jsonl").read_text().splitlines()]
    step = batches[4]
    assert step["updated"] and step["width"] in [b["width"] for b in batches[:4]], "需要有更新且已预热的第5批"
    meta = json.loads((run / "summary.json").read_text())
    reuse = meta["reuse_pack"]
    info = dict(backend=backend, reuse_pack=reuse, directory=run.name, step=5, projections=meta["projections"],
                width=step["width"], active=step["active"], generated=meta["generated"],
                microbatches=step.get("microbatches", 1), capacity=meta.get("capacity", 256),
                nsys=subprocess.check_output(["nsys", "--version"], text=True).strip(),
                sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), LOOP)})
    for role in ROLES.values():
        db = sqlite3.connect((folder / f"{role}.sqlite").as_uri() + "?mode=ro", uri=True)
        try:
            phases = ("rollout", "train", "ipc", "repack") if role == "trainer" else ("rollout", "ipc", "repack")
            if role == "trainer" and meta.get("mesh", {}).get("publish_schedule") == "adam-chunk8":
                phases += ("train_ipc",)
            info[role] = {s: profile_stage(db, s) for s in phases}
        finally:
            db.close()
    info["mesh"] = meta.get("mesh")
    (folder / "trace.json").write_text(json.dumps(info, indent=2))
    train = info["trainer"]["train"]["counts"]
    sample = info["sampler"]["rollout"]["counts"]
    if backend == "mesh":
        assert meta["mesh"]["route"] == "warp" and meta["mesh"]["transport"] == "nccl", "时间线需要标准专家采样"
        steps, m = meta["generated"], info["microbatches"]
        check_experts(meta, info, sample, train)
        red_mode = meta["mesh"].get("decode_reduce", "nccl")
        fused_peer = red_mode in ("fused_mc", "fused_uc")
        peer = red_mode in ("unicast", "multicast")
        for role in ROLES.values():
            if role.startswith("sampler"):
                counts = info[role]["rollout"]["counts"]
                assert counts.get("parallel_sum", 0) == (steps-1)*80*int(peer), "单步通信核次数不符"
                assert counts.get("decode_ar_norm_tagged", 0) == (steps-1)*80*int(fused_peer), "融合单步归约归一化次数不符"
        check_decode(meta["mesh"], sample, train, steps)
        if meta["mesh"].get("train_allreduce", "off") != "off":
            assert train.get("train_reduce", 0) == 160*m*int(step.get("ar_certified", True)), "训练保序归约次数不符"
        learned = int(meta["mesh"].get("train_norm", False))
        assert train.get("tile_norm", 0) == train.get("rms_grad", 0) == 81*m*learned, "训练残差归一化次数错误"
        assert "head_phase" not in train and "delta_gates" not in train and "rms_grad" not in sample, "核角色错位"
        assert train["histogram"] == train["place"] == 40*m, "训练路由缺失"
        check_optimizer(meta["mesh"], train)
        if meta["mesh"].get("fast_moe"):
            for op in ("select_ep8", "ordered_merge", "combine_bwd", "activate_bwd", "dispatch_bwd"):
                assert train[op] == 40*m, "训练路由前反向次数错误"
            assert not train.get("gatherTopK"), "快速路由意外回退"
        if meta["mesh"].get("fast_grpo_head"):
            assert train.get("online_row_stats", 0) > 0 and train.get("online_row_stats") == train.get("fused_grad_bf16"), "策略头核发射数错误"
        return info
    expected = 200 if meta["projections"] == "rht" else 0
    rotated = {k: n for k, n in train.items() if k.startswith("train_pair<") and k.endswith("(int)2>")}
    assert len(rotated) == 2 * bool(expected) and all(n == expected for n in rotated.values()), "训练变换次数不符"
    assert not any(k.endswith("(int)2>") and k.startswith("train_pair<") for k in sample), "采样不应旋转激活"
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
    cli.add_argument("--backend", choices=("cute", "native", "mesh"), default="cute")
    cli.add_argument("--rht", action="store_true")
    cli.add_argument("--reuse-pack", action="store_true")
    cli.add_argument("--direct-ipc", action="store_true")
    cli.add_argument("--fast-optim", action="store_true")
    cli.add_argument("--fast-moe", action="store_true")
    cli.add_argument("--train-norm", action="store_true")
    cli.add_argument("--fusion", choices=("off", "all"), default="off")
    b300_decode.arguments(cli)
    nvfp4.arguments(cli)
    publish_arguments(cli)
    cli.add_argument("--decode-reduce", choices=PEER_MODES, default="nccl")
    cli.add_argument("--parallel-shared", action="store_true")
    cli.add_argument("--trace-group", action="store_true", help="同时记录四卡采样的到达时间")
    cli.add_argument("--response", type=int, choices=(32, 64, 96, 128, 256, 384), default=32)
    cli.add_argument("--capacity", type=int, choices=(256, 512, 768), default=256)
    cli.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = cli.parse_args()
    decode = b300_decode.flags(args) + nvfp4.flags(args)
    assert args.backend == "mesh" or not decode, "融合解码只用于35B"
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 5 << 30)
    assert args.backend == "mesh" or not (args.fast_moe or args.fast_optim), "仅35B支持快速训练"
    assert args.backend == "mesh" or not args.direct_ipc, "35B专用直接导出"
    assert args.backend == "mesh" or args.fusion == "off" and not args.train_norm, "融合仅用于35B"
    assert args.backend != "mesh" or not (args.reuse_pack or args.rht), "35B本轮使用BF16"
    assert args.backend == "mesh" or not args.parallel_shared and args.decode_reduce == "nccl", "通信选项仅用于35B"
    assert args.backend == "mesh" or (args.response, args.capacity) == (32, 256), "仅35B支持变长采集"
    flags = decode + publish_flags(args)
    if args.backend == "mesh":
        flags.extend(["--response", str(args.response), "--capacity", str(args.capacity)])
    if args.trace_group:
        assert args.backend == "mesh", "四卡时间线仅用于35B"
        ROLES.update({5: "sampler1", 6: "sampler2", 7: "sampler3"})
    flags.extend(["--fusion", args.fusion, "--decode-reduce", args.decode_reduce])
    for key in ("fast_optim", "fast_moe", "parallel_shared", "trace_group", "train_norm", "direct_ipc", "reuse_pack"):
        if vars(args)[key]:
            flags.append("--" + key.replace("_", "-"))
    if args.worker:
        launch(args.worker, int(os.environ["LOCAL_RANK"]), args.backend, args.rht, flags)
    folder = Path(tempfile.mkdtemp(prefix="trace-grpo-", dir=LAB / "runs"))
    print(folder, flush=True)
    cmd = ["torchrun", "--standalone", "--nproc-per-node=8", __file__, "--worker", str(folder), "--backend", args.backend]
    cmd.extend(flags)
    if args.rht:
        cmd.append("--rht")
    with (folder / "profiler.log").open("x") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=900)
        for role in ROLES.values():
            subprocess.run(["nsys", "export", "-t", "sqlite", "-o", str(folder / f"{role}.sqlite"),
                            str(folder / f"{role}.nsys-rep")], check=True, stdout=log, stderr=subprocess.STDOUT)
    report = analyze(folder, args.backend)
    print(report["trainer"]["train"]["counts"], report["sampler"]["rollout"]["counts"])
