"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：四卡BF16的消息很短，本地内核或一次复制的时延足以改变不同实现的排名。
前因：只测NCCL默认配置或只查最大误差，无法判断对称内存、多播以及原生融合核的适用范围。
过程：为每种通信建立独立重放图，轮转测试同样的输入，另外逐批重写所有地址做压力核对。
后果：每项存四卡较慢时间、与NCCL及FP32参考的差异，异序原生结果不视为逐位替代。
"""

import hashlib
from importlib.metadata import version
import itertools
import json
import os
from pathlib import Path
import random
import tempfile

from flashinfer.comm.allreduce import allreduce_fusion, create_allreduce_fusion_workspace
from flashinfer.comm.trtllm_ar import AllReduceFusionPattern
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from b300_micro_rl import TIMEOUT
from b300_peer import LIB, Peer, create_peer, publish
from prepare_assets import LAB, check_storage

CALLS = 16
SHAPE = (64, 2048)
LAYOUTS = {"fence1": 1, "fence2": 2, "fence4": 4, "fence8": 8, "tag1": -1, "tag2": -2, "tag4": -4,
           "parallel64": -8, "parallel128": -16}
SYMM = ("one", "two", "two_in", "mc_one", "mc_in")
TRT = {f"trt_{step}_{order}_{acc}": (step == "one", order == "pdl", acc == "fp32")
       for step, order, acc in itertools.product(("one", "two"), ("plain", "pdl"), ("bf16", "fp32"))}


def launch(name: str, x: torch.Tensor, peers: dict[str, Peer], workspace: object) -> torch.Tensor:
    """背景：每种库对输入的原位改写与工作区约束不同。
    前因：把恢复输入的操作捕获在图内会使原位实现多计一轮复制。
    过程：调用原生入口或直接发布，保持同样的64行消息。工作区和输入恢复均在图外。
    后果：这里只返回真正的归约结果，后续统一比较。
    """
    if name in peers:
        return publish(x, peers[name])
    if name == "nccl":
        dist.all_reduce(x)
        return x
    out = torch.empty_like(x)
    if name in TRT:
        one, pdl, fp32 = TRT[name]
        allreduce_fusion(x, workspace, AllReduceFusionPattern.kAllReduce, launch_with_pdl=pdl,
                         output=out, use_oneshot=one, fp32_acc=fp32)
        return out
    group = dist.group.WORLD.group_name
    if name == "one":
        return torch.ops.symm_mem.one_shot_all_reduce_out(x, "sum", group, out)
    if name == "two":
        return torch.ops.symm_mem.two_shot_all_reduce_out(x, "sum", group, out)
    if name == "two_in":
        return torch.ops.symm_mem.two_shot_all_reduce_(x, "sum", group)
    if name == "mc_one":
        return torch.ops.symm_mem.multimem_one_shot_all_reduce_out(x, "sum", group, out)
    assert name == "mc_in", "未知对称内存操作"
    return torch.ops.symm_mem.multimem_all_reduce_(x, "sum", group)


def restore(rows: list, values: torch.Tensor) -> None:
    """背景：图内有16次互相独立的通信。
    前因：输入地址被原位写入，重复求和会改变数值。
    过程：在计时前逐一恢复当前卡的数据。
    后果：所有实现消费同样的原始消息。
    """
    for x, v in zip(rows, values, strict=True):
        x.copy_(v)


def capture(rows: list, peers: dict, workspace: object, names: list, source: torch.Tensor,
            expected: torch.Tensor, full: torch.Tensor) -> tuple:
    """背景：图捕获前各条通信路径均需预热。
    前因：只验证单卡的输出不足以发现其它卡加法次序改变。
    过程：比较各卡16次输出的BF16位模式，另对照完整FP32累加后舍入的参考。
    后果：不一致的原生库保留计时及差异数，自研候选有差异则立即终止。
    """
    graphs, checks = {}, {}
    for name in names:
        restore(rows, source)
        for x in rows:
            launch(name, x, peers, workspace)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = [launch(name, x, peers, workspace) for x in rows]
        restore(rows, source)
        graph.replay()
        result = torch.stack(out)
        assert torch.isfinite(result).all().item(), "输出有非有限值"
        actual = result.view(torch.int16)  # [C,T,H | 16,64,2048 | i16 | 同址位模式]
        native = expected.view(torch.int16)  # [C,T,H | 16,64,2048 | i16 | 同址位模式]
        reference = full.view(torch.int16)  # [C,T,H | 16,64,2048 | i16 | 同址位模式]
        stats = dict(nccl=int((actual != native).sum()), fp32=int((actual != reference).sum()),
                     peak=float((result.float() - expected.float()).abs().amax()))
        group = [None] * 4
        dist.all_gather_object(group, stats)
        checks[name] = group
        if name in peers or name == "nccl":
            assert not any(r["nccl"] for r in group), f"{name}改变原生位模式"
        graphs[name] = (graph, out)
    return graphs, checks


def stress(peers: dict, gen: torch.Generator) -> dict:
    """背景：连续图重放时固定值或偶数次发射可能掩盖旧代号。
    前因：每次都读同一个页，无法覆盖图首地址跨越两页的情况。
    过程：每张图15次发射，改变每次输入并让一张卡轮流延迟，按原生结果逐元素比较。
    后果：同时统计不同卡的输出与代号错误数。
    """
    x = torch.empty((15, 64, 2048), device="cuda", dtype=torch.bfloat16)
    graphs = {}
    for name, peer in peers.items():
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            outputs = [publish(v, peer) for v in x]
        graphs[name] = g, outputs
    failed = torch.zeros(len(graphs), dtype=torch.int64, device="cuda")
    for step in range(33):
        x.normal_(generator=gen)
        if step == 0:
            x[:, ::2, :32] = (512, 1, -512, 0.25)[dist.get_rank()]
        y = x.clone()
        for v in y:
            dist.all_reduce(v)
        ref = y.view(torch.int16)  # [C,T,H | 15,64,2048 | i16 | 连续]
        for j, (graph, outputs) in enumerate(graphs.values()):
            if (step + j) % 4 == dist.get_rank():
                torch.cuda._sleep(90000)
            graph.replay()
            test = torch.stack(outputs).view(torch.int16)  # [C,T,H | 15,64,2048 | i16 | 连续]
            failed[j] += (ref != test).sum()
    dist.all_reduce(failed)
    assert not failed.any().item(), "交错重放出现偏差"
    for graph, _ in graphs.values():
        graph.reset()
    return dict(replays=33, calls=15, delayed_cycles=90000, changed=dict(zip(peers, failed.tolist(), strict=True)))


def time_graphs(graphs: dict, rows: list, source: torch.Tensor) -> list:
    """背景：各卡计时起点和执行图开销存在波动。
    前因：不同通信启动时刻需要由同一个独立屏障对齐。
    过程：随机轮转32条路径，先恢复输入并同步组内流，事件间仅重放一次图。
    后果：每轮按四卡最慢耗时计入每次归约的平均微秒。
    """
    rng = random.Random(2026)
    names, results = list(graphs), []
    for i in range(28):
        rng.shuffle(names)
        for name in names:
            restore(rows, source)
            dist.barrier()
            first = torch.cuda.Event(enable_timing=True)
            last = torch.cuda.Event(enable_timing=True)
            first.record()
            graphs[name][0].replay()
            last.record()
            results.append((name, i, first, last))
    torch.cuda.synchronize()
    us = torch.tensor([a.elapsed_time(b)*1000/CALLS for _, _, a, b in results], device="cuda")
    dist.all_reduce(us, op=dist.ReduceOp.MAX)
    return [dict(mode=name, round=i-3, us=value) for (name, i, _, _), value in zip(results, us.tolist(), strict=True)
            if i >= 4]


if __name__ == "__main__":
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 1 << 30)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 4 and rank == int(os.environ["RANK"]), "单机四卡"
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    torch.manual_seed(2026)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=TIMEOUT)
    try:
        if rank == 0:
            folder = Path(tempfile.mkdtemp(prefix="peer-lab-", dir=LAB / "runs"))
            print(folder, flush=True)
        group = dist.group.WORLD
        workspace = create_allreduce_fusion_workspace(backend="trtllm", world_size=4, rank=rank,
                    max_token_num=64, hidden_dim=2048, dtype=torch.bfloat16, group=group, gpus_per_node=4)
        rows = [symm.empty(SHAPE, dtype=torch.bfloat16, device=torch.device("cuda", rank)) for _ in range(CALLS)]
        mappings = [symm.rendezvous(x, group) for x in rows]
        peers = {prefix + key: create_peer(group, prefix == "mc_", layout)
                 for prefix in ("uc_", "mc_") for key, layout in LAYOUTS.items()}
        names = ["nccl", *SYMM, *TRT, *peers]
        data = torch.randn((4, CALLS, *SHAPE), device="cuda", dtype=torch.bfloat16)
        original = data[rank].clone()
        ref = original.clone()
        for v in ref:
            dist.all_reduce(v)
        fp32 = data.float().sum(0).bfloat16()
        graphs, checks = capture(rows, peers, workspace, names, original, ref, fp32)
        samples = time_graphs(graphs, rows, original)
        for graph, _ in graphs.values():
            graph.reset()
        workspace.destroy()
        stats = stress(peers, torch.Generator(device="cuda").manual_seed(7090+rank))
        if rank == 0:
            info = dict(seed=2026, calls=CALLS, layouts=LAYOUTS, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                        nccl=torch.cuda.nccl.version(), flashinfer=version("flashinfer-python"), checks=checks,
                        stress=stats, samples=samples, library=hashlib.sha256(LIB.read_bytes()).hexdigest())
            (folder / "timing.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    finally:
        dist.destroy_process_group()
