"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：通信方式和共享专家调度都可能影响完整解码，必须分别设对照。
前因：仅检查最终词号或单独重放通信核会忽略路由、缓存及重叠等待。
过程：先对同一参考的全部层状态、末词分数和缓存逐位检查，再捕获独立图交错计时。
后果：双流与交换核分别消融，每种配置都读取同样的词并核对对数概率。
"""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist

from ablation import TP
import b300_decode
from b300_fusion import LIB as FUSED, create
from b300_mesh import Mesh, load_mesh
from b300_micro_rl import TIMEOUT
from b300_peer import LIB, decode_peer
from b300_prefill import prepare
from b300_rollout import capture, rollout
from prepare_assets import LAB, check_storage
from profile_mesh import benchmark, forced
from verify_fusion import inputs, inspect, record

OPTIONS = {"serial": (False, "nccl"), "parallel": (True, "nccl"), "unicast": (False, "unicast"),
           "both": (True, "unicast"), "multicast": (False, "multicast"), "both_mc": (True, "multicast")}


def check_and_capture(folder: Path | None, ids: torch.Tensor, words: list, w: dict, cfg: dict,
                      mesh: Mesh, info: dict) -> dict:
    """背景：多个图共享权重但各自持有状态、流及独立的通信映射。
    前因：把分片结果误当成全局结果，或复用另一张图的控制字都会使验证失真。
    过程：逐方案比对四张卡上全部记录，随后捕获单步解码和独立预填充。
    后果：移交给固定前缀回放器，任一分片出现差异都不发布计时。
    """
    graphs = {}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    mesh.fusion = create("all")
    # 先为所有配置建立通信映射并做组内自检，避免在基线图运行期间增加临时通信图。
    plans = {name: replace(mesh, side=torch.cuda.Stream() if parallel else None, peer=decode_peer(mesh.group, method))
             for name, (parallel, method) in info["variants"].items()}
    info["sentinel_ms"] = {}
    ref = record(ids, words, mesh, w, cfg)
    info.update(scalars_per_rank=sum(v.numel() for v in ref.values()), tensors_per_rank=len(ref), cases={})
    for name, plan in plans.items():
        report = inspect(record(ids, words, plan, w, cfg), ref)
        group = [None] * TP
        dist.all_gather_object(group, report)
        info["cases"][name] = group
        if folder:
            (folder / "precision.json").write_text(json.dumps(info, indent=2))
            print(name, [sum(g.values()) for g in group], flush=True)
        assert not any(group), f"{name}全层比较失败"
        decoder = capture(ids, w, cfg, mesh.group, True, plan)
        pre = prepare(ids, w, cfg, mesh.group, decoder.cache, plan, 1)
        graphs[name] = decoder, pre
        if len(graphs) == 1:
            initial, _ = rollout(decoder, ids, w, cfg, mesh.group, 32, True, events)
            sequence = initial.T.contiguous()  # [S,B | 32,64 | int64 | 逐位置连续]
        base, prompt = next(iter(graphs.values()))
        info["sentinel_ms"][name] = [forced(base, prompt, ids, w, sequence, events)[2][2] for _ in range(3)]
    if folder:
        (folder / "precision.json").write_text(json.dumps(info, indent=2))
    return graphs


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--only", choices=OPTIONS, help="每次只捕获一种配置，用独立进程隔离组图引入的时延变化")
    b300_decode.arguments(cli)
    args = cli.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 1 << 30)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP and rank == int(os.environ["RANK"]), "单机四卡"
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=TIMEOUT)
    try:
        folder = None
        if rank == 0:
            folder = Path(tempfile.mkdtemp(prefix="mesh-links-", dir=LAB / "runs"))
            print(folder, flush=True)
        ref, ids, words = inputs(args.reference, rank)
        cfg, w, wire, mesh = load_mesh(LAB / "models" / Path(ref["model"]).name, dist.group.WORLD)
        # 背景：同一解码核要单独比较通信和共享专家。前因：改变算术顺序会混入数值偏差。
        # 过程：基准与各通信组共用选中的解码计划。后果：保留全部252个张量的逐位检查。
        mesh.decode = b300_decode.build(args)
        info = dict(reference=ref, library=hashlib.sha256(LIB.read_bytes()).hexdigest(),
                    fusion=hashlib.sha256(FUSED.read_bytes()).hexdigest(), variants={args.only: OPTIONS[args.only]} if args.only else OPTIONS)
        if mesh.decode is not None:
            info["decode"] = b300_decode.flags(args)
        graphs = check_and_capture(folder, ids, words, w, cfg, mesh, info)
        stats = benchmark(ids, w, cfg, mesh, fusion=True, prepared=graphs)
        if folder:
            (folder / "timing.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    finally:
        dist.destroy_process_group()
