"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：NVFP4量化可能改变路由和词分布，首个贪心分叉后输入将不同。
前因：直接比较各自生成的后续答案无法隔离权重量化误差。
过程：分别启用独立的V2与V3进程，固定V2前缀计时，随后重算全词表与长程状态。
后果：给出首词和31步的四卡最慢事件及同词概率偏差，附加复核不参与计时。
"""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

import b300_decode
from ablation import MOE, TP
from b300_fusion import create
from b300_mesh import Mesh, load_mesh
from b300_micro_rl import TIMEOUT
from b300_nvfp4_sync import load_inference
from b300_peer import decode_peer
from prepare_assets import LAB
from profile_decode_mesh import errors, measure
from verify_decode_scores import forward_steps, verify
from verify_fusion import inputs


def configure(mesh: Mesh, args: argparse.Namespace) -> None:
    """背景：V2和V3有相同的解码核。前因：不同多播映射或共享策略会改变时延。
    过程：分别创建侧流、独立多播映射和解码计划。后果：两套配置只改变路由专家投影。
    """
    mesh.fusion = create("all")
    mesh.side = torch.cuda.Stream()
    mesh.peer = decode_peer(mesh.group, "multicast")
    mesh.decode = b300_decode.build(args)


def evaluate(args: argparse.Namespace, rank: int) -> None:
    """背景：每个进程只为一个候选捕获图。前因：附加的BF16副本会影响采样显存记录。
    过程：先完成独立计时，保存图释放后的峰值，再重载BF16权重作逐位置检查。
    后果：相同输入覆盖预填充及全部31次状态递推。
    """
    group = dist.group.WORLD
    meta, ids, _ = inputs(args.reference, rank)
    assert meta["model"] == MOE and bool(args.baseline) == args.ep_nvfp4, "需要3.5模型和对应的V2前缀"
    folder = LAB/"models"/Path(MOE).name
    loader = load_inference if args.ep_nvfp4 else load_mesh
    cfg, weights, wire, mesh = loader(folder, group)
    configure(mesh, args)
    info = dict(reference=meta, common=[s for s in b300_decode.flags(args) if s != "--decode-ep-v9"], wire_bytes=wire.nbytes,
                flags=["--ep-nvfp4"] if args.ep_nvfp4 else [])
    if args.decode_ep_v9:
        info["flags"].append("--decode-ep-v9")
    if args.baseline:
        ref = json.loads(args.baseline.read_text())
        assert ref["common"] == info["common"], "V2解码开关不一致"
    measure(args, ids, weights, cfg, mesh, info)
    info["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    if rank == 0:
        (args.output/"timing.json").write_text(json.dumps(info, allow_nan=False))
        print(info["flags"], info["medians_ms"], info["top1"], info["max_abs"], info["rel_l2"], flush=True)
    if not args.ep_nvfp4:
        return
    words = ids.new_tensor(ref["words"])  # [S,B | 32,64 | int64 | 原版逐步胜出词]
    mesh.route_ends = []
    state, candidate = forward_steps(ids, words, weights, cfg, mesh)
    ends = torch.stack(mesh.route_ends)  # [S×L,E | 1280,64 | int32 | 按位置和层排列]
    assert ends.shape == (1280, 64), "逐层路由记录不全"
    (args.output/f"ends-{rank}.json").write_text(json.dumps(ends.tolist()))
    mesh.route_ends = None
    config, bf16, backing, original = load_mesh(folder, group)
    configure(original, args)
    base, reference = forward_steps(ids, words, bf16, config, original)
    assert all(s.argmax(1).tolist() == t for s, t in zip(reference, ref["words"], strict=True)), "重放未复现V2词号"
    stats = errors(state, base, 1456)
    (args.output/f"long-{rank}.json").write_text(json.dumps(stats, allow_nan=False))
    if rank == 0:
        report = verify(candidate, reference, info, words)
        (args.output/"distribution.json").write_text(json.dumps(report, allow_nan=False))
        print("KL", report["kl"], report["worst_kl"], "logp", report["max_abs"], report["rel_l2"], flush=True)
    dist.barrier()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--ep-nvfp4", action="store_true")
    b300_decode.arguments(cli)
    args = cli.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    assert __debug__ and os.environ.get("TMPDIR") == str(LAB/"tmp"), "需通过run_local.sh启动"
    assert int(os.environ["WORLD_SIZE"]) == TP and rank == int(os.environ["RANK"]), "仅支持本机四卡"
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=TIMEOUT)
    try:
        evaluate(args, rank)
    finally:
        dist.destroy_process_group()
