"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：4对卡同时发送真实35B分片，量化可能与NVLink传输重叠。
前因：只测一次静态副本会漏掉量化和后续覆盖错误。
过程：每轮对称交替测BF16、整块拉取与两种分块直推，逐次经独立NCCL传输核对字节。
后果：保留每卡全部样本及更新标记，校验不计入刷新。
"""
import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from ablation import MOE, TP
from b300_ep_nvfp4 import bind_nvfp4
from b300_ipc_nvfp4 import COMPACT_BYTES, bind_compact_views, build_compact_layout, close_compact_pair
from b300_ipc_nvfp4 import open_compact_pair, publish_compact_nvfp4
from b300_mesh import SHARD_BYTES, load_mesh, load_parts
from b300_micro_rl import TIMEOUT, WORLD, close_pair, exported, local_group, open_pair, refresh
from prepare_assets import LAB

MODES = ("bf16", "bulk", "push4", "push8")
ROUNDS, WARM = 10, 2


def measure(rank: int, device: torch.device) -> list:
    """背景：每卡各有一块完整分片和一块压缩分片，两种传输方向独立映射。
    前因：权重别名和IPC句柄必须在进入交替计时前稳定。
    过程：在训练端以两种布局存放非专家张量，路由专家仅有一套真实BF16源。
    后果：只在压缩试验内执行40层重新量化，直推和拉取写入同一块接收区。
    """
    group = local_group(rank)
    training = rank < TP
    src = open_pair(rank, device, SHARD_BYTES)
    pull = open_compact_pair(rank, device)
    push = open_compact_pair(rank, device, reverse=True)
    wire = exported(pull if training else push, COMPACT_BYTES, device)
    path = LAB/"models"/Path(MOE).name
    lib = bind_nvfp4()
    if training:
        raw = exported(src, SHARD_BYTES, device)
        _, parts, _, mesh = load_mesh(path, group, raw)
    else:
        raw = wire.new_empty(SHARD_BYTES)  # [B | 17372518816 | u8 | 整片基线接收区]
        _, parts = load_parts(path, group.rank())
    compact = bind_compact_views(build_compact_layout(parts, group.rank()), wire, lib)
    weights = None
    if training:
        for name, dest in compact.weights.items():
            dest.copy_(parts[name])
        weights = dict(parts)
        weights.update(compact.weights)
    compute, copy = torch.cuda.Stream(), torch.cuda.Stream()
    samples = []
    for r in range(WARM + ROUNDS):
        for mode in (*MODES, *reversed(MODES)):
            version = len(samples)+1
            if training:
                parts["norm.weight"][0].fill_(version)
                weights["norm.weight"][0].fill_(version)
                parts["layers.39.mlp.experts.down_proj"][0, 0, :16].fill_(version/1024)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            if mode == "bf16":
                ms = refresh(rank, src, raw, True, True)
            else:
                chunk = {"bulk": 0, "push4": 4, "push8": 8}[mode]
                ms = publish_compact_nvfp4(rank, pull, compact, weights, lib, compute, copy,
                                           push if chunk else 0, chunk, True)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter()-begin)*1000
            if not training and mode != "bf16":
                assert compact.weights["norm.weight"][0].item() == version, "采样端未收到最新非专家版本"
            samples.append(dict(round=r-WARM, mode=mode, version=version, refresh_ms=ms,
                                check_and_sync_ms=elapsed-ms, verified=True))
    close_compact_pair(rank, push, True)
    close_compact_pair(rank, pull)
    close_pair(rank, src)
    return samples


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    assert __debug__ and os.environ.get("TMPDIR") == str(LAB/"tmp"), "需要本地缓存与断言"
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["RANK"]) == rank and int(os.environ["WORLD_SIZE"]) == WORLD, "需要本机八卡"
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=device, timeout=TIMEOUT)
    try:
        rows = measure(rank, device)
        (args.output/f"ipc-{rank}.json").write_text(json.dumps(rows, allow_nan=False))
        print(rank, len(rows), "OK", flush=True)
    finally:
        dist.destroy_process_group()
