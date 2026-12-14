"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：每片训练隐状态有11008×2048个BF16值，即45088768字节。
前因：多播需要对称区和两次屏障，训练还要求结果独立于下一次归约。
过程：先比较原位，再计入输入与输出复制，四卡最大事件耗时按ABBA保存。
后果：同时记录NCCL与FP32参考误差，识别加法顺序差异。
"""
import json
import os
from pathlib import Path
from statistics import median
import time

import torch
import torch.distributed as dist

from b300_ep import Shard, allocate, bind, reduce

ROWS, WIDTH, REPEATS = 11008, 2048, 8


def measure(name: str, staged: bool) -> float:
    """背景：8次独立输入每次归约后都被覆盖。
    前因：把还原时间计入原位测量会混入额外带宽。
    过程：预先还原，事件间执行8轮，跨卡取最大。
    后果：保留两次屏障开销，另测训练所需复制。
    """
    if not staged:
        for block in buffers:
            block.row.copy_(source)
    dist.barrier()
    start.record()
    for buf, out in zip(buffers, outputs, strict=True):
        if not staged:
            reduce(buf, name)
        elif name == "nccl":
            out.copy_(source)
            dist.all_reduce(out)
        else:
            buf.row.copy_(source)
            reduce(buf, name)
            out.copy_(buf.row)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / REPEATS


def accuracy(name: str) -> dict:
    """背景：四路BF16相加的中间舍入依赖通信算法。
    前因：仅对照和为10的整数无法发现累加差异。
    过程：相同随机输入上分别与NCCL和FP32归约求差，另对照组内广播。
    后果：四卡输出必须一致，保留逐位差异数量和相对二范数。
    """
    buf = buffers[0]
    buf.row.copy_(source)
    reduce(buf, name)
    same = buf.row.clone()
    dist.broadcast(same, 0)
    assert torch.equal(buf.row, same), "多卡输出分裂"
    actual = buf.row.float()
    err = (actual - full).norm() / full.norm()
    assert err < 0.01, "相对FP32误差过大"
    return dict(vs_nccl=(actual-native.float()).norm().item()/native.float().norm().item(),
                vs_fp32=err.item(), diff_nccl=(buf.row != native).sum().item(),
                diff_rounded=(buf.row != full.bfloat16()).sum().item())


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        torch.manual_seed(2026 + rank)
        source = torch.randn(ROWS, WIDTH, dtype=torch.bfloat16, device="cuda")
        native, full = source.clone(), source.float()
        dist.all_reduce(native)
        dist.all_reduce(full)
        shard = Shard(rank, 0, {}, {}, bind())
        buffers = [allocate(source, shard, dist.group.WORLD) for _ in range(REPEATS)]
        outputs = [torch.empty_like(source) for _ in buffers]
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        names = ("nccl", "mc", "mc4")
        checks = {name: accuracy(name) for name in names}
        samples, summaries = {}, {}
        for stage in (False, True):
            for name in names:
                measure(name, stage)
            rounds = []
            begun = time.monotonic()
            done = torch.zeros(1, device="cuda", dtype=torch.int32)
            while True:
                trial = [measure(name, stage) for name in ("nccl", "mc", "mc4", "mc4", "mc", "nccl")]
                rounds.append(trial)
                if rank == 0 and time.monotonic() - begun >= 5:
                    done.fill_(1)
                dist.broadcast(done, 0)
                if done.item():
                    break
            samples[str(stage)] = rounds
            slower = torch.tensor(rounds, device="cuda")
            dist.all_reduce(slower, op=dist.ReduceOp.MAX)
            times = slower.tolist()
            for i, name in enumerate(names):
                us = median([r[j] for r in times for j in (i, 5-i)])
                summaries[f"{name}_{stage}"] = dict(us=us, gb_s=source.nbytes/us/1000, rounds=len(times))
        report = dict(bytes=source.nbytes, checks=checks, medians=summaries, samples_us=samples)
        path = Path(os.environ["V"]) / f"reduce-{rank}.json"
        path.write_text(json.dumps(report, allow_nan=False))
        if rank == 0:
            print(checks, summaries, flush=True)
    finally:
        dist.destroy_process_group()
