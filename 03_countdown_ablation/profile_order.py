"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：分片的BF16归约顺序依赖通信库、消息尺寸和全组配置。
前因：一次四数求和常有多种顺序给出相同位模式，不能从单个样本反推执行次序。
过程：用19份独立输入筛选12种串行次序与3种二叉树，再检查实际组的解码自检。
后果：记录每行仍匹配的所有顺序，包括多解与无解。换用树算法时应拒绝错误的固定顺序。
"""

import json
import itertools
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist

from b300_micro_rl import TIMEOUT
from b300_peer import decode_peer
from prepare_assets import LAB, check_storage


def measure(rank: int) -> dict:
    """背景：选项基于行号模四切换相加顺序。
    前因：固定种子产生四份独立载荷，每个进程只提交本卡的一份。
    过程：每一轮都在同一消息尺寸执行原生归约，枚举BF16舍入点并按位求交。
    后果：统计每一种括号与次序在各行匹配的列数，保留歧义而不强行选出答案。
    """
    seq = [(a, b, c, d) for a, b, c, d in itertools.permutations(range(4)) if a < b]
    tree = [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)]
    matches = torch.ones((15, 64, 2048), device="cuda", dtype=torch.bool)
    gen = torch.Generator(device="cuda").manual_seed(2026)
    for _ in range(19):
        batch = torch.randn((4, 64, 2048), device="cuda", dtype=torch.bfloat16, generator=gen)
        target = batch[rank].clone()
        dist.all_reduce(target)
        ref = target.view(torch.int16)  # [T,H | 64,2048 | i16 | BF16原位模式]
        for i, (a, b, c, d) in enumerate(seq + tree):
            pair = batch[a] + batch[b]
            guess = pair + (batch[c] + batch[d]) if i >= 12 else (pair + batch[c]) + batch[d]
            bits = guess.view(torch.int16)  # [T,H | 64,2048 | i16 | BF16原位模式]
            matches[i] &= bits == ref
    totals = matches.sum(dim=0)
    columns = matches.sum(dim=2).T.contiguous().tolist()
    return dict(trials=19, seed=2026, chains=seq, trees=tree, counts=columns, unmatched=int((totals == 0).sum()),
                ambiguous=int((totals > 1).sum()), algorithm=os.environ.get("NCCL_ALGO", "auto"))


if __name__ == "__main__":
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 1 << 24)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 4 and rank == int(os.environ["RANK"]), "单机四卡"
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=TIMEOUT)
    try:
        report = measure(rank)
        rows = [None] * 4
        dist.all_gather_object(rows, report)
        assert all(r == report for r in rows), "各卡的候选顺序不一致"
        try:
            decode_peer(dist.group.WORLD, "multicast")
            report["accepted"] = True
        except AssertionError as error:
            if "逐行环形顺序不符" not in str(error):
                raise
            report["accepted"] = False
        if rank == 0:
            path = Path(tempfile.mkdtemp(prefix="peer-order-", dir=LAB / "runs"))
            print(path, flush=True)
            (path / "order.json").write_text(json.dumps(report))
        valid = all(row[(7, 10, 4, 0)[i % 4]] == 2048 for i, row in enumerate(report["counts"]))
        assert valid == report["accepted"], "实测顺序与运行时保护冲突"
    finally:
        dist.destroy_process_group()
