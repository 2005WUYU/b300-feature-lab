"""【建议Review阅读顺序第2/3步】在完整逻辑批边界保存双副本训练状态。
背景：分片优化器的每张卡只拥有部分专家的主权重和动量。
前因：采样版本不能推断已消耗的题数，模型检查点也不含优化器和随机流。
过程：各卡独立写入非活动槽，全部完成后原子切换清单，恢复时逐张量原位复制。
后果：不保存裸指针、临时梯度或量化影子，中途写入失败仍可读取上一轮。
"""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist

from b300_colocate import ColocateAdam


def data_config(args: argparse.Namespace) -> dict:
    """背景：题序依赖切分、种子与每次采样的题数。前因：改动这些条件会使相同游标指向另一题。
    过程：保存重建题序与参数归属所需的配置。后果：续训时允许延长总批数。"""
    keys = ("task", "seed", "logical_batch", "capacity", "response", "ppo_minibatches", "expert_zero1", "cot", "equations")
    return {key: vars(args)[key] for key in keys}


def save_state(folder: Path, optimizer: ColocateAdam, cursor: int, args: argparse.Namespace) -> None:
    """背景：每次写回后的三个FP32张量都已持久化在优化器中。前因：全量克隆会耗尽设备内存。
    过程：按归属顺序直接序列化，写入全部分片后才切换到新清单。
    后果：目录轮换两个槽，旧清单在写入期间保持有效。"""
    world, opt = optimizer.groups.world_group, optimizer.opt
    rank = world.rank()
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "latest.json"
    slot = 1 - json.loads(manifest.read_text())["slot"] if manifest.exists() else 0
    meta = dict(slot=slot, cursor=cursor, step=opt.step, world=world.size(), data=data_config(args))
    device = opt.masters[0].device
    rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
    path = folder / f"state-{slot}-rank-{rank}.pt"
    torch.save(dict(meta=meta, rank=rank, names=[k for k, _ in opt.params], masters=opt.masters,
                    moments=opt.moments, lr=opt.lr, rng=rng), path)
    if world.size() > 1:
        dist.barrier(group=world)
    if rank == 0:
        temporary = folder / "latest.json.tmp"
        temporary.write_text(json.dumps(meta))
        temporary.replace(manifest)
    if world.size() > 1:
        dist.barrier(group=world)


@torch.no_grad()
def load_state(folder: Path, optimizer: ColocateAdam, args: argparse.Namespace) -> tuple[int, torch.Tensor]:
    """背景：融合表已经持有主权重、模型和两个动量的设备地址。前因：替换张量会使地址失效。
    过程：核验清单与本卡归属，按CPU映射原位恢复并广播非归属专家。
    后果：返回真实采样游标和随机流状态，调用者在解码图预热后恢复随机流。"""
    world, opt = optimizer.groups.world_group, optimizer.opt
    meta = json.loads((folder / "latest.json").read_text())
    assert meta["world"] == world.size() and meta["data"] == data_config(args), "并行配置或数据序列不一致"
    assert 0 <= meta["cursor"] <= args.steps and 0 <= meta["step"] <= meta["cursor"] * args.ppo_minibatches, "游标越界"
    assert not args.updates or meta["step"] <= args.updates, "已超过目标步数"
    path = folder / f"state-{meta['slot']}-rank-{world.rank()}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert state["rank"] == world.rank() and state["meta"] == meta, "分片版本或进程号错误"
    assert state["names"] == [k for k, _ in opt.params], "优化器参数归属或顺序不同"
    for i, (_, p) in enumerate(opt.params):
        targets = (opt.masters[i], *opt.moments[i])
        sources = (state["masters"][i], *state["moments"][i])
        for target, source in zip(targets, sources, strict=True):
            assert target.shape == source.shape and target.dtype == source.dtype, "优化器张量形状或精度错误"
            target.copy_(source)
        p.copy_(opt.masters[i])
    opt.step, opt.lr = meta["step"], state["lr"]
    optimizer.sync_experts()
    return meta["cursor"], state["rng"].clone()
