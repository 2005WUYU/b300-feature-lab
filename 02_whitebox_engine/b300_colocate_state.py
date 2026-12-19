"""【建议Review阅读顺序第2/3步】在完整逻辑批边界保存双副本训练状态。
背景：分片优化器的每张卡只拥有部分专家的主权重和动量。
前因：采样版本不能推断已消耗的题数，模型检查点也不含优化器和随机流。
过程：各卡独立写入非活动槽，全部完成后原子切换清单，恢复时逐张量原位复制。
后果：不保存裸指针、临时梯度或量化影子，中途写入失败仍可读取上一轮。
"""

import argparse
import json
import os
from pathlib import Path
import re
import tempfile

import torch
import torch.distributed as dist

from b300_colocate import ColocateAdam
from b300_checkpoint import Checkpoints


def data_config(args: argparse.Namespace) -> dict:
    """背景：题序依赖切分、种子与每次采样的题数。前因：改动这些条件会使相同游标指向另一题。
    过程：保存重建题序与参数归属所需的配置。后果：续训时允许延长总批数。"""
    keys = ("task", "seed", "logical_batch", "capacity", "response", "ppo_minibatches", "expert_zero1", "cot", "equations")
    data = {key: vars(args)[key] for key in keys}
    data.update(dataset_digest=vars(args).get("dataset_digest"), epochs=vars(args).get("epochs", 0),
                rolling_pool=vars(args).get("rolling_pool", False), clean_v11=vars(args).get("clean_v11", False))
    if data["rolling_pool"] or data["epochs"]:
        data["decode_slots"] = args.decode_slots
    return data


def restore_checkpoints(args: argparse.Namespace) -> Checkpoints:
    """背景：导出模型和保存优化器可能相差多次更新。前因：中断可发生在目录发布和切换链接之间。
    过程：只认根目录下带完整元数据的真实版本目录，核对原链接，恢复最高分和最后导出步号。
    后果：重放旧游标不会覆盖已有版本，清理旧最佳时绝不把链接本身或外部路径交给删除函数。"""
    checkpoints = Checkpoints(args)
    if not args.resume_state:
        return checkpoints
    root = args.save_dir
    link = root / "best"
    checkpoints.best = vars(args).get("best_score", -1.)
    checkpoints.last = vars(args).get("last_checkpoint", 0)
    versions = {}
    for path in sorted(root.glob("update-*")):
        if not re.fullmatch(r"update-\d{6,}", path.name):
            continue
        assert not path.is_symlink() and path.is_dir(), "版本目录不能是链接"
        meta = json.loads((path / "checkpoint_meta.json").read_text())
        step = meta["update_step"]
        assert path.name == f"update-{step:06d}", "检查点目录与版本号不一致"
        checkpoints.last = max(checkpoints.last, step)
        score = meta["eval_score"]
        versions[path] = (score if score is not None else -1., step if score is None else -step)
    if link.is_symlink():
        assert root / link.readlink() in versions, "最佳链接必须指向本次导出目录内的完整模型"
    if versions:
        best = max(versions, key=versions.__getitem__)
        checkpoints.best = max(checkpoints.best, versions[best][0])
        checkpoints.previous = best
        if not link.is_symlink() or link.readlink() != Path(best.name):
            with tempfile.TemporaryDirectory(dir=root) as folder:
                staged = Path(folder) / "best"
                staged.symlink_to(best.name, target_is_directory=True)
                staged.replace(link)
    return checkpoints


def save_state(folder: Path, optimizer: ColocateAdam, cursor: int, args: argparse.Namespace,
               best_score: float | None = None) -> None:
    """背景：每次写回后的三个FP32张量都已持久化在优化器中。前因：全量克隆会耗尽设备内存。
    过程：按归属顺序直接序列化，写入全部分片后才切换到新清单。
    后果：目录轮换两个槽，旧清单在写入期间保持有效。"""
    world, opt = optimizer.groups.world_group, optimizer.opt
    rank = world.rank()
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "latest.json"
    slot = 1 - json.loads(manifest.read_text())["slot"] if manifest.exists() else 0
    scores = [vars(args).get("best_score", -1.) if best_score is None else best_score, vars(args).get("last_checkpoint", 0)]
    if world.size() > 1:
        dist.broadcast_object_list(scores, src=0, group=world)
    meta = dict(slot=slot, cursor=cursor, step=opt.step, world=world.size(), data=data_config(args),
                best_score=scores[0], last_checkpoint=scores[1])
    device = opt.masters[0].device
    rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
    path = folder / f"state-{slot}-rank-{rank}.pt"
    with path.open("wb") as file:
        torch.save(dict(meta=meta, rank=rank, names=[k for k, _ in opt.params], masters=opt.masters,
                        moments=opt.moments, lr=opt.lr, rng=rng), file)
        file.flush()
        os.fsync(file.fileno())
    if world.size() > 1:
        dist.barrier(group=world)
    if rank == 0:
        temporary = folder / "latest.json.tmp"
        with temporary.open("w") as file:
            json.dump(meta, file, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        directory = os.open(folder, os.O_DIRECTORY)
        try:
            os.fsync(directory)
            temporary.replace(manifest)
            os.fsync(directory)
        finally:
            os.close(directory)
    if world.size() > 1:
        dist.barrier(group=world)


@torch.no_grad()
def load_state(folder: Path, optimizer: ColocateAdam, args: argparse.Namespace) -> tuple[int, torch.Tensor]:
    """背景：融合表已经持有主权重、模型和两个动量的设备地址。前因：替换张量会使地址失效。
    过程：核验清单与本卡归属，按CPU映射原位恢复并广播非归属专家。
    后果：返回真实采样游标和随机流状态，调用者在解码图预热后恢复随机流。"""
    world, opt = optimizer.groups.world_group, optimizer.opt
    meta = json.loads((folder / "latest.json").read_text())
    saved = dict(dataset_digest=None, epochs=0, rolling_pool=False, clean_v11=False)
    saved.update(meta["data"])
    assert meta["world"] == world.size() and saved == data_config(args), "并行配置或数据序列不一致"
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
    args.best_score, args.last_checkpoint = meta.get("best_score", -1.), meta.get("last_checkpoint", 0)
    optimizer.sync_experts()
    return meta["cursor"], state["rng"].clone()
