"""【建议Review阅读顺序第4/4步】在完整逻辑批边界发布与恢复双槽训练状态。
背景：各进程的参数归属和随机流可不同，游标也可与优化器步号不同。
前因：提前切换清单或边校验边恢复可能留下不完整的训练版本。
过程：写入非活动槽后共同发布清单，恢复时全组先核验再原位复制。
后果：保留旧存档格式与存储地址，随机流交由调用方在图预热后恢复。
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist

from . import OptimizerAdapter

T = torch.Tensor
PG = dist.ProcessGroup


def _coordinate(group: PG | None, error: Exception | None, progress: tuple = ()) -> None:
    """背景：分片的读写或校验可能仅在一处失败。前因：其他进程继续同步参数会阻塞。
    过程：各进程交换错误摘要和公共进度，在任何进程进入下一阶段前达成一致。
    后果：本地保留原异常，远端也能报告具体失败进程。"""
    reports = []
    if group is not None and group.size() > 1:
        reports = [None] * group.size()
        dist.all_gather_object(reports, (None if error is None else repr(error), progress), group=group)
    if error is not None:
        raise error
    for rank, (failure, _) in enumerate(reports):
        if failure is not None:
            raise RuntimeError(f"checkpoint failure on rank {rank}: {failure}")
    if any(other != progress for _, other in reports):
        raise ValueError("checkpoint metadata or learning rate differs across ranks")


def _atomic_write(path: Path, payload: dict, manifest: bool = False) -> None:
    """背景：旧分片可能仍被只读映射。前因：直接截断文件会破坏现有映射。
    过程：同目录临时写入并刷盘，原子替换后再同步目录。
    后果：目标路径只指向完整文件，失败时清理临时文件。"""
    file = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            if manifest:
                file.write(json.dumps(payload, allow_nan=False).encode("utf-8"))
            else:
                torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
            temporary.replace(path)
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def save_state(folder: Path, optimizer: OptimizerAdapter, world_group: PG | None, cursor: int,
               data_fingerprint: Mapping, best_score: float = -1., last_checkpoint: int = 0) -> None:
    """背景：每个进程只持有自己负责的主权重和动量。前因：额外克隆会增加峰值内存。
    过程：保留原顺序直接写入非活动槽，所有分片落盘后由组内零号进程发布清单。
    后果：写入期间旧清单仍有效，所有进程确认发布结果后才返回。"""
    folder = Path(folder)
    rank, world = (0, 1) if world_group is None else (world_group.rank(), world_group.size())
    scores = [best_score, last_checkpoint]
    if world > 1:
        dist.broadcast_object_list(scores, group_src=0, group=world_group)
    manifest = folder / "latest.json"
    error = None
    progress = ()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        slot = 1 - json.loads(manifest.read_text())["slot"] if manifest.exists() else 0
        if slot not in (0, 1):
            raise ValueError("invalid checkpoint slot")
        meta = dict(slot=slot, cursor=cursor, step=optimizer.step(), world=world, data=dict(data_fingerprint),
                    best_score=scores[0], last_checkpoint=scores[1])
        lr = optimizer.learning_rate()
        progress = (meta, lr)
    except Exception as exc:
        error = exc
    _coordinate(world_group, error, progress)
    try:
        masters = optimizer.masters()
        device = masters[0].device if masters else torch.device("cpu")
        rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
        names = [name for name, _ in optimizer.parameters()]
        payload = dict(meta=meta, rank=rank, names=names, masters=masters, moments=optimizer.moments(), lr=lr, rng=rng)
        _atomic_write(folder / f"state-{slot}-rank-{rank}.pt", payload)
    except Exception as exc:
        error = exc
    _coordinate(world_group, error)
    if rank == 0:
        try:
            _atomic_write(manifest, meta, manifest=True)
        except Exception as exc:
            error = exc
    _coordinate(world_group, error)


def _validate_manifest(meta: dict, world: int, expected: Mapping, max_steps: int, ppo_minibatches: int,
                       max_updates: int, compat_defaults: Mapping | None) -> None:
    """背景：题序配置由应用提供，历史清单可缺少后来增加的字段。
    前因：覆盖已保存的值会掩盖不兼容的续训配置。
    过程：只补缺失值，核对数据、进程数、游标与实际更新上界。
    后果：允许延长训练，拒绝错位的采样版本。"""
    saved = dict(compat_defaults or {})
    saved.update(meta["data"])
    if meta["world"] != world or saved != expected:
        raise ValueError("checkpoint world size or data fingerprint mismatch")
    if any(type(meta[key]) is not int for key in ("slot", "world", "cursor", "step")) or meta["slot"] not in (0, 1):
        raise ValueError("invalid checkpoint slot or progress type")
    if not 0 <= meta["cursor"] <= max_steps or not 0 <= meta["step"] <= meta["cursor"] * ppo_minibatches:
        raise ValueError("checkpoint cursor or optimizer step out of range")
    if max_updates and meta["step"] > max_updates:
        raise ValueError("checkpoint exceeds requested optimizer updates")
    if not math.isfinite(meta.get("best_score", -1.)) or type(meta.get("last_checkpoint", 0)) is not int:
        raise ValueError("invalid checkpoint score or export step")


def _validate_shard(state: dict, meta: dict, rank: int, params: list[tuple[str, T]], masters: list[T],
                    moments: list[tuple[T, T]]) -> None:
    """背景：每个进程有独立的有序参数表。前因：只检查名称集合会错配同形状的参数。
    过程：核对分片版本、完整名称序列、列表长度与每个张量的精度、形状和布局。
    后果：即使最后一个动量异常，现有权重也尚未被改写。"""
    if type(state["rank"]) is not int or state["rank"] != rank or state["meta"] != meta:
        raise ValueError("checkpoint rank or metadata mismatch")
    if state["names"] != [name for name, _ in params]:
        raise ValueError("optimizer parameter ownership or order mismatch")
    if not len(params) == len(masters) == len(moments) == len(state["masters"]) == len(state["moments"]):
        raise ValueError("optimizer tensor list length mismatch")
    if type(state["lr"]) not in (int, float) or not math.isfinite(state["lr"]) or state["lr"] < 0:
        raise ValueError("invalid checkpoint learning rate")
    rng = state["rng"]
    if (not isinstance(rng, T) or rng.dtype != torch.uint8 or rng.ndim != 1 or not rng.numel()
            or not rng.is_contiguous() or rng.device.type != "cpu"):
        raise ValueError("invalid checkpoint RNG state")
    for i, (name, parameter) in enumerate(params):
        if parameter.shape != masters[i].shape or len(moments[i]) != 2 or len(state["moments"][i]) != 2:
            raise ValueError(f"invalid parameter shape or moment count for {name}")
        targets = (masters[i], *moments[i])
        sources = (state["masters"][i], *state["moments"][i])
        for target, source in zip(targets, sources, strict=True):
            if not isinstance(source, T) or source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError(f"optimizer tensor shape or dtype mismatch for {name}")
            if source.layout != torch.strided or source.device.type != "cpu" or target.layout != torch.strided:
                raise ValueError(f"invalid optimizer tensor storage for {name}")


@torch.no_grad()
def load_state(folder: Path, optimizer: OptimizerAdapter, world_group: PG | None,
               expected_data_fingerprint: Mapping, max_steps: int, ppo_minibatches: int, max_updates: int = 0,
               compat_defaults: Mapping | None = None) -> tuple[int, T, float, int]:
    """背景：优化器描述符和采样图引用固定地址。前因：替换张量或提前恢复随机流都会改变续训结果。
    过程：只读映射并全组核验，原位恢复主权重、动量和参数，再恢复进度并同步归属。
    后果：调用方取得独立随机状态，可在创建首张采样图之后恢复。"""
    folder = Path(folder)
    rank, world = (0, 1) if world_group is None else (world_group.rank(), world_group.size())
    error = None
    progress = ()
    try:
        meta = json.loads((folder / "latest.json").read_text())
        _validate_manifest(meta, world, expected_data_fingerprint, max_steps, ppo_minibatches, max_updates, compat_defaults)
        path = folder / f"state-{meta['slot']}-rank-{rank}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        params, masters, moments = optimizer.parameters(), optimizer.masters(), optimizer.moments()
        _validate_shard(state, meta, rank, params, masters, moments)
        progress = (meta, state["lr"])
    except Exception as exc:
        error = exc
    _coordinate(world_group, error, progress)
    for i, (_, parameter) in enumerate(params):
        masters[i].copy_(state["masters"][i])
        for target, source in zip(moments[i], state["moments"][i], strict=True):
            target.copy_(source)
        parameter.copy_(masters[i])
    optimizer.restore_progress(meta["step"], state["lr"])
    optimizer.sync_experts()
    return meta["cursor"], state["rng"].clone(), meta.get("best_score", -1.), meta.get("last_checkpoint", 0)
