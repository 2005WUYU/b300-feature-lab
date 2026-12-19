"""【建议Review阅读顺序第3/17步】
背景：35B训练组持有原精度的TP4与EP4分片，采样组可能只剩量化专家。
前因：直接保存传输区会丢失共享分支、原始头顺序及未参与训练的视觉和MTP权重。
过程：按原索引逐张量收集训练组权重，逐文件核验形状与精度，最后发布完整目录。
后果：模型文件仍按原键、原分片组织，白盒与标准加载器可共用同一份检查点。
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.distributed as dist

from . import TP
from .weights import COLUMNS, KV, PREFIX, ROWS, Weights, copies

INDEX = "model.safetensors.index.json"
ASSETS = ("config.json", "tokenizer*", "vocab.json", "merges.txt", "preprocessor_config.json",
          "video_preprocessor_config.json", "generation_config.json")
DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32}


def unshard(name: str, parts: list[torch.Tensor | None]) -> torch.Tensor:
    """背景：四个本地QKV各含512行Q、512行K和1024行V，卷积也按这三段分配。
    前因：直接拼接会交错头组，重复拼接副本则会加倍KV头或归一化宽度。
    过程：按加载器的逻辑键恢复头序、列分片、专家轴和轮转共享专家，复制项核对一致性。
    后果：返回单个连续的原模型张量，未定义的切分或不一致的副本不能写入。
    """
    assert len(parts) == TP, "反分片需要四个训练进程"
    if ".mlp.shared_expert" in name:
        owner = int(name.split(".")[1]) % TP
        assert parts[owner] is not None and sum(p is not None for p in parts) == 1, "共享专家归属错误"
        return parts[owner].contiguous()
    assert all(p is not None for p in parts), f"{name}缺少训练分片"
    assert all(p.shape == parts[0].shape and p.dtype == parts[0].dtype for p in parts), f"{name}分片不匹配"
    if copies(name, False) == TP:
        assert all(torch.equal(parts[0], p) for p in parts[1:]), f"{name}四卡副本分裂"
        return parts[0].contiguous()
    if name.endswith(KV):
        assert torch.equal(parts[0], parts[1]) and torch.equal(parts[2], parts[3]), f"{name}双卡副本分裂"
        return torch.cat((parts[0], parts[2]))  # [D,H | 512,2048 | bf16 | 两个完整头]
    if name.endswith((".in_proj_qkv.weight", ".conv1d.weight")):
        bands = [p.split((512, 512, 1024)) for p in parts]  # [C,H | 512或1024,2048 | bf16 | 本地三段]
        return torch.cat([row for band in zip(*bands) for row in band])  # [C,H | 8192,2048 | bf16 | 先类型再头序]
    if name.endswith(COLUMNS):
        return torch.cat(parts, dim=1)  # [H,D | 2048,4096 | bf16 | 输入列分片]
    assert name == "lm_head.weight" or ".mlp.experts." in name or name.endswith(ROWS), f"未知切分规则{name}"
    return torch.cat(parts)  # [E,N,K | 256,1024,2048 | bf16或fp32 | 首轴按卡序排列]


def collect(name: str, weights: Weights, group: dist.ProcessGroup,
            shape: list[int], dtype: torch.dtype) -> list[torch.Tensor | None] | None:
    """背景：每卡的参数字典因共享专家归属而不同。
    前因：按本地字典发起集合通信会错配顺序，整片聚合还会额外占用数十GB。
    过程：沿原文件顺序收集一个逻辑键，轮转参数从所属卡广播，其余按卡号收集。
    后果：仅训练组第0卡在CPU还原完整权重，临时设备区最多容纳一个完整张量。
    """
    rank = group.rank()
    x = weights.get(name)
    if ".mlp.shared_expert" in name:
        owner = int(name.split(".")[1]) % TP
        assert (x is not None) == (rank == owner), f"{name}共享专家缺失或重复"
        if x is None:
            x = torch.empty(shape, device=weights["lm_head.weight"].device, dtype=dtype)
        assert list(x.shape) == shape and x.dtype == dtype, f"{name}共享专家形状或精度错误"
        dist.broadcast(x, group=group, group_src=owner)
        if rank != 0:
            return None
        parts = [x.cpu() if r == owner else None for r in range(TP)]
    else:
        assert x is not None and x.is_contiguous() and x.dtype == dtype, f"{name}训练分片缺失或格式错误"
        packed = x.new_empty((TP * x.size(0), *x.shape[1:]))  # [E,N,K | 256,1024,2048 | bf16 | 训练卡序]
        dist.all_gather_single(packed, x, group=group)
        if rank != 0:
            return None
        parts = list(packed.cpu().chunk(TP))
    return parts


def write_shard(source: Path, destination: Path | None, keys: list[str],
                weights: Weights, group: dist.ProcessGroup) -> None:
    """背景：原模型一个分片中可能同时含文本、视觉和多词预测参数。
    前因：漏掉未训练的键会使原索引指向不完整的文件。
    过程：从文件头获取精确布局，文本权重走反分片，其余仅在主进程从原映射读取。
    后果：逐文件保存并重开检查，主机无需同时持有整套模型。
    """
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as original:
        assert set(original.keys()) == set(keys), f"{source.name}与原始索引不一致"
        for key in keys:
            if key.startswith(PREFIX) or key == "lm_head.weight":
                header = original.get_slice(key)
                name = key.removeprefix(PREFIX)
                shape, dtype = header.get_shape(), DTYPES[header.get_dtype()]
                parts = collect(name, weights, group, shape, dtype)
                if parts is not None:
                    x = unshard(name, parts)
                    assert list(x.shape) == shape and x.dtype == dtype, f"{name}反分片与源文件不符"
                    tensors[key] = x
                    del parts
            elif destination is not None:
                assert key.startswith(("model.visual.", "mtp.")), f"未知非文本权重{key}"
                tensors[key] = original.get_tensor(key)
        if destination is not None:
            save_file(tensors, destination, metadata={"format": "pt"})
            with safe_open(destination, framework="pt", device="cpu") as saved:
                assert set(saved.keys()) == set(keys), f"{source.name}导出键不完整"
                for key in keys:
                    a, b = original.get_slice(key), saved.get_slice(key)
                    assert a.get_shape() == b.get_shape() and a.get_dtype() == b.get_dtype(), f"{key}文件头不一致"


@torch.no_grad()
def export_checkpoint(weights: Weights, group: dist.ProcessGroup, model_dir: Path,
                      output: Path | None, meta: dict | None) -> None:
    """背景：每个训练进程都能只读访问原始模型索引。
    前因：若采样组加入通信或用量化专家代替训练分片，导出内容将与更新后的策略不符。
    过程：限定训练组，按文件名和键名确定统一顺序，原样复制索引和模型附属文件。
    后果：第0卡暂存目录内的文件全部完成后，调用端才能发布检查点。
    """
    assert group.size() == TP and group.rank() == dist.get_rank(), "只允许训练组0至3导出"
    assert (output is not None) == (group.rank() == 0), "只允许第0卡写检查点"
    mapping = json.loads((model_dir / INDEX).read_text())["weight_map"]
    by_file = {}
    for key, file in sorted(mapping.items()):
        assert Path(file).name == file and file.endswith(".safetensors"), "分片必须在原模型目录内"
        by_file.setdefault(file, []).append(key)
    for file in sorted(by_file):
        write_shard(model_dir / file, output / file if output else None, by_file[file], weights, group)
    if output is not None:
        assert meta is not None, "检查点缺少训练记录"
        for pattern in ASSETS:
            for asset in model_dir.glob(pattern):
                if asset.is_file():
                    shutil.copyfile(asset, output / asset.name)
        shutil.copyfile(model_dir / INDEX, output / INDEX)
        (output / "checkpoint_meta.json").write_text(json.dumps(meta, indent=2, default=str, allow_nan=False) + "\n")


class Checkpoints:
    """背景：一次评估包含多批真实题目。前因：单批最优不能代表完整留出集。
    过程：只接受整轮评估结果，按精确命中率严格择优，原子更新最佳目录链接。
    后果：写入失败时上一次成功导出仍可加载，清理范围仅限本次运行的上一最佳版本。
    """

    def __init__(self, args: argparse.Namespace) -> None:
        """背景：完整导出约72GB。前因：每次中测都永久留存会耗尽磁盘。
        过程：记录最近导出的步号和本次最佳目录。后果：同版本后测不会重复写入。
        """
        self.args = args
        self.best = -1.0
        self.previous: Path | None = None
        self.last = 0

    def request(self, step: int, phase: str, scores: dict | None) -> dict | None:
        """背景：训练前的原模型已存在，后测可能重复最后一次中测。
        前因：保存未更新版本或以格式奖励打破平局都会误报最佳模型。
        过程：比较已更新策略的整轮Pass@1，无评估时只保存最终更新。
        后果：只有确需落盘时才生成包含有效命令行选项的元数据。
        """
        if step <= self.last:
            return None
        score = scores["pass_at_1"] if scores else None
        if self.args.save_best_only and score is not None and score <= self.best:
            return None
        # 旧命令只指定采样温度，未开启新策略时保留原检查点的参数集合。
        flags = vars(self.args)
        policy_keys = ("match_temperature", "ppo_clip_low", "ppo_clip_high")
        if not any(flags.get(key) for key in policy_keys):
            flags = {key: value for key, value in flags.items() if key not in policy_keys}
        return dict(update_step=step, phase=phase, eval_score=score, novel_score=scores["novel_score"] if scores else None,
                    evaluation=scores, flags=flags)

    def save(self, weights: Weights, group: dist.ProcessGroup, meta: dict | None) -> None:
        """背景：只有主进程知道评估分数，但四卡必须执行相同通信。
        前因：提前覆盖最佳目录会使中断后只剩残缺分片。
        过程：先广播是否保存，再在同盘临时目录完整写入，重命名并切换最佳链接。
        后果：其他训练进程等待发布完成，采样进程不参与权重收集。
        """
        flag = weights["lm_head.weight"].new_tensor([int(meta is not None)], dtype=torch.int32)
        dist.broadcast(flag, group=group, group_src=0)
        if not flag.item():
            return
        if group.rank() == 0:
            root = self.args.save_dir
            root.mkdir(parents=True, exist_ok=True)
            step = meta["update_step"]
            dest = root / f"update-{step:06d}"
            assert not dest.exists() and not dest.is_symlink(), f"拒绝覆盖已有检查点{dest}"
            assert self.previous or not ((root / "best").exists() or (root / "best").is_symlink()), "请选择新的导出目录"
            with tempfile.TemporaryDirectory(prefix=".saving-", dir=root) as tmp:
                stage = Path(tmp) / "model"
                stage.mkdir()
                export_checkpoint(weights, group, self.args.model_dir, stage, meta)
                stage.rename(dest)
                if meta["eval_score"] is None or meta["eval_score"] > self.best:
                    link = Path(tmp) / "best"
                    link.symlink_to(dest.name, target_is_directory=True)
                    link.replace(root / "best")
                    if self.previous is not None and self.args.save_best_only:
                        shutil.rmtree(self.previous)
                    self.previous = dest
                    self.best = meta["eval_score"] if meta["eval_score"] is not None else -1.0
            self.last = step
            print(json.dumps(dict(checkpoint=str(dest), step=step, eval_score=meta["eval_score"])), flush=True)
        else:
            export_checkpoint(weights, group, self.args.model_dir, None, None)
        dist.barrier(group=group)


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


def qwen_bundle_handles(bundle: object) -> tuple[Weights, torch.Tensor, object]:
    """背景：规范运行时契约不暴露模型私有分片与完整权重表。
    前因：导出573项HF权重与核验17.37GB原分片需要访问模型侧真实持有者。
    过程：核验回调所属的Qwen训练后端实例，返回完整权重、连续分片与训练网格。
    后果：规范入口可显式完成检查点导出与副本指纹核验，无需反射访问或绕过工厂。
    """
    from .backends import QwenTrainBackend

    owner = bundle.train.backward.__self__
    assert isinstance(owner, QwenTrainBackend) and owner.wire is not None, "仅支持build_qwen_bundle构造的Qwen运行时"
    return owner.weights, owner.wire, owner.mesh
