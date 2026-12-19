"""【建议Review阅读顺序第1/1步】以原命令行元数据调用双槽断点编解码器。"""

import argparse
from pathlib import Path

import torch

import _legacy_root
from models.qwen35_35b_a3b.backends import QwenOptimizerAdapter
from models.qwen35_35b_a3b.checkpoint import Checkpoints, restore_checkpoints
from rl_runtime import OptimizerAdapter, state
from b300_colocate import ColocateAdam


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


def _adapter(owner: ColocateAdam) -> OptimizerAdapter:
    """背景：仅用于恢复的对象可能没有训练方法。前因：存档只需访问有序张量和步号。
    过程：延迟解析训练回调并复用模型的进度写回。后果：读档只修改已有张量与进度。"""
    opt = owner.opt
    return OptimizerAdapter(lambda: opt.params, lambda: opt.masters, lambda: opt.moments,
                            lambda: opt.step, lambda: opt.lr, QwenOptimizerAdapter(owner).restore_progress,
                            lambda dw, lr, clip: owner.apply(dw, lr, clip), owner.sync_experts, lambda: owner.zero_grad())


def save_state(folder: Path, optimizer: ColocateAdam, cursor: int, args: argparse.Namespace,
               best_score: float | None = None) -> None:
    """背景：每次写回后的三个FP32张量都已持久化在优化器中。前因：全量克隆会耗尽设备内存。
    过程：按归属顺序直接序列化，写入全部分片后才切换到新清单。
    后果：目录轮换两个槽，旧清单在写入期间保持有效。"""
    score = vars(args).get("best_score", -1.) if best_score is None else best_score
    state.save_state(folder, _adapter(optimizer), optimizer.groups.world_group, cursor, data_config(args),
                     score, vars(args).get("last_checkpoint", 0))


@torch.no_grad()
def load_state(folder: Path, optimizer: ColocateAdam, args: argparse.Namespace) -> tuple[int, torch.Tensor]:
    """背景：融合表已经持有主权重、模型和两个动量的设备地址。前因：替换张量会使地址失效。
    过程：核验清单与本卡归属，按CPU映射原位恢复并广播非归属专家。
    后果：返回真实采样游标和随机流状态，调用者在解码图预热后恢复随机流。"""
    defaults = dict(dataset_digest=None, epochs=0, rolling_pool=False, clean_v11=False)
    try:
        cursor, rng, args.best_score, args.last_checkpoint = state.load_state(
            folder, _adapter(optimizer), optimizer.groups.world_group, data_config(args),
            args.steps, args.ppo_minibatches, args.updates, defaults,
        )
    except ValueError as error:
        raise AssertionError(str(error)) from error
    return cursor, rng
