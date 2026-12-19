"""【建议Review阅读顺序第1/3步】双副本同址训练的题序、分波和缩批回收。
背景：每波先按题判分，训练才能跨波合并。
前因：不同宽度不可左填充，两个副本的物理槽位也会在生成中改变。
过程：等长组题，按逻辑行号收回两侧轨迹和终止长度，评估支持变宽提示。
后果：判分与采样槽位数无关，跨轮和续训均沿用同一题序。
"""

import argparse
from collections import defaultdict
import copy
import random

import torch
import torch.distributed as dist

from b300_shrink_rollout import ShrinkingDecoder, rollout
from b300_stop_rules import TAG, StopRules
from countdown_data import NEXT_PROBLEM, QUESTIONS, batches, prompt_batch
from grpo_log import BATCH
from hard_math_data import HardMath, build_prompt, load_dataset

EXTERNAL = {"math500": "MATH-500", "aime24": "AIME_2024", "aime25": "AIME_2025"}


def math_waves(data: HardMath, tokenizer: object, budget: int, count: int, seed: int) -> list[list]:
    """背景：训练题宽度可达数千词。前因：过长题或不足八题的桶不能截断或重复填充。
    过程：只编码训练题，每轮分别打乱桶内题序和整波顺序，每桶只取完整八题。
    后果：一轮内不重复，余题下轮重新参与，固定验证集不受训练种子影响。"""
    bins = defaultdict(list)
    for row in data.train:
        ids = build_prompt(row, tokenizer)
        if len(ids) <= min(512, budget):
            bins[len(ids)].append((row.index, ids, row, False))
    rng = random.Random(seed)
    waves = []
    while len(waves) < count:
        epoch = []
        for bucket in bins.values():
            rng.shuffle(bucket)
            epoch.extend(bucket[i:i + QUESTIONS] for i in range(0, len(bucket) - QUESTIONS + 1, QUESTIONS))
        if not epoch:
            raise ValueError("竞赛题无法组成等长八题，请增加提示预算")
        rng.shuffle(epoch)
        waves.extend(epoch[:count - len(waves)])
    return waves


def math_eval(data: HardMath, tokenizer: object, args: argparse.Namespace) -> list[list]:
    """背景：外部题集有超过512词的完整题干。前因：过滤长题会高估结果，按宽度逐题评估浪费槽位。
    过程：保留原题号和完整题干，缩批时按宽度排序，仅通信阶段用负号补齐。
    后果：所有真实题各计一次，超出实际上下文时明确报错。"""
    rows = data.validation if args.eval_split == "val" else data.held_out[EXTERNAL[args.eval_split]]
    bins = defaultdict(list)
    for i, row in enumerate(rows[:args.evaluate]):
        ids = build_prompt(row, tokenizer, args.capacity - args.response)
        bins[len(ids)].append((i, ids, row, False))
    if not args.shrink_rollout:
        return [b[i:i + BATCH] for b in bins.values() for i in range(0, len(b), BATCH)]
    ordered = [entry for width in sorted(bins) for entry in bins[width]]
    checks = []
    for i in range(0, len(ordered), BATCH):
        batch = ordered[i:i + BATCH]
        width = len(batch[-1][1])
        checks.append([(j, ids + [-1] * (width - len(ids)), row, False) for j, ids, row, _ in batch])
    return checks


def logical_jobs(args: argparse.Namespace, tokenizer: object) -> list[tuple]:
    """背景：每次原始训练判分只接受8题，每题8条相邻回答。
    前因：GSM8K相邻的两批提示长度可以不同，评估尾批也不一定满64题。
    过程：按原顺序把训练批组成逻辑批，评估批单独保留给原有调度器。
    后果：逻辑批为64时题目与原入口相同，更大的批也不跨越评估边界。
    """
    waves = args.logical_batch // BATCH
    expanded = copy.copy(args)
    expanded.steps *= waves
    if args.task == "hard_math":
        data = load_dataset()
        checks = math_eval(data, tokenizer, args)
        train = math_waves(data, tokenizer, args.capacity - args.response, expanded.steps, args.seed)
        jobs = [("before", b) for b in checks] + [("train", b) for b in train]
    else:
        jobs = batches(expanded, tokenizer)
    train = [batch for phase, batch in jobs if phase == "train"]
    assert len(train) == expanded.steps, "训练波数不足"
    result = [("before", [batch]) for phase, batch in jobs if phase == "before"]
    result.extend(("train", train[i:i + waves]) for i in range(0, len(train), waves))
    return result


def prompts(rank: int, item: tuple, logical_batch: int) -> tuple[list[torch.Tensor], bool]:
    """背景：仅主进程持有任务表。前因：其他进程在首个元数据到达前不知道阶段或波数。
    过程：先用原协议广播第一批，再按阶段补足本次训练的其他提示。
    后果：空哨兵结束八个进程，评估始终只处理原来的64行。
    """
    phase, groups = item
    first, greedy = prompt_batch(rank, (phase, groups[0] if groups else []))
    if first is None:
        return [], False
    result = [first]
    if not greedy:
        for i in range(1, logical_batch // BATCH):
            part, evaluation = prompt_batch(rank, (phase, groups[i] if groups else []))
            assert part is not None and not evaluation, "同一逻辑批不能跨训练阶段"
            result.append(part)
    return result, greedy


def gather_responses(local: torch.Tensor, dp: dist.ProcessGroup) -> torch.Tensor:
    """背景：同一TP4中的采样结果相同。前因：八卡拼接会重复每条回答四次。
    过程：每对同号分片独立按副本编号收集两半。后果：所有进程都能按原顺序索引回答。
    """
    output = local.new_empty((2 * len(local), *local.shape[1:]))
    dist.all_gather_single(output, local, group=dp)
    return output


def stop_rules(args: argparse.Namespace, eos: int, device: torch.device) -> StopRules:
    """背景：分词可合并前后换行。前因：仅匹配固定词号串会漏掉下一题。
    过程：各进程用相同本地词表编译文本转移，单换行模式也覆盖双换行。
    后果：核内遇EOS或完整标记才结束，绝不因中间答案框停下。"""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    marker = NEXT_PROBLEM if args.task == "hard_math" else TAG
    return StopRules.from_tokenizer(tokenizer, (eos,), marker, device)


def shrink_outputs(engine: ShrinkingDecoder, prompts: list[torch.Tensor], dp: dist.ProcessGroup,
                   args: argparse.Namespace, rules: StopRules) -> list[tuple]:
    """背景：多波时副本零取偶数波，副本一取奇数波。前因：逐波解码无法利用128个物理槽。
    过程：按副本合并提示，去除通信填充值，缩批后收集词号、概率和终止长度。
    后果：恢复原始波序和行序，训练始终按完整八题判分。"""
    n = len(prompts)
    if n == 1:
        local = prompts[0].chunk(2)[dp.rank()]
        rows = list(local.unbind())
        if args.task == "hard_math" and engine.greedy:
            widths = (local >= 0).sum(1).tolist()
            rows = [p[:width] for p, width in zip(rows, widths, strict=True)]
    else:
        rows = [p for wave in prompts[dp.rank()::2] for p in wave.unbind()]
    out = rollout(engine, rows, args.response, rules, poll=8)
    fields = [gather_responses(t, dp).chunk(n) for t in (out.tokens, out.logp, out.lengths)]
    gathered = list(zip(*fields, strict=True))
    return [gathered[(i % 2) * (n // 2) + i // 2] for i in range(n)]
