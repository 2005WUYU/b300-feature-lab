"""【建议Review阅读顺序第1/3步】双副本同址训练的题序、分波和缩批回收。
背景：每波先按题判分，训练才能跨波合并。
前因：不同宽度不可左填充，两个副本的物理槽位也会在生成中改变。
过程：等长组题，按逻辑行号收回两侧轨迹和终止长度，评估支持变宽提示。
后果：判分与采样槽位数无关，跨轮和续训均沿用同一题序。
"""

import argparse
from collections import defaultdict
import copy
import hashlib
import inspect
import random

import torch
import torch.distributed as dist

from b300_rolling_pool import RollingDecoder
from b300_shrink_rollout import ShrinkingDecoder, rollout
from b300_stop_rules import TAG, StopRules
from countdown_data import GROUP, NEXT_PROBLEM, QUESTIONS, batches, prompt_batch
from grpo_log import BATCH
import hard_math_data
from hard_math_data import HardMath, build_prompt, load_dataset

EXTERNAL = {"math500": "MATH-500", "aime24": "AIME_2024", "aime25": "AIME_2025"}


def dataset_digest(data: HardMath) -> str:
    """背景：相同题数可对应不同内容。前因：续训只核对游标不能发现换题。
    过程：优先使用题库摘要，旧接口按切分次序累计题目和答案。后果：切分或标签变化会拒绝续训。"""
    if hasattr(hard_math_data, "dataset_digest"):
        return hard_math_data.dataset_digest(data)
    digest = hashlib.sha256()
    for split in (data.train, data.validation, *data.held_out.values()):
        digest.update(str(len(split)).encode())
        for row in split:
            digest.update(repr(row).encode())
    return digest.hexdigest()


def epoch_manifest(data: HardMath, tokenizer: object, args: argparse.Namespace) -> list[list]:
    """背景：38571题每批256题得到150个整批和171题。前因：逐宽度取整会遗漏稀有题。
    过程：只按上下文容量筛选，完整轮次在洗牌后独立切批，固定步数模式才跨轮接续。
    后果：每一整轮恰好覆盖全部合格题，尾批不会补入下一轮的题。"""
    eligible = []
    for row in data.train:
        ids = build_prompt(row, tokenizer)
        if len(ids) <= args.capacity - args.response:
            eligible.append((row.index, ids, row, False))
    if not eligible:
        raise ValueError("no hard_math prompts fit capacity minus response")
    rng = random.Random(args.seed)
    size = args.logical_batch // GROUP
    rounds = []
    if args.epochs:
        for _ in range(args.epochs):
            rng.shuffle(eligible)
            rounds.extend(eligible[i:i + size] for i in range(0, len(eligible), size))
    else:
        order = []
        while len(order) < args.steps * size:
            rng.shuffle(eligible)
            order.extend(eligible)
        rounds = [order[i:i + size] for i in range(0, args.steps * size, size)]
    return rounds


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
    if not (args.shrink_rollout or args.rolling_pool or args.epochs):
        return [b[i:i + BATCH] for b in bins.values() for i in range(0, len(b), BATCH)]
    ordered = [entry for width in sorted(bins) for entry in bins[width]]
    checks = []
    for i in range(0, len(ordered), BATCH):
        batch = ordered[i:i + BATCH]
        width = len(batch[-1][1])
        checks.append([(j, ids + [-1] * (width - len(ids)), row, False) for j, ids, row, _ in batch])
    return checks


def logical_jobs(args: argparse.Namespace, tokenizer: object) -> list[tuple]:
    """背景：旧任务按8题判分，整轮训练可能剩171题。
    前因：整轮末尾补题会跨轮重复，旧入口改变组批则会改变基准。
    过程：旧任务仍按波合并，变长任务直接按清单构造整批，评估单独调度。
    后果：每次训练只消耗清单中当前版本的题目。
    """
    waves = args.logical_batch // BATCH
    expanded = copy.copy(args)
    expanded.steps *= waves
    if args.task == "hard_math":
        if args.clean_v11 and "clean_v11" not in inspect.signature(load_dataset).parameters:
            raise RuntimeError("--clean-v11 requires the decontaminated hard_math loader")
        data = load_dataset(clean_v11=True) if args.clean_v11 else load_dataset()
        args.dataset_digest = dataset_digest(data)
        if hasattr(hard_math_data, "run_verifier_canaries"):
            hard_math_data.run_verifier_canaries()
        checks = math_eval(data, tokenizer, args)
        if args.rolling_pool or args.epochs:
            train = epoch_manifest(data, tokenizer, args)
            args.steps = len(train)
            args.manifest_updates = sum(min(len(b), args.ppo_minibatches) for b in train)
            assert args.warmup_updates <= (args.updates or args.manifest_updates), "预热步数超过清单可用更新数"
            return [("before", [b]) for b in checks] + [("train", [b]) for b in train]
        train = math_waves(data, tokenizer, args.capacity - args.response, expanded.steps, args.seed)
        jobs = [("before", b) for b in checks] + [("train", b) for b in train]
    else:
        jobs = batches(expanded, tokenizer)
    train = [batch for phase, batch in jobs if phase == "train"]
    assert len(train) == expanded.steps, "训练波数不足"
    result = [("before", [batch]) for phase, batch in jobs if phase == "before"]
    result.extend(("train", train[i:i + waves]) for i in range(0, len(train), waves))
    return result


def prepare_jobs(args: argparse.Namespace, rank: int) -> tuple[object, list]:
    """背景：只有主卡拥有真实题序。前因：恢复时八卡都需核验题库摘要与最大游标。
    过程：先在主卡生成任务，再广播摘要、批数和实际小批上限。后果：调度和恢复使用相同的整轮边界。"""
    tokenizer, jobs = None, []
    if rank == 0:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
        jobs = logical_jobs(args, tokenizer)
    if args.task == "hard_math":
        meta = [vars(args).get("dataset_digest"), args.steps, vars(args).get("manifest_updates")]
        dist.broadcast_object_list(meta, src=0)
        args.dataset_digest, args.steps, args.manifest_updates = meta
    return tokenizer, jobs


def prompts(rank: int, item: tuple, logical_batch: int, variable: bool = False) -> tuple[list[torch.Tensor], bool]:
    """背景：仅主进程持有任务表。前因：其他进程在首个元数据到达前不知道阶段或波数。
    过程：先用原协议广播第一批，再按阶段补足本次训练的其他提示。
    后果：空哨兵结束八个进程，评估始终只处理原来的64行。
    """
    phase, groups = item
    first, greedy = prompt_batch(rank, (phase, groups[0] if groups else []))
    if first is None:
        return [], False
    result = [first]
    if not greedy and not variable:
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


def variable_outputs(engine: RollingDecoder | ShrinkingDecoder, prompt: torch.Tensor, dp: dist.ProcessGroup,
                     args: argparse.Namespace, rules: StopRules) -> tuple[list[tuple], dict]:
    """背景：171题分别分给两侧86题和85题。前因：按回答平分会拆开同一提示的八条轨迹。
    过程：按完整题切分，去除提示负号，较短侧只在通信时补八行，汇合后立即去除。
    后果：单题尾批可有空副本，任何补齐行都不参与采样、判分和更新。"""
    total = len(prompt)
    assert total % GROUP == 0, "变宽提示必须按完整八条回答传输"
    half = ((total // GROUP + 1) // 2) * GROUP
    start = dp.rank() * half
    local = prompt[start:start + half:GROUP]  # [Q,P | 86,512 | int64 | 每题只取首行]
    widths = (local >= 0).sum(1).tolist()
    rows = [p[:n] for p, n in zip(local.unbind(), widths, strict=True)]
    stats = {}
    if not rows:
        fields = (prompt.new_empty((0, args.response)), prompt.new_empty((0, args.response), dtype=torch.float32),
                  prompt.new_empty(0))
    else:
        if args.rolling_pool:
            out = engine.rollout(rows, args.response, rules)
            stats = out.stats
        else:
            out = rollout(engine, [p for p in rows for _ in range(GROUP)], args.response, rules, poll=8)
        fields = out.tokens, out.logp, out.lengths
    result = []
    for field in fields:
        if len(field) < half:
            pad = field.new_zeros((half - len(field), *field.shape[1:]))
            field = torch.cat((field, pad))  # [B,T | 688,8192 | int64或fp32 | 仅补通信尾行]
        result.append(gather_responses(field.contiguous(), dp)[:total])
    if args.rolling_pool:
        keys = ("refills", "prefill_ms", "decode_ms", "decode_steps", "issued", "hit_cap",
                "eos_stops", "marker_stops", "repetitions")
        metrics = prompt.new_tensor([stats.get(k, 0) for k in keys], dtype=torch.float64)
        both = gather_responses(metrics[None, :], dp)
        stats = dict(zip(keys, both.sum(0).tolist(), strict=True))
        useful = int(result[2].sum()) - total
        stats.update(mean_alive=useful / max(1, stats["decode_steps"]), occupancy=useful / max(1, stats["issued"]))
    return [tuple(result)], stats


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
