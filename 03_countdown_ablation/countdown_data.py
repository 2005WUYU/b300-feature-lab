"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：4B和35B使用同一切分、同一提示与判分约定。
前因：比较生成长度时若同时改变题目、分桶或答案规则，无法确认截断的影响。
过程：按提示长度分桶、广播词号，按首个回答结束或EOS裁剪后判分。
后果：不同模型和长度都能在完整1024题及排除训练等价题的917题上复查。
"""

import argparse
from collections import defaultdict
import random

import pyarrow.parquet as pq
import torch
import torch.distributed as dist

from b300_infer import CAPACITY
from b300_train import advantages
from countdown_step import EXAMPLES, GROUP, STEPS
from grpo_log import BATCH
from prepare_assets import DATA
from rewards import COUNTDOWN, TEST, TRAIN, countdown

EQUATIONS = """Use each number once with +, -, * or /. Give the intermediate equations, then the expression in <answer> tags.
Numbers: 3, 8, 12. Target: 12.
12 - 8 = 4. 4 * 3 = 12.
<answer>(12-8)*3</answer>
Numbers: 7, 2, 4. Target: 18.
7 * 2 = 14. 14 + 4 = 18.
<answer>7*2+4</answer>
"""
QUESTIONS = BATCH // GROUP


def batches(args: argparse.Namespace, tokenizer: object) -> list[tuple]:
    """背景：训练每批8题各8条，贪心评估每批64个独立提示。
    前因：给DeltaNet随意补词会改变递推状态，按奖励筛题又会引入偏差。
    过程：训练索引固定种子不放回抽取，仅按词数分组。测试尾批重复填满，计分时只取真实行。
    后果：前后使用同一批测试题，单独标记与训练切分等价的题目。
    """
    template = EQUATIONS if vars(args).get("equations", False) else EXAMPLES
    limit = vars(args).get("response", STEPS)
    path = args.countdown_dir / next(iter(DATA[COUNTDOWN]))
    rows = pq.read_table(path, columns=["nums", "target"]).slice(0, TRAIN + TEST).to_pylist()
    assert len(rows) == TRAIN + TEST, "Countdown切分不足"
    seen = {(r["target"], tuple(sorted(r["nums"]))) for r in rows[:TRAIN]} if args.evaluate else set()
    train, test = [], []
    order = random.Random(args.seed).sample(range(TRAIN), min(TRAIN, args.steps * QUESTIONS + 512))
    for evaluation, indices in ((True, range(TRAIN, TRAIN + args.evaluate)), (False, order)):
        bins = defaultdict(list)
        size = BATCH if evaluation else QUESTIONS
        for i in indices:
            row = rows[i]
            nums = ", ".join(map(str, row["nums"]))
            prompt = template + f"Numbers: {nums}. Target: {row['target']}.\n"
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            assert 0 < len(ids) <= CAPACITY - limit, "提示与回答超过缓存容量"
            overlap = (row["target"], tuple(sorted(row["nums"]))) in seen
            bucket = bins[len(ids)]
            bucket.append((i, ids, row, overlap))
            if len(bucket) == size:
                if evaluation:
                    test.append(bucket)
                else:
                    train.append(bucket)
                bins[len(ids)] = []
            if not evaluation and len(train) == args.steps:
                break
        if evaluation:
            test.extend(batch for batch in bins.values() if batch)
    assert len(train) == args.steps, "训练切分无法组成指定数量的无填充批次"
    return [("before", b) for b in test] + [("train", b) for b in train] + [("after", b) for b in test]


def judge(tokenizer: object, tokens: torch.Tensor, batch: list, greedy: bool, eos: int) -> tuple:
    """背景：64×96个词中有若干位于答案结束标签之后。
    前因：把截断后的新问题一起判分会误判，并且污染该组的优势。
    过程：保留第一个结束标记所在的最短前缀，逐行记录索引和奖励，仅训练计算组内优势。
    后果：尾批重复项不入评估分母，同分训练组的每个位置梯度为0。
    """
    items, lengths, rewards = [], [], []
    for i, ids in enumerate(tokens.tolist()):
        j = i if greedy else i // GROUP
        if j >= len(batch):
            break
        index, _, row, overlap = batch[j]
        for length in range(1, len(ids) + 1):
            text = tokenizer.decode(ids[:length], skip_special_tokens=False)
            if "</answer>" in text or ids[length - 1] == eos:
                break
        reward = countdown(text, row["nums"], row["target"])
        items.append(dict(index=index, reward=reward, text=text, length=length, overlap=overlap))
        lengths.append(length)
        rewards.append(reward)
    if greedy:
        return items, None, None
    reward = torch.tensor(rewards, device="cuda").view(QUESTIONS, GROUP)  # [Q,G | 8,8 | fp32 | 同题相邻]
    adv = advantages(reward).flatten()  # [B | 64 | fp32 | 题目优先]
    return items, torch.tensor(lengths, device="cuda"), adv


def prompt_batch(rank: int, item: tuple) -> tuple:
    """背景：仅第0卡读取题目与分词器，所有卡都要知道当轮提示的准确长度。
    前因：每轮长度可变，分布式通信两端的分配必须相同。
    过程：先广播阶段与长度，长度0表示结束，再广播整数编号。
    后果：各卡使用完全相同的连续提示，训练时同题连续复制8次。
    """
    phase, batch = item
    size = len(batch[0][1]) if batch else 0
    meta = torch.tensor([size, int(phase != "train")], device="cuda")
    dist.broadcast(meta, 0)
    width, greedy = meta.tolist()
    if not width:
        return None, False
    if rank == 0:
        rows = [b[1] for b in batch]
        if greedy:
            rows += [rows[0]] * (BATCH - len(rows))
        else:
            rows = [r for r in rows for _ in range(GROUP)]
        prompt = torch.tensor(rows, device="cuda")  # [B,P | 64,141 | int64 | 每批等长]
    else:
        prompt = torch.empty((BATCH, width), dtype=torch.long, device="cuda")
    dist.broadcast(prompt, 0)
    return prompt, bool(greedy)
