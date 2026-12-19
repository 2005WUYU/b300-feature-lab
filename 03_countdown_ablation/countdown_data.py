"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：4B和35B共用Countdown及GSM8K的题集和判分规则。
前因：比较生成长度时若同时改变题目、分桶或答案规则，无法确认截断的影响。
过程：按提示长度分桶、广播词号，按首个回答结束或EOS裁剪后判分。
后果：不同模型和长度都能在完整1024题及排除训练等价题的917题上复查。
"""

import argparse
from collections import defaultdict
from pathlib import Path
import random

import pyarrow.parquet as pq
import torch
import torch.distributed as dist

from b300_rl import CAPACITY, advantages
from grpo_log import BATCH
from prepare_assets import DATA, LAB
from rewards import COUNTDOWN, GSM8K, TEST, TRAIN, countdown, gsm8k

GROUP = 8
STEPS = 32
EXAMPLES = """Use every number exactly once with +, -, * or /. Output only the expression enclosed in <answer> and </answer>.
Numbers: 3, 8, 12. Target: 12.
<answer>(12-8)*3</answer>
Numbers: 7, 2, 4. Target: 18.
<answer>7*2+4</answer>
Numbers: 5, 15, 8. Target: 28.
<answer>5+15+8</answer>
"""
EQUATIONS = """Use each number once with +, -, * or /. Give the intermediate equations, then the expression in <answer> tags.
Numbers: 3, 8, 12. Target: 12.
12 - 8 = 4. 4 * 3 = 12.
<answer>(12-8)*3</answer>
Numbers: 7, 2, 4. Target: 18.
7 * 2 = 14. 14 + 4 = 18.
<answer>7*2+4</answer>
"""
COT = """Use each number once. Show steps, then the expression in <answer> tags.
Numbers: 3, 8, 12. Target: 12.
Need 4 times 3. Try 12-8=4, then 4*3=12.
<answer>(12-8)*3</answer>
Numbers: 7, 2, 4. Target: 18.
Adding fails. Try 7*2=14, then 14+4=18.
<answer>7*2+4</answer>
Numbers: 5, 3, 2, 8. Target: 32.
Make 4 first. 5+3=8, 8/2=4, 4*8=32.
<answer>((5+3)/2)*8</answer>
"""
GSM_EXAMPLE = """Solve step by step. Put only the final number in <answer> tags.
Question: A box has 6 red and 4 blue pens. How many pens are in 3 boxes?
Answer: Each box has 6 + 4 = 10 pens. Three boxes have 3 * 10 = 30 pens.
<answer>30</answer>
"""
GSM_TRAIN, GSM_TEST = 7473, 1319
QUESTIONS = BATCH // GROUP
NEXT_PROBLEM = "\nProblem:"


def batches(args: argparse.Namespace, tokenizer: object) -> list[tuple]:
    """背景：训练每批8题各8条，贪心评估每批64个独立提示。
    前因：给DeltaNet随意补词会改变递推状态，按奖励筛题又会引入偏差。
    过程：训练索引固定种子不放回抽取，仅按词数分组。测试尾批重复填满，计分时只取真实行。
    后果：前后使用同一批测试题，单独标记与训练切分等价的题目。
    """
    budget = min(512, vars(args).get("capacity", CAPACITY) - vars(args).get("response", STEPS))
    if vars(args).get("task", "countdown") == "gsm8k":
        return gsm_batches(args, tokenizer, budget)
    template = EQUATIONS if vars(args).get("equations", False) else EXAMPLES
    if vars(args).get("cot", False):
        assert not vars(args).get("equations", False), "推导与等式提示不能同时使用"
        template = COT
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
            assert 0 < len(ids) <= budget, f"提示长{len(ids)}超过可用{budget}词，请增大--capacity或减小--response"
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


def gsm_prompt(question: str, tokenizer: object, budget: int) -> list[int]:
    """背景：GSM8K题干长度相差近两百词。
    前因：短缓存下截断题干可能删掉条件或最后的提问。
    过程：优先使用带完整示例的提示，空间不足时只保留题干与答案格式。
    后果：不把真实答案放进提示，也不静默丢弃超长题目。
    """
    prompt = GSM_EXAMPLE + f"Question: {question}\nAnswer:"
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(ids) > budget:
        ids = tokenizer.encode(question + "\nEnd with <answer>number</answer>.\n", add_special_tokens=False)
    assert 0 < len(ids) <= budget, f"GSM8K题干需{len(ids)}词，剩余{budget}词，请增大--capacity或减小--response"
    return ids


def gsm_batches(args: argparse.Namespace, tokenizer: object, budget: int) -> list[tuple]:
    """背景：GSM8K训练和测试使用独立的官方文件，行号均从0开始。
    前因：直接丢弃每个长度桶的尾批会永久遗漏罕见长度，重复分词又增加长跑开销。
    过程：缓存训练词号，每轮重新洗牌并跨轮保留未满的桶，测试尾批只返回真实行。
    后果：任意批数均可复现，前后测不受训练轮次影响。
    """
    folder = vars(args).get("gsm_dir", LAB / "datasets" / Path(GSM8K).name)
    train, test = [], []
    for split, size in (("train", GSM_TRAIN), ("test", GSM_TEST)):
        path = folder / "main" / f"{split}-00000-of-00001.parquet"
        table = pq.read_table(path, columns=["question", "answer"])
        assert table.num_rows == size, f"GSM8K的{split}切分数量错误"
        rows = table.slice(0, args.evaluate if split == "test" else size).to_pylist()
        target = test if split == "test" else train
        for i, row in enumerate(rows):
            ids = gsm_prompt(row["question"], tokenizer, budget)
            target.append((i, ids, row, False))
    bins = defaultdict(list)
    for entry in test:
        bins[len(entry[1])].append(entry)
    checks = [bucket[i:i + BATCH] for bucket in bins.values() for i in range(0, len(bucket), BATCH)]
    rng = random.Random(args.seed)
    jobs, pending = [], defaultdict(list)
    while len(jobs) < args.steps:
        rng.shuffle(train)
        for entry in train:
            width = len(entry[1])
            pending[width].append(entry)
            if len(pending[width]) == QUESTIONS:
                jobs.append(("train", pending.pop(width)))
                if len(jobs) == args.steps:
                    break
    return [("before", b) for b in checks] + jobs + [("after", b) for b in checks]


def completion(tokenizer: object, ids: list[int], eos: int, gsm: bool, math: bool = False) -> tuple[str, int]:
    """背景：长回答可能在结束标签后继续生成下一题，GSM8K还接受井号答案。
    前因：逐词解码所有前缀开销随长度平方增长，数值结束前不可提前停止。
    过程：原短答保留逐词判定，长答在首个EOS前二分查找结束标记，竞赛题只查下一题。
    后果：保留终止词对应的训练概率，中间答案框不会提前结束推理。
    """
    if not gsm and not math and len(ids) <= 96:
        for length in range(1, len(ids) + 1):
            text = tokenizer.decode(ids[:length], skip_special_tokens=False)
            if "</answer>" in text or ids[length - 1] == eos:
                break
        return text, length
    stop = ids.index(eos) + 1 if eos in ids else len(ids)
    text = tokenizer.decode(ids[:stop], skip_special_tokens=False)
    marker = NEXT_PROBLEM if math else "</answer>"
    if marker in text or gsm and "\n" in text.partition("####")[2]:
        lo, hi = 1, stop
        while lo < hi:
            mid = (lo + hi) // 2
            prefix = tokenizer.decode(ids[:mid], skip_special_tokens=False)
            if marker in prefix or gsm and "\n" in prefix.partition("####")[2]:
                hi = mid
            else:
                lo = mid + 1
        stop = lo
        text = tokenizer.decode(ids[:stop], skip_special_tokens=False)
    if (gsm or math) and ids[stop - 1] == eos:
        text = tokenizer.decode(ids[:stop - 1], skip_special_tokens=False)
    if math:
        text = text.partition(NEXT_PROBLEM)[0]
    return text, stop


def judge(tokenizer: object, tokens: torch.Tensor, batch: list, greedy: bool, eos: int,
          task: str = "countdown", adv_mode: str = "grpo", limits: torch.Tensor | None = None) -> tuple:
    """背景：64×96个词中有若干位于答案结束标签之后。
    前因：把截断后的新问题一起判分会误判，并且污染该组的优势。
    过程：保留第一个结束标记所在的最短前缀，逐行记录索引和奖励，仅训练计算组内优势。
    后果：尾批重复项不入评估分母，同分训练组的每个位置梯度为0。
    """
    items, lengths, rewards = [], [], []
    sizes = limits.tolist() if limits is not None else None
    pairs = []
    for i, row_ids in enumerate(tokens.cpu().unbind()):
        j = i if greedy else i // GROUP
        if j >= len(batch):
            break
        index, _, row, overlap = batch[j]
        ids = row_ids.tolist() if sizes is None else row_ids[:sizes[i]].tolist()
        if task == "hard_math" and sizes is not None:
            length = len(ids)
            answer = ids[:-1] if ids[-1] == eos else ids
            text = tokenizer.decode(answer, skip_special_tokens=False).partition(NEXT_PROBLEM)[0]
        else:
            text, length = completion(tokenizer, ids, eos, task == "gsm8k", task == "hard_math")
        if task == "hard_math":
            pairs.append((text, row.answer))
            reward = 0.
        else:
            reward = gsm8k(text, row["answer"]) if task == "gsm8k" else countdown(text, row["nums"], row["target"])
        items.append(dict(index=index, reward=reward, text=text, length=length, overlap=overlap))
        if task == "hard_math":
            items[-1].update(source=row.source, source_index=row.index)
        lengths.append(length)
        rewards.append(reward)
    if pairs:
        import hard_math_data as math_data

        if hasattr(math_data, "verify_batch"):
            rewards = list(map(float, math_data.verify_batch(pairs, timeout=2.0)))
        else:
            rewards = [float(math_data.verify(t, a)) for t, a in pairs]
        for item, value in zip(items, rewards, strict=True):
            item["reward"] = value
    if greedy:
        return items, None, None
    reward = torch.tensor(rewards, device=tokens.device).view(len(batch), GROUP)  # [Q,G | 171,8 | fp32 | 同题相邻]
    adv = advantages(reward, adv_mode).flatten()  # [B | 64 | fp32 | 题目优先]
    return items, torch.tensor(lengths, device=tokens.device), adv


def prompt_batch(rank: int, item: tuple) -> tuple:
    """背景：仅第0卡读取题目与分词器，所有卡都要知道当轮提示的准确长度。
    前因：每轮长度可变，分布式通信两端的分配必须相同。
    过程：先广播阶段与长度，长度0表示结束，再广播整数编号。
    后果：各卡使用完全相同的连续提示，训练时同题连续复制8次。
    """
    phase, batch = item
    size = max((len(b[1]) for b in batch), default=0)
    meta = torch.tensor([size, int(phase != "train"), len(batch)], device="cuda")
    dist.broadcast(meta, 0)
    width, greedy, count = meta.tolist()
    if not width:
        return None, False
    if rank == 0:
        rows = [b[1] + [-1] * (width - len(b[1])) for b in batch]
        if greedy:
            rows += [rows[0]] * (BATCH - len(rows))
        prompt = torch.tensor(rows, device="cuda")  # [Q,P | 171,512 | int64 | 右侧负号仅供通信]
    else:
        prompt = torch.empty((BATCH if greedy else count, width), dtype=torch.long, device="cuda")
    dist.broadcast(prompt, 0)
    if not greedy:
        prompt = prompt.repeat_interleave(GROUP, dim=0)  # [B,P | 1368,512 | int64 | 同题相邻]
    return prompt, bool(greedy)
