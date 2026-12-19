"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】题库与判分，随后读check_v11_data_cpu.py。
背景：DeepScaleR仍含近重复题和矛盾标签，三个外部测试集只用于评估。
前因：混用文件行号、按长度丢弃尾组或执行不可信表达式都会影响训练。
过程：按来源记录原始行号，独立划分验证集，提取最终标记并隔离符号判分。
后果：训练抽样可复现，提示不含解答，异常和超时均计为错误。
"""
from __future__ import annotations

import atexit
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import threading

import pyarrow.parquet as pq
from hard_math_expr import Worker

DATA = Path(__file__).resolve().parents[1] / ".lab/datasets/hard_math"
TRAIN = "DeepScaleR-clean"
COUNTS = {TRAIN: 39094, "MATH-500": 500, "AIME_2024": 30, "AIME_2025": 30}
BOXED = re.compile(r"\\(?:boxed|fbox)\s*\{")
FALLBACK = re.compile(r"####|<answer>", re.I)
INTEGER = re.compile(r"[+-]?[0-9]+")
# 固定原文件行号，避免运行时判分超时改变清单。check_v11_data_cpu.py逐组复核冲突和保留项。
# 例如2^16除以500余36，保留18976，排除写成536的16655。两种公比±1/4都成立，隔离两个单解标签。
V11_LABEL_EXCLUSIONS = frozenset({
    307, 803, 2092, 2818, 9680, 9840, 12164, 12338, 12555, 16496, 16655, 17137, 18369, 20994, 21401, 22577,
    23039, 24381, 24794, 24933, 25027, 25236, 25609, 25905, 25926, 26233, 26700, 26905, 27357,
    27602, 27618, 27661, 27767, 28024, 28134, 28320, 28517, 29182, 29190, 30628, 31493, 31512, 32065,
})


@dataclass(frozen=True)
class Problem:
    """来源与原文件行号共同标识一题。"""
    source: str
    index: int
    problem: str
    answer: str


@dataclass(frozen=True)
class HardMath:
    """训练、内部验证和三个外部评估集物理分开。"""
    train: tuple[Problem, ...]
    validation: tuple[Problem, ...]
    held_out: dict[str, tuple[Problem, ...]]
    excluded: tuple[Problem, ...]

    def sample(self, count: int, seed: int) -> list[Problem]:
        """背景：一次更新可使用多个采样波。前因：按波采样会使结果依赖物理槽数。
        过程：用局部随机源从训练集一次不放回抽取。后果：物理分波和验证流程均不改变题序。"""
        return random.Random(seed).sample(self.train, count)


def read_problems(source: str, folder: Path = DATA) -> tuple[Problem, ...]:
    """背景：2024年竞赛文件的列名以大写开头。前因：加载完整解答会增加内存并带来泄露风险。
    过程：只读题目与答案列，统一为字符串并校验审计数量。后果：任何缺失行都在训练前报错。"""
    if source not in COUNTS:
        raise ValueError("unknown or unfiltered math corpus")
    columns = ["Problem", "Answer"] if source == "AIME_2024" else ["problem", "answer"]
    table = pq.read_table(folder / (source + ".parquet"), columns=columns)
    if table.num_rows != COUNTS[source] or any(column.null_count for column in table.columns):
        raise ValueError(f"unexpected row count or missing values in {source}")
    rows = tuple(Problem(source, i, str(p).strip(), str(a).strip())
                 for i, (p, a) in enumerate(zip(table[0].to_pylist(), table[1].to_pylist(), strict=True)))
    if any(not r.problem or (source != TRAIN and not r.answer) for r in rows):
        raise ValueError(f"empty problem or reference in {source}")
    return rows


def problem_key(text: str) -> str:
    """背景：同一道题可能在标点前后放置不同的数学边界。前因：原文件仍有排版变体。
    过程：去掉空白、显示标记和伸缩括号指令。后果：外部评估题及内部近重复题按同一键隔离。"""
    return re.sub(r"\\(?:left|right|,|!|;|:|[()\[\]])|[\s$]", "", text).casefold().strip(".")


def canonical_prompt(key: str) -> str:
    """背景：36361与3674使用不同分数指令。前因：先删反斜线会保留额外的d并破坏邻近片段。
    过程：在原分组键上统一分数、省略号和不等号。后果：只影响V11复核，旧版分组不变。"""
    key = re.sub(r"\\[dt]frac", r"\\frac", key)
    key = re.sub(r"\\[cl]dots", r"\\dots", key)
    return key.replace(r"\leq", r"\le").replace(r"\geq", r"\ge")


def prompt_grams(text: str) -> set[str]:
    """背景：公式定界符和标点会改变原串。前因：逐词比较易受空格干扰。
    过程：仅保留字母数字，抽取连续5字符，如abcdef产生abcde与bcdef。后果：短题保留整串作精确比较。"""
    key = re.sub("[^a-z0-9]", "", text)
    return {key[i:i+5] for i in range(max(1, len(key)-4))}


def evaluation_overlaps(train: Sequence[Problem], reserved: Sequence[Problem]) -> set[int]:
    """背景：26534与验证题28432只在局部措辞上不同。前因：精确键无法发现这类泄漏。
    过程：Jaccard至少4/5要求100个片段中至少80个相同，任取21个必命中，优先查低频片段。
    后果：倒排索引不改变交并比判定，题干高度相似但数字不同的题也隔离。"""
    reference = [prompt_grams(canonical_prompt(problem_key(row.problem))) for row in reserved]
    postings = defaultdict(list)
    for i, grams in enumerate(reference):
        for gram in grams:
            postings[gram].append(i)
    overlaps = set()
    for row in train:
        grams = prompt_grams(canonical_prompt(problem_key(row.problem)))
        minimum = (4 * len(grams) + 4) // 5
        matches = [postings[g] for g in grams if g in postings]
        if len(matches) < minimum:
            continue
        candidates = set()
        for group in sorted(matches, key=len)[:len(matches)-minimum+1]:
            candidates.update(group)
        for i in candidates:
            other = reference[i]
            if minimum <= len(other) <= len(grams) * 5 // 4:
                shared = len(grams & other)
                if 5 * shared >= 4 * (len(grams) + len(other) - shared):
                    overlaps.add(row.index)
                    break
    return overlaps


def dataset_digest(data: HardMath) -> str:
    """背景：续训依赖题序和答案。前因：行数相同也可能更换标签。
    过程：先训练再验证，每行将来源、原行号和答案编码为紧凑UTF-8的JSON数组并追加换行。后果：SHA-256保留顺序差异。"""
    digest = hashlib.sha256()
    for row in data.train + data.validation:
        record = json.dumps([row.source, row.index, row.answer], ensure_ascii=False, separators=(",", ":"))
        digest.update((record + "\n").encode())
    return digest.hexdigest()


def load_dataset(seed: int = 0, validation_size: int = 512, folder: Path = DATA, *, clean_v11: bool = False) -> HardMath:
    """背景：外部评估集固定，验证题只能来自去污染训练文件。
    前因：把四个文件拼接后再随机划分会引入测试题。
    过程：先按旧规则分组，V11固定种子0划出验证集，再从训练部分移出重合题和冲突标签。
    后果：默认512条验证题及其顺序不变，隔离行不参与抽样，评估集原序不变。"""
    held = {name: read_problems(name, folder) for name in COUNTS if name != TRAIN}
    reserved = {problem_key(row.problem) for data in held.values() for row in data}
    groups, excluded = defaultdict(list), []
    for row in read_problems(TRAIN, folder):
        key = problem_key(row.problem)
        if key in reserved or row.answer.casefold() in ("", "n/a") or row.answer.count("{") != row.answer.count("}"):
            excluded.append(row)
        else:
            groups[key].append(row)
    blocks = list(groups.values())
    random.Random(0 if clean_v11 else seed).shuffle(blocks)
    train, validation = [], []
    for group in blocks:
        target = validation if len(validation) + len(group) <= validation_size else train
        target.extend(group)
    if len(validation) != validation_size or not train:
        raise ValueError("invalid validation size")
    if clean_v11:
        evaluation = validation + [row for rows in held.values() for row in rows]
        overlaps = evaluation_overlaps(train, evaluation)
        labels = V11_LABEL_EXCLUSIONS.intersection(row.index for row in train)
        logging.getLogger(__name__).info("V11 overlaps=%d labels=%d label_indices=%s",
                                         len(overlaps), len(labels), sorted(labels))
        removed = overlaps | labels
        excluded.extend(row for row in train if row.index in removed)
        train = [row for row in train if row.index not in removed]
    return HardMath(tuple(train), tuple(validation), held, tuple(excluded))


def build_prompt(row: Problem, tokenizer: object, budget: int | None = None) -> list[int]:
    """背景：题干长度不同。前因：精确等长组批或截断题目会改变原始问题分布。
    过程：仅编码题干和答案格式要求，逐题返回未填充的词号列表。
    后果：过长提示显式报出来源，可直接将不同长度的列表交给缩批采样器。"""
    text = ("Solve the following problem step by step. Put only the final answer in "
            "\\boxed{...}.\n\n" + row.problem + "\n\nSolution:\n")
    encoded = tokenizer.encode(text, add_special_tokens=False)
    ids = encoded if isinstance(encoded, list) else encoded.ids
    if not ids or (budget is not None and len(ids) > budget):
        raise ValueError(f"{row.source}[{row.index}] needs {len(ids)} prompt tokens")
    return list(ids)


def extract_answer(solution: str) -> str | None:
    """背景：最后一个答案框可包含多层分数、内嵌框和转义集合括号。
    前因：非贪婪正则会在首个右括号提前结束，残缺末框不能回退到旧答案。
    过程：一次顺序扫描每个外框，以未转义括号计数，无框时接受最后一组井号或答案标签。
    后果：不递归也不截断有效深层结构，空框和残缺框均返回空值。"""
    if not isinstance(solution, str) or not solution:
        return None
    last = None
    pos = 0
    while match := BOXED.search(solution, pos):
        start = pos = match.end()
        depth = 1
        while pos < len(solution) and depth:
            char = solution[pos]
            if char == "\\":
                pos += 2
                continue
            depth += (char == "{") - (char == "}")
            pos += 1
        if depth:
            return None
        last = solution[start:pos - 1].strip()
    if last is None:
        marker = max(FALLBACK.finditer(solution), key=lambda m: m.start(), default=None)
        if marker is None:
            return None
        suffix = solution[marker.end():]
        if marker[0] == "####":
            last = suffix.partition("\n")[0].strip()
        else:
            close = re.search(r"</answer>", suffix, re.I)
            last = suffix[:close.start()].strip() if close else None
    if not last:
        return None
    return last.removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip() or None


def answer_text(raw: str) -> str | None:
    """背景：参考答案也可能带框。前因：二次提取不能接受空框。
    过程：仅对有标记的文本再提取一层。后果：裸分数和内嵌答案框都可进入判分。"""
    text = raw.strip()
    return extract_answer(text) if BOXED.search(text) or FALLBACK.search(text) else text


class Verifier:
    """进程按需启动，整数直接比较，非整数按比较次数轮流分配。"""

    def __init__(self, workers: int = 4, recycle_every: int = 2500) -> None:
        """背景：符号比较耗时不固定。前因：单进程会串行等待化简。
        过程：默认分配4个独立实例和每个2500次配额。后果：统计锁只覆盖分配，不阻塞其他实例计算。"""
        if workers < 1 or recycle_every < 1:
            raise ValueError("workers and recycle_every must be positive")
        self.owner = os.getpid()
        self.lock = threading.Lock()
        self.workers = [Worker(recycle_every) for _ in range(workers)]
        self.stats = dict(calls=0, fast_int=0, sympy=0, canary_failures=0)

    def close(self) -> None:
        """背景：子进程可能继承父进程的管道。前因：错误终止会中断父进程判分。
        过程：仅在所属进程内逐个加锁回收。后果：重复关闭不影响下一次使用。"""
        if self.owner == os.getpid():
            for worker in self.workers:
                with worker.lock:
                    worker.close()

    def check(self, given: str | None, gold: str | int, timeout: float = 2.0) -> bool:
        """背景：一次判分可能发生两次进程通信。前因：重试不能增加样本计数。
        过程：按输入计数，限制长度和时限，短整数直接比较，其余轮流使用独立进程。
        后果：语法错误与故障都不给奖励，故障计数由各进程单独保留。"""
        if self.owner != os.getpid():
            self.__init__(len(self.workers), self.workers[0].recycle_every)
        with self.lock:
            self.stats["calls"] += 1
        if not isinstance(given, str) or not isinstance(gold, (str, int)):
            return False
        if not isinstance(timeout, (int, float)) or not 0 < timeout <= 60:
            return False
        try:
            left, right = answer_text(given), answer_text(str(gold))
            if not left or not right or max(len(left), len(right)) > 2048:
                return False
            with self.lock:
                if INTEGER.fullmatch(left) and INTEGER.fullmatch(right):
                    self.stats["fast_int"] += 1
                    return int(left) == int(right)
                worker = self.workers[self.stats["sympy"] % len(self.workers)]
                self.stats["sympy"] += 1
            return worker.check(left, right, timeout)
        except (ValueError, OverflowError):
            return False

    def verify_batch(self, pairs: Sequence[tuple[str, str | int]], timeout: float = 2.0) -> list[float]:
        """背景：训练回答与标准答案按位置配对。前因：第3题可能比第1题先返回。
        过程：逐题要求显式答案标记，线程池按输入顺序读取结果。后果：奖励与原序列一一对应。"""
        if self.owner != os.getpid():
            self.__init__(len(self.workers), self.workers[0].recycle_every)
        with ThreadPoolExecutor(max_workers=len(self.workers)) as pool:
            scores = pool.map(lambda pair: self.check(extract_answer(pair[0]), pair[1], timeout), pairs)
            return list(map(float, scores))

    def verifier_stats(self) -> dict[str, int]:
        """背景：进程重启会清空内部计数。前因：训练需要跨回收累计的故障数据。
        过程：复制请求计数并汇总各实例记录。后果：调用者修改返回值不影响内部状态。"""
        with self.lock:
            return dict(self.stats, timeouts=sum(w.timeouts for w in self.workers),
                        restarts=sum(w.restarts for w in self.workers), recycles=sum(w.recycles for w in self.workers))

    def run_verifier_canaries(self) -> bool:
        """背景：判分器可能持续输出同一值。前因：只测正例不能识别错误奖励。
        过程：逐对核验百分数、分数、根式和开闭区间。后果：记录失败题数并返回本轮整体结果。"""
        cases = [("50%", "50", False), ("50%", "0.5", True), (r"\frac{1}{2}", "2/4", True),
                 (r"\sqrt{8}", r"2\sqrt{2}", True), ("[0,1/2)", "[0,0.5)", True), ("[0,1)", "(0,1)", False)]
        failures = sum(self.check(a, b) != expected for a, b, expected in cases)
        with self.lock:
            self.stats["canary_failures"] += failures
        return failures == 0


VERIFIER = Verifier()
atexit.register(VERIFIER.close)


def verify_batch(pairs: Sequence[tuple[str, str | int]], timeout: float = 2.0) -> list[float]:
    """背景：批量回答需要对应原采样位置。前因：并行判分完成顺序不同。
    过程：按verify的答案标记要求调用共享池。后果：输出按输入顺序排列的浮点奖励。"""
    return VERIFIER.verify_batch(pairs, timeout)


def verifier_stats() -> dict[str, int]:
    """背景：单题和批量判分共用进程。前因：分开统计会漏记故障。
    过程：读取共享池累计计数。后果：日志可直接记录本进程的完整快照。"""
    return VERIFIER.verifier_stats()


def run_verifier_canaries() -> bool:
    """背景：训练依靠同一组判分进程。前因：另建测试池不能发现当前故障。
    过程：在共享池核验已知正负例。后果：调用方可据返回值判断判分是否正常。"""
    return VERIFIER.run_verifier_canaries()


def grade_answer(given: str | None, gold: str | int, timeout: float = 2.0) -> bool:
    """背景：调用者已提取标量。前因：再次要求答案标记会拒绝裸值。
    过程：直接调用共享池比较两侧答案。后果：保留原有布尔返回值。"""
    return VERIFIER.check(given, gold, timeout)


def verify(solution: str, gold: str | int, timeout: float = 2.0) -> bool:
    """背景：训练回答常含多个中间数。前因：从正文猜末尾数字会给无答案的轨迹奖励。
    过程：强制提取明确答案标记后调用等价判分。后果：无标记、残缺和超时都返回假。"""
    return grade_answer(extract_answer(solution), gold, timeout)
