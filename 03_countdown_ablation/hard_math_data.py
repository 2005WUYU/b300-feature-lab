"""【建议Review阅读顺序第2/2步】竞赛数学题库、变长提示和带超时的训练判分入口。
背景：DeepScaleR已去重去污染，三个外部测试集只用于评估。
前因：混用文件行号、按长度丢弃尾组或执行不可信表达式都会影响训练。
过程：按来源记录原始行号，独立划分验证集，提取最终标记并隔离符号判分。
后果：训练抽样可复现，提示不含解答，异常和超时均计为错误。
"""
from __future__ import annotations

import atexit
from collections import defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import re
import select
import subprocess
import sys
import threading
import time

import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parents[1] / ".lab/datasets/hard_math"
TRAIN = "DeepScaleR-clean"
COUNTS = {TRAIN: 39094, "MATH-500": 500, "AIME_2024": 30, "AIME_2025": 30}
BOXED = re.compile(r"\\(?:boxed|fbox)\s*\{")
FALLBACK = re.compile(r"####|<answer>", re.I)
INTEGER = re.compile(r"[+-]?[0-9]+")
WORKER = Path(__file__).with_name("hard_math_expr.py").resolve()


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


def load_dataset(seed: int = 0, validation_size: int = 512, folder: Path = DATA) -> HardMath:
    """背景：外部评估集固定，验证题只能来自去污染训练文件。
    前因：把四个文件拼接后再随机划分会引入测试题。
    过程：隔离空标签、缺括号答案和外部重合题，仅洗牌训练来源，按题干成组取验证题。
    后果：每条来源记录均可核查，隔离题不参与抽样，评估集原序不变。"""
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
    random.Random(seed).shuffle(blocks)
    train, validation = [], []
    for group in blocks:
        target = validation if len(validation) + len(group) <= validation_size else train
        target.extend(group)
    if len(validation) != validation_size or not train:
        raise ValueError("invalid validation size")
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


class Verifier:
    """复用独立CPU子进程，超时即回收。主线程和后台线程均不修改进程信号。"""

    def __init__(self) -> None:
        """背景：数值答案占多数。前因：每题启动一次SymPy会增加判分时延。
        过程：仅初始化串行访问锁和进程归属。后果：首次非整数答案才启动解释器。"""
        self.lock = threading.Lock()
        self.owner = os.getpid()
        self.proc: subprocess.Popen | None = None

    def close(self) -> None:
        """背景：超时的符号化简可能仍占用CPU。前因：仅放弃返回值会留下后台工作。
        过程：只结束本进程创建的专用判分器并回收管道。后果：下一题可从干净进程重新开始。"""
        proc, self.proc = self.proc, None
        if proc is not None and self.owner == os.getpid():
            proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()

    def check(self, given: str, gold: str, timeout: float) -> bool:
        """背景：任意嵌套算式可能导致运行时间过长。前因：进程内计时器无法中止所有本地调用。
        过程：短整数直接比较，其他输入交给固定路径的子进程，通过管道等候单字节结果。
        后果：超时、异常或进程退出均失败关闭，避免旧回复被下一题读取。"""
        if not given or not gold or max(len(given), len(gold)) > 2048 or not 0 < timeout <= 60:
            return False
        if INTEGER.fullmatch(given) and INTEGER.fullmatch(gold):
            return int(given) == int(gold)
        if self.owner != os.getpid():
            self.__init__()
        with self.lock:
            try:
                deadline = time.monotonic() + timeout
                if self.proc is None:
                    self.proc = subprocess.Popen([sys.executable, "-I", "-B", "-u", str(WORKER)],
                                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                proc = self.proc
                payload = json.dumps([given, gold], ensure_ascii=False).encode() + b"\n"
                proc.stdin.write(payload)
                proc.stdin.flush()
                remaining = deadline - time.monotonic()
                if remaining > 0 and select.select([proc.stdout], [], [], remaining)[0]:
                    result = proc.stdout.readline()
                    if time.monotonic() <= deadline and result in (b"0\n", b"1\n"):
                        return result == b"1\n"
            except (OSError, ValueError, OverflowError):
                pass
            self.close()
            return False


VERIFIER = Verifier()
atexit.register(VERIFIER.close)


def grade_answer(given: str | None, gold: str | int, timeout: float = 2.0) -> bool:
    """背景：提取后的标量与数据集标准答案都可能仍带外框。前因：空答案不能互相匹配。
    过程：统一剥离剩余标记，随后执行隔离的精确比较。后果：非法输入只影响当前奖励。"""
    try:
        if not isinstance(given, str) or not isinstance(gold, (str, int)):
            return False
        values = []
        for raw in (given, str(gold)):
            answer = raw.strip()
            if BOXED.search(answer) or "####" in answer or "<answer>" in answer.lower():
                answer = extract_answer(answer)
            if not answer:
                return False
            values.append(answer)
        return VERIFIER.check(values[0], values[1], timeout)
    except Exception:
        return False


def verify(solution: str, gold: str | int, timeout: float = 2.0) -> bool:
    """背景：训练回答常含多个中间数。前因：从正文猜末尾数字会给无答案的轨迹奖励。
    过程：强制提取明确答案标记后调用等价判分。后果：无标记、残缺和超时都返回假。"""
    return grade_answer(extract_answer(solution), gold, timeout)
