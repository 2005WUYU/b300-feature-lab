"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：Countdown的输入可有重复数字，GSM8K答案中可能包含千位分隔符。
前因：匹配最后一个数字或直接执行模型文本会误判不合法表达式。
过程：只解析单个最终答案，四则运算使用有理数，测试集按原始行号对账。
后果：区分格式奖励与Pass@1，并保留原始切分及排除训练等价题的独立统计。
"""

import argparse
import ast
from collections import Counter
from fractions import Fraction
import json
import operator
from pathlib import Path
import re

import pyarrow.parquet as pq

from prepare_assets import DATA, LAB

TRAIN = 327680
TEST = 1024
COUNTDOWN = "Jiayi-Pan/Countdown-Tasks-3to4"
GSM8K = "openai/gsm8k"
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
NUMBER = re.compile(r"-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")


def final_answer(text: str) -> str:
    """背景：一条生成结果可以有推导过程和最终答案。
    前因：给出多个答案再选其中正确的一个会高估单次命中率。
    过程：只接收末尾恰好一对answer标签，忽略之前的推导文本。
    后果：缺失、嵌套或重复的答案返回空字符串。
    """
    if text.count("<answer>") != 1 or text.count("</answer>") != 1:
        return ""
    match = re.search(r"<answer>([^<>]{1,128})</answer>\s*\Z", text)
    return match[1].strip() if match else ""


def countdown(text: str, numbers: list[int], target: int) -> float:
    """背景：44、19、35各用一次，和为98。
    前因：把19使用两次或写成乘方，即使结果相同也违反算式约束。
    过程：逆序处理语法树节点，保留整数叶子的出现次数，用分数精确计算四则运算。
    后果：数字与运算合法时正确得1，算错得0.1，其他情况得0。
    """
    expr = final_answer(text)
    if not re.fullmatch(r"[0-9+*/() \t-]+", expr) or len(numbers) not in (3, 4):
        return 0.0
    try:
        root = ast.parse(expr, mode="eval").body
        values = {}
        leaves = []
        for node in reversed(list(ast.walk(root))):
            if isinstance(node, ast.Constant) and type(node.value) is int:
                values[node] = Fraction(node.value)
                leaves.append(node.value)
            elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
                values[node] = OPS[type(node.op)](values[node.left], values[node.right])
            elif type(node) not in OPS:
                return 0.0
        if Counter(leaves) != Counter(numbers):
            return 0.0
        return 1.0 if values[root] == target else 0.1
    except (SyntaxError, ZeroDivisionError, ValueError):
        return 0.0


def gsm8k(text: str, label: str) -> float:
    """背景：标准答案使用四个井号分隔，1200也可写作1,200。
    前因：推导中可能含多个数字，删除所有逗号又会接受错误分组。
    过程：仅比较末尾规范标记后的数字，检查千位分组后再解析为十进制分数。
    后果：只奖励精确数值相等，不执行模型生成的代码。
    """
    gold = label.rpartition("####")[2].strip()
    if not NUMBER.fullmatch(gold):
        raise ValueError("GSM8K原始答案缺少有效的最终数值")
    answer = final_answer(text)
    if answer and "####" in text:
        return 0.0
    if "<answer>" not in text and "</answer>" not in text and text.count("####") == 1:
        answer = text.rpartition("####")[2].strip()
    if len(answer) > 128 or not NUMBER.fullmatch(answer):
        return 0.0
    return float(Fraction(answer.replace(",", "")) == Fraction(gold.replace(",", "")))


def load_splits(countdown_dir: Path, gsm_dir: Path) -> tuple[list[dict], list[dict], set[int]]:
    """背景：TinyZero默认使用前327680题训练，紧随其后的1024题测试。
    前因：相同目标及相同数字只要改变排列，就能以另一行出现在测试集。
    过程：以目标和保留重复次数的排序数字作为键，逐行标记训练中出现过的测试题。
    后果：保持原始测试行号稳定，另给出未重合子集，GSM8K只读官方main测试分片。
    """
    file = countdown_dir / next(iter(DATA[COUNTDOWN]))
    table = pq.read_table(file, columns=["nums", "target"])
    if table.num_rows < TRAIN + TEST:
        raise ValueError("Countdown数据不足以复现TinyZero切分")
    train = set()
    for batch in table.slice(0, TRAIN).to_batches(max_chunksize=8192):
        train.update((row["target"], tuple(sorted(row["nums"]))) for row in batch.to_pylist())
    test = table.slice(TRAIN, TEST).to_pylist()
    seen = {i for i, row in enumerate(test) if (row["target"], tuple(sorted(row["nums"]))) in train}
    gsm_file = next(name for name in DATA[GSM8K] if name.startswith("main/test-"))
    return test, pq.read_table(gsm_dir / gsm_file, columns=["question", "answer"]).to_pylist(), seen


def evaluate(task: str, rows: list[dict], seen: set[int], predictions: Path) -> dict:
    """背景：1024道题的Pass@1分母必须固定为1024。
    前因：跳过空答案、重复抽样或把0.1算作命中都会夸大准确率。
    过程：每个测试索引只接收1条结果，拒绝缺失或重复，只累计得分为1的题。
    后果：标准准确率与未重合子集各自带分母，可独立复核。
    """
    correct = set()
    answered = set()
    with predictions.open() as source:
        for line in source:
            record = json.loads(line)
            i = record["index"]
            if type(i) is not int or i in answered or not 0 <= i < len(rows):
                raise ValueError(f"测试索引{i}重复或越界")
            answered.add(i)
            row = rows[i]
            text = record["completion"]
            if task == "countdown":
                score = countdown(text, row["nums"], row["target"])
            else:
                score = gsm8k(text, row["answer"])
            if score == 1.0:
                correct.add(i)
    if len(answered) != len(rows):
        raise ValueError(f"只提供了{len(answered)}/{len(rows)}条回答，拒绝报告不完整分数")
    result = {"task": task, "n": len(rows), "correct": len(correct), "pass_at_1": len(correct) / len(rows)}
    if task == "countdown":
        remaining = len(rows) - len(seen)
        result["unseen_n"] = remaining
        result["unseen_pass_at_1"] = len(correct - seen) / remaining if remaining else None
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="核对数据切分，或读取每题一条回答的JSONL")
    parser.add_argument("--countdown-dir", type=Path, default=LAB / "datasets" / Path(COUNTDOWN).name)
    parser.add_argument("--gsm-dir", type=Path, default=LAB / "datasets" / Path(GSM8K).name)
    parser.add_argument("--task", choices=("countdown", "gsm8k"), default="countdown")
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    tasks, gsm, overlap = load_splits(args.countdown_dir, args.gsm_dir)
    if args.predictions:
        selected = tasks if args.task == "countdown" else gsm
        print(json.dumps(evaluate(args.task, selected, overlap, args.predictions)))
    else:
        print(json.dumps({"countdown_train": TRAIN, "countdown_test": len(tasks), "shared": len(overlap),
                          "countdown_unseen": len(tasks) - len(overlap), "gsm8k_test": len(gsm)}))
