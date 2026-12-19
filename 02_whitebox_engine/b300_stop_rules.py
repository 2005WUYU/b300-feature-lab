"""【建议Review阅读顺序第1/2步】将终止字符串和嵌套答案框编译为逐词设备转移表。
背景：分词器可能把标签和前后符号合并为一个词，也可能拆开多个右花括号。
前因：只匹配独立编码的标签会漏停，遇到分数的第一个右括号就停又会截断答案。
过程：启动时扫描词表，记录各前缀状态下的新状态、深度增量和最小深度。
后果：生成期间状态留在设备上，整词命中时保留该词及其概率。
"""
from __future__ import annotations

from dataclasses import dataclass
import re

import torch

BOX = r"\boxed{"
TAG = "</answer>"


def transition(prefix: int, piece: str, marker: str) -> tuple[int, int, int]:
    """背景：前缀可跨词，答案框允许分数、根式和转义括号。
    前因：同一词可能先闭合最外层框又开始下个表达式。
    过程：未匹配时求最长后缀，进入框后同时累计净深度和最小前缀深度。
    后果：两种框内状态分别表示下一字符是否被转义。"""
    end = len(marker)
    escaped = prefix == end + 1
    depth = low = 0
    if prefix < end:
        joined = marker[:prefix] + piece
        if marker == BOX:
            joined = re.sub(r"\\boxed\s*(?=\{|$)", r"\\boxed", joined)
        start = joined.find(marker)
        if start < 0:
            partial = next(i for i in range(end - 1, -1, -1) if joined.endswith(marker[:i]))
            return partial, 0, 0
        if marker != BOX:
            return end, 0, 0
        depth = low = 1
        piece = joined[start + end:]
    for char in piece:
        if not escaped:
            depth += (char == "{") - (char == "}")
            low = min(low, depth)
        escaped = char == "\\" and not escaped
    return end + int(escaped), depth, low


@dataclass(frozen=True)
class StopRules:
    """EOS可有多个。可同时给出精确词串和一个按解码文本识别的停止标记。"""
    eos: tuple[int, ...]
    sequences: tuple[tuple[int, ...], ...] = ()
    classes: torch.Tensor | None = None
    table: torch.Tensor | None = None
    end: int = 0

    def __post_init__(self) -> None:
        """背景：空词串匹配任意位置。前因：无意配置会导致所有轨迹首词终止。
        过程：拒绝空模式并确认两张查找表成对出现。后果：只按长度或EOS停止仍然可用。"""
        if any(not seq for seq in self.sequences) or (self.classes is None) != (self.table is None):
            raise ValueError("invalid token sequence or incomplete stop table")

    @classmethod
    def from_tokenizer(cls, tokenizer: object, eos: tuple[int, ...], marker: str | None = TAG,
                       device: str | torch.device = "cpu") -> StopRules:
        """背景：词表中多数词不会延长标签。前因：逐步解码到主机会阻塞图重放。
        过程：一次性将无关字符归为同一类，每类只编译一次，空标记参数表示只按EOS停止。
        后果：表按设备常驻，词内换行或多个括号都在一次查询中处理。"""
        if marker is None:
            return cls(eos)
        if not marker:
            raise ValueError("empty stop string")
        vocab = tokenizer.get_vocab()
        classes = [0] * (max(vocab.values()) + 1)
        patterns = {"\0": 0}
        other = re.compile("[^" + re.escape(marker + "\\{}") + r"\s]+")
        for token in vocab.values():
            piece = tokenizer.decode([token], skip_special_tokens=False)
            key = other.sub("\0", piece)
            classes[token] = patterns.setdefault(key, len(patterns))
        moves = [[transition(state, text, marker) for text in patterns] for state in range(len(marker) + 2)]
        return cls(eos, (), torch.tensor(classes, device=device), torch.tensor(moves, device=device), len(marker))

    def advance(self, tokens: torch.Tensor, history: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor,
                state: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """背景：不同提示长度对应不同回答列。前因：同一步未必都在生成回答。
        过程：在设备上并行比较EOS、已写入的回答后缀及词内状态转移。
        后果：返回终止位及新状态，调用者仅提交真实回答行。"""
        stop = torch.zeros_like(tokens, dtype=torch.bool)
        for eos in self.eos:
            stop |= tokens == eos
        for seq in self.sequences:
            match = cols >= len(seq) - 1
            for offset, token in enumerate(reversed(seq)):
                match &= history[rows, (cols - offset).clamp_min(0)] == token
            stop |= match
        if self.table is not None:
            code = self.classes[tokens.clamp(0, len(self.classes) - 1)]
            code = code.masked_fill((tokens < 0) | (tokens >= len(self.classes)), 0)
            state, delta, low = self.table[state, code].unbind(1)
            stop |= (state >= self.end) & (depth + low <= 0)
            depth = depth + delta
        return stop, state, depth
