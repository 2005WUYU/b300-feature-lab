"""【建议Review阅读顺序第1/1步】沿用旧答案标签和公式框的停止规则。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import _legacy_root
from rl_runtime import rollout as runtime

BOX = r"\boxed{"
TAG = "</answer>"


def transition(prefix: int, piece: str, marker: str) -> tuple[int, int, int]:
    """背景：前缀可跨词，答案框允许分数、根式和转义括号。
    前因：同一词可能先闭合最外层框又开始下个表达式。
    过程：未匹配时求最长后缀，进入框后同时累计净深度和最小前缀深度。
    后果：两种框内状态分别表示下一字符是否被转义。"""
    return runtime.transition(prefix, piece, marker, balanced=marker == BOX)


@dataclass(frozen=True)
class StopRules:
    """EOS可有多个。可同时给出精确词串和一个按解码文本识别的停止标记。"""
    eos: tuple[int, ...]
    sequences: tuple[tuple[int, ...], ...] = ()
    classes: torch.Tensor | None = None
    table: torch.Tensor | None = None
    end: int = 0

    __post_init__ = runtime.StopRules.__post_init__
    advance = runtime.StopRules.advance

    @classmethod
    def from_tokenizer(cls, tokenizer: object, eos: tuple[int, ...], marker: str | None = TAG,
                       device: str | torch.device = "cpu") -> StopRules:
        """背景：词表中多数词不会延长标签。前因：逐步解码到主机会阻塞图重放。
        过程：一次性将无关字符归为同一类，每类只编译一次，空标记参数表示只按EOS停止。
        后果：表按设备常驻，词内换行或多个括号都在一次查询中处理。"""
        rules = runtime.build_stop_rules(tokenizer, eos, marker, device, balanced=marker == BOX)
        return cls(rules.eos, rules.sequences, rules.classes, rules.table, rules.end)
