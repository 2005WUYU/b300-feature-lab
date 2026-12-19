"""【建议Review阅读顺序第1/1步】保留卷积与独立递推库的选择方式。"""

import os
from pathlib import Path

from _legacy_root import CACHE
from models.qwen35_35b_a3b.decode_state import (
    DELTA as ALL_MODES, MODES, DecodeDelta, check_tensors, create_delta, decode_conv_delta, decode_delta,
)

LIB = Path(os.environ.get("B300_DELTA_LIB", CACHE / "decode_delta.so"))
CONV_LIB = CACHE / "decode_conv_delta.so"


def create(mode: str = "warp16", lib_path: Path | None = None) -> DecodeDelta:
    """背景：卷积融合与普通递推各有独立库。前因：旧基准可指定单个实验文件。
    过程：先选模式默认路径，再应用显式覆盖。后果：解码入口与规范计划一致。"""
    default = CONV_LIB if mode == "conv_l2" else LIB
    return create_delta(mode, default if lib_path is None else lib_path)
