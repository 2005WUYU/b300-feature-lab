"""【建议Review阅读顺序第1/1步】将旧解码分片配置交给Qwen工作区与位置绑定。"""

import ctypes as ct
from pathlib import Path

import torch

from _legacy_root import CACHE
from models.qwen35_35b_a3b import bind_native
from models.qwen35_35b_a3b.decode_state import (
    ATTENTION as MODES, HEAD_DIM, SPLITS_MAP, DecodeAttn, allocate_workspace, check_bf16, create_attn, decode_attn,
)

LIB = CACHE / "decode_attn.so"


def _single_position(lib: ct.CDLL) -> None:
    """背景：早期库只实现共享位置。前因：逐行位置符号尚未加入。
    过程：仅配置已有入口的指针和尺寸。后果：固定位置仍可使用原库。"""
    lib.decode_attn_launch.argtypes = [ct.c_void_p] * 11 + [ct.c_int] * 4 + [ct.c_void_p]
    lib.decode_attn_launch.restype = ct.c_int


def create(mode: str = "off", max_batch: int = 256, num_heads: int = 4,
           lib_path: str | Path | None = None) -> DecodeAttn | None:
    """背景：旧基准允许指定单独编译的库。前因：部分历史文件没有逐行入口。
    过程：优先复用完整绑定，缺该符号时只绑定共享位置。后果：分片仍共用规范工作区。"""
    path = LIB if lib_path is None else Path(lib_path)
    try:
        return create_attn(mode, max_batch, num_heads, path)
    except AttributeError as error:
        if "decode_attn_launch_varpos" not in str(error):
            raise
    lib = bind_native(path.expanduser().resolve(), _single_position)
    splits = SPLITS_MAP[mode]
    if splits == 1:
        return DecodeAttn(lib, splits)
    work = allocate_workspace(max_batch, splits, num_heads, torch.cuda.current_device())
    return DecodeAttn(lib, splits, *work)
