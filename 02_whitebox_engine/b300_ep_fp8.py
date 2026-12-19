"""【建议Review阅读顺序第1/1步】让V10长短入口与解码端共享模块和工作区。"""

import ctypes as ct
import os
from pathlib import Path
import sys

from _legacy_root import CACHE
from models.qwen35_35b_a3b import ep_fp8

ep_fp8.CACHE = CACHE
ep_fp8.LIB = Path(os.environ.get("B300_EP_V10_LIB", CACHE / "ep_fp8_v10.so"))

if "B300_EP_V10_LIB" in os.environ:
    _bind = ep_fp8.bind_fp8

    def bind_fp8(path: Path | None = None, *, qwen_lib_dir: Path | None = None) -> ct.CDLL:
        """背景：旧命令可单独替换V10库。前因：目录选择无法表达不同文件名。
        过程：显式文件或目录优先，否则读取旧路径。后果：绑定仍复用规范句柄。"""
        if path is None and qwen_lib_dir is None:
            path = ep_fp8.LIB
        return _bind(path, qwen_lib_dir=qwen_lib_dir)

    ep_fp8.bind_fp8 = bind_fp8

sys.modules[__name__] = ep_fp8
