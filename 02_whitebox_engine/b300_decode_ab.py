"""【建议Review阅读顺序第1/1步】复用Qwen双投影，兼容独立编译的旧动态库。"""

import ctypes as ct

from _legacy_root import CACHE
from models.qwen35_35b_a3b import bind_native
from models.qwen35_35b_a3b.decode import bind_ab, project_ab

LIB = CACHE / "decode_ab.so"

if LIB.is_file() and not (CACHE / "decode_proj.so").is_file():
    def _configure(lib: ct.CDLL) -> None:
        """背景：独立库只有双投影。前因：合并库另含共享专家入口。
        过程：仅声明双投影参数。后果：旧文件可供同一投影函数使用。"""
        lib.decode_ab.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_void_p]
        lib.decode_ab.restype = ct.c_int

    def bind_ab() -> ct.CDLL:
        """背景：早期产物分库存放。前因：重复加载会丢失配置。
        过程：按真实路径绑定。后果：多次请求共享句柄。"""
        return bind_native(LIB.resolve(), _configure)
