"""【建议Review阅读顺序第1/1步】复用Qwen共享专家，兼容独立编译的旧动态库。"""

import ctypes as ct

from _legacy_root import CACHE
from models.qwen35_35b_a3b import bind_native
from models.qwen35_35b_a3b.decode import BATCH, INNER, WIDTH, bind_shared_moe, shared_decode_fused

LIB = CACHE / "decode_shared_moe.so"

if LIB.is_file() and not (CACHE / "decode_proj.so").is_file():
    def _configure(lib: ct.CDLL) -> None:
        """背景：共享专家曾单独编译。前因：旧库没有双投影入口。
        过程：只配置初始化与发射签名。后果：合并前后使用同一计算接口。"""
        lib.init_shared_moe.argtypes = []
        lib.launch_shared_moe.argtypes = [ct.c_void_p] * 9
        lib.init_shared_moe.restype = lib.launch_shared_moe.restype = ct.c_int

    def bind_shared_moe() -> ct.CDLL:
        """背景：上投影需要额外共享内存。前因：捕获期间无法配置。
        过程：取得缓存句柄后初始化当前设备。后果：解码图可直接发射。"""
        lib = bind_native(LIB.resolve(), _configure)
        status = lib.init_shared_moe()
        if status:
            raise RuntimeError(f"共享专家动态共享内存初始化失败{status}")
        return lib
