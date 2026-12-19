"""【建议Review阅读顺序第1/1步】复用Qwen融合对象，在分库存放时单独配置采样入口。"""

import ctypes as ct

from _legacy_root import CACHE
from models.qwen35_35b_a3b import bind_native
from models.qwen35_35b_a3b.fusion import MODES, NORM, Fusion, addresses, create, gates, phase, skip_norm

LIB = CACHE / "fusion.so"
GRAD_LIB = CACHE / "fusion_grad.so"

if GRAD_LIB.is_file() and GRAD_LIB.resolve() != LIB.resolve():
    def _configure(lib: ct.CDLL) -> None:
        """背景：采样库曾独立编译。前因：此库没有训练符号。
        过程：声明三个采样入口。后果：规范融合对象可直接引用旧句柄。"""
        ptr, size = ct.c_void_p, ct.c_int
        lib.rms_skip.argtypes = [ptr] * 5 + [size, size, ptr]
        lib.phase.argtypes = [ptr] * 8 + [size, size, ptr]
        lib.gates.argtypes = [ptr] * 9 + [size, ptr]
        lib.rms_skip.restype = lib.phase.restype = lib.gates.restype = size

    def create(mode: str) -> Fusion | None:
        """背景：旧采样命令各自选择融合粒度。前因：旧库没有反传入口。
        过程：只绑定前向算子并按模式组装计划。后果：关闭时无需加载库。"""
        assert mode in MODES, "未知融合模式"
        if mode == "off":
            return None
        lib = bind_native(LIB.resolve(), _configure)
        norm = mode if mode in NORM else "auto" if mode in ("auto", "both", "all") else "off"
        if mode == "tile_all":
            norm = "tile"
        return Fusion(lib, norm, mode in ("phase", "both", "all", "tile_all"), mode in ("gates", "all", "tile_all"))
