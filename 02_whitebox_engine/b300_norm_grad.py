"""【建议Review阅读顺序第1/1步】训练归一化与Qwen共享反向类，保留分库绑定。"""

import ctypes as ct

import _legacy_root
from b300_fusion import GRAD_LIB, LIB, addresses
from models.qwen35_35b_a3b import bind_native
from models.qwen35_35b_a3b.fusion import TrainNorm, bind_train_norm

if GRAD_LIB.is_file() and GRAD_LIB.resolve() != LIB.resolve():
    def _configure(lib: ct.CDLL) -> None:
        """背景：旧归一化单独存放。前因：训练库没有采样入口。
        过程：只声明训练前反向签名。后果：规范反传类可复用该库。"""
        ptr = ct.c_void_p
        lib.rms_learn.argtypes = [ptr] * 6 + [ct.c_int, ptr]
        lib.rms_back.argtypes = [ptr] * 7 + [ct.c_int, ptr]
        lib.rms_learn.restype = lib.rms_back.restype = ct.c_int

    def bind_train_norm() -> ct.CDLL:
        """背景：旧反向库仍由采集脚本加载。前因：前向计划独立。
        过程：取训练文件的真实路径。后果：训练入口复用同一句柄。"""
        return bind_native(GRAD_LIB.resolve(), _configure)
