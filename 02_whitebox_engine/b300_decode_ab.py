"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：每层a和b各8行权重都由IPC逐步刷新。
前因：在捕获前拼接两者会在第二步后读到过期权重。
过程：通过两个独立原始地址一次生成两份门控输入。
后果：输出布局保持原生连续，与递推核选择相互独立。
"""
import ctypes as ct
import os
from pathlib import Path
import torch
from prepare_assets import LAB

LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "decode_ab.so"


def bind_ab() -> ct.CDLL:
    """背景：五个指针均为设备地址。前因：默认参数为32位整数。
    过程：捕获前声明64位指针签名。后果：图内不再加载动态库。
    """
    lib = ct.CDLL(str(LIB))
    lib.decode_ab.argtypes = [ct.c_void_p]*5 + [ct.c_int, ct.c_void_p]
    lib.decode_ab.restype = ct.c_int
    return lib


def project_ab(x: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor, lib: ct.CDLL) -> tuple:
    """背景：每个词有2048列。前因：非连续输入会破坏整行读取。
    过程：核对原始指针、布局与设备，在当前流发射一次小投影。
    后果：返回两份原始排列的BF16输出。
    """
    assert not torch.is_grad_enabled() and x.shape == (len(x), 1, 2048), "仅限35B采样单步"
    assert wa.shape == wb.shape == (8, 2048), "a与b均应为8行"
    device = torch.cuda.current_device()
    for value in (x, wa, wb):
        assert value.get_device() == device and value.dtype == torch.bfloat16, "需要同卡BF16"
        assert value.is_contiguous() and value.data_ptr() % 32 == 0, "连续输入须对齐32字节"
    a = x.new_empty((len(x), 1, 8))  # [B,T,H | 64,1,8 | bf16 | 按头连续]
    b = torch.empty_like(a)  # [B,T,H | 64,1,8 | bf16 | 按头连续]
    status = lib.decode_ab(x.data_ptr(), wa.data_ptr(), wb.data_ptr(), a.data_ptr(), b.data_ptr(),
                           len(x), torch.cuda.current_stream().cuda_stream)
    assert status == 0, "小投影发射失败"
    return a, b
