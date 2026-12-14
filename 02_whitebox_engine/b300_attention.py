"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：完整注意力的投影与位置旋转因融合方式产生不同步长。
前因：复制输入会扭曲短提示时延，使用不带反向的算子训练还会截断梯度。
过程：只在采样预填充解释两个物理开关，原样传递每组地址、步长和当前流。
后果：训练与带缓存的单步解码沿用原生路径，诊断用独立编译实例。
"""

import ctypes as ct
from dataclasses import dataclass
import os
from pathlib import Path

import torch

from ablation import AblationConfig, v9, v10, v11
from prepare_assets import LAB

LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "attention.so"
CASES = {"shared": v9, "tmem": v10, "ex2": v11}
MODES = ("sdpa", *CASES, "ex2_bf16x2")


@dataclass
class Attention:
    """位置与指数的单变量消融，采样列表仅在图外记录首层输入。"""
    lib: ct.CDLL
    mode: int
    sample: list | None = None


def create(name: str) -> Attention | None:
    """背景：三个实验仅借用消融表的两项注意力字段。
    前因：直接根据版本号联动其他物理开关会破坏单变量比较。
    过程：先选概率位置，再选择指数指令，按指针与整数宽度绑定入口。
    后果：默认SDPA无需动态库，其他实现缺库会直接失败。
    """
    if name == "sdpa":
        return None
    if name == "ex2_bf16x2":
        mode = 3
    else:
        cfg: AblationConfig = CASES[name]
        mode = int(cfg.use_attn_tmem_resident_p)
        if cfg.use_attn_b300_double_ex2:
            assert mode == 1, "该消融需要先启用TMEM概率"
            mode = 2
    lib = ct.CDLL(str(LIB))
    ptr, num = ct.c_void_p, ct.c_int
    lib.launch.argtypes = [ptr, num, num, num] * 3 + [ptr] + [num] * 6 + [ptr, ptr]
    lib.launch.restype = num
    return Attention(lib, mode)


def operand(x: torch.Tensor) -> tuple:
    """背景：TMA描述符的连续维按16字节对齐。
    前因：低精度切片可能首地址失配或跨行步长错误。
    过程：逐个检查当前设备、精度、通道布局和各维跨度。
    后果：返回BF16元素步长，由CUDA端统一转为字节。
    """
    assert x.is_cuda and x.get_device() == torch.cuda.current_device(), "输入必须在当前设备"
    assert x.dtype == torch.bfloat16 and x.stride(-1) == 1 and not x.is_neg(), "需要头内连续的BF16"
    assert x.data_ptr() % 16 == 0, "TMA首地址必须16字节对齐"
    strides = x.stride()[:3]
    assert all(0 < s < 2**31 and s % 8 == 0 for s in strides), "TMA行距超界或未对齐"
    return x.data_ptr(), *strides


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, plan: Attention,
           probe: torch.Tensor | None = None) -> torch.Tensor:
    """背景：短因果预填充可在单CTA内取得整行，按相邻查询头共用键值。
    前因：不等长、非完整分组或调试区太小都会破坏地址计算。
    过程：验证张量，按真实步长启动单个核，返回带头维视图的词优先输出。
    后果：正式图只写输出，诊断区按每行256个分子及一个分母倒数排列。
    """
    assert not torch.is_grad_enabled(), "手写注意力仅支持无梯度预填充"
    b, h, t, d = q.shape
    kv = k.size(1)
    assert 0 < b <= 65535 and 0 < h <= 65535 and 2 <= t <= 256 and d in (128, 256), "不支持该查询形状"
    assert k.shape == v.shape == (b, kv, t, d) and 0 < kv <= h and h % kv == 0, "KV分组或序列长度错误"
    assert b * h * ((t + 127) // 128 * 128) * 257 < 2**31, "输出索引溢出"
    inputs = [operand(x) for x in (q, k, v)]
    if probe is not None:
        assert plan.mode in (1, 2, 3) and probe.shape == (b, h, (t + 127) // 128 * 128, 257), "诊断区形状错误"
        assert probe.is_contiguous() and probe.device == q.device and probe.dtype == torch.float32, "诊断区需连续FP32"
        assert not probe.is_neg() and not probe.requires_grad, "诊断区必须是可直接写入的缓冲"
        assert all(probe.untyped_storage().data_ptr() != x.untyped_storage().data_ptr() for x in (q, k, v)), "诊断区重叠"
    if plan.sample == []:
        assert not torch.cuda.is_current_stream_capturing(), "取样应在图外完成"
        plan.sample.extend([x.clone() for x in (q, k, v)])
    out = q.new_empty((b, t, h, d))
    stream = torch.cuda.current_stream().cuda_stream
    status = plan.lib.launch(*inputs[0], *inputs[1], *inputs[2], out.data_ptr(), b, h, kv, t, d,
                             plan.mode, stream, probe.data_ptr() if probe is not None else None)
    if status:
        raise RuntimeError(f"注意力启动失败{status}")
    return out.transpose(1, 2)  # [B,N,T,D | 64,4,141,256 | bf16 | 词优先且头内连续]
