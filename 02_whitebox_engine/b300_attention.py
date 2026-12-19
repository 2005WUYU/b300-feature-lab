"""【建议Review阅读顺序第1/1步】兼容旧消融配置与首层取样，按显式模式调用注意力算子。"""

import ctypes as ct
from dataclasses import dataclass

import torch

from _legacy_root import CACHE
from ablation import AblationConfig, v9, v10, v11
from b300_ops.attention import MODES, bind_attention, operand, tmem_attention

LIB = CACHE / "attention.so"
CASES = {"shared": v9, "tmem": v10, "ex2": v11}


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
    return Attention(bind_attention(explicit=LIB), mode)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, plan: Attention,
           probe: torch.Tensor | None = None) -> torch.Tensor:
    """背景：旧计划用整数标记计算模式。前因：诊断脚本还会取首层样本。
    过程：在图外保留首组输入，把模式与诊断缓冲交给算子。后果：发射使用统一的步长检查。"""
    assert not torch.is_grad_enabled(), "手写注意力仅支持无梯度预填充"
    if plan.sample == []:
        assert not torch.cuda.is_current_stream_capturing(), "取样应在图外完成"
        plan.sample.extend([x.clone() for x in (q, k, v)])
    return tmem_attention(q, k, v, MODES[plan.mode + 1], plan.lib, probe)
