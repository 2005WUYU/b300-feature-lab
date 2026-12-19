"""【建议Review阅读顺序第1/4步】声明原生接口，构建按专家补齐的设备计划。
背景：每个专家独立补齐128行，真实容量要在读取前缀末项后才确定。
前因：先写计划再按实际行数重建同一对象会丢失刚写好的前缀与归属表。
过程：预留独立的计划区，小专家集合使用单块扫描，大集合使用设备前缀与查找。
后果：激活扩容不影响计划，训练只保存当前有效区间。
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from b300_ops import Layout, Mxfp8MoESpec
from b300_ops.libraries import load_library

INT_MAX = 2**31 - 1


def _configure(lib: ct.CDLL) -> None:
    """背景：原生库同时服务固定槽数与通用槽数调用方。
    前因：指针、整型尺寸和无符号种子具有不同的调用约定。
    过程：按每个入口的指针数量和标量尾部设置完整签名。
    后果：同一进程可安全混用三个版本的接口。
    """
    p, i, u = ct.c_void_p, ct.c_int, ct.c_uint32
    for fn, pointers, tail in (
        (lib.build_mxfp8_plan, 7, [i, i]),
        (lib.build_mxfp8_plan_v2, 6, [i, i]),
        (lib.pad_inverse, 3, [i]),
        (lib.pad_inverse_v3, 3, [i, i]),
        (lib.pad_inverse_direct, 5, [i] * 3),
        (lib.pad_inverse_direct_v3, 5, [i] * 4),
        (lib.fused_dispatch_mxfp8_row, 6, [i] * 3),
        (lib.fused_dispatch_mxfp8_row_v2, 7, [i] * 3),
        (lib.fused_dispatch_mxfp8_row_v3, 7, [i] * 4),
        (lib.fused_dispatch_mxfp8_panel, 7, [i] * 3),
        (lib.fused_dispatch_mxfp8_panel_v3, 7, [i] * 4),
        (lib.fused_dispatch_mxfp8_dual, 9, [i] * 3),
        (lib.fused_dispatch_mxfp8_dual_v3, 9, [i] * 4),
        (lib.quantize_weight_mxfp8_dual, 5, [i] * 3),
        (lib.fused_combine_bwd_mxfp8, 12, [i] * 5 + [u]),
        (lib.fused_combine_bwd_mxfp8_v2, 13, [i] * 5 + [u]),
        (lib.fused_combine_bwd_mxfp8_v3, 13, [i] * 6 + [u]),
        (lib.fused_dswiglu_mxfp8, 11, [i] * 4 + [u]),
        (lib.fused_dswiglu_mxfp8_v2, 11, [i] * 4 + [u, i]),
        (lib.quantize_bf16_to_mxfp8_row, 3, [i, i, i, u]),
        (lib.quantize_bf16_to_mxfp8_panel, 3, [i, i, i, u]),
    ):
        fn.argtypes = [p] * pointers + tail + [p]
        fn.restype = i


def bind_mxfp8_cuda(lib_dir: Path | None = None, explicit: Path | None = None) -> ct.CDLL:
    """背景：所有层共享同一套量化入口。前因：重复绑定增加主机开销。
    过程：按路径与ABI版本取得进程内句柄。后果：版本不全的旧库在初始化时报错。
    """
    return load_library("moe_mxfp8", "v3", _configure, explicit, lib_dir)


def validate_spec(spec: Mxfp8MoESpec) -> str:
    """背景：硬件要求完整特征块，权重沿网格第三维分专家。
    前因：尺寸溢出会截断启动参数、TMA行坐标或常驻网格任务数。
    过程：区分不对齐的显式参考路径，按最小输出块校验原生尺寸上界。
    后果：非法规格在申请权重和工作区之前被拒绝。
    """
    h, i, e, k = spec.hidden_size, spec.intermediate_size, spec.local_experts, spec.top_k
    if spec.fallback not in ("error", "bf16"):
        raise ValueError('fallback must be "error" or "bf16"')
    if any(type(n) is not int or not 0 < n <= INT_MAX for n in (h, i, e, k)):
        raise ValueError("H, I, local_experts and top_k must be positive int32 dimensions")
    if h % 128 or i % 128:
        if spec.fallback == "bf16":
            return "bf16"
        raise ValueError("MXFP8 requires hidden_size and intermediate_size divisible by 128")
    largest = max(h, 2 * i)
    if e > 65535 or largest // 128 > 65535 or e * largest > INT_MAX:
        raise ValueError("expert weight grid or TMA coordinate exceeds CUDA limits")
    if e * (2 * i // 128) * (h // 128) > INT_MAX - 148 or 4 * e * h * i >= 1 << 63:
        raise ValueError("weight task count or byte offset exceeds kernel limits")
    return "mxfp8"


def block_capacity(spec: Mxfp8MoESpec, tokens: int) -> int:
    """背景：每个本地专家至多多占一个面板。前因：动态有效行数不应限制元数据容量。
    过程：按全部槽数上取整并补足专家数，检查补齐行号与最大投影任务编号。
    后果：后续INT32转换和四路概率梯度缓冲可安全寻址。
    """
    slots = tokens * spec.top_k
    cap = (slots + 127) // 128 + spec.local_experts
    width = max(spec.hidden_size, 2 * spec.intermediate_size)
    if not 0 < slots <= INT_MAX or cap * 128 > INT_MAX or cap * (width // 128) > INT_MAX - 148:
        raise ValueError("invalid token count, padded row count or projection task count")
    return cap


def select_wgrad(m: int, n: int, blocks: int, accumulate: bool, is_up: bool) -> str:
    """背景：权重梯度按输出行列整块回写。前因：双CTA及宽列变体不能处理残块。
    过程：长归约上投影累加优先使用宽列，其次双CTA窄列，最后单CTA。
    后果：只有完整256列参与W3R，单CTA使用软件BF16累加。
    """
    if min(m, n) <= 0 or m % 128 or n % 128:
        raise ValueError("wgrad requires complete 128 x 128 tiles")
    if is_up and accumulate and blocks >= 384 and m % 256 == 0 and n % 256 == 0:
        return "W3R"
    return "W4R7" if m % 256 == 0 else "W1"


def select_recipes(spec: Mxfp8MoESpec, b_act: int = 0, accumulate: bool = False) -> dict[str, str]:
    """背景：六次投影对输出列宽和流水的要求不同。
    前因：下投影输入梯度始终使用单CTA，不能统一切换到成对模式。
    过程：根据完整列块和累加状态分别选择前向、输入梯度与权重梯度。
    后果：上层能读取实际后端和各方向的配方。
    """
    backend = validate_spec(spec)
    if backend == "bf16":
        return {"backend": backend}
    h, i = spec.hidden_size, spec.intermediate_size
    hidden = "M4-pair" if spec.use_m4_pair and h % 256 == 0 else "M1-128"
    return dict(backend=backend, up_fprop_train="M1-128", up_fprop_freeze="M1-128",
                down_fprop=hidden, up_dgrad=hidden, dn_dgrad="M1-256" if i % 256 == 0 else "M1-128",
                down_wgrad=select_wgrad(h, i, b_act, accumulate, False),
                up_wgrad=select_wgrad(2 * i, h, b_act, accumulate, True))


@dataclass(frozen=True)
class Plan:
    """一次调用的只读前缀、专家降序表、有效面板归属与补齐逆表。"""
    kb: Tensor
    desc_order: Tensor
    table: Tensor
    pad_inv: Tensor


class PlanBuffers:
    """单流规划专用存储，与任何激活张量的容量无关。"""

    def __init__(self, spec: Mxfp8MoESpec, device: torch.device) -> None:
        """背景：层间可复用固定专家数组。前因：词数变化只影响两张变长表。
        过程：固定专家数及设备，延迟预留变长表。后果：首次规划前不依赖词数估计。
        """
        self.spec, self.device = spec, device
        self.max_tokens = 0
        e = spec.local_experts
        # 冻结前向可能首次建表，后续训练仍需原位更新这些长期张量。
        with torch.inference_mode(False):
            self.counts = torch.empty(e, dtype=torch.int32, device=device)
            self.kb = self.counts.new_empty(e + 1)
            self.pad_starts = torch.empty_like(self.counts)
            self.desc_order = torch.empty_like(self.counts)

    def reserve(self, tokens: int) -> None:
        """背景：规划前只能确定槽数上界。前因：归属表必须能容纳极端偏斜的批次。
        过程：独立扩展面板表和槽逆表。后果：规划完毕后不再触碰两者容量。
        """
        cap = block_capacity(self.spec, tokens)
        if tokens <= self.max_tokens:
            return
        with torch.inference_mode(False):
            self.table_cap = self.counts.new_empty(cap)
            self.pad_inv = self.counts.new_empty(tokens * self.spec.top_k)
            if self.spec.local_experts > 64:
                self.block_ids = torch.arange(cap, dtype=torch.int64, device=self.device)
        self.max_tokens = tokens

    def _torch_plan(self, ends: Tensor, slots: int) -> int:
        """背景：超过64个专家时单CTA扫描无法覆盖所有前缀。
        前因：空专家前缀相等，左侧查找会返回错误归属。
        过程：设备上按INT64求差与前缀，校验后右侧查找并按块数稳定降序排列。
        后果：仅回读有效块数，结果与小规模扫描的INT32格式相同。
        """
        limits = ends.long()
        counts = torch.diff(limits, prepend=limits.new_zeros(1))
        blocks = (counts + 127) // 128
        prefix = blocks.cumsum(0)
        valid = (counts >= 0).all() & (limits[-1] <= slots)
        active = int(torch.where(valid, prefix[-1], -1).item())
        if not 0 <= active <= self.table_cap.numel():
            raise ValueError("invalid expert ends or padded row count")
        self.counts.copy_(counts)
        self.kb[0].zero_()
        self.kb[1:].copy_(prefix)
        self.pad_starts.copy_(self.kb[:-1] * 128)
        torch.searchsorted(prefix, self.block_ids[:active], right=True, out_int32=True, out=self.table_cap[:active])
        self.desc_order.copy_(torch.argsort(blocks, descending=True, stable=True))
        return active

    def build(self, layout: Layout, tokens: int, lib: ct.CDLL, save: bool = True) -> Plan:
        """背景：每个前向拥有独立的路由生命周期。
        前因：后续前向会覆盖规划区，冻结调用则不会进入反向。
        过程：先预留再规划，按实际块数生成逆表，仅训练时复制有效元数据。
        后果：跨层反向可按任意次序读取各自前缀和归属。
        """
        self.reserve(tokens)
        e, k = self.spec.local_experts, self.spec.top_k
        stream = torch.cuda.current_stream(self.device).cuda_stream
        cap = self.table_cap.numel()
        if e <= 64:
            rc = lib.build_mxfp8_plan_v2(
                layout.ends.data_ptr(), self.counts.data_ptr(), self.kb.data_ptr(), self.pad_starts.data_ptr(),
                self.table_cap.data_ptr(), self.desc_order.data_ptr(), e, cap, stream)
            if rc != 0:
                raise RuntimeError(f"build_mxfp8_plan_v2 failed with CUDA error {rc}")
            active = int(self.kb[e].item())
            if not 0 <= active <= cap:
                raise ValueError("invalid number of active blocks")
        else:
            active = self._torch_plan(layout.ends, tokens * k)
        table = self.table_cap[:active]
        inverse = torch.empty(tokens * k, dtype=torch.int32, device=self.device) if save else self.pad_inv[:tokens * k]
        if active:
            rc = lib.pad_inverse_direct_v3(
                layout.order.data_ptr(), layout.ends.data_ptr(), self.kb.data_ptr(), table.data_ptr(),
                inverse.data_ptr(), tokens, e, active, k, stream)
            if rc != 0:
                raise RuntimeError(f"pad_inverse_direct_v3 failed with CUDA error {rc}")
        else:
            inverse.fill_(-1)
        if save:
            return Plan(self.kb.clone(), self.desc_order.clone(), table.clone(), inverse)
        return Plan(self.kb, self.desc_order, table, inverse)
