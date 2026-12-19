"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
背景：B300专家训练需要行量化与转置量化双份MXFP8权重，以及按包复用的临时缓冲。
前因：每次反向都在线转置量化全部64个专家会浪费显存带宽，逐层分配临时区也会触发显存碎片。
过程：按层持有交错上投影、转置上投影和下投影双方向量化缓存，所有40层共享一套工作区。
后果：每次优化器更新后同流原位刷新全部40层权重，总静态开销约15.47GiB。
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING

import torch

from moe_mxfp8_layout import interleave_gate_up_blocks
from prepare_assets import LAB

if TYPE_CHECKING:
    from b300_ep import Shard

EXPERTS, WIDTH, INNER, TOP = 64, 2048, 512, 8
LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "moe_mxfp8_cuda.so"


def bind_mxfp8_cuda() -> ct.CDLL:
    """背景：V2规划、派发、合并反向与激活反向均位于同一CUDA动态库。
    前因：未显式声明指针与无符号种子类型会截断64位设备地址。
    过程：统一绑定所有V2与兼容入口参数类型及整型返回码。
    后果：单卡训练进程只需绑定一次库句柄并安全透传CUDA错误码。
    """
    lib = ct.CDLL(str(LIB))
    p, i, u = ct.c_void_p, ct.c_int, ct.c_uint32
    lib.build_mxfp8_plan_v2.argtypes = [p] * 6 + [i, i, p]
    lib.pad_inverse_direct.argtypes = [p] * 5 + [i, i, i, p]
    lib.fused_dispatch_mxfp8_row_v2.argtypes = [p] * 7 + [i, i, i, p]
    lib.fused_dispatch_mxfp8_panel.argtypes = [p] * 7 + [i, i, i, p]
    lib.fused_dispatch_mxfp8_dual.argtypes = [p] * 9 + [i, i, i, p]
    lib.quantize_weight_mxfp8_dual.argtypes = [p] * 5 + [i, i, i, p]
    lib.fused_combine_bwd_mxfp8_v2.argtypes = [p] * 13 + [i, i, i, i, i, u, p]
    lib.fused_dswiglu_mxfp8_v2.argtypes = [p] * 11 + [i, i, i, i, u, i, p]
    for fn in (
        lib.build_mxfp8_plan_v2, lib.pad_inverse_direct, lib.fused_dispatch_mxfp8_row_v2,
        lib.fused_dispatch_mxfp8_panel, lib.fused_dispatch_mxfp8_dual,
        lib.quantize_weight_mxfp8_dual, lib.fused_combine_bwd_mxfp8_v2, lib.fused_dswiglu_mxfp8_v2,
    ):
        fn.restype = i
    return lib


@dataclass
class LayerMxfp8:
    """单层64个本地专家的双方向MXFP8权重和SWIZZLE_32_4_4刻度，约占396MiB。"""
    up_int_q: torch.Tensor   # [E,2I,H | 64,1024,2048 | uint8 | 半块交错前向权重]
    up_int_sf: torch.Tensor  # [E,2I,H/32 | 64,1024,64 | uint8 | 交错UE8M0]
    up_t_q: torch.Tensor     # [E,H,2I | 64,2048,1024 | uint8 | 标准转置反向权重]
    up_t_sf: torch.Tensor    # [E,H,2I/32 | 64,2048,32 | uint8 | 交错UE8M0]
    dn_q: torch.Tensor       # [E,H,I | 64,2048,512 | uint8 | 下投影前向权重]
    dn_sf: torch.Tensor      # [E,H,I/32 | 64,2048,16 | uint8 | 交错UE8M0]
    dn_t_q: torch.Tensor     # [E,I,H | 64,512,2048 | uint8 | 下投影转置权重]
    dn_t_sf: torch.Tensor    # [E,I,H/32 | 64,512,64 | uint8 | 交错UE8M0]


@dataclass
class WeightScratch:
    """刷新权重时共用的临时目标，避免40层重复丢弃冗余转置或标准方向输出。"""
    up_t_tmp: torch.Tensor    # [E,H,2I | 64,2048,1024 | uint8 | 交错权重废弃转置]
    up_tsf_tmp: torch.Tensor  # [E,H,2I/32 | 64,2048,32 | uint8 | 交错权重废弃刻度]
    up_c_tmp: torch.Tensor    # [E,2I,H | 64,1024,2048 | uint8 | 标准权重废弃行序]
    up_csf_tmp: torch.Tensor  # [E,2I,H/32 | 64,1024,64 | uint8 | 标准权重废弃刻度]


@dataclass
class Mxfp8Workspace:
    """跨层共享的单层瞬时缓冲区，随实际有效面板上限按需扩容。"""
    max_tokens: int
    max_blocks: int
    counts: torch.Tensor      # [E | 64 | int32 | 每专家紧凑行数]
    kb: torch.Tensor          # [E+1 | 65 | int32 | 128行面板前缀]
    pad_starts: torch.Tensor  # [E | 64 | int32 | 补齐起始行]
    desc_order: torch.Tensor  # [E | 64 | int32 | 长度降序专家号]
    table_cap: torch.Tensor   # [B_cap | 2112 | int32 | 最大面板归属表]
    dp_partial: torch.Tensor  # [4,8T | 4,262144 | fp32 | 四路概率偏导部分和]
    x_row_q: torch.Tensor     # [P,H | 81920,2048 | uint8 | 前向行量化输入]
    x_row_sf: torch.Tensor    # [P,H/32 | 81920,64 | uint8 | 输入行刻度]
    s_row_q: torch.Tensor     # [P,I | 81920,512 | uint8 | 融合SwiGLU量化激活]
    s_row_sf: torch.Tensor    # [P,I/32 | 81920,16 | uint8 | 激活行刻度]
    dy_row_q: torch.Tensor    # [P,H | 81920,2048 | uint8 | 反向行量化梯度]
    dy_row_sf: torch.Tensor   # [P,H/32 | 81920,64 | uint8 | 梯度行刻度]
    dy_pan_q: torch.Tensor    # [B,H,128 | 640,2048,128 | uint8 | 下投影权重梯度面板A]
    dy_pan_sf: torch.Tensor   # [B,H/128,512 | 640,16,512 | uint8 | 面板A刻度]
    ds_pad: torch.Tensor      # [P,I | 81920,512 | bf16 | 下投影输入梯度]
    dz_row_q: torch.Tensor    # [P,2I | 81920,1024 | uint8 | 激活反向行量化]
    dz_row_sf: torch.Tensor   # [P,2I/32 | 81920,32 | uint8 | 激活反向行刻度]
    dz_pan_q: torch.Tensor    # [B,2I,128 | 640,1024,128 | uint8 | 上投影权重梯度面板A]
    dz_pan_sf: torch.Tensor   # [B,2I/128,512 | 640,8,512 | uint8 | 上投影面板A刻度]
    s_pan_q: torch.Tensor     # [B,I,128 | 640,512,128 | uint8 | 下投影权重梯度面板B]
    s_pan_sf: torch.Tensor    # [B,I/128,512 | 640,4,512 | uint8 | 下投影面板B刻度]
    dr_pad: torch.Tensor      # [P,H | 81920,2048 | bf16 | 上投影输入梯度]
    x_pan_tmp_q: torch.Tensor   # [B,H,128 | 640,2048,128 | uint8 | 重算路径输入面板B]
    x_pan_tmp_sf: torch.Tensor  # [B,H/128,512 | 640,16,512 | uint8 | 重算面板B刻度]

    @classmethod
    def allocate(cls, max_tokens: int, init_blocks: int, device: torch.device) -> Mxfp8Workspace:
        """背景：单卡实际命中面板数远小于8倍理论上限。
        前因：直接按8倍上限分配全套瞬时区会白白占用数GiB显存。
        过程：按初始面板上限分配连续32字节对齐工作区，元数据表留足理论容量。
        后果：首次运行几乎不触发重分配，峰值路由偏斜时仍可安全扩容。
        """
        cap = (max_tokens * TOP + 127) // 128 + EXPERTS + 4
        b = max(init_blocks, 256)
        p = b * 128
        u8, bf, i32, f32 = torch.uint8, torch.bfloat16, torch.int32, torch.float32
        return cls(
            max_tokens=max_tokens, max_blocks=b,
            counts=torch.empty(EXPERTS, dtype=i32, device=device),
            kb=torch.empty(EXPERTS + 1, dtype=i32, device=device),
            pad_starts=torch.empty(EXPERTS, dtype=i32, device=device),
            desc_order=torch.empty(EXPERTS, dtype=i32, device=device),
            table_cap=torch.empty(cap, dtype=i32, device=device),
            dp_partial=torch.empty((4, max_tokens * TOP), dtype=f32, device=device),
            x_row_q=torch.empty((p, WIDTH), dtype=u8, device=device),
            x_row_sf=torch.empty((p, WIDTH // 32), dtype=u8, device=device),
            s_row_q=torch.empty((p, INNER), dtype=u8, device=device),
            s_row_sf=torch.empty((p, INNER // 32), dtype=u8, device=device),
            dy_row_q=torch.empty((p, WIDTH), dtype=u8, device=device),
            dy_row_sf=torch.empty((p, WIDTH // 32), dtype=u8, device=device),
            dy_pan_q=torch.empty((b, WIDTH, 128), dtype=u8, device=device),
            dy_pan_sf=torch.empty((b, WIDTH // 128, 512), dtype=u8, device=device),
            ds_pad=torch.empty((p, INNER), dtype=bf, device=device),
            dz_row_q=torch.empty((p, 2 * INNER), dtype=u8, device=device),
            dz_row_sf=torch.empty((p, (2 * INNER) // 32), dtype=u8, device=device),
            dz_pan_q=torch.empty((b, 2 * INNER, 128), dtype=u8, device=device),
            dz_pan_sf=torch.empty((b, (2 * INNER) // 128, 512), dtype=u8, device=device),
            s_pan_q=torch.empty((b, INNER, 128), dtype=u8, device=device),
            s_pan_sf=torch.empty((b, INNER // 128, 512), dtype=u8, device=device),
            dr_pad=torch.empty((p, WIDTH), dtype=bf, device=device),
            x_pan_tmp_q=torch.empty((b, WIDTH, 128), dtype=u8, device=device),
            x_pan_tmp_sf=torch.empty((b, WIDTH // 128, 512), dtype=u8, device=device),
        )

    def ensure(self, tokens: int, blocks: int) -> None:
        """背景：个别热点层或超大包可能突破初始面板估计。
        前因：截断面板会破坏零容量丢弃承诺。
        过程：当本包词数或实际面板超出容量时按1.25倍重新分配工作区。
        后果：常见批次零分配，极端偏斜批次安全扩容不崩溃。
        """
        if tokens <= self.max_tokens and blocks <= self.max_blocks:
            return
        new_t = max(self.max_tokens, tokens)
        new_b = max(self.max_blocks, int(blocks * 1.25) + 32)
        fresh = Mxfp8Workspace.allocate(new_t, new_b, self.counts.device)
        self.__dict__.update(fresh.__dict__)


def _alloc_layer(device: torch.device) -> LayerMxfp8:
    """背景：每层权重尺寸固定。前因：刷新时原位写回避免重复申请。
    过程：按64专家与B300交错刻度形状分配八份uint8缓冲区。后果：地址在整个训练期不变。"""
    u8 = torch.uint8
    return LayerMxfp8(
        up_int_q=torch.empty((EXPERTS, 2 * INNER, WIDTH), dtype=u8, device=device),
        up_int_sf=torch.empty((EXPERTS, 2 * INNER, WIDTH // 32), dtype=u8, device=device),
        up_t_q=torch.empty((EXPERTS, WIDTH, 2 * INNER), dtype=u8, device=device),
        up_t_sf=torch.empty((EXPERTS, WIDTH, (2 * INNER) // 32), dtype=u8, device=device),
        dn_q=torch.empty((EXPERTS, WIDTH, INNER), dtype=u8, device=device),
        dn_sf=torch.empty((EXPERTS, WIDTH, INNER // 32), dtype=u8, device=device),
        dn_t_q=torch.empty((EXPERTS, INNER, WIDTH), dtype=u8, device=device),
        dn_t_sf=torch.empty((EXPERTS, INNER, WIDTH // 32), dtype=u8, device=device),
    )


class Mxfp8TrainContext:
    """持有40层MXFP8双方向权重缓存、共享工作区与随机舍入配置。"""

    def __init__(self, shards: list[Shard], max_tokens: int = 32768, *, use_sr: bool = False,
                 save_x_panel: bool = True, use_m4_pair: bool = True) -> None:
        """背景：训练计划初始化时只建立一次MXFP8缓存。
        前因：先量化初始权重可让第一步前向和冻结旧策略立即生效。
        过程：分配40层缓存、刷新临时区和共享工作区，随后同流完成首次量化。
        后果：每次优化器更新后调用refresh即可原位同步全部40层。
        """
        assert len(shards) == 40, "需要完整40层EP4分片"
        device = shards[0].weights["experts.gate_up_proj"].device
        self.lib = bind_mxfp8_cuda()
        self.use_sr = bool(use_sr)
        self.save_x_panel = bool(save_x_panel)
        self.use_m4_pair = bool(use_m4_pair)
        self.seed_counter = 20261219
        self.layers = [_alloc_layer(device) for _ in range(40)]
        u8 = torch.uint8
        self._scratch = WeightScratch(
            up_t_tmp=torch.empty((EXPERTS, WIDTH, 2 * INNER), dtype=u8, device=device),
            up_tsf_tmp=torch.empty((EXPERTS, WIDTH, (2 * INNER) // 32), dtype=u8, device=device),
            up_c_tmp=torch.empty((EXPERTS, 2 * INNER, WIDTH), dtype=u8, device=device),
            up_csf_tmp=torch.empty((EXPERTS, 2 * INNER, WIDTH // 32), dtype=u8, device=device),
        )
        init_blocks = max(512, (max_tokens * 3) // 128 + EXPERTS)
        self.ws = Mxfp8Workspace.allocate(max_tokens, init_blocks, device)
        self.last_refresh_ms = self.refresh(shards)

    def next_seed(self) -> int:
        """背景：随机舍入需要每层每步独立的无符号32位种子。前因：复用种子会引入跨步相关噪声。
        过程：线性递增模2^32。后果：同配置同起点的训练过程完全可复现。"""
        self.seed_counter = (self.seed_counter + 0x9E3779B9) & 0xFFFFFFFF
        return self.seed_counter

    @torch.no_grad()
    def refresh(self, shards: list[Shard]) -> float:
        """背景：AdamW与Zero1广播更新了BF16主参数。前因：量化副本必须与最新权重一致。
        过程：对40层依次生成半块交错上投影、标准转置上投影及下投影双方向MXFP8缓存。
        后果：原地覆写不改变指针，返回单卡40层刷新毫秒数。
        """
        stream = torch.cuda.current_stream()
        sptr = stream.cuda_stream
        t0 = time.perf_counter()
        sc = self._scratch
        for shard, lay in zip(shards, self.layers, strict=True):
            w_up = shard.weights["experts.gate_up_proj"]
            w_dn = shard.weights["experts.down_proj"]
            w_up_int = interleave_gate_up_blocks(w_up, 64).reshape(EXPERTS, 2 * INNER, WIDTH).contiguous()  # [E,2I,H | 64,1024,2048 | bf16 | 半块交错行主序]
            assert self.lib.quantize_weight_mxfp8_dual(
                w_up_int.data_ptr(), lay.up_int_q.data_ptr(), lay.up_int_sf.data_ptr(),
                sc.up_t_tmp.data_ptr(), sc.up_tsf_tmp.data_ptr(), EXPERTS, 2 * INNER, WIDTH, sptr) == 0, "交错上投影权重量化失败"
            assert self.lib.quantize_weight_mxfp8_dual(
                w_up.data_ptr(), sc.up_c_tmp.data_ptr(), sc.up_csf_tmp.data_ptr(),
                lay.up_t_q.data_ptr(), lay.up_t_sf.data_ptr(), EXPERTS, 2 * INNER, WIDTH, sptr) == 0, "转置上投影权重量化失败"
            assert self.lib.quantize_weight_mxfp8_dual(
                w_dn.data_ptr(), lay.dn_q.data_ptr(), lay.dn_sf.data_ptr(),
                lay.dn_t_q.data_ptr(), lay.dn_t_sf.data_ptr(), EXPERTS, WIDTH, INNER, sptr) == 0, "下投影双方向权重量化失败"
        self.last_refresh_ms = (time.perf_counter() - t0) * 1000.0
        return self.last_refresh_ms
