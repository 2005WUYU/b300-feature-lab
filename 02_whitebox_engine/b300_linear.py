"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
背景：4B的TP4分片含96个MLP、72个DeltaNet和32个完整注意力投影。
前因：只让采样侧MLP用FP4无法检验训练反向的转置刻度、随机舍入或更新后的采样。
过程：用同一组权重块和激活规则执行采样及训练前向，反向分别计算输入与权重梯度。
后果：词表、归一化、衰减和写入门、卷积、注意力状态及跨卡残差保留原有精度。
"""

from collections import Counter
import ctypes as ct
from dataclasses import dataclass
import json

import torch
import torch.nn.functional as F

from ablation import AblationConfig, DENSE, model_ladder
from b300_fp4_train import Packed, build_pair, native, paired
from b300_mlp import Plan, create, product

MODES = {"sampler": "v5", "rn": "v5", "block": "v6", "sr": "v7", "rht": "v8"}
PARTS = {"mlp": ("gate_proj", "up_proj", "down_proj"),
         "linear_attn": ("in_proj_qkv", "in_proj_z", "out_proj"),
         "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj")}


@dataclass
class Projections:
    """每张卡只持有一种职责。动态重打包图与CuTe编译对象在最后一次重放后再释放。"""
    engine: Plan
    cfg: AblationConfig
    lib: ct.CDLL
    training: bool
    backend: str
    counts: Counter
    pow2: bool = False
    seed: int = 2026
    comparison: list | None = None
    reuse: bool = False
    refresh: torch.cuda.CUDAGraph | None = None


def create_projections(mode: str, backend: str, training: bool, pow2: bool = False) -> Projections:
    """背景：训练与采样共用块刻度选择，但只有反向需要随机转换。
    前因：只量化采样时也要使用与确定性训练组相同的1D16权重与激活。
    过程：选择稠密配置中的打包字段，逐卡编译核验打包库，按需延迟编译CuTe。
    后果：档名只指定量化规则，实际启用范围与通信方式单独记录。
    """
    assert mode in MODES and backend in ("cute", "native"), "未知投影规则或后端"
    assert not training or mode != "sampler", "仅采样组的训练仍使用BF16"
    cfg = model_ladder(DENSE)[MODES[mode]]
    engine = create(96, True)
    # 仅寄存器变换分支启用双路FP32及归一化折叠，其他投影仍走各自的原始特化。
    lib, ops = build_pair(engine.directory, wide=True, fold=True)
    (engine.directory / "packing.json").write_text(json.dumps(ops, indent=2))
    return Projections(engine, cfg, lib, training, backend, Counter(), pow2)


def keys(w: dict) -> list[str]:
    """背景：32层均含MLP，每4层中的最后1层是完整注意力。
    前因：用矩阵大小选取投影可能误量化词表或漏掉单头的K与V。
    过程：显式枚举每层的逻辑投影，并逐个验证TP4形状和对齐。
    后果：任何缺失权重都在第一次打包之前失败。
    """
    names = []
    for i in range(32):
        kind = "self_attn" if i % 4 == 3 else "linear_attn"
        for section in (kind, "mlp"):
            names.extend(f"layers.{i}.{section}.{key}.weight" for key in PARTS[section])
    assert len(names) == len(set(names)) == 200, "4B每卡应有200个大投影"
    for name in names:
        v = w[name]
        assert v.ndim == 2 and v.dtype == torch.bfloat16 and v.is_contiguous(), f"原始分片错误{name}"
        assert v.data_ptr() % 32 == 0 and v.size(0) % 256 == v.size(1) % 256 == 0, f"双CTA对齐错误{name}"
    return names


@torch.no_grad()
def refresh(plan: Projections, w: dict) -> None:
    """背景：权重同步改变BF16内容，解码图内量化权重的指针不能变化。
    前因：逐个矩阵在主机发射和复制三份缓冲会引入大量同步间隙。
    过程：仅首次录制全部200组权重打包到固定地址的图，后续在IPC完成后重放。
    后果：打包图输出贯穿整个采样期，转置临时缓冲由图内存池复用。
    """
    assert not plan.training, "训练侧在前向直接保留所需的转置"
    if plan.refresh is None:
        names = keys(w)
        paired(w[names[0]], "weight", plan.cfg, plan.lib)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for key in names:
                plan.engine.tensors[key] = paired(w[key], "weight", plan.cfg, plan.lib)[0]
        plan.refresh = graph
    plan.refresh.replay()
    plan.counts["refresh"] += 1


@torch.no_grad()
def verify_refresh(plan: Projections, w: dict) -> None:
    """背景：IPC传输校验只覆盖原始BF16与FP32参数。
    前因：若打包图使用旧权重或错误目标，IPC逐字节核对仍然会通过。
    过程：按当前权重独立发射打包，对全部数据、缩放和增益逐元素比较。
    后果：用于首轮与末轮核对，不计入稳态重放时间。
    """
    assert plan.refresh is not None and not plan.training, "仅核对已初始化的采样权重"
    same = []
    for name in keys(w):
        current = paired(w[name], "weight", plan.cfg, plan.lib)[0]
        for dst, ref in zip(plan.engine.tensors[name], current, strict=True):
            same.append(torch.eq(dst, ref).all())
    assert len(same) == 600 and torch.stack(same).all().item(), "采样权重图与当前参数不符"
    plan.counts["verified"] += 1


def multiply(a: Packed, b: Packed, plan: Projections, pair: int) -> torch.Tensor:
    """背景：两个接口均计算A乘B的转置，输出为BF16。
    前因：后端比较必须固定FP4字节、物理刻度排列和全局增益。
    过程：显式选择PyTorch原生scaled_mm或逐形状检查SASS的CuTe内核。
    后果：仅白盒调用承诺指定K96和CTA数。
    """
    if plan.backend == "native":
        return native(a, b, torch.bfloat16)
    return product(a, b, plan.engine, pair)


class TrainLinear(torch.autograd.Function):
    """训练前向与反向都在张量核执行，自动微分只保存两组转置打包值。"""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, w: torch.Tensor, plan: Projections) -> torch.Tensor:
        """背景：训练行数是64乘以提示长度加有效的输入回答列数。
        前因：dW的K维也是这些行，必须让补零同时覆盖激活与输出梯度。
        过程：对连续输入补齐256行，在前向独立打包两种方向并保存转置。
        后果：输出只返回原行，后续归一化、门控与残差不包含补齐行。
        """
        assert plan.training and x.dtype == w.dtype == torch.bfloat16, "需训练计划与BF16激活"
        rows = x.size(0)
        padded = F.pad(x, (0, 0, 0, -rows % 256))
        # 每批每卡200个投影。按前向编号生成密钥，跳步也占用自己的编号。
        # 只保存一个整数，不保存整张符号表，也不消耗采样或梯度随机数流。
        ctx.key = None
        if plan.cfg.use_wgrad_hadamard_16x16:
            ctx.key = (plan.seed + plan.counts["y"] * 0x85ebca6b) & 0xffffffff
        a, at = paired(padded, "activation", plan.cfg, plan.lib, pow2=plan.pow2, key=ctx.key)
        b, bt = paired(w, "weight", plan.cfg, plan.lib)
        ctx.save_for_backward(*at, *bt)
        ctx.plan = plan
        plan.counts["y"] += 1
        return multiply(a, b, plan, 2)[:rows]

    @staticmethod
    def backward(ctx: object, dy: torch.Tensor) -> tuple:
        """背景：dX=dY乘W，dW=dY转置乘X，两个方向的梯度沿不同维度量化。
        前因：直接转置一维刻度会把相邻16列与相邻16行混淆。
        过程：重新按行和按列打包梯度，按开关仅对梯度使用独立Philox子序列与硬件随机舍入。
        后果：向自动微分返回两份BF16梯度，外层继续做TP4归约和FP32主权重更新。
        """
        plan = ctx.plan
        at, bt = ctx.saved_tensors[:3], ctx.saved_tensors[3:]
        rows = dy.size(0)
        padded = F.pad(dy.contiguous(), (0, 0, 0, -rows % 256))
        grad, transposed = paired(padded, "gradient", plan.cfg, plan.lib, philox=True, key=ctx.key)
        if ctx.key is not None:
            plan.counts["rht"] += 1
        dx = multiply(grad, bt, plan, 2)[:rows]
        dw = multiply(transposed, at, plan, 2)
        plan.counts["dx"] += 1
        plan.counts["dw"] += 1
        return dx, dw, None


def pack_input(x: torch.Tensor, plan: Projections) -> Packed:
    """背景：同一归一化结果可能送入2个或3个投影。
    前因：重复打包既多次读激活，又为完全相同的全局增益重复执行归约。
    过程：按单词解码或提示的行粒度补零，打包结果由当前子层的局部变量持有。
    后果：图重放沿用本轮写入的字节，不跨层缓存，也不试图按指针推断输入相等。
    """
    assert not plan.training and not torch.is_grad_enabled(), "复用只允许采样前向"
    batch, tokens, width = x.shape
    pair = 1 if tokens == 1 else 2
    flat = x.reshape(batch * tokens, width)  # [T,K | 64,2560 | bf16 | 词优先]
    padded = F.pad(flat, (0, 0, 0, -flat.size(0) % (128 * pair)))
    return paired(padded, "activation", plan.cfg, plan.lib, pow2=plan.pow2)[0]


def linear(x: torch.Tensor, weights: dict, key: str, plan: Projections | None,
           shared: Packed | None = None) -> torch.Tensor:
    """背景：训练、提示与解码使用相同的逻辑投影。
    前因：单步解码只有64行，只需补齐128行。训练与提示使用双CTA。
    过程：按职责选择BF16、可求导NVFP4或图内NVFP4，前向打包规则完全相同。
    后果：保留原批次及时间维，张量最后一维由本卡权重行数决定。
    """
    w = weights[key]
    if plan is None:
        return F.linear(x, w)
    batch, tokens, width = x.shape
    rows = batch * tokens
    if plan.training:
        flat = x.reshape(rows, width)  # [T,K | 11008,2560 | bf16 | 词优先]
        out = TrainLinear.apply(flat, w, plan)
    else:
        assert not torch.is_grad_enabled() and plan.refresh is not None, "采样要求先完成权重刷新"
        pair = 1 if tokens == 1 else 2
        a = pack_input(x, plan) if shared is None else shared
        b = plan.engine.tensors[key]
        out = multiply(a, b, plan, pair)[:rows]
        if plan.comparison is not None:
            # 独立检查时原生路径只消费同一组字节，参考结果不回写模型状态。
            assert plan.backend == "cute" and not torch.cuda.is_current_stream_capturing(), "后端核对只能在图外执行"
            ref = native(a, b, torch.bfloat16)[:rows]
            diff = out.float() - ref.float()
            plan.comparison.append((key, out.numel(), (out != ref).sum(), diff.norm(), ref.float().norm()))
    return out.reshape(batch, tokens, w.size(0))  # [B,T,N | 64,172,2304 | bf16 | 连续]
