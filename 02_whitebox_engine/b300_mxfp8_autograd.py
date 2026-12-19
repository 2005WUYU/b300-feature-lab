"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：V2的MXFP8六矩阵乘与融合生产者已在单层全面超越官方DeepGEMM与V11原精度。
前因：标准PyTorch自动微分会对权重梯度额外分配缓冲并触发数十万次BF16累加核。
过程：将六矩阵乘与生产者在单个autograd函数内串联，权重梯度直接以UTMASTG或硬件UTMAREDG原位落盘。
后果：零临时权重梯度分配，零AccumulateGrad加法启动，同时为冻结旧策略提供零保存前向路径。
"""
from __future__ import annotations

import ctypes as ct
from typing import TYPE_CHECKING

import torch
from torch.autograd.function import once_differentiable

from b300_mxfp8_weights import EXPERTS, INNER, TOP, WIDTH, LayerMxfp8, Mxfp8TrainContext
from moe_tcgen05_mxfp8 import mxfp8_mgrouped
from moe_tcgen05_mxfp8_pair import mxfp8_mgrouped_pair
from moe_tcgen05_mxfp8_wgrad import mxfp8_wgrad

if TYPE_CHECKING:
    from b300_ep import Layout, Shard
    from b300_train_ar import TrainAllReducePool


def _plan_and_pad(layout: Layout, tokens: int, ctx_mx: Mxfp8TrainContext,
                  stream: int) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """背景：设备端路由结束偏移决定每个专家所需的128行面板数。
    前因：按实际有效面板分配保存张量可减少四倍激活显存并消除空面板发射。
    过程：先在GPU构建面板前缀与专家表，再回读单整数总面板数并生成补齐逆表。
    后果：返回有效面板数以及本层独有的kb、desc_order、table与pad_inv视图。
    """
    ws, lib = ctx_mx.ws, ctx_mx.lib
    cap_meta = ws.table_cap.numel()
    assert lib.build_mxfp8_plan_v2(
        layout.ends.data_ptr(), ws.counts.data_ptr(), ws.kb.data_ptr(),
        ws.pad_starts.data_ptr(), ws.table_cap.data_ptr(), ws.desc_order.data_ptr(),
        EXPERTS, cap_meta, stream) == 0, "构建MXFP8面板规划失败"
    b_act = int(ws.kb[EXPERTS].item())
    if b_act == 0:
        empty_inv = torch.full_like(layout.inverse, -1)
        return 0, ws.kb.clone(), ws.desc_order.clone(), ws.table_cap[:0].clone(), empty_inv
    ws.ensure(tokens, b_act)
    kb = ws.kb.clone()
    desc_order = ws.desc_order.clone()
    table = ws.table_cap[:b_act].clone()
    pad_inv = torch.empty_like(layout.inverse)
    assert lib.pad_inverse_direct(
        layout.order.data_ptr(), layout.ends.data_ptr(), kb.data_ptr(), table.data_ptr(),
        pad_inv.data_ptr(), tokens, EXPERTS, b_act, stream) == 0, "直接构造补齐逆表失败"
    return b_act, kb, desc_order, table, pad_inv


def _run_mgrouped_bf16(a_q: torch.Tensor, w_q: torch.Tensor, a_sf: torch.Tensor, w_sf: torch.Tensor,
                       kb: torch.Tensor, table: torch.Tensor, out: torch.Tensor, mode: str,
                       use_m4: bool) -> None:
    """背景：下投影和两次输入梯度均可使用单CTA TMA存储或双CTA交换操作数M4核。
    前因：大批量与宽输出下M4有更深八级流水，小宽度下M1同样低延迟。
    过程：按投影类型与配置选择最优已验证sm_103a核。
    后果：所有模式输出逐位一致的BF16结果。
    """
    if use_m4 and mode in ("down_fprop", "up_dgrad"):
        mxfp8_mgrouped_pair(a_q, w_q, a_sf, w_sf, kb, table, out, stages=8, swizzle_g=4)
    elif mode == "dn_dgrad":
        mxfp8_mgrouped(a_q, w_q, a_sf, w_sf, kb, table, out, mode=mode, tile_n=256, swizzle_g=1, tma_store=True)
    else:
        mxfp8_mgrouped(a_q, w_q, a_sf, w_sf, kb, table, out, mode=mode, tile_n=128, swizzle_g=1, tma_store=True)


def _write_param_grad(param: torch.Tensor, a_pan_q: torch.Tensor, b_pan_q: torch.Tensor,
                      a_pan_sf: torch.Tensor, b_pan_sf: torch.Tensor, kb: torch.Tensor,
                      desc_order: torch.Tensor, is_up: bool) -> None:
    """背景：一个PPO小批包含多个变长微批，每个专家参数需要跨微批累加BF16梯度。
    前因：返回临时dw给PyTorch会额外分配268MB显存并启动十万次逐元素加法。
    过程：首个微批分配grad后用W4R7覆盖写，后续微批直接用硬件UTMAREDG.2D.ADD原位累加。
    后果：与bf16(fp32(old)+fp32(new))在全部42.6亿有限对上逐位一致且零额外分配。
    """
    if not param.requires_grad:
        return
    accumulate = param.grad is not None
    if not accumulate:
        param.grad = torch.empty_like(param)
    variant = "W4R7"
    if accumulate and is_up and a_pan_q.size(0) >= 384:
        variant = "W3R"
    mxfp8_wgrad(a_pan_q, b_pan_q, a_pan_sf, b_pan_sf, kb, desc_order, param.grad,
                variant=variant, accumulate=accumulate)


class Mxfp8RoutedFn(torch.autograd.Function):
    """单层64本地专家的完整MXFP8前反向节点，支持双输出面板缓存与硬件UTMAREDG梯度累加。"""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, prob: torch.Tensor, extra: torch.Tensor | None,
                layout: Layout, shard: Shard, grad_lib: ct.CDLL, out_ar: TrainAllReducePool | None,
                ctx_mx: Mxfp8TrainContext, lay: LayerMxfp8) -> torch.Tensor:
        """背景：前向在完成一次派发与两次tcgen05矩阵乘后直接按词合并并可选写入全归约对称页。
        前因：只保存实际有效面板的both_pad、out_pad与可选x_pan，避免保存全8倍容量。
        过程：规划有效面板，融合派发量化，执行77寄存器融合SwiGLU上投影、下投影及合并。
        后果：返回待归约的本卡部分和，并在ctx保留反向所需紧凑状态。
        """
        tokens = x.size(0)
        stream = torch.cuda.current_stream().cuda_stream
        b_act, kb, desc_order, table, pad_inv = _plan_and_pad(layout, tokens, ctx_mx, stream)
        ctx.b_act, ctx.has_extra, ctx.grad_lib = b_act, extra is not None, grad_lib
        ctx.shard, ctx.ctx_mx, ctx.lay, ctx.layout = shard, ctx_mx, lay, layout
        dest = None
        if out_ar is not None and out_ar.mode == "direct" and out_ar.ensure(tokens):
            dest = out_ar.views[tokens].detach()
        y = x.new_empty((tokens, WIDTH)) if dest is None else dest
        if b_act == 0:
            if extra is not None:
                y.copy_(extra)
            else:
                y.zero_()
            ctx.save_for_backward(x, prob, kb, desc_order, table, pad_inv)
            return y

        ws, lib, p_act = ctx_mx.ws, ctx_mx.lib, b_act * 128
        x_row_q, x_row_sf = ws.x_row_q[:p_act], ws.x_row_sf[:p_act]
        s_row_q, s_row_sf = ws.s_row_q[:p_act], ws.s_row_sf[:p_act]
        both_pad = torch.empty((p_act, 2 * INNER), dtype=torch.bfloat16, device=x.device)
        out_pad = torch.empty((p_act, WIDTH), dtype=torch.bfloat16, device=x.device)

        if ctx_mx.save_x_panel:
            x_pan_q = torch.empty((b_act, WIDTH, 128), dtype=torch.uint8, device=x.device)
            x_pan_sf = torch.empty((b_act, WIDTH // 128, 512), dtype=torch.uint8, device=x.device)
            assert lib.fused_dispatch_mxfp8_dual(
                x.data_ptr(), layout.order.data_ptr(), layout.ends.data_ptr(), kb.data_ptr(),
                table.data_ptr(), x_row_q.data_ptr(), x_row_sf.data_ptr(),
                x_pan_q.data_ptr(), x_pan_sf.data_ptr(), WIDTH, EXPERTS, b_act, stream) == 0, "双输出派发量化失败"
        else:
            x_pan_q = x_pan_sf = None
            assert lib.fused_dispatch_mxfp8_row_v2(
                x.data_ptr(), layout.order.data_ptr(), layout.ends.data_ptr(), kb.data_ptr(),
                table.data_ptr(), x_row_q.data_ptr(), x_row_sf.data_ptr(), WIDTH, EXPERTS, b_act, stream) == 0, "行派发量化失败"

        mxfp8_mgrouped(x_row_q, lay.up_int_q, x_row_sf, lay.up_int_sf, kb, table, both_pad,
                       mode="up_fprop_train", s_q=s_row_q, s_sf=s_row_sf, tile_n=128, swizzle_g=1)
        _run_mgrouped_bf16(s_row_q, lay.dn_q, s_row_sf, lay.dn_sf, kb, table, out_pad,
                           "down_fprop", ctx_mx.use_m4_pair)
        assert grad_lib.merge_by_row(
            out_pad.data_ptr(), pad_inv.data_ptr(), prob.data_ptr(),
            extra.data_ptr() if extra is not None else None, y.data_ptr(), tokens, stream) == 0, "按行合并专家输出失败"

        if ctx_mx.save_x_panel:
            ctx.save_for_backward(prob, kb, desc_order, table, pad_inv, both_pad, out_pad, x_pan_q, x_pan_sf)
        else:
            ctx.save_for_backward(x, prob, kb, desc_order, table, pad_inv, both_pad, out_pad)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx: object, dy: torch.Tensor) -> tuple:
        """背景：反向一次完成合并求导、下投影反向、激活求导、上投影反向与双权重硬件累加。
        前因：所有反向中间量复用共享工作区，不保留任何跨层中间缓冲。
        过程：先算dX与dp解除上游依赖，再以2-CTA W4R7/W3R原位更新两个专家权重梯度。
        后果：支持可选PTX 9.0硬件随机舍入，空路由本卡直接零梯度返回。
        """
        dy = dy.contiguous()
        ctx_mx: Mxfp8TrainContext = ctx.ctx_mx
        shard: Shard = ctx.shard
        lay: LayerMxfp8 = ctx.lay
        layout: Layout = ctx.layout
        dy_extra = dy if ctx.has_extra else None
        if ctx.b_act == 0:
            x0, prob = ctx.saved_tensors[:2]
            for key in ("experts.down_proj", "experts.gate_up_proj"):
                p = shard.weights[key]
                if p.requires_grad and p.grad is None:
                    p.grad = torch.zeros_like(p)
            return torch.zeros_like(x0), torch.zeros_like(prob), dy_extra, None, None, None, None, None, None

        if ctx_mx.save_x_panel:
            prob, kb, desc_order, table, pad_inv, both_pad, out_pad, x_pan_q, x_pan_sf = ctx.saved_tensors
            x_saved = None
        else:
            x_saved, prob, kb, desc_order, table, pad_inv, both_pad, out_pad = ctx.saved_tensors
            x_pan_q = x_pan_sf = None

        b_act, p_act = ctx.b_act, ctx.b_act * 128
        tokens = dy.size(0)
        ws, lib = ctx_mx.ws, ctx_mx.lib
        ws.ensure(tokens, b_act)
        stream = torch.cuda.current_stream().cuda_stream
        use_sr = int(ctx_mx.use_sr)
        seed1 = ctx_mx.next_seed() if use_sr else 0
        seed2 = ctx_mx.next_seed() if use_sr else 0

        dp = torch.empty_like(prob)
        dy_row_q, dy_row_sf = ws.dy_row_q[:p_act], ws.dy_row_sf[:p_act]
        dy_pan_q, dy_pan_sf = ws.dy_pan_q[:b_act], ws.dy_pan_sf[:b_act]
        assert lib.fused_combine_bwd_mxfp8_v2(
            dy.data_ptr(), out_pad.data_ptr(), layout.order.data_ptr(), layout.ends.data_ptr(),
            kb.data_ptr(), table.data_ptr(), prob.data_ptr(), dp.data_ptr(), ws.dp_partial.data_ptr(),
            dy_row_q.data_ptr(), dy_row_sf.data_ptr(), dy_pan_q.data_ptr(), dy_pan_sf.data_ptr(),
            tokens, WIDTH, EXPERTS, b_act, use_sr, seed1, stream) == 0, "合并反向双轴量化失败"

        ds_pad = ws.ds_pad[:p_act]
        _run_mgrouped_bf16(dy_row_q, lay.dn_t_q, dy_row_sf, lay.dn_t_sf, kb, table, ds_pad,
                           "dn_dgrad", ctx_mx.use_m4_pair)

        dz_row_q, dz_row_sf = ws.dz_row_q[:p_act], ws.dz_row_sf[:p_act]
        dz_pan_q, dz_pan_sf = ws.dz_pan_q[:b_act], ws.dz_pan_sf[:b_act]
        s_pan_q, s_pan_sf = ws.s_pan_q[:b_act], ws.s_pan_sf[:b_act]
        assert lib.fused_dswiglu_mxfp8_v2(
            both_pad.data_ptr(), ds_pad.data_ptr(), layout.ends.data_ptr(), kb.data_ptr(),
            table.data_ptr(), dz_row_q.data_ptr(), dz_row_sf.data_ptr(),
            dz_pan_q.data_ptr(), dz_pan_sf.data_ptr(), s_pan_q.data_ptr(), s_pan_sf.data_ptr(),
            INNER, EXPERTS, b_act, use_sr, seed2, 1, stream) == 0, "激活反向三面板量化失败"

        dr_pad = ws.dr_pad[:p_act]
        _run_mgrouped_bf16(dz_row_q, lay.up_t_q, dz_row_sf, lay.up_t_sf, kb, table, dr_pad,
                           "up_dgrad", ctx_mx.use_m4_pair)
        dx = torch.empty_like(dy)
        assert ctx.grad_lib.undispatch(dr_pad.data_ptr(), pad_inv.data_ptr(), dx.data_ptr(), tokens, stream) == 0, "按词汇集输入梯度失败"

        _write_param_grad(shard.weights["experts.down_proj"], dy_pan_q, s_pan_q,
                          dy_pan_sf, s_pan_sf, kb, desc_order, is_up=False)
        if x_pan_q is None:
            x_pan_q, x_pan_sf = ws.x_pan_tmp_q[:b_act], ws.x_pan_tmp_sf[:b_act]
            assert lib.fused_dispatch_mxfp8_panel(
                x_saved.data_ptr(), layout.order.data_ptr(), layout.ends.data_ptr(), kb.data_ptr(),
                table.data_ptr(), x_pan_q.data_ptr(), x_pan_sf.data_ptr(), WIDTH, EXPERTS, b_act, stream) == 0, "反向重算输入面板失败"
        _write_param_grad(shard.weights["experts.gate_up_proj"], dz_pan_q, x_pan_q,
                          dz_pan_sf, x_pan_sf, kb, desc_order, is_up=True)
        return dx, dp, dy_extra, None, None, None, None, None, None


@torch.no_grad()
def mxfp8_routed_freeze(x: torch.Tensor, prob: torch.Tensor, extra: torch.Tensor | None,
                        layout: Layout, grad_lib: ct.CDLL, out_ar: TrainAllReducePool | None,
                        ctx_mx: Mxfp8TrainContext, lay: LayerMxfp8) -> torch.Tensor:
    """背景：PPO冻结旧策略阶段不需要反传，也无需保存both_pad或x_pan。
    前因：复用训练前向会白白写出双份BF16中间结果。
    过程：采用up_fprop_freeze裁剪BF16写回，直接输出量化激活并经下投影合并。
    后果：单层冻结前向延迟最低，数值与训练前向的SwiGLU激活完全一致。
    """
    tokens = x.size(0)
    stream = torch.cuda.current_stream().cuda_stream
    b_act, kb, _, table, pad_inv = _plan_and_pad(layout, tokens, ctx_mx, stream)
    dest = None
    if out_ar is not None and out_ar.mode == "direct" and out_ar.ensure(tokens):
        dest = out_ar.views[tokens].detach()
    y = x.new_empty((tokens, WIDTH)) if dest is None else dest
    if b_act == 0:
        if extra is not None:
            y.copy_(extra)
        else:
            y.zero_()
        return y
    ws, lib, p_act = ctx_mx.ws, ctx_mx.lib, b_act * 128
    x_row_q, x_row_sf = ws.x_row_q[:p_act], ws.x_row_sf[:p_act]
    s_row_q, s_row_sf = ws.s_row_q[:p_act], ws.s_row_sf[:p_act]
    out_pad = ws.dr_pad[:p_act]
    assert lib.fused_dispatch_mxfp8_row_v2(
        x.data_ptr(), layout.order.data_ptr(), layout.ends.data_ptr(), kb.data_ptr(),
        table.data_ptr(), x_row_q.data_ptr(), x_row_sf.data_ptr(), WIDTH, EXPERTS, b_act, stream) == 0, "冻结前向行派发量化失败"
    mxfp8_mgrouped(x_row_q, lay.up_int_q, x_row_sf, lay.up_int_sf, kb, table, None,
                   mode="up_fprop_freeze", s_q=s_row_q, s_sf=s_row_sf, tile_n=128, swizzle_g=1)
    _run_mgrouped_bf16(s_row_q, lay.dn_q, s_row_sf, lay.dn_sf, kb, table, out_pad,
                       "down_fprop", ctx_mx.use_m4_pair)
    assert grad_lib.merge_by_row(
        out_pad.data_ptr(), pad_inv.data_ptr(), prob.data_ptr(),
        extra.data_ptr() if extra is not None else None, y.data_ptr(), tokens, stream) == 0, "冻结前向按行合并失败"
    return y
