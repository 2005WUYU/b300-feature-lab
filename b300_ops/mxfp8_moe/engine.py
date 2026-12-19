"""【建议Review阅读顺序第3/4步】串联MXFP8派发、分组投影、归并和反向。
背景：每层有六次矩阵乘，输入梯度与参数梯度沿不同的轴量化。
前因：多个前向可同时等待反向，且生产路径需要直接写最终梯度区。
过程：只保存本次有效激活与计划，反向按目的地选择覆盖或原位累加。
后果：冻结前向省去保存，函数式和生产反向共享相同数值路径。
"""
from __future__ import annotations

import weakref

import torch
from torch import Tensor

from b300_ops import ExpertWeights, Layout
from b300_ops.routing import merge_by_row, undispatch
from .mgrouped import mxfp8_mgrouped
from .pair import mxfp8_mgrouped_pair
from .planning import Plan, select_recipes, select_wgrad
from .wgrad import mxfp8_wgrad
from .workspace import LayerMxfp8, Mxfp8Context, Quantized, SEED_STEP


def _dispatch(x: Tensor, order: Tensor, ends: Tensor, plan: Plan, context: Mxfp8Context,
              row: Quantized | None, panel: Quantized | None) -> None:
    """背景：前向需要行量化，权重梯度需要另一轴的面板。
    前因：冻结不需要面板，训练可在保存面板和反向重算之间选择。
    过程：按目标组合选择V3的行、面板或双输出入口。后果：各方向都从原始BF16独立量化。
    """
    spec, lib = context.spec, context.lib
    sources = (x.data_ptr(), order.data_ptr(), ends.data_ptr(), plan.kb.data_ptr(), plan.table.data_ptr())
    sizes = (spec.hidden_size, spec.local_experts, plan.table.numel(), spec.top_k,
             torch.cuda.current_stream(x.device).cuda_stream)
    if row is None:
        rc = lib.fused_dispatch_mxfp8_panel_v3(*sources, *panel.pointers(), *sizes)
    elif panel is None:
        rc = lib.fused_dispatch_mxfp8_row_v3(*sources, *row.pointers(), *sizes)
    else:
        rc = lib.fused_dispatch_mxfp8_dual_v3(*sources, *row.pointers(), *panel.pointers(), *sizes)
    if rc != 0:
        raise RuntimeError(f"MXFP8 dispatch failed with CUDA error {rc}")


def _project(a: Quantized, weight: Quantized, plan: Plan, dest: Tensor, mode: str, recipe: str) -> None:
    """背景：下投影与两个输入梯度都写BF16。前因：不同输出列宽要求不同的块形状。
    过程：按已选配方启动双CTA或单CTA并保留TMA回写。后果：小宽度与非整对宽度也能完整覆盖。
    """
    args = (a.q, weight.q, a.sf, weight.sf, plan.kb, plan.table, dest)
    if recipe == "M4-pair":
        mxfp8_mgrouped_pair(*args, stages=8, swizzle_g=4, local_experts=weight.q.size(0))
    else:
        mxfp8_mgrouped(*args, mode=mode, tile_n=256 if recipe == "M1-256" else 128,
                       swizzle_g=1, tma_store=True, local_experts=weight.q.size(0))


def forward(ctx: object | None, x: Tensor, prob: Tensor, weights: ExpertWeights, extra: Tensor | None,
            layout: Layout, context: Mxfp8Context, layer: LayerMxfp8, out: Tensor | None) -> Tensor:
    """背景：冻结和训练使用完全相同的前向舍入次序。
    前因：只有训练需要保留标准门值、专家输出和可选输入面板。
    过程：先完成独立规划，再按实际面板数申请激活，依次派发、融合上投影、下投影并归并。
    后果：反向保存值与可复用工作区没有重叠，空路由直接返回旁路或零。
    """
    training = ctx is not None
    spec = context.spec
    planner, ws = context.buffers()
    plan = planner.build(layout, x.size(0), context.lib, save=training)
    blocks = plan.table.numel()
    recipes = select_recipes(spec, blocks)
    context.last_recipes = recipes
    y = torch.empty_like(x) if out is None else out
    both = projected = x_panel = None
    if blocks:
        rows = 128 * blocks
        ws.ensure(x.size(0), blocks)
        x_row, s_row = ws.x_row.prefix(rows), ws.s_row.prefix(rows)
        if training and spec.save_x_panel:
            x_panel = Quantized.panels(x.device, blocks, spec.hidden_size)
        _dispatch(x, layout.order, layout.ends, plan, context, x_row, x_panel)
        if training:
            both = x.new_empty((rows, 2 * spec.intermediate_size))
            projected = x.new_empty((rows, spec.hidden_size))
        else:
            projected = ws.dr_pad[:rows]
        mxfp8_mgrouped(x_row.q, layer.up_int.q, x_row.sf, layer.up_int.sf, plan.kb, plan.table, both,
                       mode="up_fprop_train" if training else "up_fprop_freeze", s_q=s_row.q, s_sf=s_row.sf,
                       tile_n=128, swizzle_g=1, local_experts=spec.local_experts)
        _project(s_row, layer.dn, plan, projected, "down_fprop", recipes["down_fprop"])
        merge_by_row(projected, plan.pad_inv, prob, extra, y, lib=context.merge_lib)
    elif extra is None:
        y.zero_()
    else:
        y.copy_(extra)
    if training:
        ctx.context, ctx.layer, ctx.has_extra, ctx.recipes = context, layer, extra is not None, recipes
        ctx.save_for_backward(x if x_panel is None else None, prob, weights.gate_up, weights.down,
                              layout.order, layout.ends, plan.kb, plan.desc_order, plan.table, plan.pad_inv,
                              both, projected, x_panel.q if x_panel else None, x_panel.sf if x_panel else None)
    return y


def _write_param_grad(weight: Tensor, a: Quantized | None, b: Quantized | None, plan: Plan,
                      layer: LayerMxfp8 | None, is_up: bool, recipes: dict[str, str]) -> Tensor | None:
    """背景：函数式调用返回独立梯度，生产调用以最终参数梯度为目标。
    前因：预留内存不能代表已有贡献，空专家在累加模式必须保持原值。
    过程：按实际首写状态选择覆盖或累加，完全空路由只在首写时清零。
    后果：生产路径无临时权重梯度，支持硬件归约的变体直接向目标累加。
    """
    if not weight.requires_grad:
        return None
    if layer is None:
        dest, accumulate = torch.empty_like(weight), False
    else:
        dest, accumulate = layer.destination(is_up)
    blocks = plan.table.numel()
    variant = select_wgrad(weight.size(1), weight.size(2), blocks, accumulate, is_up)
    recipes["up_wgrad" if is_up else "down_wgrad"] = variant
    if blocks:
        mxfp8_wgrad(a.q, b.q, a.sf, b.sf, plan.kb, plan.desc_order, dest, variant=variant,
                    accumulate=accumulate, local_experts=weight.size(0))
    elif not accumulate:
        dest.zero_()
    if layer is None:
        return dest
    layer.written[is_up] = weakref.ref(dest)
    return None


def _activation_grads(context: Mxfp8Context, layer: LayerMxfp8, plan: Plan, order: Tensor, ends: Tensor,
                      prob: Tensor, dy: Tensor, both: Tensor, projected: Tensor, seeds: tuple[int, int],
                      recipes: dict[str, str]) -> tuple[Tensor, Tensor, Quantized, Quantized, Quantized]:
    """背景：两次梯度量化都要生成行与面板，概率梯度使用未乘概率的上游值。
    前因：复用峰值工作区时四个FP32平面的实际步幅仍是本批槽数。
    过程：按有效行调用合并反向、下投影输入梯度、激活导数与上投影输入梯度。
    后果：返回词梯度、概率梯度及直接供两次权重梯度使用的三个面板。
    """
    spec, ws, lib = context.spec, context.ws, context.lib
    h, i, e, k = spec.hidden_size, spec.intermediate_size, spec.local_experts, spec.top_k
    tokens, blocks = dy.size(0), plan.table.numel()
    rows, sr = blocks * 128, int(spec.use_sr)
    ws.ensure(tokens, blocks)
    stream = torch.cuda.current_stream(dy.device).cuda_stream
    metadata = (ends.data_ptr(), plan.kb.data_ptr(), plan.table.data_ptr())
    dy_row, dy_panel = ws.dy_row.prefix(rows), ws.dy_panel.prefix(blocks)
    dp = torch.empty_like(prob)
    rc = lib.fused_combine_bwd_mxfp8_v3(
        dy.data_ptr(), projected.data_ptr(), order.data_ptr(), *metadata, prob.data_ptr(), dp.data_ptr(),
        ws.dp_partial.data_ptr(), *dy_row.pointers(), *dy_panel.pointers(), tokens, h, e, blocks, k, sr, seeds[0], stream)
    if rc != 0:
        raise RuntimeError(f"fused_combine_bwd_mxfp8_v3 failed with CUDA error {rc}")
    ds = ws.ds_pad[:rows]
    _project(dy_row, layer.dn_t, plan, ds, "dn_dgrad", recipes["dn_dgrad"])
    dz_row, dz_panel, s_panel = ws.dz_row.prefix(rows), ws.dz_panel.prefix(blocks), ws.s_panel.prefix(blocks)
    rc = lib.fused_dswiglu_mxfp8_v2(
        both.data_ptr(), ds.data_ptr(), *metadata, *dz_row.pointers(), *dz_panel.pointers(), *s_panel.pointers(),
        i, e, blocks, sr, seeds[1], 1, stream)
    if rc != 0:
        raise RuntimeError(f"fused_dswiglu_mxfp8_v2 failed with CUDA error {rc}")
    dr = ws.dr_pad[:rows]
    _project(dz_row, layer.up_t, plan, dr, "up_dgrad", recipes["up_dgrad"])
    dx = undispatch(dr, plan.pad_inv, tokens, k, lib=context.merge_lib)
    return dx, dp, dy_panel, dz_panel, s_panel


def backward(ctx: object, dy: Tensor) -> tuple:
    """背景：每个反向只能读取对应前向的有效面板和计划。
    前因：工作区可能已扩容，随机舍入也必须遵循本次调用的种子约定。
    过程：恢复只读保存值，按顺序生成两个种子，先写输入梯度再写下、上投影梯度。
    后果：空路由不消耗随机数，函数式返回五项，生产权重两项为空。
    """
    x, prob, gate, down, order, ends, kb, desc, table, inverse, both, projected, xq, xsf = ctx.saved_tensors
    context, layer = ctx.context, ctx.layer
    direct = layer if ctx.direct else None
    plan = Plan(kb, desc, table, inverse)
    blocks = table.numel()
    recipes = ctx.recipes
    context.last_recipes = recipes
    dy = dy.contiguous()
    if dy.data_ptr() % 32:
        dy = dy.clone()
    dy_panel = dz_panel = s_panel = x_panel = None
    if blocks:
        seeds = (0, 0)
        if context.spec.use_sr:
            if ctx.direct:
                seeds = (context.next_seed(), context.next_seed())
            else:
                seeds = ((ctx.seed + SEED_STEP) & 0xFFFFFFFF, (ctx.seed + 2 * SEED_STEP) & 0xFFFFFFFF)
        dx, dp, dy_panel, dz_panel, s_panel = _activation_grads(
            context, layer, plan, order, ends, prob, dy, both, projected, seeds, recipes)
    else:
        dx, dp = torch.zeros_like(dy), torch.zeros_like(prob)
    dw_down = _write_param_grad(down, dy_panel, s_panel, plan, direct, False, recipes)
    if blocks and gate.requires_grad:
        if xq is None:
            x_panel = context.ws.x_panel.prefix(blocks)
            _dispatch(x, order, ends, plan, context, None, x_panel)
        else:
            x_panel = Quantized(xq, xsf)
    dw_gate = _write_param_grad(gate, dz_panel, x_panel, plan, direct, True, recipes)
    return dx, dp, dw_gate, dw_down, dy if ctx.has_extra else None


def bf16_reference(x: Tensor, prob: Tensor, weights: ExpertWeights, layout: Layout, extra: Tensor | None) -> Tensor:
    """背景：非整块宽度可由调用方显式选择BF16参考。
    前因：参考计算不能依赖原生面板或不完整的硬件特征块。
    过程：逐专家做两次BF16线性变换，末行补零，按紧凑行序以FP32合并。
    后果：普通自动微分可返回所有输入的梯度，空路由也保留零梯度依赖。
    """
    from torch.nn import functional as F
    tokens, k = prob.shape
    up, down = weights.gate_up, weights.down
    limits = layout.ends.tolist()
    if not limits[-1]:
        zero = x[:0].sum() + prob[:0].sum() + up[:0].sum() + down[:0].sum()
        return (torch.zeros_like(x) if extra is None else extra) + zero
    # 先展开槽轴，反向按词归约FP32槽梯度后再舍入，避免逐专家累加到BF16。
    active = layout.order[:limits[-1]].long()
    slots = x.float()[:, None, :].expand(-1, k, -1)
    source = slots[active // k, active % k].bfloat16()
    values = []
    first = 0
    for e, end in enumerate(limits):
        if end > first:
            gate, value = F.linear(source[first:end], up[e]).chunk(2, dim=-1)
            values.append(F.linear(F.silu(gate) * value, down[e]))
        first = end
    values.append(x.new_zeros((1, x.size(1))))
    rows = torch.cat(values, dim=0).float()  # [R,H | R+1,H | FP32 | 末行为远端占位]
    inverse = layout.inverse.view(tokens, k)  # [T,K | T,K>=1 | INT32 | 词优先]
    indices, slots = inverse.sort(1)
    scales = prob.gather(1, slots).float()
    result = torch.zeros_like(x, dtype=torch.float32)
    for j in range(k):
        result = result + rows[indices[:, j]] * scales[:, j:j+1]
    if extra is not None:
        result = result + extra.float()
    return result.bfloat16()


def bf16_direct_backward(ctx: object, dy: Tensor) -> tuple:
    """背景：非整块参考后端也可显式选择生产梯度接口。
    前因：整层自动微分会额外生成两份完整权重梯度。
    过程：按专家重算中间值，用矩阵乘直接覆盖或累加最终权重切片。
    后果：空专家首写为零，后续跳过，旁路梯度等于上游。
    """
    from torch.nn import functional as F
    x, prob, up, down, order, ends = ctx.saved_tensors
    layer = ctx.layer
    du, add_up = layer.destination(True)
    dd, add_down = layer.destination(False)
    dx_slots = x.new_zeros((*prob.shape, x.size(1)), dtype=torch.float32)
    dp = torch.zeros_like(prob)
    first = 0
    for e, end in enumerate(ends.tolist()):
        if first == end:
            if du is not None and not add_up:
                du[e].zero_()
            if dd is not None and not add_down:
                dd[e].zero_()
            continue
        slots = order[first:end].long()
        row, col = slots // prob.size(1), slots % prob.size(1)
        source = x[row]
        gate, value = F.linear(source, up[e]).chunk(2, dim=-1)
        silu = F.silu(gate)
        middle = silu * value
        dp[row, col] = (F.linear(middle, down[e]).float() * dy[row].float()).sum(1).bfloat16()
        local = dy[row] * prob[row, col, None]
        ds = local @ down[e]
        dg = torch.ops.aten.silu_backward(ds * value, gate)
        dz = torch.cat((dg, ds * silu), 1)  # [R,C | R,2I | BF16 | 标准门值顺序]
        dx_slots[row, col] = (dz @ up[e]).float()
        for grad, accumulate, lhs, rhs in ((dd, add_down, local, middle), (du, add_up, dz, source)):
            if grad is not None:
                torch.addmm(grad[e], lhs.mT, rhs, beta=int(accumulate), out=grad[e])
        first = end
    for is_up, dest in ((True, du), (False, dd)):
        if dest is not None:
            layer.written[is_up] = weakref.ref(dest)
    return dx_slots.sum(1).bfloat16(), dp, None, None, dy if ctx.has_extra else None
