"""【建议Review阅读顺序第1/1步】适配旧路由参数并保留真实梯度写回与冻结前向的采集点。"""

from __future__ import annotations

from contextvars import ContextVar
import ctypes as ct
from typing import TYPE_CHECKING

import torch
from torch import Tensor

import _legacy_root
from b300_ops import Layout, Mxfp8MoESpec, mxfp8_moe as moe
from b300_ops.mxfp8_moe import engine
from b300_ops.mxfp8_moe.planning import Plan
from b300_ops.mxfp8_moe.workspace import Quantized
from b300_mxfp8_weights import EXPERTS, INNER, TOP, WIDTH, LayerMxfp8, Mxfp8TrainContext

if TYPE_CHECKING:
    from b300_ep import Shard
    from b300_train_ar import TrainAllReducePool


def _plan_and_pad(layout: Layout, tokens: int, ctx_mx: Mxfp8TrainContext,
                  stream: int) -> tuple[int, Tensor, Tensor, Tensor, Tensor]:
    """背景：旧入口传入调用流。前因：规划元数据现由流内工作区管理。
    过程：检查当前流并建立带保存副本的规划。后果：下一层不会覆盖本层反向数据。"""
    assert stream == torch.cuda.current_stream().cuda_stream, "规划流必须是当前流"
    planner, ws = ctx_mx.context.buffers()
    plan = planner.build(layout, tokens, ctx_mx.context.lib)
    blocks = plan.table.numel()
    ws.ensure(tokens, blocks)
    return blocks, plan.kb, plan.desc_order, plan.table, plan.pad_inv


def _run_mgrouped_bf16(a_q: torch.Tensor, w_q: torch.Tensor, a_sf: torch.Tensor, w_sf: torch.Tensor,
                       kb: torch.Tensor, table: torch.Tensor, out: torch.Tensor, mode: str,
                       use_m4: bool) -> None:
    """背景：下投影和两次输入梯度均可使用单CTA TMA存储或双CTA交换操作数M4核。
    前因：大批量与宽输出下M4有更深八级流水，小宽度下M1同样低延迟。
    过程：按投影类型与配置选择最优已验证sm_103a核。
    后果：所有模式输出逐位一致的BF16结果。
    """
    from b300_ops.mxfp8_moe.mgrouped import mxfp8_mgrouped
    from b300_ops.mxfp8_moe.pair import mxfp8_mgrouped_pair

    if use_m4 and mode in ("down_fprop", "up_dgrad"):
        mxfp8_mgrouped_pair(a_q, w_q, a_sf, w_sf, kb, table, out, stages=8, swizzle_g=4)
    elif mode == "dn_dgrad":
        mxfp8_mgrouped(a_q, w_q, a_sf, w_sf, kb, table, out, mode=mode, tile_n=256, swizzle_g=1, tma_store=True)
    else:
        mxfp8_mgrouped(a_q, w_q, a_sf, w_sf, kb, table, out, mode=mode, tile_n=128, swizzle_g=1, tma_store=True)


def _output(pool: TrainAllReducePool | Tensor | None, rows: int) -> Tensor | None:
    """背景：旧调用方传池，规范路由已取出对称页。前因：二次申请会影响池的状态。
    过程：直接复用选定输出或按词数查询旧池。后果：训练和冻结均支持原位合并。"""
    if isinstance(pool, Tensor):
        return pool
    if pool is not None and pool.mode == "direct" and pool.ensure(rows):
        return pool.views[rows].detach()
    return None


class Mxfp8RoutedFn(torch.autograd.Function):
    """旧签名只有输入、门概率与共享分支需要自动微分返回梯度。"""

    @staticmethod
    def forward(ctx: object, x: Tensor, prob: Tensor, extra: Tensor | None, layout: Layout, shard: Shard,
                grad_lib: ct.CDLL, out_ar: TrainAllReducePool | None, ctx_mx: Mxfp8TrainContext,
                lay: moe.LayerMxfp8) -> Tensor:
        """背景：旧路由把专家参数藏在分片中。前因：规范算子显式核验权重及输出存储。
        过程：传递当前层的两块主权重与规范上下文。后果：前向保存和梯度累加共用同一层。"""
        weights = shard.weights
        return moe.Mxfp8RoutedInPlaceFn.forward(
            ctx, x, prob, weights["experts.gate_up_proj"], weights["experts.down_proj"], extra,
            layout, ctx_mx.spec, ctx_mx.context, lay, _output(out_ar, len(x)))

    @staticmethod
    def backward(ctx: object, dy: Tensor) -> tuple:
        """背景：规范反向已直接写入两份参数梯度。前因：旧调用方没有显式参数槽。
        过程：仅保留输入、门概率和共享分支梯度。后果：每份参数梯度只写一次。"""
        grads = moe.Mxfp8RoutedInPlaceFn.backward(ctx, dy)
        return grads[0], grads[1], grads[4], None, None, None, None, None, None


_freeze = moe.mxfp8_routed_freeze
_write = engine._write_param_grad
# 仅采集器包装旧函数时携带原规划与层状态，隔离不同反向线程和嵌套调用。
_active_write: ContextVar[tuple[Plan, moe.LayerMxfp8, dict[str, str]] | None] = ContextVar("active_write", default=None)


@torch.no_grad()
def mxfp8_routed_freeze(x: Tensor, prob: Tensor, extra: Tensor | None, layout: Layout, grad_lib: ct.CDLL,
                        out_ar: TrainAllReducePool | Tensor | None, ctx_mx: Mxfp8TrainContext,
                        lay: moe.LayerMxfp8) -> Tensor:
    """背景：冻结旧策略不保存反向数据。前因：旧入口只传层影子，主权重由上下文持有。
    过程：取同一对权重及归约目标交给通用入口。后果：冻结和训练使用一致的量化布局。"""
    return _freeze(x, prob, lay.weights.gate_up, lay.weights.down, extra, layout, ctx_mx.spec,
                   ctx_mx.context, lay, _output(out_ar, len(x)))


def _write_param_grad(param: Tensor, a_pan_q: Tensor, b_pan_q: Tensor, a_pan_sf: Tensor, b_pan_sf: Tensor,
                      kb: Tensor, desc_order: Tensor, is_up: bool) -> None:
    """背景：旧分析器按八个参数包装写回操作。前因：规范实现还记录首次覆盖和后续累加。
    过程：采集时交还完整层状态，独立调用沿用已有梯度。后果：采集范围覆盖真实写回内核。"""
    current = _active_write.get()
    if current is not None:
        plan, layer, recipes = current
        _write(param, Quantized(a_pan_q, a_pan_sf), Quantized(b_pan_q, b_pan_sf), plan, layer, is_up, recipes)
        return
    if not param.requires_grad:
        return
    from b300_ops.mxfp8_moe.wgrad import mxfp8_wgrad
    accumulate = param.grad is not None
    if not accumulate:
        param.grad = torch.empty_like(param)
    variant = moe.select_wgrad(param.size(1), param.size(2), len(a_pan_q), accumulate, is_up)
    mxfp8_wgrad(a_pan_q, b_pan_q, a_pan_sf, b_pan_sf, kb, desc_order, param.grad,
                variant=variant, accumulate=accumulate, local_experts=len(param))


_default_freeze = mxfp8_routed_freeze
_default_write = _write_param_grad


def _observe_freeze(x: Tensor, prob: Tensor, gate_up: Tensor, down: Tensor, extra: Tensor | None,
                    layout: Layout, spec: Mxfp8MoESpec, context: moe.Mxfp8Context, layer: moe.LayerMxfp8,
                    out: Tensor | None = None) -> Tensor:
    """背景：Qwen在调用时解析规范冻结入口。前因：采集器只包装旧模块的同名函数。
    过程：仅对已包装的旧上下文转入旧签名。后果：通用调用保留全部显式参数。"""
    if mxfp8_routed_freeze is not _default_freeze and "legacy_owner" in vars(layer):
        owner = layer.legacy_owner()
        if owner is not None:
            return mxfp8_routed_freeze(x, prob, extra, layout, context.merge_lib, out, owner, layer)
    return _freeze(x, prob, gate_up, down, extra, layout, spec, context, layer, out)


def _observe_write(weight: Tensor, a: Quantized | None, b: Quantized | None, plan: Plan,
                   layer: moe.LayerMxfp8 | None, is_up: bool, recipes: dict[str, str]) -> Tensor | None:
    """背景：规范反向支持函数式及直接梯度。前因：空层和函数式路径没有旧写回操作。
    过程：只在已包装的旧层真实写入时展开面板。后果：异常退出也恢复上一层的采集状态。"""
    if (_write_param_grad is _default_write or layer is None or "legacy_owner" not in vars(layer)
            or a is None or b is None or not weight.requires_grad):
        return _write(weight, a, b, plan, layer, is_up, recipes)
    token = _active_write.set((plan, layer, recipes))
    try:
        _write_param_grad(weight, a.q, b.q, a.sf, b.sf, plan.kb, plan.desc_order, is_up)
    finally:
        _active_write.reset(token)
    return None


# 旧采集器按模块名替换函数，规范训练只在执行时读取以下两个入口。
moe.mxfp8_routed_freeze = _observe_freeze
engine._write_param_grad = _observe_write
