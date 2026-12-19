"""【建议Review阅读顺序第4/4步】公开路由专家的函数式、梯度直写和冻结接口。
背景：训练与验证使用同一份本地路由表和标准门值权重。
前因：自动微分期望返回权重梯度，生产训练则要求直接写入最终梯度区。
过程：在入口校验契约，按明确的回退策略选择实现，共用原生前反向。
后果：使用者可显式复用上下文、预留存储和检查各投影配方。
"""
from __future__ import annotations

import warnings

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from b300_ops import ExpertWeights, Layout, Mxfp8MoESpec
from . import engine
from .planning import PlanBuffers, bind_mxfp8_cuda, block_capacity, select_recipes, select_wgrad, validate_spec
from .workspace import ActivationWorkspace, LayerMxfp8, Mxfp8Context, check_weight_pair

__all__ = [
    "ActivationWorkspace", "ExpertWeights", "LayerMxfp8", "Layout", "Mxfp8Context", "Mxfp8MoESpec",
    "Mxfp8RoutedInPlaceFn", "PlanBuffers", "bind_mxfp8_cuda", "mxfp8_moe_apply", "mxfp8_moe_vjp",
    "mxfp8_routed_freeze", "select_recipes", "select_wgrad",
]


def _validate(x: Tensor, prob: Tensor, weights: ExpertWeights, extra: Tensor | None, layout: Layout,
              spec: Mxfp8MoESpec, context: Mxfp8Context | None = None, layer: LayerMxfp8 | None = None,
              out: Tensor | None = None) -> str:
    """背景：同一入口允许急切执行、预留输出及独立参考。
    前因：裸指针调用前必须检查规格、槽数、设备、类型和连续区间。
    过程：先判定后端，再核对所有逻辑张量与上下文身份，拒绝重叠输出。
    后果：非法规格不会触发原生分配，非整块参考路径显式报告后端。
    """
    backend = validate_spec(spec)
    if x.ndim != 2 or not x.size(0) or x.size(1) != spec.hidden_size:
        raise ValueError("expected nonempty x [T,hidden_size]")
    t, k = x.size(0), spec.top_k
    if t * k >= 1 << 31:
        raise ValueError("T * top_k exceeds int32")
    if backend == "mxfp8":
        block_capacity(spec, t)
        if not x.is_cuda:
            raise ValueError("MXFP8 requires CUDA BF16 tensors")
    if context is not None and (context.spec != spec or context.device != x.device):
        raise ValueError("context must match spec and input device")
    if layer is not None:
        if layer.weights.gate_up is not weights.gate_up or layer.weights.down is not weights.down:
            raise ValueError("layer must own the supplied weight pair")
        if context is None or id(layer) not in context._layer_ids:
            raise ValueError("layer is not registered with context")
    check_weight_pair(weights, spec, x.device)
    if prob.shape != (t, k):
        raise ValueError("expected probabilities [T,top_k]")
    for tensor in (x, prob, extra, out):
        if tensor is None:
            continue
        if tensor.device != x.device or tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
            raise ValueError("expected contiguous BF16 operands on one device")
        if tensor is not prob and (tensor.shape != x.shape or backend == "mxfp8" and tensor.data_ptr() % 32):
            raise ValueError("expected aligned [T,H] input, extra and output")
    for tensor, length in ((layout.order, t * k), (layout.inverse, t * k), (layout.ends, spec.local_experts)):
        if tensor.shape != (length,) or tensor.dtype != torch.int32 or tensor.device != x.device or not tensor.is_contiguous():
            raise ValueError(f"expected contiguous int32 routing metadata [{length}] on {x.device}")
    if out is not None:
        if out.requires_grad:
            raise ValueError("out must be detached storage")
        for src in (x, prob, extra, weights.gate_up, weights.down, layout.order, layout.inverse, layout.ends):
            if src is not None and src.data_ptr() < out.data_ptr() + out.nbytes and out.data_ptr() < src.data_ptr() + src.nbytes:
                raise ValueError("out overlaps a routed input")
    if backend == "bf16":
        warnings.warn("Using the explicit Torch BF16 MoE reference for unaligned dimensions", RuntimeWarning, stacklevel=3)
    return backend


class _Functional(torch.autograd.Function):
    """与普通叶张量求导一致的MXFP8节点，返回独立权重梯度。"""

    @staticmethod
    def forward(ctx: object, x: Tensor, prob: Tensor, gate_up: Tensor, down: Tensor, extra: Tensor | None,
                layout: Layout, context: Mxfp8Context, layer: LayerMxfp8, seed: int) -> Tensor:
        """背景：函数式调用的种子属于本次求导。前因：不能消耗共享生产计数器。
        过程：按值保存种子，执行训练前向。后果：相同输入与种子可重复求导。
        """
        ctx.direct, ctx.seed = False, seed
        return engine.forward(ctx, x, prob, ExpertWeights(gate_up, down), extra, layout, context, layer, None)

    @staticmethod
    @once_differentiable
    def backward(ctx: object, dy: Tensor) -> tuple:
        """背景：函数式权重和激活均是可求导输入。前因：布局、上下文和种子无梯度。
        过程：返回五个张量位置的导数并补齐非张量空项。后果：支持标准自动微分累加。
        """
        with torch.cuda.device(dy.device):
            return (*engine.backward(ctx, dy), None, None, None, None)


def mxfp8_moe_apply(x: Tensor, prob: Tensor, gate_up: Tensor, down: Tensor, layout: Layout,
                     spec: Mxfp8MoESpec, extra: Tensor | None = None, seed: int = 0,
                     context: Mxfp8Context | None = None) -> Tensor:
    """背景：路由表包含按本地专家稳定排列的有效槽位和紧凑逆表。
    前因：独立调用无需层号，上层也可复用已准备的权重与激活区。
    过程：校验后按权重对取得副本，启用梯度时保存反向状态，否则采用冻结前向。
    后果：返回带可选旁路的BF16结果，权重梯度遵循标准自动微分语义。
    """
    weights = ExpertWeights(gate_up, down)
    if _validate(x, prob, weights, extra, layout, spec, context) == "bf16":
        return engine.bf16_reference(x, prob, weights, layout, extra)
    with torch.cuda.device(x.device):
        if context is None:
            context = Mxfp8Context(spec, device=x.device)
        layer = context.layer_for(gate_up, down)
        if not torch.is_grad_enabled() or not any(t.requires_grad for t in (x, prob, gate_up, down, extra) if t is not None):
            return engine.forward(None, x, prob, weights, extra, layout, context, layer, None)
        return _Functional.apply(x, prob, gate_up, down, extra, layout, context, layer, seed)


def mxfp8_moe_vjp(x: Tensor, prob: Tensor, gate_up: Tensor, down: Tensor, layout: Layout,
                   spec: Mxfp8MoESpec, dy: Tensor, extra: Tensor | None = None, seed: int = 0,
                   context: Mxfp8Context | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
    """背景：单层校验需要显式的向量雅可比乘积。前因：原始输入未必设置了求导标志。
    过程：在共享存储的独立叶子上求导，依次返回输入、概率、两份权重与可选旁路梯度。
    后果：调用方原有grad及生产首写状态不变。
    """
    if dy.shape != x.shape or dy.device != x.device or dy.dtype != torch.bfloat16:
        raise ValueError("dy must be BF16 with the same shape and device as x")
    with torch.enable_grad():
        leaves = [t.detach().requires_grad_() for t in (x, prob, gate_up, down, extra) if t is not None]
        side = leaves[4] if extra is not None else None
        y = mxfp8_moe_apply(*leaves[:4], layout, spec, side, seed, context)
        grads = torch.autograd.grad(y, leaves, dy)
    return grads[0], grads[1], grads[2], grads[3], grads[4] if extra is not None else None


class Mxfp8RoutedInPlaceFn(torch.autograd.Function):
    """生产训练入口，主参数梯度由本节点直接写入，调用方在新一轮复用前重置首写状态。"""

    @staticmethod
    def forward(ctx: object, x: Tensor, prob: Tensor, gate_up: Tensor, down: Tensor, extra: Tensor | None,
                layout: Layout, spec: Mxfp8MoESpec, context: Mxfp8Context, layer: LayerMxfp8,
                out: Tensor | None = None) -> Tensor:
        """背景：上层可提供独占输出存储。前因：算子不应依赖通信池的具体实现。
        过程：核对层与主参数身份，按需直写目标地址。后果：反向不依赖输出区内容。
        """
        weights = ExpertWeights(gate_up, down)
        backend = _validate(x, prob, weights, extra, layout, spec, context, layer, out)
        ctx.direct, ctx.backend = True, backend
        if backend == "bf16":
            ctx.layer, ctx.has_extra = layer, extra is not None
            ctx.save_for_backward(x, prob, gate_up, down, layout.order, layout.ends)
            y = engine.bf16_reference(x, prob, weights, layout, extra)
            return y if out is None else out.copy_(y).detach()
        with torch.cuda.device(x.device):
            return engine.forward(ctx, x, prob, weights, extra, layout, context, layer, out).detach()

    @staticmethod
    @once_differentiable
    def backward(ctx: object, dy: Tensor) -> tuple:
        """背景：生产模式权重梯度已在目标地址完成覆盖或累加。
        前因：再返回权重梯度会触发自动微分重复相加。
        过程：保留输入、概率和旁路导数，其余位置均为空。后果：无需临时权重梯度。
        """
        if ctx.backend == "bf16":
            grads = engine.bf16_direct_backward(ctx, dy)
        else:
            with torch.cuda.device(dy.device):
                grads = engine.backward(ctx, dy)
        return (*grads, None, None, None, None, None)[:len(ctx.needs_input_grad)]


@torch.no_grad()
def mxfp8_routed_freeze(x: Tensor, prob: Tensor, gate_up: Tensor, down: Tensor, extra: Tensor | None,
                         layout: Layout, spec: Mxfp8MoESpec, context: Mxfp8Context, layer: LayerMxfp8,
                         out: Tensor | None = None) -> Tensor:
    """背景：冻结前向不需要任何反向保存值。前因：训练用中间量会占用额外带宽。
    过程：使用不保存门值的融合投影和工作区输出，按需写入调用方提供的张量。
    后果：冻结与训练使用相同的量化权重和归并顺序。
    """
    weights = ExpertWeights(gate_up, down)
    if _validate(x, prob, weights, extra, layout, spec, context, layer, out) == "bf16":
        y = engine.bf16_reference(x, prob, weights, layout, extra)
        return y if out is None else out.copy_(y)
    with torch.cuda.device(x.device):
        return engine.forward(None, x, prob, weights, extra, layout, context, layer, out)
