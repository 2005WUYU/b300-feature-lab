"""【建议Review阅读顺序第2/4步】管理量化权重、按流复用的激活区和梯度目的地。
背景：不同批次共享权重，同一批次的各层可共享瞬时激活。
前因：反向尚未执行时不能复用对应的保存张量，预留梯度也未必已有贡献。
过程：按权重对管理量化副本，分离计划、激活和首写状态。
后果：任意层数和变长微批均可复用缓冲区，更新后原位刷新权重。
"""
from __future__ import annotations

from collections.abc import Sequence
import ctypes as ct
from dataclasses import dataclass, field
from pathlib import Path
import time
import weakref

import torch
from torch import Tensor

from b300_ops import ExpertWeights, Mxfp8MoESpec
from b300_ops.routing import bind_ordered_merge
from .planning import INT_MAX, PlanBuffers, bind_mxfp8_cuda, block_capacity, select_recipes, validate_spec

SEED_STEP = 0x9E3779B9


@dataclass(frozen=True)
class Quantized:
    """量化数据及独立的UE8M0指数缓冲。"""
    q: Tensor
    sf: Tensor

    @classmethod
    def rows(cls, device: torch.device, rows: int, width: int, experts: int = 0) -> Quantized:
        """背景：按行量化每32列共享指数。前因：权重比激活多一个专家轴。
        过程：按逻辑尺寸分配连续字节张量。后果：转换核与矩阵乘可共用地址。
        """
        shape = (experts, rows) if experts else (rows,)
        return cls(torch.empty((*shape, width), dtype=torch.uint8, device=device),
                   torch.empty((*shape, width // 32), dtype=torch.uint8, device=device))

    @classmethod
    def panels(cls, device: torch.device, blocks: int, width: int) -> Quantized:
        """背景：反向按行块归约。前因：面板最后一轴必须是连续128词。
        过程：每块每128列附加512个指数。后果：权重梯度可以直接使用三维TMA。
        """
        return cls(torch.empty((blocks, width, 128), dtype=torch.uint8, device=device),
                   torch.empty((blocks, width // 128, 512), dtype=torch.uint8, device=device))

    def prefix(self, count: int) -> Quantized:
        """背景：工作区按峰值容量分配。前因：描述符需要本次实际尺寸。
        过程：同步切取数据和指数的首轴前缀。后果：不复制底层存储。
        """
        return Quantized(self.q[:count], self.sf[:count])

    def pointers(self) -> tuple[int, int]:
        """背景：原生接口成对接收地址。前因：数据和刻度不可颠倒。
        过程：先数据后指数。后果：调用点无需重复拆包逻辑。
        """
        return self.q.data_ptr(), self.sf.data_ptr()


class ActivationWorkspace:
    """仅持有瞬时激活，计划和反向保存值均在外部持有。"""

    def __init__(self, spec: Mxfp8MoESpec, device: torch.device) -> None:
        """背景：容量可能由首次调用确定。前因：最坏路由上界会高估实际显存。
        过程：先记录设备、规格及零容量。后果：可显式预留或按需扩容。
        """
        self.spec, self.device = spec, device
        self.max_tokens = self.max_blocks = 0

    def ensure(self, tokens: int, blocks: int) -> None:
        """背景：实际面板数与词数并非单调对应。
        前因：重建规划对象会破坏已发布的前缀，概率工作区则只依赖槽数。
        过程：独立扩大概率缓冲和瞬时激活，后者仅按有效面板容量分配。
        后果：同一流上的后续调用复用高水位，保存的前向状态不受影响。
        """
        spec, device = self.spec, self.device
        if tokens > self.max_tokens:
            self.dp_partial = torch.empty((4, tokens * spec.top_k), dtype=torch.float32, device=device)
            self.max_tokens = tokens
        if blocks <= self.max_blocks:
            return
        h, i, rows = spec.hidden_size, spec.intermediate_size, blocks * 128
        self.x_row = Quantized.rows(device, rows, h)
        self.s_row = Quantized.rows(device, rows, i)
        self.dy_row = Quantized.rows(device, rows, h)
        self.dy_panel = Quantized.panels(device, blocks, h)
        self.ds_pad = torch.empty((rows, i), dtype=torch.bfloat16, device=device)
        self.dz_row = Quantized.rows(device, rows, 2 * i)
        self.dz_panel = Quantized.panels(device, blocks, 2 * i)
        self.s_panel = Quantized.panels(device, blocks, i)
        self.dr_pad = torch.empty((rows, h), dtype=torch.bfloat16, device=device)
        if not spec.save_x_panel:
            self.x_panel = Quantized.panels(device, blocks, h)
        self.max_blocks = blocks


def check_weight_pair(weights: ExpertWeights, spec: Mxfp8MoESpec, device: torch.device) -> None:
    """背景：上投影门值在前，下投影接受一半特征。
    前因：裸指针不带形状、步幅和数据类型。
    过程：逐一核验专家维、特征维、存储和对齐。后果：刷新与前向均可安全复用权重。
    """
    e, i, h = spec.local_experts, spec.intermediate_size, spec.hidden_size
    for weight, shape in ((weights.gate_up, (e, 2 * i, h)), (weights.down, (e, h, i))):
        if weight.shape != shape or weight.device != device or weight.dtype != torch.bfloat16:
            raise ValueError(f"expected BF16 weight {shape} on {device}")
        if not weight.is_contiguous() or (h % 128 == i % 128 == 0 and weight.data_ptr() % 32):
            raise ValueError("expected contiguous weights with native 32-byte alignment")


@dataclass
class LayerMxfp8:
    """一对主参数的量化副本与独立的梯度首写状态。"""
    weights: ExpertWeights
    up_int: Quantized | None = None
    up_t: Quantized | None = None
    dn: Quantized | None = None
    dn_t: Quantized | None = None
    written: dict[bool, weakref.ReferenceType] = field(default_factory=dict)
    versions: tuple = ()

    def version(self) -> tuple:
        """背景：普通张量可在调用间原位更新。前因：旧量化副本无法反映新参数。
        过程：记录两份参数的版本号，推理张量依靠显式刷新。后果：普通更新后按需重新量化。
        """
        return tuple(None if w.is_inference() else w._version for w in (self.weights.gate_up, self.weights.down))

    def refresh(self, lib: ct.CDLL, scratch: Quantized) -> None:
        """背景：融合上投影按64行交错，输入梯度读取标准顺序的转置。
        前因：转置量化与行量化沿不同轴求峰值，不能互相推导。
        过程：交错和标准权重各量化一次，共享被丢弃的另一个方向，随后量化下投影。
        后果：全部有效副本原地更新，梯度与主参数保持门在前的标准顺序。
        """
        from .layout import interleave_gate_up_blocks
        gate, down = self.weights.gate_up, self.weights.down
        e, n, h = gate.shape
        device = gate.device
        if self.up_int is None:
            self.up_int = Quantized.rows(device, n, h, e)
            self.up_t = Quantized.rows(device, h, n, e)
            self.dn = Quantized.rows(device, h, n // 2, e)
            self.dn_t = Quantized.rows(device, n // 2, h, e)
        interleaved = interleave_gate_up_blocks(gate, 64)
        stream = torch.cuda.current_stream(device).cuda_stream
        for w, row, trans, rows, width in (
            (interleaved, self.up_int, scratch, n, h), (gate, scratch, self.up_t, n, h),
            (down, self.dn, self.dn_t, h, n // 2),
        ):
            rc = lib.quantize_weight_mxfp8_dual(
                w.data_ptr(), *row.pointers(), *trans.pointers(), e, rows, width, stream)
            if rc != 0:
                raise RuntimeError(f"quantize_weight_mxfp8_dual failed with CUDA error {rc}")
        self.versions = self.version()

    def destination(self, up: bool) -> tuple[Tensor | None, bool]:
        """背景：预分配的梯度区可能含旧值。前因：仅按grad是否为空无法判定首写。
        过程：比较目的张量身份与本轮已写记录，缺失时分配最终目的地。
        后果：首批覆盖，后续批次直接在同一梯度区累加。
        """
        weight = self.weights.gate_up if up else self.weights.down
        if not weight.requires_grad:
            return None, False
        if weight.grad is None:
            with torch.inference_mode(False):
                weight.grad = torch.empty_like(weight)
        grad = weight.grad
        if not grad.is_contiguous() or grad.data_ptr() % 32 or grad.requires_grad:
            raise ValueError("expected contiguous aligned gradient storage without autograd history")
        if grad.data_ptr() < weight.data_ptr() + weight.nbytes and weight.data_ptr() < grad.data_ptr() + grad.nbytes:
            raise ValueError("weight gradient storage overlaps its parameter")
        return grad, up in self.written and self.written[up]() is grad


class Mxfp8Context:
    """同规格任意层共享的权重缓存、流私有工作区与随机舍入状态。"""

    def __init__(self, spec: Mxfp8MoESpec, weights: Sequence[ExpertWeights] = (), max_tokens: int = 0, *,
                 device: torch.device | str | None = None, init_blocks: int | None = None,
                 lib_dir: Path | None = None, seed: int = 20261219) -> None:
        """背景：同一规格可服务任意数量的权重对。前因：重复绑定和量化会增加训练成本。
        过程：先验证规格，再建立副本，可按最大词数与初始面板数预留空间。
        后果：未提供权重时允许在首次调用时登记，参考后端不加载原生库。
        """
        self.spec, self.backend = spec, validate_spec(spec)
        self.last_recipes = select_recipes(spec)
        self.seed_counter = seed & 0xFFFFFFFF
        self.layers = [LayerMxfp8(pair) for pair in weights]
        if device is None:
            device = weights[0].gate_up.device if weights else ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._buffers: dict[int, tuple[PlanBuffers, ActivationWorkspace]] = {}
        self._layer_ids: set[int] = {id(layer) for layer in self.layers}
        self._scratch: Quantized | None = None
        self.last_refresh_ms = 0.0
        if self.backend == "bf16":
            return
        if self.device.type != "cuda":
            raise ValueError("native MXFP8 requires a CUDA device")
        if max_tokens:
            block_capacity(spec, max_tokens)
        self.lib = bind_mxfp8_cuda(lib_dir)
        self.merge_lib = bind_ordered_merge(lib_dir)
        self._scratch = Quantized.rows(self.device, 2 * spec.intermediate_size,
                                       spec.hidden_size, spec.local_experts)
        if self.layers:
            self.refresh()
        if max_tokens:
            self.reserve(max_tokens, init_blocks)

    def buffers(self) -> tuple[PlanBuffers, ActivationWorkspace]:
        """背景：同一设备可能并发运行多个前向。前因：不同流复用瞬时缓冲会互相覆盖。
        过程：按当前流句柄独立建表。后果：串行层共享工作区，并行流各自扩容。
        """
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if stream not in self._buffers:
            self._buffers[stream] = PlanBuffers(self.spec, self.device), ActivationWorkspace(self.spec, self.device)
        return self._buffers[stream]

    @property
    def ws(self) -> ActivationWorkspace:
        """背景：调用方可检查容量。前因：各流高水位独立。
        过程：选择当前流的激活区。后果：计划区不会随激活区扩容。
        """
        return self.buffers()[1]

    def reserve(self, max_tokens: int, max_blocks: int | None = None, *, preallocate_grads: bool = False) -> None:
        """背景：固定工作负载可提前准备执行空间。前因：覆盖模式不需要预清零。
        过程：预留完整计划与指定激活容量，可选预留所有最终梯度区。
        后果：实际容量更大时仍允许增长，训练保存值随前向单独分配。
        """
        if self.backend == "mxfp8":
            cap = block_capacity(self.spec, max_tokens)
            blocks = cap if max_blocks is None else max_blocks
            if not 0 <= blocks <= INT_MAX // 128:
                raise ValueError("invalid activation block capacity")
            plan, ws = self.buffers()
            plan.reserve(max_tokens)
            ws.ensure(max_tokens, blocks)
        if preallocate_grads:
            for layer in self.layers:
                layer.destination(True)
                layer.destination(False)

    def reset_grad_state(self) -> None:
        """背景：下一轮可能复用上一轮梯度地址。前因：旧值必须被首个微批覆盖。
        过程：清空每层首写记录。后果：保留所有预留地址且无需清零。
        """
        for layer in self.layers:
            layer.written.clear()

    def next_seed(self) -> int:
        """背景：两次梯度量化各用独立种子。前因：跨次复用会引入相关噪声。
        过程：按固定增量模2的32次幂递增。后果：恢复计数器即可复现后续序列。
        """
        self.seed_counter = (self.seed_counter + SEED_STEP) & 0xFFFFFFFF
        return self.seed_counter

    @torch.no_grad()
    def refresh(self, weights: Sequence[ExpertWeights] | None = None) -> float:
        """背景：优化器更新后需同步量化权重。前因：副本地址必须跨更新保持稳定。
        过程：在同一设备流依次刷新各层，临时方向复用同一对字节缓冲。
        后果：记录主机提交耗时，调用方负责更新与跨流读取的顺序。
        """
        start = time.perf_counter()
        if weights is not None:
            if len(weights) != len(self.layers):
                raise ValueError("refresh requires one weight pair per registered layer")
            for pair in weights:
                check_weight_pair(pair, self.spec, self.device)
            for layer, pair in zip(self.layers, weights, strict=True):
                layer.weights = pair
        else:
            for layer in self.layers:
                check_weight_pair(layer.weights, self.spec, self.device)
        if self.layers and self.backend == "mxfp8":
            with torch.cuda.device(self.device):
                scratch = self._scratch
                if scratch is None:
                    scratch = Quantized.rows(self.device, 2 * self.spec.intermediate_size,
                                             self.spec.hidden_size, self.spec.local_experts)
                    self._scratch = scratch
                for layer in self.layers:
                    layer.refresh(self.lib, scratch)
        self.last_refresh_ms = (time.perf_counter() - start) * 1000.0
        return self.last_refresh_ms

    @torch.no_grad()
    def layer_for(self, gate_up: Tensor, down: Tensor) -> LayerMxfp8:
        """背景：函数式调用可复用显式上下文。前因：求导视图与原参数可共享相同地址。
        过程：按权重对的设备地址查找，首次登记或版本改变时单独刷新。
        后果：函数式梯度仍由自动微分返回，不修改生产梯度状态。
        """
        pair = ExpertWeights(gate_up, down)
        check_weight_pair(pair, self.spec, self.device)
        for layer in self.layers:
            if layer.weights.gate_up.data_ptr() == gate_up.data_ptr() and layer.weights.down.data_ptr() == down.data_ptr():
                break
        else:
            layer = LayerMxfp8(pair)
            self.layers.append(layer)
            self._layer_ids.add(id(layer))
        if self.backend == "mxfp8" and layer.versions != layer.version():
            with torch.cuda.device(self.device):
                scratch = self._scratch
                if scratch is None:
                    scratch = Quantized.rows(self.device, 2 * self.spec.intermediate_size,
                                             self.spec.hidden_size, self.spec.local_experts)
                    self._scratch = scratch
                layer.refresh(self.lib, scratch)
        return layer
