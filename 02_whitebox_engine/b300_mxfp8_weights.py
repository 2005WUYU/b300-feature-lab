"""【建议Review阅读顺序第1/1步】把旧分片和可变训练开关绑定到Qwen专家上下文。"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass, replace
from weakref import ref

import torch

from _legacy_root import CACHE
from b300_ops import Mxfp8MoESpec, mxfp8_moe as moe
from b300_ops.libraries import KernelLibraries, load_library
from b300_ops.mxfp8_moe import ActivationWorkspace, PlanBuffers
from b300_ops.mxfp8_moe.workspace import Quantized
from models.qwen35_35b_a3b import ep_grad, routed_train
from models.qwen35_35b_a3b.ep import INNER, LOCAL as EXPERTS, TOP, WIDTH, Shard

LIB = CACHE / "moe_mxfp8_cuda.so"


def _configure_v2(lib: ct.CDLL) -> None:
    """背景：旧缓存把路由数固定为八。前因：通用接口多一个路由数形参。
    过程：仅为原有八个函数配置旧签名。后果：传给设备的指针和种子保持原位宽。"""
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


def bind_mxfp8_cuda() -> ct.CDLL:
    """背景：过渡期间两种库名可能共存。前因：新接口要求完整的可变槽数入口。
    过程：优先走通用绑定，旧文件缺少新入口时按固定槽数绑定。后果：相同路径和ABI共享句柄。"""
    try:
        return moe.bind_mxfp8_cuda(lib_dir=LIB.parent)
    except AttributeError as error:
        if error.name != "pad_inverse_v3":
            raise
        return load_library("moe_mxfp8", "v2", _configure_v2, explicit=LIB)


class _Top8Kernels:
    """仅用于原有固定Top8库，规划、工作区和投影算法仍由通用算子管理。"""

    def __init__(self, lib: ct.CDLL) -> None:
        """背景：训练中有三处签名没有变化。前因：重复绑定会覆盖现有入口。
        过程：保留原函数，其余函数显式适配。后果：旧库仍使用同一量化与规划句柄。"""
        self.lib = lib
        self.build_mxfp8_plan_v2 = lib.build_mxfp8_plan_v2
        self.quantize_weight_mxfp8_dual = lib.quantize_weight_mxfp8_dual
        self.fused_dswiglu_mxfp8_v2 = lib.fused_dswiglu_mxfp8_v2

    def pad_inverse_direct_v3(self, order: int, ends: int, kb: int, table: int, inv: int, tokens: int,
                              experts: int, blocks: int, k: int, stream: int) -> int:
        """背景：旧逆表每词八项。前因：不同槽数会越界。
        过程：核验槽数再去掉该参数。后果：保留原序及原流。"""
        assert k == TOP, "旧逆表要求Top8"
        return self.lib.pad_inverse_direct(order, ends, kb, table, inv, tokens, experts, blocks, stream)

    def fused_dispatch_mxfp8_row_v3(self, x: int, order: int, ends: int, kb: int, table: int, q: int, sf: int,
                                     width: int, experts: int, blocks: int, k: int, stream: int) -> int:
        """背景：冻结只需行量化。前因：旧派发按八槽取词。
        过程：验证槽数并转交行量化。后果：输出仍由规范工作区持有。"""
        assert k == TOP, "旧行量化要求Top8"
        return self.lib.fused_dispatch_mxfp8_row_v2(x, order, ends, kb, table, q, sf, width, experts, blocks, stream)

    def fused_dispatch_mxfp8_panel_v3(self, x: int, order: int, ends: int, kb: int, table: int, q: int, sf: int,
                                       width: int, experts: int, blocks: int, k: int, stream: int) -> int:
        """背景：反向可重算输入面板。前因：旧面板按八槽还原词号。
        过程：核实槽数并调用原入口。后果：不额外保存输入面板。"""
        assert k == TOP, "旧面板量化要求Top8"
        return self.lib.fused_dispatch_mxfp8_panel(x, order, ends, kb, table, q, sf, width, experts, blocks, stream)

    def fused_dispatch_mxfp8_dual_v3(self, x: int, order: int, ends: int, kb: int, table: int, q: int, sf: int,
                                      pq: int, psf: int, width: int, experts: int, blocks: int,
                                      k: int, stream: int) -> int:
        """背景：训练可同时生成行与面板。前因：旧双向入口不接收槽数。
        过程：验证后转交两对输出。后果：两种布局仍共享派发顺序。"""
        assert k == TOP, "旧双向量化要求Top8"
        return self.lib.fused_dispatch_mxfp8_dual(x, order, ends, kb, table, q, sf, pq, psf, width, experts, blocks, stream)

    def fused_combine_bwd_mxfp8_v3(self, dy: int, out: int, order: int, ends: int, kb: int, table: int,
                                    prob: int, dp: int, partial: int, q: int, sf: int, pq: int, psf: int,
                                    tokens: int, width: int, experts: int, blocks: int, k: int, sr: int,
                                    seed: int, stream: int) -> int:
        """背景：合并反向产生概率和专家输入梯度。前因：旧库随机舍入参数紧跟块数。
        过程：校验并移除新槽数参数。后果：种子、流和量化结果的地址不变。"""
        assert k == TOP, "旧合并反向要求Top8"
        return self.lib.fused_combine_bwd_mxfp8_v2(dy, out, order, ends, kb, table, prob, dp, partial,
                                                    q, sf, pq, psf, tokens, width, experts, blocks, sr, seed, stream)


@dataclass
class _OrderedMerge:
    """早期固定宽度的保序合并和反派发位于模型梯度库中。"""
    lib: ct.CDLL

    def merge_by_row_gen(self, rows: int, inv: int, prob: int, extra: int | None, out: int, tokens: int,
                         width: int, k: int, stream: int) -> int:
        """背景：旧合并固定隐藏宽度。前因：不同宽度会改变每行跨度。
        过程：验证两维后传递原指针。后果：允许直接写入归约页。"""
        assert (width, k) == (WIDTH, TOP), "旧专家合并仅支持2048列和Top8"
        return self.lib.merge_by_row(rows, inv, prob, extra, out, tokens, stream)

    def undispatch_gen(self, rows: int, inv: int, dx: int, tokens: int, width: int, k: int, stream: int) -> int:
        """背景：输入梯度按原词还原。前因：旧库内置行宽与槽数。
        过程：核实维度再转交反派发。后果：词序与前向一致。"""
        assert (width, k) == (WIDTH, TOP), "旧反派发仅支持2048列和Top8"
        return self.lib.undispatch(rows, inv, dx, tokens, stream)


class _Top8Context:
    """仅适配旧缓存的两份动态库，复用规范上下文的所有计算和缓冲管理。"""
    buffers = moe.Mxfp8Context.buffers
    ws = moe.Mxfp8Context.ws
    reserve = moe.Mxfp8Context.reserve
    next_seed = moe.Mxfp8Context.next_seed
    refresh = moe.Mxfp8Context.refresh
    reset_grad_state = moe.Mxfp8Context.reset_grad_state

    def __init__(self, shards: list[Shard], spec: Mxfp8MoESpec, max_tokens: int) -> None:
        """背景：旧缓存没有独立的通用合并库。前因：规范构造器绑定新版ABI。
        过程：单独适配旧句柄并注册每层权重，再走规范刷新和预留。后果：训练仍走相同的路由与反向。"""
        self.spec, self.backend = spec, "mxfp8"
        self.layers = [moe.LayerMxfp8(pair) for pair in routed_train.expert_pairs(shards)]
        self.device = self.layers[0].weights.gate_up.device
        if self.device.type != "cuda":
            raise ValueError("native MXFP8 requires a CUDA device")
        self.lib = _Top8Kernels(bind_mxfp8_cuda())
        self.merge_lib = _OrderedMerge(ep_grad.bind_grad())
        self.seed_counter = 20261219
        self._buffers: dict[int, tuple[PlanBuffers, ActivationWorkspace]] = {}
        self.last_recipes = moe.select_recipes(spec)
        self.refresh()
        self.reserve(max_tokens, max(512, max_tokens * 3 // 128 + EXPERTS))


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


def _alloc_layer(device: torch.device) -> LayerMxfp8:
    """背景：旧基准可单独申请一层量化张量。前因：未注册的层没有主权重。
    过程：使用规范行布局申请四对原始存储。后果：独立构造器保留八个张量的原顺序。"""
    up = Quantized.rows(device, 2 * INNER, WIDTH, EXPERTS)
    ut = Quantized.rows(device, WIDTH, 2 * INNER, EXPERTS)
    dn = Quantized.rows(device, WIDTH, INNER, EXPERTS)
    dt = Quantized.rows(device, INNER, WIDTH, EXPERTS)
    return LayerMxfp8(up.q, up.sf, ut.q, ut.sf, dn.q, dn.sf, dt.q, dt.sf)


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
    def from_buffers(cls, plan: PlanBuffers, ws: ActivationWorkspace) -> Mxfp8Workspace:
        """背景：旧接口把规划和激活放在同一记录中。前因：规范算子只在重算时分配输入面板。
        过程：为查询旧工作区的调用方补齐临时区并引用当前流的张量。后果：无需重复分配其余存储。"""
        if "x_panel" not in vars(ws) or len(ws.x_panel.q) < ws.max_blocks:
            ws.x_panel = Quantized.panels(ws.device, ws.max_blocks, WIDTH)
        view = cls(ws.max_tokens, ws.max_blocks, plan.counts, plan.kb, plan.pad_starts, plan.desc_order,
                   plan.table_cap, ws.dp_partial, ws.x_row.q, ws.x_row.sf, ws.s_row.q, ws.s_row.sf,
                   ws.dy_row.q, ws.dy_row.sf, ws.dy_panel.q, ws.dy_panel.sf, ws.ds_pad,
                   ws.dz_row.q, ws.dz_row.sf, ws.dz_panel.q, ws.dz_panel.sf, ws.s_panel.q, ws.s_panel.sf,
                   ws.dr_pad, ws.x_panel.q, ws.x_panel.sf)
        view.plan, view.activation = plan, ws
        return view

    @classmethod
    def allocate(cls, max_tokens: int, init_blocks: int, device: torch.device) -> Mxfp8Workspace:
        """背景：旧调用方可独立预留工作区。前因：规范实现区分元数据与激活。
        过程：按模型规格分配两组存储。后果：容量可独立扩展。"""
        spec = Mxfp8MoESpec(WIDTH, INNER, EXPERTS, TOP, save_x_panel=False)
        plan, ws = PlanBuffers(spec, device), ActivationWorkspace(spec, device)
        plan.reserve(max_tokens)
        ws.ensure(max_tokens, max(init_blocks, 256))
        return cls.from_buffers(plan, ws)

    def ensure(self, tokens: int, blocks: int) -> None:
        """背景：不同批次的词数和面板数不相同。前因：扩容后旧张量引用会失效。
        过程：复用规范扩容并更新字段。后果：现有调用方持有的工作区对象仍有效。"""
        if tokens <= self.max_tokens and blocks <= self.max_blocks:
            return
        if "plan" in vars(self):
            self.plan.reserve(tokens)
            self.activation.ensure(tokens, blocks)
            fresh = self.from_buffers(self.plan, self.activation)
        else:
            fresh = self.allocate(max(tokens, self.max_tokens), max(blocks, self.max_blocks), self.counts.device)
        self.__dict__.update(vars(fresh))


class Mxfp8TrainContext:
    """旧脚本可在两次反传间改舍入方式，重置种子或测量刷新时间。"""
    seed_counter = routed_train.Mxfp8TrainContext.seed_counter
    next_seed = routed_train.Mxfp8TrainContext.next_seed
    refresh = routed_train.Mxfp8TrainContext.refresh

    def __init__(self, shards: list[Shard], max_tokens: int = 32768, *, use_sr: bool = False,
                 save_x_panel: bool = True, use_m4_pair: bool = True) -> None:
        """背景：旧入口接收完整四十层分片。前因：运行时需要统一规格、层注册表与流内存储。
        过程：首选规范Qwen构造器，仅为缺少新版入口的旧缓存适配ABI。后果：采集器可继续按层观察同一权重。"""
        try:
            train = routed_train.Mxfp8TrainContext(shards, max_tokens, use_sr=use_sr, save_x_panel=save_x_panel,
                                                   use_m4_pair=use_m4_pair, libraries=KernelLibraries(lib_dir=LIB.parent))
            self.context = train.context
        except (AttributeError, FileNotFoundError) as error:
            if isinstance(error, AttributeError) and error.name != "pad_inverse_v3":
                raise
            if isinstance(error, FileNotFoundError) and "ordered_merge" not in str(error):
                raise
            spec = Mxfp8MoESpec(WIDTH, INNER, EXPERTS, TOP, use_m4_pair, use_sr, save_x_panel)
            self.context = _Top8Context(shards, spec, max_tokens)
        self.layers = self.context.layers
        self.last_refresh_ms = self.context.last_refresh_ms
        for layer in self.layers:
            layer.legacy_owner = ref(self)
            if layer.up_int is not None:
                layer.up_int_q, layer.up_int_sf = layer.up_int.q, layer.up_int.sf
                layer.up_t_q, layer.up_t_sf = layer.up_t.q, layer.up_t.sf
                layer.dn_q, layer.dn_sf = layer.dn.q, layer.dn.sf
                layer.dn_t_q, layer.dn_t_sf = layer.dn_t.q, layer.dn_t.sf

    @property
    def spec(self) -> Mxfp8MoESpec:
        """背景：路由逐层传递规格。前因：保存副本会遗漏临时开关。
        过程：直接查询算子上下文。后果：校验和执行始终使用同一规格。"""
        return self.context.spec

    @property
    def lib(self) -> ct.CDLL:
        """背景：脚本可检查原始量化入口。前因：旧接口外有一层参数适配。
        过程：返回实际动态库。后果：旧签名仍可直接使用。"""
        lib = self.context.lib
        return lib.lib if isinstance(lib, _Top8Kernels) else lib

    @property
    def ws(self) -> Mxfp8Workspace:
        """背景：采集按当前流查看工作区。前因：多流不能共用规划表。
        过程：从当前流取两份存储再建立旧视图。后果：已存在的工作区沿用原张量。"""
        return Mxfp8Workspace.from_buffers(*self.context.buffers())

    @property
    def use_sr(self) -> bool:
        """背景：校验会交替舍入模式。前因：反传通过规格决定种子用量。
        过程：读取实时规格。后果：脚本与内核观察一致。"""
        return self.spec.use_sr

    @use_sr.setter
    def use_sr(self, value: bool) -> None:
        """背景：同一套权重测试两种舍入。前因：规格为冻结对象。
        过程：替换舍入字段。后果：反传立即读取新模式且保留原种子。"""
        self.context.spec = replace(self.spec, use_sr=bool(value))

    @property
    def use_m4_pair(self) -> bool:
        """背景：投影配方可变。前因：独立开关可能过期。
        过程：读取当前成对模式。后果：与投影选择器一致。"""
        return self.spec.use_m4_pair

    @use_m4_pair.setter
    def use_m4_pair(self, value: bool) -> None:
        """背景：成对投影可以禁用。前因：各方向有独立约束。
        过程：更新规格开关。后果：下投影输入梯度仍由规范选择器决定。"""
        self.context.spec = replace(self.spec, use_m4_pair=bool(value))

    @property
    def save_x_panel(self) -> bool:
        """背景：可在批次间重选面板策略。前因：前向和反向须一致。
        过程：读取规格。后果：真实保存模式对外可见。"""
        return self.spec.save_x_panel

    @save_x_panel.setter
    def save_x_panel(self, value: bool) -> None:
        """背景：重算需要每流一份输入面板。前因：只保存模式下没有临时区。
        过程：同步各流的扩容规格并按需准备重算面板。后果：后续批次无需重建权重。"""
        self.context.spec = replace(self.spec, save_x_panel=bool(value))
        for plan, ws in self.context._buffers.values():
            plan.spec = ws.spec = self.spec
            if not value and ("x_panel" not in vars(ws) or len(ws.x_panel.q) < ws.max_blocks):
                ws.x_panel = Quantized.panels(ws.device, ws.max_blocks, WIDTH)
