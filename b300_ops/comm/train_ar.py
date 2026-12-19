"""【建议Review阅读顺序第2/4步】按BF16元素总数认证四卡保序训练归约。
背景：硬件通道按4096字节分区，张量的逻辑行宽由调用方决定。
前因：NCCL可能按长度更换算法，直接套用另一种加法次序会改变结果。
过程：在池所属流上按长度做两轮逐位比对，仅缓存全组通过的对称视图。
后果：单卡直通，未通过或不支持的输入使用标准集合通信。
"""
from __future__ import annotations

import ctypes as ct
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import torch.nn.functional as F

from b300_ops.comm import BARRIER_MS, exchange
from b300_ops.libraries import load_library

MODES = ("off", "borrow", "direct")
UNIT = 2048
MAX_ELEMENTS = 32768 * UNIT


def reduction_units(elements: int, max_elements: int = MAX_ELEMENTS) -> int | None:
    """背景：原生核按2048个BF16组成一行。前因：32通道均分后末通道必须非空。
    过程：核验容量、整行、四路均分及256位向量索引范围。后果：返回可认证的行数或空值。
    """
    rows, tail = divmod(elements, UNIT)
    if tail or elements <= 0 or elements > max_elements or rows * 128 >= 2**31:
        return None
    if rows % 4 or rows // 4 <= 31 * ((rows + 127) // 128):
        return None
    return rows


def _configure(lib: ct.CDLL) -> None:
    """背景：发射入口接收八个对称地址。前因：设备指针不能被隐式截断。
    过程：指定指针、组号、几何与流的参数类型。后果：可固定缓存地址前缀。
    """
    ptr, num = ct.c_void_p, ct.c_int
    lib.train_launch.argtypes = [ptr] * 8 + [num] + [ptr] * 4 + [num] * 4 + [ptr]
    lib.train_launch.restype = num


def bind_train_ar(lib_dir: Path | None = None, *, explicit: Path | None = None) -> ct.CDLL:
    """背景：仅四卡原生路径需要协作核。前因：单卡和其他组不应强制装载动态库。
    过程：按需解析路径并配置发射入口。后果：多池复用同一库句柄。
    """
    return load_library("train_ar", "train_ar_v1", _configure, explicit, lib_dir)


class DirectOutProj(torch.autograd.Function):
    """行并行注意力输出直接写入对称缓冲，反向只保存原输入与权重。"""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, w: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
        """背景：注意力输出投影结果紧接着进入四卡前向全归约。
        前因：先写临时张量再复制到对称缓冲会增加一次完整读写。
        过程：将输入摊平后直接以torch.mm写入对称缓冲并保留原输入与权重。
        后果：零拷贝衔接保序全归约，反向梯度路径与原生线性层完全相同。
        """
        ctx.save_for_backward(x, w)
        flat = x.reshape(-1, x.shape[-1])  # [T,K | 11264,1024 | bf16 | 词优先]
        torch.mm(flat, w.T, out=buf)
        return buf.view(*x.shape[:-1], w.shape[0]).detach()  # [B,S,H | 64,176,2048 | bf16 | 对称视图]

    @staticmethod
    def backward(ctx: object, dy: torch.Tensor) -> tuple:
        """背景：反向输入梯度来自上一层的残差节点。
        前因：对称输出视图仅在前向归约前有效，不可在反向复用。
        过程：用保存的原输入与权重分别计算输入梯度与权重梯度。
        后果：返回与F.linear逐位一致的两路梯度，第三个缓冲参数无梯度。
        """
        x, w = ctx.saved_tensors
        d = dy.reshape(-1, w.shape[0])  # [T,H | 11264,2048 | bf16 | 词优先]
        a = x.reshape(-1, w.shape[1])  # [T,K | 11264,1024 | bf16 | 词优先]
        dx = (d @ w).view_as(x)
        return dx, d.T @ a, None


class TrainSum(torch.autograd.Function):
    """前向与反向均通过同一对称池执行32通道保序NVLink5全归约。"""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, pool: object, reverse: bool) -> torch.Tensor:
        """背景：复制边界在前向恒等而在反向归约，行并行边界则相反。
        前因：两类边界必须共用同一可导抽象以保持autograd图简洁。
        过程：非反向边界立即执行保序归约，反向边界原样透传待反向归约。
        后果：借出对称视图在下一个归约前即被下游残差节点消费完毕。
        """
        ctx.pool, ctx.reverse = pool, reverse
        return x if reverse else pool.reduce_tensor(x, False)

    @staticmethod
    def backward(ctx: object, grad: torch.Tensor) -> tuple:
        """背景：反向穿过复制边界时需要把四卡局部梯度精确按环形序相加。
        前因：反向梯度张量由上游计算产生，需先拷入对称页再归约。
        过程：反向边界调用保序归约并返回借出视图，非反向边界原样透传。
        后果：每次只对有局部贡献的一侧归约。
        """
        return (ctx.pool.reduce_tensor(grad, True) if ctx.reverse else grad), None, None


class TrainAllReducePool:
    """对称输出是借用视图，仅在同流下一次使用池之前有效。容量和认证键均按元素计。"""

    def __init__(self, group: dist.ProcessGroup | None, mode: str, max_elements: int = MAX_ELEMENTS,
                 frozen_ar_mode: str = "pool", lib_dir: Path | None = None) -> None:
        """背景：同一进程可能有多个互相独立的通信域。前因：协作核只能在四卡组上使用。
        过程：先记录逻辑配置，再为合适的组绑定对称区、设备代号与唯一提交流。
        后果：其他组不分配对称页，仍可使用相同的交换和投影接口。
        """
        if mode not in MODES or frozen_ar_mode not in ("pool", "nccl") or max_elements <= 0:
            raise ValueError("训练归约模式、冻结归约模式或容量无效")
        self.group, self.mode = group, mode
        self.max_elements, self.frozen_ar_mode = max_elements, frozen_ar_mode
        self.size = 1 if group is None else group.size()
        self.views: dict[int, torch.Tensor] = {}
        self.certified: set[int] = set()
        self.rejected: set[int] = set()
        self.buf = None
        if self.size != 4 or mode == "off" or max_elements < 128 * UNIT:
            return
        if not torch.cuda.is_available() or dist.get_backend(group) == "gloo":
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("对称池必须在图外建立")
        self.stream = torch.cuda.current_stream()
        device = self.stream.device
        self.lib = bind_train_ar(lib_dir)
        self.buf = symm.empty((max_elements,), dtype=torch.bfloat16, device=device)
        self.buf.zero_()
        self.mp = symm.rendezvous(self.buf, group)
        self.flags = symm.empty((16,), dtype=torch.int32, device=device)
        self.flags.zero_()
        self.fm = symm.rendezvous(self.flags, group)
        self.gen = torch.zeros(160, dtype=torch.int32, device=device)
        for mapping, data in ((self.mp, self.buf), (self.fm, self.flags)):
            if mapping.world_size != 4 or mapping.rank != group.rank() or not mapping.multicast_ptr:
                raise RuntimeError("四卡对称映射或组内编号错误")
            if mapping.offset or data.data_ptr() != mapping.buffer_ptrs[group.rank()] or data.nbytes > mapping.buffer_size:
                raise RuntimeError("对称映射基址或容量错误")
        if any(addr % 32 for addr in self.mp.buffer_ptrs):
            raise RuntimeError("四卡对称数据页须按32字节对齐")
        self.mp.barrier(timeout_ms=BARRIER_MS)
        self.fm.barrier(timeout_ms=BARRIER_MS)
        self.stream.synchronize()
        self._launch_fn = self.lib.train_launch
        self._prefix = (*self.mp.buffer_ptrs, *self.fm.buffer_ptrs, self.mp.rank,
                        self.fm.multicast_ptr, self.flags.data_ptr(), self.gen.data_ptr(), self.mp.multicast_ptr)
        self._stream_ptr = self.stream.cuda_stream

    def _launch(self, rows: int) -> None:
        """背景：全单播保序路径采用64块各128线程。前因：控制字的设备代号由固定流推进。
        过程：检查提交流，使用缓存前缀发射模式5。后果：每轮入口与出口均由设备同步。
        """
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("训练归约不可跨流调用")
        code = self._launch_fn(*self._prefix, rows, 5, 64, 128, self._stream_ptr)
        if code:
            raise RuntimeError(f"保序归约发射失败{code}")

    @torch.no_grad()
    def ensure(self, elements: int) -> bool:
        """背景：首次使用的长度可能改变NCCL分区。前因：局部比对无法确认全组一致性。
        过程：用独立随机数生成器连续检查两轮，再对各卡通过标志取最小值。
        后果：保留通过的长度与拒绝记录，捕获时只复用已验证的结果。
        """
        if self.buf is None or elements in self.rejected:
            return False
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("借用对称区必须在池的所属流")
        if elements in self.certified:
            return True
        rows = reduction_units(elements, self.max_elements)
        if rows is None:
            self.rejected.add(elements)
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        view = self.buf[:elements]
        generator = torch.Generator(device=view.device).manual_seed(2730 + self.group.rank())
        ok = torch.ones((), device=view.device, dtype=torch.int32)
        for _ in range(2):
            view.normal_(generator=generator)
            ref = view.clone()
            dist.all_reduce(ref, group=self.group)
            self._launch(rows)
            a = view.view(torch.int16)  # [N | 262144 | i16 | 保序结果位模式]
            b = ref.view(torch.int16)  # [N | 262144 | i16 | 标准结果位模式]
            ok.bitwise_and_((a == b).all().int())
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.group)
        if not ok.item():
            self.rejected.add(elements)
            return False
        self.certified.add(elements)
        self.views[elements] = view
        return True

    def direct_buffer(self, rows: int, width: int) -> torch.Tensor | None:
        """背景：投影与其他上游算子可直接生产归约输入。前因：物理分区与逻辑形状不同。
        过程：按总元素数认证，返回指定宽度的借用视图。后果：下次池操作前必须消费完毕。
        """
        elements = rows * width
        if self.mode != "direct" or rows <= 0 or width <= 0 or not self.ensure(elements):
            return None
        return self.views[elements].view(rows, width).detach()  # [T,H | 512,512 | bf16 | 借用同址前缀]

    def reduce_tensor(self, x: torch.Tensor, backward: bool = False) -> torch.Tensor:
        """背景：前向输入可能已直写对称区，反向输入由上游产生。前因：不支持的布局不能按向量寻址。
        过程：未认证时归约连续副本，已认证时借用同形视图并只复制不同址数据。
        后果：结果保持原始逻辑形状，单卡不访问通信库。
        """
        if self.size == 1:
            return x
        elements = x.numel()
        eligible = (self.buf is not None and x.device == self.buf.device and x.dtype == torch.bfloat16
                    and x.is_contiguous() and not x.is_neg())
        if not eligible or not self.ensure(elements):
            out = x.clone(memory_format=torch.contiguous_format)
            dist.all_reduce(out, group=self.group)
            return out
        buf = self.views[elements].view_as(x).detach()
        if backward or self.mode != "direct" or x.data_ptr() != buf.data_ptr():
            buf.copy_(x)
        self._launch(elements // UNIT)
        return buf

    def project(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """背景：投影的输出宽度取决于权重行数。前因：冻结策略也可以直写，不能依赖梯度开关。
        过程：检查设备与精度，按输出元素数借用对称区。后果：其余投影保持标准线性层语义。
        """
        if (self.mode == "direct" and self.buf is not None and x.ndim > 0 and w.ndim == 2
                and x.shape[-1] == w.shape[1] > 0 and x.device == w.device == self.buf.device
                and x.dtype == w.dtype == torch.bfloat16):
            buf = self.direct_buffer(x.numel() // x.shape[-1], w.shape[0])
            if buf is not None:
                return DirectOutProj.apply(x, w, buf)
        return F.linear(x, w)

    def exchange(self, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        """背景：冻结前向可选择保序池或原生交换。前因：历史路径只判断张量本身是否需导。
        过程：原生模式对无梯度输入使用标准交换，池模式在关闭梯度时省去反传节点。
        后果：需导输入仍保留相同的前向或反向边界。
        """
        if self.size == 1:
            return x
        if self.frozen_ar_mode == "nccl":
            if not x.requires_grad:
                return exchange(x, self.group, reverse)
        elif not x.requires_grad or not torch.is_grad_enabled():
            return x if reverse else self.reduce_tensor(x)
        return TrainSum.apply(x, self, reverse)


def create_train_ar(group: dist.ProcessGroup | None, mode: str, max_elements: int = MAX_ELEMENTS,
                    frozen_ar_mode: str = "pool", lib_dir: Path | None = None) -> TrainAllReducePool | None:
    """背景：只有显式开启才需要训练池。前因：组大小可能无法运行原生四卡核。
    过程：关闭时返回空值，其他模式由池选择实际归约路径。后果：单卡和双卡无需分配对称内存。
    """
    if mode not in MODES or frozen_ar_mode not in ("pool", "nccl"):
        raise ValueError("未知训练或冻结归约模式")
    if mode == "off":
        return None
    return TrainAllReducePool(group, mode, max_elements, frozen_ar_mode, lib_dir)
