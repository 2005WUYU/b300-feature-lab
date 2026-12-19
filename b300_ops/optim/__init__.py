"""【建议Review阅读顺序第2/2步】按调用方给定的参数顺序构建融合AdamW更新表。
背景：导出权重的精度、梯度的精度和副本缩放是三个独立选择。
前因：从参数名推断通信或平均规则会改变不同模型的更新。
过程：以ParamSpec建立固定64字节描述符，逐步刷新梯度指针并按显式组归约。
后果：保持FP32主权重与动量，复用固定系数0.9、0.999和零权重衰减的原生实现。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import ctypes as ct
from dataclasses import dataclass
import math
from pathlib import Path

import torch
import torch.distributed as dist

from b300_ops import ParamSpec
from b300_ops.libraries import load_library

TILE, BLOCKS = 16384, 2368
MAX_RATE = torch.finfo(torch.float32).max
T = torch.Tensor
Group = dist.ProcessGroup | None
BucketGroups = Sequence[Group] | Mapping[int, Group]
Ready = Callable[[int, torch.cuda.Stream], None]


@dataclass(frozen=True)
class WireRanges:
    """分段工作表每项依次存放参数号和局部块号，回调在对应段提交后执行。"""
    worklist: T
    spans: tuple[tuple[int, int], ...]
    ready: Ready | None = None


@dataclass
class WireAdam:
    """主权重、动量、桶和索引常驻同一设备，参数标识只用于上层维护原始顺序。"""
    lib: ct.CDLL
    params: list[tuple[int | str, T]]
    masters: list[T]
    moments: list[tuple[T, T]]
    buckets: list[T]
    host: T
    table: T
    ids: T
    scratch: T
    flag: T
    sums: T
    lr: float
    step: int = 0
    ranges: WireRanges | None = None
    specs: tuple[ParamSpec, ...] = ()
    bucket_groups: tuple[Group, ...] = ()
    scales: T | None = None
    use_scaled_pack: bool = True
    gradients: tuple[T, ...] = ()
    copied: torch.cuda.Event | None = None


def _configure(lib: ct.CDLL) -> None:
    """背景：分段入口多一个起点。前因：设备指针和步号的宽度不同。
    过程：设置四个原有入口并识别可选缩放入口。后果：未启用扩展的构建仍可执行原路径。
    """
    ptr, num, scalar = ct.c_void_p, ct.c_int, ct.c_float
    lib.pack.argtypes = [ptr, num, ptr]
    lib.check_grad.argtypes = [ptr, ptr, num, ptr, ptr, ptr, ptr]
    lib.update_wire.argtypes = [ptr, ptr, num, scalar, scalar, ptr]
    lib.update_wire_range.argtypes = [ptr, ptr, num, num, scalar, scalar, ptr]
    lib.pack.restype = lib.check_grad.restype = lib.update_wire.restype = lib.update_wire_range.restype = num
    if hasattr(lib, "pack_scaled"):
        lib.pack_scaled.argtypes = [ptr, ptr, num, ptr]
        lib.pack_scaled.restype = num


def bind_optim(lib_dir: Path | None = None, *, explicit: Path | None = None) -> ct.CDLL:
    """背景：每步更新复用同一组入口。前因：重复加载会丢失签名缓存。
    过程：按显式路径或目录获取库。后果：返回已配置的进程内句柄。
    """
    return load_library("optim", "optim_v1", _configure, explicit, lib_dir)


def _check_spec(spec: ParamSpec, device: torch.device, scaled: bool) -> None:
    """背景：每个完整向量占32字节。前因：模式2只改变梯度精度，短尾走标量访问。
    过程：核验精度、几何、地址与整数循环边界。后果：避免向量越界和错误缩放。
    """
    p, m = spec.wire, spec.master
    if not isinstance(spec.grad_mode, int) or spec.grad_mode not in (0, 1, 2):
        raise ValueError("梯度模式必须为0、1或2")
    if p.dtype != (torch.float32 if spec.grad_mode == 1 else torch.bfloat16):
        raise ValueError("参数精度与梯度模式不符")
    if p.device != device or m.device != device or m.dtype != torch.float32 or p.shape != m.shape:
        raise ValueError("主权重必须是同设备同形状的FP32张量")
    if not p.is_contiguous() or not m.is_contiguous() or p.is_neg() or m.is_neg() or p.data_ptr() == m.data_ptr():
        raise ValueError("参数和主权重需要独立的连续存储")
    if not 0 < p.numel() <= 2**31 - 32768 or p.numel() >= 16 and (p.data_ptr() | m.data_ptr()) % 32:
        raise ValueError("参数长度越界或未对齐32字节")
    if not isinstance(spec.copies, int) or spec.copies <= 0 or not math.isfinite(ct.c_float(spec.scale).value):
        raise ValueError("副本数必须为正且缩放系数可用FP32表示")
    if spec.bucket is not None:
        if not isinstance(spec.bucket, int) or spec.bucket < 0:
            raise ValueError("梯度桶编号必须是非负整数")
        if not scaled and spec.scale not in (1.0, 0.25):
            raise ValueError("原打包入口仅支持原值或四分之一")


def _bucket_groups(groups: BucketGroups | None, count: int) -> tuple[Group, ...]:
    """背景：梯度桶按编号访问通信组。前因：缺失的键不能默认使用世界组。
    过程：核验组数与映射键，按桶号生成固定顺序。后果：每个桶明确选择本地打包或组内求和。
    """
    if groups is None:
        return (None,) * count
    if len(groups) != count or isinstance(groups, Mapping) and set(groups) != set(range(count)):
        raise ValueError("通信组与梯度桶编号不匹配")
    return tuple(groups[i] for i in range(count))


def build_wire_adam(specs: list[ParamSpec], lr: float, bucket_groups: BucketGroups | None = None,
                    use_scaled_pack: bool = True, lib_dir: Path | None = None) -> WireAdam:
    """背景：六个地址和四个INT32刚好占八个INT64字。前因：设备核按字节偏移直接解引用。
    过程：用固定页主机表保留指针，按桶号拼接对齐区间，按原参数顺序展开分块索引。
    后果：每个桶可指定独立通信组，空组只打包，不使用默认世界组。
    """
    n = len(specs)
    if not 0 < n <= 65535 or not 0 <= lr <= MAX_RATE:
        raise ValueError("描述符数量超出网格范围或学习率无效")
    device = specs[0].wire.device
    if device.type != "cuda":
        raise ValueError("融合更新需要CUDA张量")
    for spec in specs:
        _check_spec(spec, device, use_scaled_pack)
    # 不同参数可以是同一存储的切片，但并行更新的写区间不能相交。
    regions = sorted((x.data_ptr(), x.data_ptr() + x.nbytes) for s in specs for x in (s.wire, s.master))
    if any(stop > start for (_, stop), (start, _) in zip(regions, regions[1:])):
        raise ValueError("参数或主权重的写区间重叠")
    if sum((s.wire.numel() + TILE - 1) // TILE for s in specs) > 2**31 - BLOCKS:
        raise ValueError("分块总数超出归约索引范围")
    used = {s.bucket for s in specs if s.bucket is not None}
    if used != set(range(len(used))):
        raise ValueError("梯度桶编号必须从零连续排列")
    groups = _bucket_groups(bucket_groups, len(used))
    lib = bind_optim(lib_dir)
    if use_scaled_pack and not hasattr(lib, "pack_scaled"):
        raise RuntimeError("优化器库缺少pack_scaled入口")
    host = torch.empty((n, 8), dtype=torch.int64, pin_memory=True, device="cpu")
    sizes, offsets, moments, ids = [0] * len(used), [], [], []
    for i, s in enumerate(specs):
        p, m, bucket = s.wire, s.master, s.bucket
        size = p.numel()
        first, second = torch.zeros_like(m), torch.zeros_like(m)
        moments.append((first, second))
        average = int(bucket is not None and s.scale == 0.25)
        # 末两字的低半部分依次是元素数和梯度模式，高半部分是首块号和旧平均标志。
        row = (p.data_ptr(), m.data_ptr(), first.data_ptr(), second.data_ptr(), 0, 0,
               size | (len(ids) << 32), s.grad_mode | (average << 32))
        host[i] = torch.tensor(row, dtype=torch.int64, device="cpu")
        ids.extend([i] * ((size + TILE - 1) // TILE))
        if bucket is not None:
            start = sizes[bucket]
            if size >= 16:
                start = (start + 7) // 8 * 8
            offsets.append((i, bucket, start))
            sizes[bucket] = start + size
    buckets = [torch.zeros(size, device=device, dtype=torch.float32) for size in sizes]
    for i, bucket, start in offsets:
        host[i, 5] = buckets[bucket].data_ptr() + 4 * start
    scales = torch.tensor([s.scale for s in specs], device=device, dtype=torch.float32)
    return WireAdam(
        lib, [(i, s.wire) for i, s in enumerate(specs)], [s.master for s in specs], moments, buckets,
        host, torch.empty_like(host, device=device), torch.tensor(ids, device=device, dtype=torch.int32),
        torch.empty(BLOCKS, device=device, dtype=torch.float32), torch.zeros(1, device=device, dtype=torch.int32),
        torch.empty(2, device=device, dtype=torch.float32), lr, specs=tuple(specs), bucket_groups=groups,
        scales=scales, use_scaled_pack=use_scaled_pack,
    )


@torch.no_grad()
def pack_gradients(opt: WireAdam, grads: Sequence[T] | None = None,
                   bucket_groups: BucketGroups | None = None) -> None:
    """背景：反传可逐步重建梯度，模式2需要外部提供FP32梯度。
    前因：裸地址不保活张量，异步上传未结束时也不能改写固定页。
    过程：核验有序梯度，刷新地址并记录上传事件，再按显式缩放打包和求和。
    后果：保留源张量直到更新，原始梯度与桶仍可由调用方进一步裁剪。
    """
    gradients = tuple(s.wire.grad for s in opt.specs) if grads is None else tuple(grads)
    groups = opt.bucket_groups if bucket_groups is None else _bucket_groups(bucket_groups, len(opt.buckets))
    if len(gradients) != len(opt.specs):
        raise ValueError("梯度数量错误")
    device = opt.table.device
    stream = torch.cuda.current_stream(device)
    pointers = []
    for i, (spec, g) in enumerate(zip(opt.specs, gradients, strict=True)):
        if g is None or g.shape != spec.wire.shape or g.device != device or not g.is_contiguous() or g.is_neg():
            raise ValueError(f"第{i}项梯度缺失或布局不符")
        if g.dtype != (torch.float32 if spec.grad_mode else torch.bfloat16):
            raise ValueError(f"第{i}项梯度精度错误")
        if g.numel() >= 16 and spec.bucket is None and g.data_ptr() % 32:
            raise ValueError(f"第{i}项梯度未按32字节对齐")
        pointers.append(g.data_ptr())
    if opt.copied is None:
        opt.copied = torch.cuda.Event()
    else:
        opt.copied.synchronize()
    opt.host[:, 4].copy_(torch.tensor(pointers, dtype=torch.int64, device="cpu"))
    opt.gradients = ()
    with torch.cuda.device(device):
        opt.table.copy_(opt.host, non_blocking=True)
        opt.copied.record(stream)
        if not opt.buckets:
            opt.gradients = gradients
            return
        if opt.use_scaled_pack:
            code = opt.lib.pack_scaled(opt.table.data_ptr(), opt.scales.data_ptr(), len(gradients), stream.cuda_stream)
        else:
            code = opt.lib.pack(opt.table.data_ptr(), len(gradients), stream.cuda_stream)
        if code:
            raise RuntimeError(f"梯度打包发射失败{code}")
        for i, bucket in enumerate(opt.buckets):
            group = groups[i]
            if group is not None and group.size() > 1:
                dist.all_reduce(bucket, group=group)
    opt.gradients = gradients


@torch.no_grad()
def check_gradients(opt: WireAdam, group: Group = None) -> tuple[float, float]:
    """背景：更新前需检查实际读取的桶与裸梯度。前因：非有限值会污染两份动量。
    过程：按原分块表定序求平方和，必要时跨组相加。后果：返回各片范数之和与总平方和开方。
    """
    if not opt.gradients:
        raise RuntimeError("检查前需要先打包梯度")
    with torch.cuda.device(opt.table.device):
        stream = torch.cuda.current_stream()
        code = opt.lib.check_grad(opt.table.data_ptr(), opt.ids.data_ptr(), opt.ids.numel(), opt.scratch.data_ptr(),
                                  opt.flag.data_ptr(), opt.sums.data_ptr(), stream.cuda_stream)
        if code:
            raise RuntimeError(f"范数检查发射失败{code}")
        if group is not None and group.size() > 1:
            dist.all_reduce(opt.sums, group=group)
        square, norm = opt.sums.tolist()
    if not math.isfinite(square) or square <= 0:
        raise ValueError("梯度非有限或全部为零")
    return norm, math.sqrt(square)


def bind_ranges(opt: WireAdam, groups: Sequence[Sequence[int]], ready: Ready | None = None) -> WireRanges:
    """背景：分段发布的参数顺序可以与范数归约不同。前因：段内块号不能沿用全局起点。
    过程：检查每个参数恰好归属一段，再生成局部块号和连续范围。后果：更新无需重排描述符。
    """
    if not all(groups) or sorted(i for group in groups for i in group) != list(range(len(opt.specs))):
        raise ValueError("各段必须非空且无重复地覆盖所有参数")
    work = torch.empty((opt.ids.numel(), 2), dtype=torch.int32)
    spans, pos = [], 0
    for group in groups:
        start = pos
        for i in group:
            count = (opt.specs[i].wire.numel() + TILE - 1) // TILE
            work[pos:pos + count, 0] = i
            work[pos:pos + count, 1] = torch.arange(count, dtype=torch.int32)
            pos += count
        spans.append((start, pos - start))
    opt.ranges = WireRanges(work.to(opt.table.device), tuple(spans), ready)
    return opt.ranges


@torch.no_grad()
def step_wire_ranges(opt: WireAdam, ranges: WireRanges | None = None, lr: float | None = None) -> None:
    """背景：每段提交后可通知侧流。前因：提前释放输入会造成异步读取失效。
    过程：使用相同步号逐段发射，回调后等待更新流。后果：完整更新只推进一次步号。
    """
    ranges = opt.ranges if ranges is None else ranges
    rate = opt.lr if lr is None else lr
    if ranges is None or not opt.gradients or not 0 <= rate <= MAX_RATE:
        raise ValueError("分段更新需要工作表、已打包梯度和有效学习率")
    work = ranges.worklist
    if work.shape != (opt.ids.numel(), 2) or work.device != opt.ids.device or work.dtype != torch.int32:
        raise ValueError("工作表形状、设备或精度不符")
    if not work.is_contiguous() or work.data_ptr() % 8:
        raise ValueError("分段工作表必须连续并按8字节对齐")
    pos = 0
    for start, count in ranges.spans:
        if start != pos or count <= 0:
            raise ValueError("工作表各段必须非空且连续")
        pos += count
    if pos != len(work):
        raise ValueError("分段没有覆盖工作表")
    step = opt.step + 1
    with torch.cuda.device(work.device):
        current = torch.cuda.current_stream()
        for i, (start, count) in enumerate(ranges.spans):
            code = opt.lib.update_wire_range(opt.table.data_ptr(), work.data_ptr(), start, count,
                                             rate, step, current.cuda_stream)
            if code:
                raise RuntimeError(f"第{i}段更新发射失败{code}")
            if ranges.ready is not None:
                ranges.ready(i, current)
        current.synchronize()
    opt.step, opt.lr, opt.gradients = step, rate, ()


@torch.no_grad()
def step_wire(opt: WireAdam, lr: float | None = None) -> None:
    """背景：调用方在打包与更新之间完成全局裁剪。前因：重复打包会覆盖裁剪结果。
    过程：直接使用已上传的表和当前学习率原位更新。后果：保持导出地址，成功发射后推进一步。
    """
    if opt.ranges is not None:
        step_wire_ranges(opt, opt.ranges, lr)
        return
    rate = opt.lr if lr is None else lr
    if not opt.gradients or not 0 <= rate <= MAX_RATE:
        raise ValueError("更新需要已打包梯度和有效学习率")
    step = opt.step + 1
    with torch.cuda.device(opt.table.device):
        stream = torch.cuda.current_stream()
        code = opt.lib.update_wire(opt.table.data_ptr(), opt.ids.data_ptr(), opt.ids.numel(),
                                   rate, step, stream.cuda_stream)
        if code:
            raise RuntimeError(f"融合更新发射失败{code}")
        for g in opt.gradients:
            g.record_stream(stream)
    opt.step, opt.lr, opt.gradients = step, rate, ()
