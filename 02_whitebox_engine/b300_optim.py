"""【建议Review阅读顺序第1/1步】保留NumPy工作表和P3检查顺序，设备描述符及更新复用通用优化器。"""

from collections.abc import Callable
import ctypes as ct
import math

import numpy as np
import torch
import torch.distributed as dist

from _legacy_root import CACHE
from b300_ops import optim
from b300_ops.libraries import KernelLibraries
from b300_ops.optim import BLOCKS, TILE, WireAdam, WireRanges
from models.qwen35_35b_a3b import HEAD, Weights, optimizer
from models.qwen35_35b_a3b.weights import copies
from b300_rl import clip_gradients


def wire_worklist(params: list[tuple[str, torch.Tensor]], prefix: Weights) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    """背景：原表中专家与非专家按名字交错。前因：分段发射后块号重新从零开始。
    过程：依次枚举压缩前缀和五组专家，用原参数号与局部分块号描述每个CTA。
    后果：每个分块只出现一次，原表的起点和两个梯度桶不变。
    """
    index = {name: i for i, (name, _) in enumerate(params)}
    groups = [list(prefix)]
    for first in range(0, 40, 8):
        groups.append([f"layers.{layer}.mlp.experts.{proj}" for layer in range(first, first + 8)
                       for proj in ("gate_up_proj", "down_proj")])
    assert len(index) == len(params) == 573 and len(prefix) == 493, "需要573个独立参数及493个前缀视图"
    assert {name for group in groups for name in group} == set(index), "前缀与路由专家必须恰好覆盖原表"
    sizes = [(p.numel() + TILE - 1) // TILE for _, p in params]
    work = np.empty((sum(sizes), 2), dtype=np.int32)  # [D,F | 约530000,2 | int32 | 参数号与局部分块号]
    spans, pos = [], 0
    for group in groups:
        start = pos
        for name in group:
            i = index[name]
            stop = pos + sizes[i]
            work[pos:stop, 0] = i
            work[pos:stop, 1] = np.arange(sizes[i], dtype=np.int32)
            pos = stop
        spans.append((start, pos - start))
    assert pos == len(work) and all(n > 0 for _, n in spans), "工作表分段长度错误"
    return work, tuple(spans)


def bind_ranges(opt: WireAdam, prefix: Weights, ready: Callable[[int, torch.cuda.Stream], None]) -> None:
    """背景：训练视图必须与压缩前缀同址。前因：段尾直推没有额外的前缀打包。
    过程：启动时核对别名与分块总数，一次上传二元组并声明新入口的参数类型。
    后果：每步只传起点和长度，设备工作表与优化器同寿命。
    """
    assert opt.ranges is None and opt.step == 0, "只允许初始化一次分段更新"
    if opt.specs:
        optimizer.bind_ranges(opt, prefix, ready)
        return
    work, spans = wire_worklist(opt.params, prefix)
    assert len(work) == opt.ids.numel(), "分段工作表与原表块数不同"
    assert all(p.data_ptr() == prefix[k].data_ptr() for k, p in opt.params if k in prefix), "前缀必须原位写回"
    ptr = ct.c_void_p
    opt.lib.update_wire_range.argtypes = [ptr, ptr, ct.c_int, ct.c_int, ct.c_float, ct.c_float, ptr]
    opt.lib.update_wire_range.restype = ct.c_int
    opt.ranges = WireRanges(torch.from_numpy(work).to(opt.ids.device), spans, ready)


def wire_adam(w: Weights, masters: list, lr: float, replicas: int = 4, *, expert_zero1: bool = False) -> WireAdam:
    """背景：一组64个专家的上投影含134217728个元素，对应8192个分块。
    前因：逐步遍历每个分块或每个参数单独发射都会增加主机开销。
    过程：按已归属的573或533个张量生成64字节描述符和分块索引，保留两个连续梯度区。
    后果：只有反传后重新分配的梯度地址需要逐步更新。
    """
    assert replicas in (1, 4), "只支持独立单卡对照与四卡实测"
    assert torch.cuda.get_device_capability() == (10, 3), "融合更新只编译了B300机器码"
    expected = 533 if expert_zero1 else 573
    assert len(w) == len(masters) == expected and w[HEAD] is not w["embed_tokens.weight"], "35B归属数量或独立输出头错误"
    if w[HEAD].is_cuda:
        return optimizer.wire_adam(w, masters, lr, replicas, expert_zero1=expert_zero1,
                                   libraries=KernelLibraries(lib_dir=CACHE))
    return _host_descriptors(w, masters, lr, replicas)


def _host_descriptors(w: Weights, masters: list, lr: float, replicas: int) -> WireAdam:
    """背景：独立核验用主机张量模拟地址表。前因：通用构造器只接受CUDA张量。
    过程：用规范复制规则与旧NumPy视图生成相同的八字描述符。后果：本模块的分配器与绑定均可替换。"""
    lib = ct.CDLL(str(CACHE / "optim_b300.so"))
    ptr = ct.c_void_p
    lib.pack.argtypes = [ptr, ct.c_int, ptr]
    lib.check_grad.argtypes = [ptr, ptr, ct.c_int, ptr, ptr, ptr, ptr]
    lib.update_wire.argtypes = [ptr, ptr, ct.c_int, ct.c_float, ct.c_float, ptr]
    params, moments = list(w.items()), []
    host = torch.empty((len(params), 8), dtype=torch.int64, pin_memory=True)  # [P,U | 573或533,8 | int64 | 连续描述符]
    rows = host.numpy()
    groups = [[], []]
    sizes = []
    begin = 0
    for i, spec in enumerate(optimizer.param_specs(w, masters, replicas)):
        p, m = spec.wire, spec.master
        n = p.numel()
        if spec.bucket is not None:
            groups[spec.bucket].append(i)
        a, b = torch.zeros_like(m), torch.zeros_like(m)
        moments.append((a, b))
        mode = spec.grad_mode | (int(spec.scale == 0.25) << 32)
        rows[i] = (p.data_ptr(), m.data_ptr(), a.data_ptr(), b.data_ptr(), 0, 0, n | (begin << 32), mode)
        sizes.append((n + TILE - 1) // TILE)
        begin += sizes[-1]
    assert list(map(len, groups)) == [171, 20], "TP4与KV2复制参数数量错误"
    buckets = []
    for indices in groups:
        size = sum(masters[i].numel() for i in indices)
        bucket = torch.empty(size, device="cuda", dtype=torch.float32)  # [N | 21146368或10485760 | fp32 | 分组拼接]
        buckets.append(bucket)
        offset = 0
        for i in indices:
            assert offset % 8 == 0, "桶内梯度未对齐32字节"
            rows[i, 5] = bucket.data_ptr() + 4 * offset
            offset += masters[i].numel()
    ids = np.repeat(np.arange(len(w), dtype=np.int32), sizes)  # [D | 530000以上 | int32 | 分块序]
    return WireAdam(lib, params, masters, moments, buckets, host, torch.empty_like(host, device="cuda"),
                    torch.from_numpy(ids).cuda(), torch.empty(BLOCKS, device="cuda"),
                    torch.zeros(1, device="cuda", dtype=torch.int32), torch.empty(2, device="cuda"), lr)


def pack_wire(opt: WireAdam, group: dist.ProcessGroup, pair: dist.ProcessGroup, dw: torch.Tensor, stream: int) -> None:
    """背景：两种拓扑的TP4与KV2梯度语义相同。前因：融合更新优先读取FP32桶。
    过程：校验梯度并上传地址，按表设置的平均或求和规则归约两个桶。
    后果：后续跨副本同步和裁剪可以直接修改更新核的输入。
    """
    if opt.specs:
        grads = [dw if name == HEAD else p.grad for name, p in opt.params]
        optim.pack_gradients(opt, grads, (group, pair))
        return
    rows = opt.host.numpy()
    for i, (name, p) in enumerate(opt.params):
        g = dw if name == HEAD else p.grad
        assert g is not None and g.shape == p.shape and g.is_contiguous(), f"{name}缺少连续梯度"
        assert g.dtype == (torch.float32 if name == HEAD else p.dtype) and g.device == p.device, "梯度精度或设备不符"
        addr = g.data_ptr()
        assert p.numel() == 8 or addr % 32 == 0, f"{name}梯度未对齐32字节"
        rows[i, 4] = addr
    opt.table.copy_(opt.host, non_blocking=True)
    packed = opt.lib.pack(opt.table.data_ptr(), len(opt.params), stream)
    assert packed == 0, "复制梯度打包失败"
    dist.all_reduce(opt.buckets[0], group=group)
    dist.all_reduce(opt.buckets[1], group=pair)


@torch.no_grad()
def apply_wire(opt: WireAdam, group: dist.ProcessGroup, pair: dist.ProcessGroup,
               dw: torch.Tensor, trace: bool = False, grad_clip: float = 0.0) -> tuple[float, float]:
    """背景：独立头梯度已在分块交叉熵中按FP32累加，512份BF16梯度保持原精度。
    前因：裸指针不延长张量生存期，错误梯度也不能污染两个动量和IPC区。
    过程：保留梯度到发射完毕，先交换两个桶，再用一次标量通信核验各卡平方和。
    后果：只有通过检查的批次才推进步号，返回分片范数和与全组平方和开方。
    """
    if trace:
        torch.cuda.nvtx.range_push("P3")
    stream = torch.cuda.current_stream().cuda_stream
    table, ids, n = opt.table.data_ptr(), opt.ids.data_ptr(), opt.ids.numel()
    pack_wire(opt, group, pair, dw, stream)
    status = opt.lib.check_grad(table, ids, n, opt.scratch.data_ptr(), opt.flag.data_ptr(), opt.sums.data_ptr(), stream)
    assert status == 0, "分片平方和归约失败"
    dist.all_reduce(opt.sums, group=group)
    square, norm = opt.sums.tolist()
    assert math.isfinite(square) and square > 0, "分片梯度非有限或全部为0，禁止写入动量和权重"
    global_l2 = math.sqrt(square)
    if grad_clip:
        # 更新核优先读两个FP32桶，只有不入桶的参数才读原梯度。
        grads = [(dw if name == HEAD else p.grad, 1) for name, p in opt.params if copies(name, False) == 1]
        grads.extend([(opt.buckets[0], 4), (opt.buckets[1], 2)])
        global_l2 = clip_gradients(grads, group, grad_clip)
    if trace:
        torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push("P4")
    step = opt.step + 1
    if opt.specs:
        optim.step_wire(opt)
    elif opt.ranges is None:
        status = opt.lib.update_wire(table, ids, n, opt.lr, step, stream)
        assert status == 0, "AdamW融合写回失败"
    else:
        current = torch.cuda.current_stream()
        work = opt.ranges.worklist.data_ptr()
        for chunk, (start, count) in enumerate(opt.ranges.spans):
            status = opt.lib.update_wire_range(table, work, start, count, opt.lr, step, stream)
            assert status == 0, f"第{chunk}段AdamW写回失败"
            opt.ranges.ready(chunk, current)
        # 六段裸指针的梯度只由训练流读取，侧流此后只读常驻权重。
        current.synchronize()
    opt.step = step
    for _, p in opt.params:
        p.grad = None
    if trace:
        torch.cuda.nvtx.range_pop()
    return norm, global_l2
