"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：35B的573个参数分片只有191个需要副本通信。
前因：复制的归一化参数可能只有局部贡献，也可能已经看见完整损失。
过程：按通信组和梯度语义建表，更新时只替换梯度地址，直接写回原分片。
后果：主权重和动量始终为FP32，只有输出头与两个小桶需要额外FP32梯度。
"""

from collections.abc import Callable
import ctypes as ct
from dataclasses import dataclass
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from b300_rl import clip_gradients
from b300_tp import KV, PER_HEAD, REPLICATED, Weights, copies
from prepare_assets import LAB

HEAD = "lm_head.weight"
TILE, BLOCKS = 16384, 2368


@dataclass(frozen=True)
class WireRanges:
    """背景：P4顺序按压缩分片划分。前因：原块号还供P3定序归约。
    过程：另存只读二元组、六段起点和长度及段尾通知。后果：默认路径无需加载新符号。
    """
    worklist: torch.Tensor
    spans: tuple[tuple[int, int], ...]
    ready: Callable[[int, torch.cuda.Stream], None]


@dataclass
class WireAdam:
    """背景：融合更新复用设备参数表。前因：跳步时动量与步号均应保持不变。
    过程：一起保存持久主权重、梯度桶及学习率。后果：每次有效更新只推进一步。
    """
    lib: ct.CDLL
    params: list
    masters: list
    moments: list
    buckets: list
    host: torch.Tensor
    table: torch.Tensor
    ids: torch.Tensor
    scratch: torch.Tensor
    flag: torch.Tensor
    sums: torch.Tensor
    lr: float
    step: int = 0
    ranges: WireRanges | None = None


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
    lib = ct.CDLL(str(Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "optim_b300.so"))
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
    for i, ((name, p), m) in enumerate(zip(params, masters, strict=True)):
        n = p.numel()
        assert n % 16 == 0 or n == 8, "只允许8个元素的短尾偏置"
        assert p.dtype in (torch.float32, torch.bfloat16) and m.dtype == torch.float32, "模型或主权重精度错误"
        assert p.is_contiguous() and m.is_contiguous() and p.shape == m.shape, "参数布局必须一致"
        assert (n == 8 or not p.data_ptr() % 32) and not m.data_ptr() % 32, "完整向量须满足32字节对齐"
        mean = name == "norm.weight" or name.endswith(REPLICATED)
        if mean or name.endswith(PER_HEAD + (".mlp.gate.weight",)):
            groups[0].append(i)
        elif name.endswith(KV):
            groups[1].append(i)
        a, b = torch.zeros_like(m), torch.zeros_like(m)  # [E,N,K | 64,1024,2048 | fp32 | 跟随主权重]
        moments.append((a, b))
        mode = 2 if name == HEAD else int(p.dtype == torch.float32)
        rows[i] = (p.data_ptr(), m.data_ptr(), a.data_ptr(), b.data_ptr(), 0, 0, n + (begin << 32), mode + ((mean and replicas == 4) << 32))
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
    if opt.ranges is None:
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
