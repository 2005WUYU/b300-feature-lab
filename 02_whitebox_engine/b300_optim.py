"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：35B的573个参数分片只有191个需要副本通信。
前因：复制的归一化参数可能只有局部贡献，也可能已经看见完整损失。
过程：按通信组和梯度语义建表，更新时只替换梯度地址，直接写回原分片。
后果：主权重和动量始终为FP32，只有输出头与两个小桶需要额外FP32梯度。
"""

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


def wire_adam(w: Weights, masters: list, lr: float, replicas: int = 4) -> WireAdam:
    """背景：一组64个专家的上投影含134217728个元素，对应8192个分块。
    前因：逐步遍历每个分块或每个参数单独发射都会增加主机开销。
    过程：一次性生成设备分块索引与573条64字节描述符，保留两个连续梯度区。
    后果：只有反传后重新分配的梯度地址需要逐步更新。
    """
    assert replicas in (1, 4), "只支持独立单卡对照与四卡实测"
    assert torch.cuda.get_device_capability() == (10, 3), "融合更新只编译了B300机器码"
    assert len(w) == len(masters) == 573 and w[HEAD] is not w["embed_tokens.weight"], "只接受35B独立输出头"
    lib = ct.CDLL(str(Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "optim_b300.so"))
    ptr = ct.c_void_p
    lib.pack.argtypes = [ptr, ct.c_int, ptr]
    lib.check_grad.argtypes = [ptr, ptr, ct.c_int, ptr, ptr, ptr, ptr]
    lib.update_wire.argtypes = [ptr, ptr, ct.c_int, ct.c_float, ct.c_float, ptr]
    params, moments = list(w.items()), []
    host = torch.empty((len(params), 8), dtype=torch.int64, pin_memory=True)  # [P,U | 573,8 | int64 | 连续描述符]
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
    rows = opt.host.numpy()
    for i, (name, p) in enumerate(opt.params):
        g = dw if name == HEAD else p.grad
        assert g is not None and g.shape == p.shape and g.is_contiguous(), f"{name}缺少连续梯度"
        assert g.dtype == (torch.float32 if name == HEAD else p.dtype) and g.device == p.device, "梯度精度或设备不符"
        addr = g.data_ptr()
        assert p.numel() == 8 or addr % 32 == 0, f"{name}梯度未对齐32字节"
        rows[i, 4] = addr
    opt.table.copy_(opt.host, non_blocking=True)
    packed = opt.lib.pack(table, len(opt.params), stream)
    assert packed == 0, "复制梯度打包失败"
    dist.all_reduce(opt.buckets[0], group=group)
    dist.all_reduce(opt.buckets[1], group=pair)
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
    status = opt.lib.update_wire(table, ids, n, opt.lr, step, stream)
    assert status == 0, "AdamW融合写回失败"
    opt.step = step
    for _, p in opt.params:
        p.grad = None
    if trace:
        torch.cuda.nvtx.range_pop()
    return norm, global_l2
