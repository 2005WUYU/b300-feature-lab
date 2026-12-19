"""【建议Review阅读顺序第2/2步】独立验证词表头、Adam描述符、通信和短因果注意力。
背景：单卡无需进程组，多卡必须以子组内部编号分片。
前因：只对照同源策略公式无法发现单边裁剪与温度缩放的错误。
过程：用高精度可微目标和完整词表求导，并逐字节核验优化器描述符。
后果：CPU可先验证数学与布局，设备模式再验证原生计算和集合通信。

Run with --cpu-only or --gpu and optionally --out-json PATH.
For TP2 and TP4 including nonzero-rank subgroups use torchrun --nproc-per-node=8.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import unittest

import torch
import torch.distributed as dist
import torch.nn.functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from b300_ops import ParamSpec, VocabSpec, grpo_head

T = torch.Tensor
VOCABS = (32000, 128256, 151936, 248320)
TAILS = (2047, 2048, 2049)
TEMPS = (1.0, 0.9, 0.5)
# 每项为重要性校正、冻结、下侧宽度、上侧宽度。
POLICIES = ((False, False, 0., 0.), (True, False, 0., 0.), (True, True, 0., 0.),
            (True, True, 0.13, 0.25), (True, False, 0., 0.2), (True, True, 0., 0.2),
            (False, False, 0.1, 0.))
ABI = struct.Struct("<6Q4i")
CPU_CASES = [(v, 13, TEMPS[i % 3], POLICIES[i + 2]) for i, v in enumerate(VOCABS)]
CPU_CASES.extend((68, r, t, POLICIES[4]) for r, t in zip(TAILS, TEMPS, strict=True))


def objective(pi: T, rollout: T, adv: T, tis: bool, old: T | None, low: float, high: float) -> T:
    """背景：比率损失和对数损失有不同导数。
    前因：校正系数不能再对当前概率求导。
    过程：直接构建逐词收益的两个分支，裁剪后选择较小的有符号收益。
    后果：自动微分独立决定哪些位置的梯度为零。
    """
    if old is None and not (low or high):
        correction = (pi.detach() - rollout).exp().clamp(0.5, 2) if tis else 1
        return pi * adv * correction
    if tis and old is not None:
        adv = adv * (old - rollout).exp().clamp(0.5, 2)
    r = (pi - (rollout if old is None else old)).exp()
    raw = r * adv
    return torch.minimum(raw, r.clamp(1 - low, 1 + high) * adv) if low or high else raw


def test_policy() -> None:
    """背景：高侧独立启用时下界为一，比值等于一时仍应保留导数。
    前因：只测对称裁剪或正优势无法区分分支。
    过程：混合符号、零优势、比值两端和冻结漂移，比较FP64目标、梯度及计数。
    后果：单侧裁剪、温度和分母错误可在CPU直接复现。
    """
    adv = torch.tensor([1., -2., 0., 3., -1., 1., -1., 2., -1.])
    pi = torch.tensor([0.6, 0.6, 0.6, 0., 0., -0.6, -0.6, 0.04, -0.04])
    baseline = torch.zeros_like(pi)
    for (tis, frozen, low, high), temp in itertools.product(POLICIES, TEMPS):
        old = baseline if frozen else None
        rollout = torch.linspace(-1.5, 1.5, len(pi)) if frozen else baseline
        x = pi.double().requires_grad_()
        gain = objective(x, rollout.double(), adv.double(), tis, old, low, high)
        grad, = torch.autograd.grad(gain.sum(), x)
        actual = grpo_head.policy_weight(pi, rollout, adv, 37, tis, temp, old, low, high)
        torch.testing.assert_close(actual.double(), grad / (37 * temp), atol=2e-8, rtol=2e-6)
        metrics = grpo_head.policy_metrics(pi, rollout, adv, tis, old, low, high)
        assert math.isclose(metrics["loss"], -gain.detach().mean().item(), abs_tol=2e-6), metrics
        active = bool(frozen or low or high)
        assert grpo_head.ppo_active(low, high, old) == active, (low, high, old)
        if active:
            assert metrics["ppo_active"] == grad.count_nonzero().item(), metrics
            assert metrics["ppo_clipped"] == ((grad == 0) & (adv != 0)).sum().item(), metrics
    for args in ((0., 0., 0.), (float("nan"), 0., 0.), (1., -1., 0.), (1., 0., float("inf"))):
        with unittest.TestCase().assertRaises(ValueError):
            grpo_head.validate_policy(*args)


def head_case(vocab: int, rows: int, temperature: float, policy: tuple, gpu: bool,
              group: dist.ProcessGroup | None) -> dict:
    """背景：每卡只持有部分词表，标签可能在其他卡或块尾。
    前因：按全局卡号分片或按块长归一会得到错误梯度。
    过程：在每卡独立构造同一个完整FP32投影并自动微分，截取本地权重梯度。
    后果：同时覆盖冻结概率、训练概率、隐藏归约和分片权重梯度。
    """
    torch.manual_seed(vocab + rows)
    device = "cuda" if gpu else "cpu"
    width = 64 if gpu else 8
    size, rank = (1, 0) if group is None else (group.size(), group.rank())
    spec = VocabSpec(vocab, group)
    shard = slice(rank * (vocab // size), (rank + 1) * (vocab // size))
    x = torch.randn(rows, width, device=device).bfloat16()
    w = (torch.randn(vocab, width, device=device) / math.sqrt(width)).bfloat16()
    labels = torch.arange(rows, device=device) * (vocab - 1) // (rows - 1)
    hidden, weight = x.float().requires_grad_(), w.float().requires_grad_()
    logits = F.linear(hidden, weight) / temperature
    pi = logits.log_softmax(-1).gather(1, labels[:, None])[:, 0]
    tis, frozen, low, high = policy
    diff = pi.new_tensor([0.4, -0.6, 0.08, -0.07, 0.9]).repeat(rows // 5 + 1)[:rows]
    old = pi.detach() - diff if frozen else None
    rollout = pi.detach() - diff if old is None else old + diff.flip(0) * 2
    adv = (torch.arange(rows, device=device) % 7 - 3).float()
    total = rows + 23
    loss = -objective(pi, rollout, adv, tis, old, low, high).sum() / total
    dx, dw = torch.autograd.grad(loss, (hidden, weight))
    del logits
    select = grpo_head.selected_logpi if gpu else grpo_head.selected_logpi_ref
    train = grpo_head.policy_head_fast if gpu else grpo_head.policy_head_ref
    local = w[shard]
    fixed = select(x, local, labels, spec, temperature)
    logp, gx, gw = train(x, local, labels, rollout, adv, spec, tis, total, temperature, old, low, high)
    torch.testing.assert_close(fixed, pi.detach(), rtol=1e-6, atol=2e-5)
    torch.testing.assert_close(logp, fixed, rtol=0, atol=0)
    errors = {}
    for key, got, want in (("dx", gx, dx), ("dw", gw, dw[shard])):
        assert got.shape == want.shape and got.dtype == torch.float32, (key, got.shape)
        rel = ((got - want).norm() / want.norm().clamp_min(1e-20)).item()
        assert rel < 0.007, (key, size, vocab, rows, temperature, policy, rel)
        errors[key] = rel
    return dict(tp=size, vocab=vocab, rows=rows, temperature=temperature, policy=policy, rel_l2=errors,
                logp_max_error=(logp - pi.detach()).abs().max().item())


def test_tp1() -> None:
    """背景：CPU张量头也支持单片词表。前因：单卡意外发起集合通信会要求世界组。
    过程：大词表用短批，小词表遍历实际分块边界。后果：CPU测试不分配巨型分数矩阵。"""
    torch.set_num_threads(4)
    assert not dist.is_initialized(), "TP1 must precede process group initialization"
    for case in CPU_CASES:
        head_case(*case, False, None)


def test_descriptor_abi() -> None:
    """背景：主机表混合指针、元素数、工作表偏移和两个精度标志。
    前因：同为64字节的结构也可能交换字段。
    过程：逐个核对原生偏移声明，用高位非零的样本比较整行字节。
    后果：CPU检查覆盖尾部四个整数的字节序和位置。
    """
    from b300_ops import optim
    native = Path(optim.__file__).with_name("optim_b300.cu").read_text()
    native = "".join(c for c in native if not c.isspace())
    assert ABI.size == 64 and "static_assert(sizeof(Param)==64)" in native, "Param size changed"
    names = ("wire", "master", "first", "second", "grad", "bucket", "size", "begin", "fp32", "average")
    for name, offset in zip(names, (0, 8, 16, 24, 32, 40, 48, 52, 56, 60), strict=True):
        assert f"static_assert(offsetof(Param,{name})=={offset})" in native, (name, offset)
    ptrs = [0xABC00000100 + i * 32 for i in range(6)]
    for mode in (0, 1, 2):
        wire = torch.zeros(16389, dtype=torch.float32 if mode == 1 else torch.bfloat16)
        spec = ParamSpec(wire, torch.zeros(16389), mode, 0, 0.375, 3)
        optim._check_spec(spec, wire.device, True)
        with unittest.TestCase().assertRaises(ValueError):
            optim._check_spec(spec, wire.device, False)
        row = torch.tensor([*ptrs, (37 << 32) + 16389, (1 << 32) + mode], dtype=torch.int64)
        raw = row.view(torch.uint8)  # [bytes | 64 | u8 | 逐字节检查主机行]
        assert bytes(raw.tolist()) == ABI.pack(*ptrs, 16389, 37, mode, 1), mode


def check_table(opt: object, grads: list[T], expected: list[T]) -> None:
    """背景：设备表每步更新梯度地址。前因：只看首行无法发现分块偏移和桶内对齐错误。
    过程：从真实张量首地址和独立计算的块号重建每行，检查拼接区的精确缩放值。
    后果：未入桶项、短尾和多块张量均按描述符顺序验证。
    """
    assert torch.equal(opt.table.cpu(), opt.host), "device descriptor differs from host"
    begin, offsets, tiles = 0, [0] * len(opt.buckets), []
    for i, (s, g, want) in enumerate(zip(opt.specs, grads, expected, strict=True)):
        n, bucket = s.wire.numel(), s.bucket
        addr = 0
        if bucket is not None:
            offset = offsets[bucket]
            if n >= 16:
                offset += -offset % 8
            region = opt.buckets[bucket][offset:offset + n]
            addr = region.data_ptr()
            torch.testing.assert_close(region, want, rtol=0, atol=0)
            offsets[bucket] = offset + n
        ptrs = [p.data_ptr() for p in (s.wire, s.master, *opt.moments[i], g)]
        expected_bytes = ABI.pack(*ptrs, addr, n, begin, s.grad_mode, int(bucket is not None and s.scale == 0.25))
        raw = opt.host[i].view(torch.uint8)  # [bytes | 64 | u8 | 描述符原始内存]
        assert bytes(raw.tolist()) == expected_bytes, (i, n, s.grad_mode)
        count = (n + 16383) // 16384
        tiles.extend([i] * count)
        begin += count
    assert opt.ids.tolist() == tiles, "Adam worklist missed a partial tile"


def check_optimizer(scaled: bool) -> None:
    """背景：三个梯度模式和两个复制桶可以任意交错。
    前因：重复乘旧平均系数、错误处理未入桶参数或四舍五入主权重都会改变第二步。
    过程：两次提供新梯度，比较打包、平方和、FP64偏差校正、动量与导出权重。
    后果：每步都能定位错误的梯度来源和精度。
    """
    from b300_ops import optim
    specs = []
    scales = (0.25, 1.75, -0.3, 0.0, 1 / 3, 0.625, 2.0)
    for i, n in enumerate((7, 16, 16389, 1, 31, 4097, 33)):
        m = torch.randn(n, device="cuda")
        wire = m.clone() if i % 3 == 1 else m.bfloat16()
        scale = scales[i] if scaled else (0.25 if i % 2 == 0 else 1.)
        specs.append(ParamSpec(wire, m, i % 3, None if i in (5, 6) else i % 2, scale, 4))
    lr = 0.0007
    opt = optim.build_wire_adam(specs, lr, [None, None], use_scaled_pack=scaled)
    reference = [(s.master.double(), torch.zeros_like(s.master.double()), torch.zeros_like(s.master.double()))
                 for s in specs]
    for step in (1, 2):
        grads = [torch.randn_like(s.wire, dtype=torch.float32 if s.grad_mode else torch.bfloat16) for s in specs]
        expected = [g.float() * (s.scale if s.bucket is not None else 1.) for s, g in zip(specs, grads, strict=True)]
        optim.pack_gradients(opt, grads)
        check_table(opt, grads, expected)
        sums = optim.check_gradients(opt)
        square = sum(g.double().square().sum().item() for g in expected)
        assert all(math.isclose(g, math.sqrt(square), rel_tol=2e-5) for g in sums), (sums, square)
        if step == 2:
            optim.bind_ranges(opt, [[5, 2, 3], [0, 4, 1, 6]])
        optim.step_wire(opt)
        assert opt.step == step, "optimizer progress lost"
        for i, (w, a, b) in enumerate(reference):
            g = expected[i].double()
            a.mul_(0.9).add_(g, alpha=0.1)
            b.mul_(0.999).addcmul_(g, g, value=0.001)
            w.sub_(lr * (a / (1 - 0.9**step)) / ((b / (1 - 0.999**step)).sqrt() + 1e-8))
            torch.testing.assert_close(specs[i].master, w.float(), rtol=2e-6, atol=3e-7)
            torch.testing.assert_close(opt.moments[i][0], a.float(), rtol=2e-6, atol=1e-7)
            torch.testing.assert_close(opt.moments[i][1], b.float(), rtol=3e-5, atol=1e-9)
            assert torch.equal(specs[i].wire, specs[i].master.to(specs[i].wire.dtype)), i


def test_comm(device: str = "cpu") -> None:
    """背景：支持资格按元素总量而非隐藏宽度计算。
    前因：不支持的尺寸不能分配对称页或进入错误的通信域。
    过程：核验单卡同址、任意行宽、容量上界、通道尾部与缩放幅度。
    后果：未初始化分布式环境时也能检查通信决策。"""
    from b300_ops import comm
    from b300_ops.comm.train_ar import create_train_ar, reduction_units
    x = torch.randn(5, 2176, requires_grad=True, device=device)
    pool = create_train_ar(None, "direct")
    for reverse in (False, True):
        assert comm.exchange(x, None, reverse) is x and pool.exchange(x, reverse) is x, "TP1 cloned input"
        assert comm.tp4_multimem_sum(x, None, reverse) is x, "TP1 attempted multimem"
    assert not pool.ensure(512 * 512) and pool.reduce_tensor(x) is x, "TP1 allocated reduction pool"
    assert reduction_units(512 * 512) == 128 and reduction_units(128 * 4096) == 256, "unit mismatch"
    for n in (0, 1, 124 * 2048, 128 * 2048 + 1, 132 * 2048, 384 * 2048):
        assert reduction_units(n, 256 * 2048) is None, (n, "unsupported reduction accepted")
    comm.validate_fp8_scales([0.25] * 4, 112.)
    for scales, peak in (([1.] * 4, 113.), ([1., 2., 1., 1.], 1.), ([0.] * 4, 1.)):
        with unittest.TestCase().assertRaises(ValueError):
            comm.validate_fp8_scales(scales, peak)


def collectives(group: dist.ProcessGroup, gpu: bool) -> dict:
    """背景：双卡和不整齐宽度应回退标准归约。前因：认证只对具体长度有效。
    过程：在独立子组对两种输入与标准归约逐位比较。后果：报告实际认证和回退次数。"""
    from b300_ops.comm.train_ar import create_train_ar
    pool = create_train_ar(group, "direct", max_elements=512 * 512 if gpu else 2048)
    for shape in ((512, 512), (3, 2176)):
        x = torch.randn(shape, device="cuda" if gpu else "cpu", dtype=torch.bfloat16) + group.rank()
        ref = x.clone()
        dist.all_reduce(ref, group=group)
        y = pool.exchange(x)
        assert torch.equal(y, ref), (group.size(), shape)
        if not gpu or group.size() != 4 or shape[0] == 3:
            assert not pool.ensure(x.numel()) and y.data_ptr() != x.data_ptr(), "expected standard reduction"
    return dict(tp=group.size(), certified=len(pool.certified), fallback=2 - len(pool.certified))


@torch.no_grad()
def attention(gpu: bool) -> list[dict]:
    """背景：短因果预填的两种头宽都包含不完整尾块。前因：共享键值头容易分组错误。
    过程：用显式重复键值的FP32因果SDPA对照各个可用模式。
    后果：报告每项相对误差并单独检查首词因果边界。"""
    from b300_ops.attention import MODES, tmem_attention
    results = []
    for d, t in itertools.product((128, 256), (2, 65, 129, 256) if gpu else (17,)):
        q, k, v = [torch.randn(2, t, h, d, device="cuda" if gpu else "cpu",
                               dtype=torch.bfloat16).movedim(1, 2) for h in (4, 2, 2)]
        expanded = [p.float().repeat_interleave(2, dim=1) for p in (k, v)]
        ref = F.scaled_dot_product_attention(q.float(), *expanded, is_causal=True)
        for mode in MODES if gpu else ("sdpa",):
            out = tmem_attention(q, k, v, mode=mode)
            rel = ((out.float() - ref).norm() / ref.norm()).item()
            assert rel < 0.012 and torch.equal(out[:, :, 0], ref[:, :, 0].bfloat16()), (mode, d, t, rel)
            results.append(dict(mode=mode, head_dim=d, tokens=t, rel_l2=rel))
    return results


def main() -> None:
    """背景：设备验收需要先证明单卡直通，再初始化多卡进程组。
    前因：默认世界组会掩盖分片偏移错误。
    过程：遍历各组的词表、温度、块边界和策略，零号进程输出报告。
    后果：单进程报告只列出实际执行过的规模。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-only", action="store_true")
    mode.add_argument("--gpu", action="store_true")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if args.gpu:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    start = time.perf_counter()
    test_policy()
    test_descriptor_abi()
    test_comm("cuda" if args.gpu else "cpu")
    report = dict(gpu=args.gpu, world=world, policy_cases=len(POLICIES) * 3, descriptor_bytes=ABI.size,
                  attention=attention(args.gpu), heads=[], collectives=[], adam_steps=0)
    assert not dist.is_initialized(), "TP1 must precede process group initialization"
    if args.gpu:
        for scaled in (True, False):
            check_optimizer(scaled)
            report["adam_steps"] += 2
    for size in (1, 2, 4):
        if world % size:
            continue
        group = None
        if size > 1:
            if not dist.is_initialized():
                dist.init_process_group("nccl" if args.gpu else "gloo")
            for base in range(0, world, size):
                members = list(range(base, base + size))
                candidate = dist.new_group(members)
                if dist.get_rank() in members:
                    group = candidate
            report["collectives"].append(collectives(group, args.gpu))
        cases = itertools.product(VOCABS, TAILS, TEMPS, POLICIES) if args.gpu else CPU_CASES
        for vocab, rows, temp, policy in cases:
            report["heads"].append(head_case(vocab, rows, temp, policy, args.gpu, group))
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    report["elapsed_s"] = time.perf_counter() - start
    if int(os.environ.get("RANK", "0")) == 0:
        data = json.dumps(report, indent=2, allow_nan=False)
        if args.out_json:
            args.out_json.write_text(data + "\n")
        print(data)


if __name__ == "__main__":
    main()
