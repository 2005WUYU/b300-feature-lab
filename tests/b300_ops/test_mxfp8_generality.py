"""【建议Review阅读顺序第1/2步】以独立逐专家自动微分验证路由训练和工作区生命周期。
背景：本地专家数、槽数及投影宽度均随模型变化。
前因：共用生产逆表或量化代码的对照可能重复同一错误。
过程：直接按原始专家号取词，逐专家求导，分块统计与原生结果的误差。
后果：大形状无需同时保留整套FP32权重和梯度。

Use --quick for smoke coverage or --full for B300 qualification. Both accept --out-json PATH.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import itertools
import json
import math
from pathlib import Path
import sys
import time
import unittest

import torch
import torch.nn.functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from b300_ops import ExpertWeights, Mxfp8MoESpec
from b300_ops.mxfp8_moe import (Mxfp8Context, Mxfp8RoutedInPlaceFn, mxfp8_moe_apply,
                               mxfp8_moe_vjp, select_recipes)
from b300_ops.routing import build_layout, merge_by_row, undispatch

T = torch.Tensor
SHAPES = ((2048, 512, 64, 8), (7168, 2048, 64, 8), (4096, 1536, 32, 8), (4096, 14336, 8, 2),
          (2176, 640, 17, 3), (2048, 512, 128, 4), (1024, 128, 1, 1), (2064, 528, 7, 3))
NAMES = ("y", "dx", "dprob", "dw_gate_up", "dw_down", "dextra")
BOUNDARIES = (127, 128, 129, 255, 256, 257)


def reference(ids: T, x: T, prob: T, up: T, down: T, extra: T, dy: T) -> tuple[T, ...]:
    """背景：同一词的多个槽可能落在本地或远端。
    前因：巨型权重若整体升精度并反传会保留多套完整副本。
    过程：逐专家独立构建FP32计算图，概率也参与求导，按原始词号相加。
    后果：空专家和远端槽梯度严格为零，旁路导数直接等于上游。
    """
    y, dx = extra.detach().float().clone(), torch.zeros_like(x, dtype=torch.float32)
    dp = torch.zeros_like(prob, dtype=torch.float32)
    du, dd = torch.zeros_like(up), torch.zeros_like(down)
    for expert in range(len(up)):
        row, slot = torch.where(ids == expert)
        if not len(row):
            continue
        values = (x[row], prob[row, slot], up[expert], down[expert])
        a, p, u, d = [t.detach().float().requires_grad_() for t in values]
        gate, value = F.linear(a, u).chunk(2, dim=-1)
        output = p[:, None] * F.linear(F.silu(gate) * value, d)
        da, ds, gu, gd = torch.autograd.grad(output, (a, p, u, d), dy[row].float())
        y.index_add_(0, row, output.detach())
        dx.index_add_(0, row, da)
        dp[row, slot] = ds
        du[expert].copy_(gu)
        dd[expert].copy_(gd)
    return y, dx, dp, du, dd, dy


def compare(actual: tuple[T, ...], expected: tuple[T, ...], limit: float) -> dict:
    """背景：部分路由会产生全零梯度。
    前因：零向量余弦无定义，整张量升精度又会抬高峰值显存。
    过程：分段计算两范数、内积和差的平方和，全零参考单独检查。
    后果：逐项记录余弦与相对误差，旁路必须精确相等。
    """
    result = {}
    for name, got, want in zip(NAMES, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == torch.bfloat16, (name, got.shape, got.dtype)
        stats = torch.zeros(4, device=got.device, dtype=torch.float64)
        for begin in range(0, got.numel(), 1 << 22):
            part = slice(begin, begin + (1 << 22))
            a, b = got.detach().ravel()[part].float(), want.ravel()[part].float()
            stats += torch.stack((a @ a, b @ b, a @ b, (a - b).square().sum()))
        aa, bb, ab, diff = stats.tolist()
        assert all(map(math.isfinite, (aa, bb, ab, diff))), (name, stats)
        if bb == 0 or name == "dextra":
            assert diff == 0, (name, diff)
        cos = ab / math.sqrt(aa * bb) if aa and bb else float(aa == bb)
        rel = math.sqrt(diff / bb) if bb else 0.
        result[name] = dict(cosine=cos, rel_l2=rel)
        assert cos >= 1 - limit**2 / 2 and rel <= limit, (name, result[name], limit)
    return result


class Case:
    """保存一次调用的原始槽、布局与输入，便于切换执行策略而保持数据不变。"""

    def __init__(self, spec: Mxfp8MoESpec, tokens: int, device: str, route: str = "local",
                 weights: ExpertWeights | None = None) -> None:
        """背景：常规、单热和全远端路由应使用相同输入契约。
        前因：均匀小批无法暴露单行尾块或扩容覆盖的错误。
        过程：循环分配本地专家，按场景替换为远端或单个本地槽。
        后果：有效面板数可从每个专家的真实行数独立推导。
        """
        self.spec, self.route = spec, route
        h, i, e, k = spec.hidden_size, spec.intermediate_size, spec.local_experts, spec.top_k
        self.shape = (h, i, e, k)
        self.ids = (torch.arange(tokens * k, device=device) % e).unflatten(0, (tokens, k))  # [T,k | 128,8 | i64 | 槽序]
        if route in ("remote", "hot"):
            self.ids.fill_(e + 1)
            if route == "hot":
                self.ids[:, -1] = e - 1
        self.layout = build_layout(self.ids, e, 0)
        counts = torch.bincount(self.ids.ravel(), minlength=e)[:e]
        self.blocks = int(((counts + 127) // 128).sum())
        if weights is None:
            up = torch.empty(e, 2 * i, h, device=device, dtype=torch.bfloat16).normal_(std=h**-0.5)
            down = torch.empty(e, h, i, device=device, dtype=torch.bfloat16).normal_(std=i**-0.5)
            weights = ExpertWeights(up, down)
        self.weights = weights
        self.x = torch.randn(tokens, h, device=device, dtype=torch.bfloat16)
        self.prob = torch.randn(tokens, k, device=device).softmax(1).bfloat16()
        self.extra, self.dy = torch.randn_like(self.x) * 0.02, torch.randn_like(self.x)
        self.inputs = (self.x, self.prob, weights.gate_up, weights.down, self.extra)
        for operand in self.inputs:
            operand.requires_grad_()

    def oracle(self) -> tuple[T, ...]:
        """背景：对照只读原始槽号。前因：传入生产布局会掩盖错排。
        过程：独立执行逐专家求导。后果：返回输出及五项梯度。"""
        return reference(self.ids, *self.inputs, self.dy)

    def apply(self, seed: int = 43, context: Mxfp8Context | None = None) -> tuple[T, ...]:
        """背景：公开算子需要支持普通张量求导。前因：仅测便利接口可能遗漏梯度顺序。
        过程：执行公开前向并一次取齐五个导数。后果：不改写叶子梯度。"""
        y = mxfp8_moe_apply(*self.inputs[:4], self.layout, self.spec, self.extra, seed, context)
        return y.detach(), *torch.autograd.grad(y, self.inputs, self.dy)

    def measure(self, repeat: int) -> dict:
        """背景：编译与稳态执行的耗时不同。前因：异步提交时主机计时可能提前结束。
        过程：同步后逐次计时，另行计算参考值，记录配方和最大分配量。
        后果：报告区分首次与重复调用，非预期回退立即失败。
        """
        ctx = Mxfp8Context(self.spec, device=self.x.device)
        fallback = self.shape == SHAPES[-1]
        assert ctx.backend == ("bf16" if fallback else "mxfp8"), ctx.backend
        if self.x.is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        times = []
        for step in range(repeat):
            if step:
                del values
            start = time.perf_counter()
            values = self.apply(context=ctx)
            if self.x.is_cuda:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        peak = torch.cuda.max_memory_allocated() if self.x.is_cuda else 0
        assert ctx.last_recipes == select_recipes(self.spec, self.blocks), ctx.last_recipes
        quality = compare(values, self.oracle(), 0.025 if fallback else 0.15)
        return dict(shape=self.shape, route=self.route, tokens=len(self.x), blocks=self.blocks,
                    recipes=ctx.last_recipes, sr=self.spec.use_sr, save_x_panel=self.spec.save_x_panel,
                    elapsed_ms=times, peak_bytes=peak, metrics=quality, fallback_count=int(fallback) * repeat)


def routes(device: str) -> int:
    """背景：大专家数和超过一个Warp的槽数均合法。
    前因：只检查逆表往返无法发现同专家内部的乱序。
    过程：按全局槽号建立独立分组，设备上额外逐项对照加权归并和反派发。
    后果：空专家、非零分片起点和远端槽同时被覆盖。
    """
    cases = list(itertools.product((65, 127, 256), (1, 2, 3, 4, 6, 8, 16, 33)))
    for n, (e, k) in enumerate(cases):
        t = BOUNDARIES[n % len(BOUNDARIES)]
        ids = torch.randint(0, e + 22, (t, k), device=device)
        ids[0] = 0
        layout = build_layout(ids, e, 11)
        groups = [[] for _ in range(e)]
        for slot, expert in enumerate(ids.ravel().tolist()):
            if 11 <= expert < 11 + e:
                groups[expert - 11].append(slot)
        order = list(itertools.chain.from_iterable(groups))
        inverse = [-1] * (t * k)
        for i, slot in enumerate(order):
            inverse[slot] = i
        assert all(a.dtype == torch.int32 for a in (layout.order, layout.inverse, layout.ends)), (e, k)
        assert layout.order[:len(order)].tolist() == order and layout.inverse.tolist() == inverse, (e, k)
        assert layout.ends.tolist() == list(itertools.accumulate(map(len, groups))), (e, k)
        if device != "cuda":
            continue
        rows = torch.randn(len(order), 64, device=device, dtype=torch.bfloat16)
        prob = torch.randn(t, k, device=device, dtype=torch.bfloat16)
        extra = torch.randn(t, 64, device=device, dtype=torch.bfloat16)
        by_slot = layout.inverse.unflatten(0, (t, k))  # [T,k | 128,8 | i32 | 原始槽逆表]
        merged, dx = torch.zeros_like(extra).float(), torch.zeros_like(extra).float()
        by_row = by_slot.argsort(1)
        r = torch.arange(t, device=device)
        for j in range(k):
            ix = by_slot[r, by_row[:, j]]
            merged += rows[ix].float() * (prob[r, by_row[:, j]] * (ix >= 0))[:, None]
            col = by_slot[:, j]
            dx += rows[col].float() * (col >= 0)[:, None]
        y = merge_by_row(rows, layout.inverse, prob, extra)
        grad = undispatch(rows, layout.inverse, t, k)
        assert torch.equal(y, (merged + extra).bfloat16()) and torch.equal(grad, dx.bfloat16()), (e, k)
    return len(cases)


def test_recipes() -> None:
    """背景：配方取决于两个不同的矩阵宽度。前因：相同元素数不意味着可用双CTA。
    过程：核对全部形状、禁用成对路径、宽列阈值和未对齐拒绝策略。
    后果：硬件分支可在无设备时独立测试。"""
    for h, i, e, k in SHAPES[:-1]:
        spec = Mxfp8MoESpec(h, i, e, k)
        recipe = select_recipes(spec, 383, True)
        assert recipe["up_fprop_train"] == recipe["up_fprop_freeze"] == "M1-128", recipe
        assert recipe["down_fprop"] == recipe["up_dgrad"] == ("M1-128" if h % 256 else "M4-pair"), recipe
        assert recipe["dn_dgrad"] == ("M1-128" if i % 256 else "M1-256"), recipe
        assert recipe["down_wgrad"] == ("W1" if h % 256 else "W4R7"), recipe
        assert recipe["up_wgrad"] == "W4R7", recipe
        assert select_recipes(spec, 384, True)["up_wgrad"] == ("W4R7" if h % 256 else "W3R"), recipe
        assert select_recipes(replace(spec, use_m4_pair=False))["down_fprop"] == "M1-128", recipe
    with unittest.TestCase().assertRaisesRegex(ValueError, "128"):
        select_recipes(Mxfp8MoESpec(*SHAPES[-1]))


def direct_gradients(full: bool) -> dict:
    """背景：训练可能先保留小批前向，再扩容执行大批。
    前因：扩容覆盖计划或把预留梯度当作已有贡献都会污染首批结果。
    过程：逆序反传两份在途激活，重复累加并穿插全空调用，最后重置首写状态。
    后果：验证前向计划、硬件累加和原位写回三种不同的存储寿命。"""
    spec = Mxfp8MoESpec(512, 256, 8, 2)
    small = Case(spec, 128, "cuda", "hot")
    big = Case(spec, 24576 if full else 257, "cuda", weights=small.weights)
    empty = Case(spec, 129, "cuda", "remote", small.weights)
    ctx = Mxfp8Context(spec, [small.weights], max_tokens=128, init_blocks=1)
    ctx.reserve(128, 1, preallocate_grads=True)
    params = small.inputs[2:4]
    for w in params:
        w.grad.fill_(float("nan"))
    addresses = [w.grad.data_ptr() for w in params]

    def forward(c: Case) -> T:
        """背景：输出区由调用方提供。前因：重分配会使别名失效。
        过程：通过生产入口传入独立输出区。后果：返回值必须共享该地址。"""
        out = torch.empty_like(c.x)
        y = Mxfp8RoutedInPlaceFn.apply(*c.inputs, c.layout, spec, ctx, ctx.layers[0], out)
        assert y.data_ptr() == out.data_ptr(), "direct output was replaced"
        return y

    expected, recipes = [torch.zeros_like(w) for w in params], []
    answers = {c: c.apply() for c in (small, big, empty)}
    pending = forward(small)
    assert ctx.ws.max_blocks == 1, "first routing should need one panel"
    large = forward(big)
    assert ctx.ws.max_blocks >= big.blocks > 1 and ctx.ws.max_tokens >= len(big.x), "workspace did not grow"
    for c, y in ((big, large), (small, pending), (big, forward(big)), (big, forward(big)), (empty, forward(empty))):
        ref = answers[c]
        assert torch.equal(y, ref[0]), "routing plan changed on growth"
        c.x.grad = c.prob.grad = c.extra.grad = None
        y.backward(c.dy)
        assert ctx.last_recipes == select_recipes(spec, c.blocks, bool(recipes)), ctx.last_recipes
        recipes.append(ctx.last_recipes.copy())
        for got, want in zip((c.x.grad, c.prob.grad, c.extra.grad), (ref[1], ref[2], ref[5]), strict=True):
            assert torch.equal(got, want), "saved tape corrupted"
        for w, total, dw in zip(params, expected, ref[3:5], strict=True):
            total.add_(dw)
            assert torch.isfinite(w.grad).all() and (w.grad.float() - total).norm() <= 0.006 * total.float().norm(), c.route
        assert [w.grad.data_ptr() for w in params] == addresses, "preallocated gradients were replaced"
    ctx.reset_grad_state()
    forward(empty).backward(empty.dy)
    assert all(w.grad.count_nonzero() == 0 for w in params), "empty first write must zero stale gradients"
    return dict(blocks=big.blocks, recipes=recipes, contributions=len(recipes))


def variants() -> dict:
    """背景：面板重算和随机舍入拥有不同缓存键。
    前因：跨规格复用错误的编译结果或共享流工作区会产生隐蔽偏差。
    过程：交错规格、并行双流、切换舍入并核对相同种子和显式反向。
    后果：确定性结果精确相同，随机模式仍接近独立参考。"""
    case = Case(Mxfp8MoESpec(512, 256, 8, 2), 129, "cuda")
    other = Case(Mxfp8MoESpec(512, 256, 17, 3), 255, "cuda")
    baseline = case.apply()
    second = other.apply()
    case.spec = replace(case.spec, save_x_panel=False)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    results = []
    for stream, c in zip(streams, (case, other), strict=True):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            results.append(c.apply())
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    grads = mxfp8_moe_vjp(*case.inputs[:4], case.layout, case.spec, case.dy, case.extra, 43)
    for got, expected in ((results[0], baseline), (results[1], second), (grads, baseline[1:])):
        assert all(torch.equal(a, b) for a, b in zip(got, expected, strict=True)), "RNE repeat or panel mismatch"
    case.spec = replace(case.spec, use_sr=True)
    sr = case.apply()
    assert all(torch.equal(a, b) for a, b in zip(sr, case.apply(), strict=True)), "SR seed not reproducible"
    assert not torch.equal(sr[1], baseline[1]) and not torch.equal(sr[1], case.apply(99)[1]), "SR inactive"
    return dict(metrics=compare(sr, case.oracle(), 0.18), streams=len(streams), seeds=[43, 99])


def test_cpu_reference() -> None:
    """背景：无卡测试也要核对梯度。前因：只测选型不会执行回退。
    过程：有意选择不对齐的规格并核验回退告警。后果：直接对照全部五种导数。"""
    torch.set_num_threads(4)
    assert routes("cpu") == 24, "routing matrix incomplete"
    with unittest.TestCase().assertWarns(RuntimeWarning):
        Case(Mxfp8MoESpec(*SHAPES[-1], fallback="bf16"), 33, "cpu").measure(1)


def main() -> None:
    """背景：无卡环境可以核对布局、选型和未对齐回退。
    前因：设备资格验收不能悄悄降级。过程：完整模式强制CUDA，按形状逐项释放大权重。
    后果：报告实际执行范围、回退次数、精度、峰值与耗时。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.full and device != "cuda":
        parser.error("--full requires B300 hardware")
    torch.manual_seed(501)
    torch.set_num_threads(4)
    test_recipes()
    report = dict(device=device, full=args.full, routing_cases=routes(device), recipe_shapes=SHAPES, cases=[])
    if device == "cuda":
        for shape, tokens in zip(SHAPES[:-1], (128, 64, 127, 32, 129, 257, 256), strict=True):
            rows = tokens if args.full else min(tokens, 32)
            report["cases"].append(Case(Mxfp8MoESpec(*shape), rows, device).measure(3 if args.full else 1))
        for rows in BOUNDARIES:
            report["cases"].append(Case(Mxfp8MoESpec(512, 256, 8, 2), rows, device, "hot").measure(1))
        report["cases"].append(Case(Mxfp8MoESpec(512, 256, 8, 2), 33, device, "remote").measure(1))
        report["sr"] = variants()
        report["direct"] = direct_gradients(args.full)
    last = Case(Mxfp8MoESpec(*SHAPES[-1]), 33, device)
    with unittest.TestCase().assertRaisesRegex(ValueError, "128"):
        last.apply()
    last.spec = replace(last.spec, fallback="bf16")
    report["cases"].append(last.measure(1))
    report["fallback_count"] = sum(c["fallback_count"] for c in report["cases"])
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.out_json:
        args.out_json.write_text(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
