"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：专家命中数随词变化，部分专家完全空闲，反向仍须写出正确梯度。
前因：只验证前向或梯度范数不足以排除槽位错配、空段未清零或遗漏路由器梯度。
过程：以逐专家Torch线性层独立计算各条路径，对照稳定直方图加分组乘法的输出和反向。
后果：只需一张卡即可检查首层的四个分片，包括一个轮转共享专家。
"""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from ablation import MOE, TP
from b300_ep import LOCAL, Shard, load_shard
from b300_mesh import routed_grad
from b300_ep_grad import bind_grad, fast_routed
from prepare_assets import LAB


def separate(x: torch.Tensor, shard: Shard) -> tuple[torch.Tensor, list[int]]:
    """背景：独立对照由256列中选8列，每个专家扫描一次被选位置。
    前因：直接复用直方图或同一组结束偏移会掩盖排序错误。
    过程：逐个专家调用线性层，通过词与槽的二维位置加回结果，另算共享贡献。
    后果：保留空专家位置用于核对分组权重的零梯度。
    """
    w = shard.weights
    scores = F.linear(x, w["gate.weight"])
    probs = torch.softmax(scores.float(), dim=1)
    values, ids = probs.topk(8)
    scale = (values / values.sum(1, keepdim=True)).to(x.dtype)
    left = w["experts.gate_up_proj"].unbind()
    right = w["experts.down_proj"].unbind()
    y = torch.zeros_like(x, dtype=torch.float32)
    empty = []
    for i in range(LOCAL):
        row, slot = torch.where(ids == i + shard.rank * LOCAL)
        if row.numel() == 0:
            empty.append(i)
            continue
        a, b = F.linear(x[row], left[i]).chunk(2, -1)
        projection = F.linear(F.silu(a) * b, right[i])
        y.index_add_(0, row, projection.float() * scale[row, slot, None].float())
    if shard.rank == shard.layer % TP:
        a = F.linear(x, w["shared_expert.gate_proj.weight"])
        b = F.linear(x, w["shared_expert.up_proj.weight"])
        weight = F.linear(x, w["shared_expert_gate.weight"]).sigmoid()
        projection = F.linear(F.silu(a) * b, w["shared_expert.down_proj.weight"])
        y = y + (projection * weight).float()
    return y.bfloat16(), empty


def check(shard: Shard, rows: int, grad: ct.CDLL | None, side: torch.cuda.Stream | None) -> dict:
    """背景：23行覆盖不齐的分组尾部，257行检验更大分组和累加。
    前因：同一批梯度不能先后累加在同一个叶节点上。
    过程：用相同的上游梯度独立求导，逐参数对比，并检查所有未命中专家。
    后果：空专家非零或任一相对二范数偏差超过百分之二都拒绝训练。
    """
    x = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    params = {"input": x, **shard.weights}
    for v in params.values():
        v.requires_grad_(True)
    # 训练入口来自主流复制边界，测试也在主流建立别名后再分支，避免叶梯度由侧流创建。
    source = x.view_as(x)  # [T,H | 257,2048 | bf16 | 主流同址]
    actual = routed_grad(source, shard) if grad is None else fast_routed(source, shard, grad, side)
    got = torch.autograd.grad(actual, tuple(params.values()), dy)
    actual = actual.detach()
    ref, empty = separate(x, shard)
    expected = torch.autograd.grad(ref, tuple(params.values()), dy)
    errors, cosine = {}, {}
    for key, a, b in zip(["output", *params], [actual, *got], [ref, *expected], strict=True):
        if key.startswith("experts.") and empty:
            assert not a[empty].any().item(), "空专家具有非零梯度"
        error = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-8)
        errors[key] = error.item()
        dot = torch.sum(a.float() * b.float())
        cosine[key] = (dot / (a.float().norm() * b.float().norm()).clamp_min(1e-16)).item()
    result = dict(rank=shard.rank, rows=rows, empty=len(empty), relative=errors, cos=cosine, fast=grad is not None)
    print(json.dumps(result, allow_nan=False), flush=True)
    assert all(v < 0.02 for v in errors.values()), "逐专家对照超出容差"
    return result


if __name__ == "__main__":
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    cli = argparse.ArgumentParser()
    cli.add_argument("--fast-moe", action="store_true")
    cli.add_argument("--parallel-shared", action="store_true")
    args = cli.parse_args()
    grad = bind_grad() if args.fast_moe else None
    side = torch.cuda.Stream() if args.parallel_shared else None
    torch.manual_seed(2026)
    for rank in range(TP):
        shard = load_shard(LAB / "models" / Path(MOE).name, rank)
        for n in (23, 257):
            check(shard, n, grad, side)
