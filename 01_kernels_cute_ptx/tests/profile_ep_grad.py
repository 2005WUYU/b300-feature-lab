"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：35B首层的第0卡同时持有64个路由专家和唯一共享专家。
前因：23行独立核对无法反映11008词的搬运量、并行收益和路由同分情况。
过程：固定输入、真实权重和上游梯度，逐次交替前反向，单独检查Top8求导。
后果：同时给出逐参数误差、梯度方向与含主机等待的事件耗时。
"""
import json
from pathlib import Path
from statistics import median

import torch

from ablation import MOE
from b300_ep import load_shard, select
from b300_ep_grad import bind_grad, fast_routed
from b300_mesh import routed_grad
from prepare_assets import LAB

TOKENS, WIDTH = 11008, 2048


def run(mode: str) -> tuple:
    """背景：三个路径输入完全相同。前因：记录事件前不能残留其它计算。
    过程：主流记录前向和反向结束位置，框架负责等待侧流梯度。
    后果：返回脱离计算图的结果，避免保留上一轮的累加节点。
    """
    start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    start.record()
    source = x.view_as(x)  # [T,H | 11008,2048 | bf16 | 主流同址]
    if mode == "ref":
        y = routed_grad(source, shard)
    else:
        y = fast_routed(source, shard, lib, side if mode == "side" else None)
    middle.record()
    gradients = torch.autograd.grad(y, tuple(params.values()), dy)
    end.record()
    end.synchronize()
    return (y.detach(), *gradients), [start.elapsed_time(middle), middle.elapsed_time(end), start.elapsed_time(end)]


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(2026)
    lib, side = bind_grad(), torch.cuda.Stream()
    shard = load_shard(LAB / "models" / Path(MOE).name, 0)
    x = torch.randn(TOKENS, WIDTH, dtype=torch.bfloat16, device="cuda")  # [T,H | 11008,2048 | bf16 | 词优先]
    dy = torch.randn_like(x)
    params = {"input": x, **shard.weights}
    for p in params.values():
        p.requires_grad_(True)
    gate = shard.weights["gate.weight"]
    ids, probs = select(x, gate)
    upstream = torch.randn_like(probs)
    ref_grad = torch.autograd.grad(probs, (x, gate), upstream)
    which, mass = select(x, gate, shard.lib)
    got_grad = torch.autograd.grad(mass, (x, gate), upstream)
    checks = [torch.equal(a, b) for a, b in zip((ids, probs, *ref_grad), (which, mass, *got_grad))]
    assert all(checks), "Top8列号、概率或路由反向有偏差"
    del probs, mass
    reference, _ = run("ref")
    result = dict(tokens=TOKENS, route_exact=checks, local_rows=int((ids < 64).sum().item()))
    for method in ("serial", "side"):
        actual, _ = run(method)
        errors = {}
        for key, a, b in zip(["out", *params], actual, reference, strict=True):
            rel = (a.float()-b.float()).norm() / b.float().norm().clamp_min(1e-8)
            sim = (a.float()*b.float()).sum() / (a.float().norm()*b.float().norm()).clamp_min(1e-16)
            errors[key] = [rel.item(), sim.item()]
            assert rel < 0.02 and sim > 0.999, "完整层对照失败"
        times = {"ref": [], method: []}
        for _ in range(8):
            for name in ("ref", method, method, "ref"):
                _, timing = run(name)
                times[name].append(timing)
        medians = {name: [median(v) for v in zip(*rows)] for name, rows in times.items()}
        result[method] = dict(rel_cos=errors, ms=times, medians=medians)
    print(json.dumps(result, allow_nan=False))
