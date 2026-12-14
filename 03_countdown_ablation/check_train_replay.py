"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：同一种子独立采样仍可能在首轮更新后得到不同的词。
前因：重新编码结束标签也不能保证恢复原来32个词的切分。
过程：直接复用时间线前3批整数与概率，分别固定输入和首轮真实梯度。
后果：独立比较采样、反传顺序和优化器误差，复核不计入性能。
"""
import argparse
import gc
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from ablation import MOE, v0
from b300_ep_grad import bind_grad
from b300_mesh import Mesh, check_replicas, load_mesh
from b300_norm_grad import bind_train_norm
from b300_optim import HEAD
from b300_prefill import forward
from b300_tp import Weights
from b300_train import apply_tp, optimizer_tp, policy_head, train_tp
from prepare_assets import LAB

LR = 2e-7


def gradients(batch: tuple, w: Weights, mesh: Mesh, cfg: dict) -> dict:
    """背景：每张训练卡有573个参数，输出头的梯度直接由策略项返回。
    前因：再做一次反传可能改变原子加法顺序。
    过程：只反传一次，取出所有叶梯度并断开引用，保留原始精度。
    后果：两个优化器均能消费同一批数据。
    """
    prompt, words, logp, lengths, adv = batch
    data = torch.cat((prompt, words[:, :-1]), dim=1)  # [B,T | 64,175 | int64 | 最后一词为目标]
    valid = torch.arange(words.size(1), device="cuda")[None, :] < lengths[:, None]
    hidden = forward(data, w, cfg, mesh.group, plan=mesh)[:, -words.size(1):][valid]
    weights = adv[:, None].expand_as(words)[valid]  # [V | 1055 | fp32 | 逐有效词]
    with torch.no_grad():
        _, dx, dw = policy_head(hidden, w[HEAD], words[valid], logp[valid], weights, mesh.group, v0)
    hidden.backward(dx.bfloat16())
    values = {k: p.grad for k, p in w.items()}
    values[HEAD] = dw
    for p in w.values():
        p.grad = None
    return values


def compare_grad(g: dict, ref: dict) -> dict:
    """背景：专家上投影一片约1.34亿个元素。前因：全量升精度会增加显存。
    过程：逐张量计算FP32误差平方、参考平方及内积，跨4卡相加。
    后果：保留全片与路由器两种口径，不混入优化器。
    """
    parts, gates, summed = [], [], []
    for key, a in g.items():
        b = ref[key].float()
        x = a.float()
        row = torch.stack(((x-b).square().sum(), b.square().sum(), x.square().sum(), (x*b).sum()))
        parts.append(row)
        if key.endswith(".mlp.gate.weight"):
            gates.append(row)
            dist.all_reduce(x)
            dist.all_reduce(b)
            summed.append(torch.stack(((x-b).square().sum(), b.square().sum(), x.square().sum(), (x*b).sum())))
    result = {}
    for name, terms in (("all", parts), ("router", gates), ("router_tp4", summed)):
        sums = torch.stack(terms).sum(0)
        dist.all_reduce(sums)
        error, base, current, dot = sums.tolist()
        result[name] = dict(relative=(error/base)**0.5, cosine=dot/(base*current)**0.5)
    return result


@torch.no_grad()
def same_gradient(w: Weights, mesh: Mesh, wire: torch.Tensor, original: torch.Tensor, grads: dict) -> dict:
    """背景：两套状态同时常驻需超过200GB。前因：还要存输入梯度和输出参考。
    过程：依次更新，只保留首套主权重，FP32小层单独复制避免原位通信污染。
    后果：比较相同梯度下全片结果，再验证异常范数不会推进更新。
    """
    stats = {}
    for fast in (False, True):
        wire.copy_(original)
        opt = optimizer_tp(w, LR, fast)
        for key, p in w.items():
            if key != HEAD:
                p.grad = grads[key].clone() if p.dtype == torch.float32 else grads[key]
        value, total = apply_tp(w, mesh.group, opt, grads[HEAD], mesh.pair)
        stats[str(fast)] = dict(grad_norm=value, global_l2=total, replicas=check_replicas(w, mesh))
        if not fast:
            ref = opt.param_groups[0]["params"]
            del opt
            gc.collect()
    delta, changes, absolute = [], [], []
    for master, expected, p in zip(opt.masters, ref, w.values(), strict=True):
        delta.append((master-expected).abs().amax())
        target = expected.to(p.dtype)
        changes.append(torch.count_nonzero(target != p))
        absolute.append((target.float()-p.float()).abs().amax())
    stats.update(master_max=torch.stack(delta).amax().item(), wire_diff=torch.stack(changes).sum().item(),
                 wire_max=torch.stack(absolute).amax().item())
    assert stats["master_max"] < 1e-6, "真实梯度更新偏差过大"
    del ref
    saved = wire.clone()
    for k, p in w.items():
        if k != HEAD:
            p.grad = torch.zeros_like(p)
    stats["rejected"] = []
    for value, name in ((0., "zero"), (float("inf"), "inf"), (float("nan"), "nan")):
        dw = torch.zeros_like(grads[HEAD])
        if mesh.group.rank() == 0:
            dw[0, 0] = value
        try:
            apply_tp(w, mesh.group, opt, dw, mesh.pair)
        except AssertionError as e:
            assert "分片梯度非有限" in str(e), "拒绝原因不符"
            stats["rejected"].append(name)
        assert opt.step == 1 and torch.equal(wire, saved), "无效梯度污染导出结果"
    assert len(stats["rejected"]) == 3, "异常检查不完整"
    for p in w.values():
        p.grad = None
    return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("run", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(2026 + rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device)
    try:
        group = dist.group.WORLD
        assert group.size() == 4, "需要四张训练卡"
        pairs = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        cfg, w, wire, mesh = load_mesh(LAB / "models" / Path(MOE).name, group)
        mesh.training, mesh.pair, mesh.learn_norm = True, pairs[rank//2], bind_train_norm()
        batches = [torch.load(args.run/f"replay-{i}.pt", map_location=device, weights_only=True) for i in (1, 2, 3)]
        for p in w.values():
            p.requires_grad_(True)
        start = wire.clone()
        saved = gradients(batches[0], w, mesh, cfg)
        report = {}
        for key in ("baseline_repeat", "serial", "side"):
            mesh.grad = None if key == "baseline_repeat" else bind_grad()
            mesh.side = torch.cuda.Stream() if key == "side" else None
            sample = gradients(batches[0], w, mesh, cfg)
            report[key] = compare_grad(sample, saved)
            del sample
        torch.cuda.empty_cache()
        report["optimizer"] = same_gradient(w, mesh, wire, start, saved)
        del saved
        torch.cuda.empty_cache()
        for name in ("base", "repeat", "adam", "both"):
            wire.copy_(start)
            mesh.grad = bind_grad() if name == "both" else None
            mesh.side = torch.cuda.Stream() if name == "both" else None
            opt = optimizer_tp(w, LR, name in ("adam", "both"))
            report[name] = []
            for prompt, words, logp, lengths, adv in batches:
                row = train_tp(w, cfg, group, opt, prompt, words, logp, lengths, adv, mesh)
                report[name].append(row)
            check_replicas(w, mesh)
            del opt
            gc.collect()
            torch.cuda.empty_cache()
        report["peak_allocated"] = torch.cuda.max_memory_allocated()
        path = args.output / f"replay-rank{rank}.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False))
        if not rank:
            print(json.dumps(report), flush=True)
    finally:
        dist.destroy_process_group()
