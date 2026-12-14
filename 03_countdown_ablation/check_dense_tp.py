"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：TP4分片、单词缓存与NVFP4投影可能各自改变4B的下一词分布。
前因：只看训练奖励无法区分切分错误、缓存位置错误和正常精度损失。
过程：先用BF16单卡和逐次重算对账，再将完全相同的FP4字节交给原生和自研投影。
后果：逐项报告相对L2误差，不把激活量化损失计作矩阵乘错误。
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ablation import DENSE, TP
from b300_attention import MODES as ATTN_MODES, create as attention_plan
from b300_infer import VOCAB, Weights, dense_hidden, load_text
from b300_mlp import create, mlp, pack, pack_1d16, pack_decode, product, repack
from b300_rollout import draw
from b300_tp import partition
from nvfp4 import PACK_TYPE, SF_TYPE
from prepare_assets import LAB


@torch.no_grad()
def check_products(weights: Weights) -> dict:
    """背景：TP4把gate的N缩为2304，也把down的K缩为2304。
    前因：全宽投影的正确性测试没有覆盖这个内积和两种CTA分块。
    过程：第0层真实分片配固定种子的BF16输入，复用相同缩放和权重，核对原生FP32输出。
    后果：误差包含BF16写回，两个步长必须分别通过。
    """
    plans = [create(64), create(96)]
    recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    layout = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    errors = {}
    for key, p in weights.items():
        if ".mlp." in key:
            ref_bytes = pack(p, "weight", plans[0])
            test_bytes = pack_1d16(p, plans[0].lib)
            assert all(torch.equal(u, v) for u, v in zip(ref_bytes, test_bytes, strict=True)), f"{key}融合打包字节不符"
    for name in ("gate", "down"):
        w = weights[f"layers.0.mlp.{name}_proj.weight"]
        b = pack(w, "weight", plans[0])
        weight = b[0].view(PACK_TYPE)  # [N,K/2 | 2304,1280 | E2M1x2 | K连续]
        sw = b[1].view(SF_TYPE)  # [S | 368640 | UE4M3 | 128×4交错]
        gw = b[2].reshape(1)  # [G | 1 | fp32 | 张量共享]
        for m, pair in ((128, 1), (9216, 2)):
            x = torch.randn((m, w.size(1)), device=w.device, dtype=w.dtype)  # [M,K | 9216,2560 | bf16 | 行主序]
            x[:64].zero_()
            a = pack(x, "activation", plans[0])
            other = pack_1d16(x, plans[0].lib)
            assert all(torch.equal(u, v) for u, v in zip(a, other, strict=True)), "融合激活打包与原始字节不符"
            act = a[0].view(PACK_TYPE)  # [M,K/2 | 9216,1280 | E2M1x2 | K连续]
            sx = a[1].view(SF_TYPE)  # [S | 1474560 | UE4M3 | 128×4交错]
            gx = a[2].reshape(1)  # [G | 1 | fp32 | 张量共享]
            ref = F.scaled_mm(act, weight.T, [sx, gx], recipe, [sw, gw], recipe, layout, layout, output_dtype=torch.float32)
            for plan in plans:
                out = product(a, b, plan, pair)
                err = ((out.float() - ref).norm() / ref.norm()).item()
                assert err < 0.0025, f"{name}的{m}行步长{plan.step}与原生差值过大{err}"
                errors[f"{name}_m{m}_k{plan.step}"] = err
    return errors


@torch.no_grad()
def check_decode(weights: Weights) -> dict:
    """背景：每卡64行的两次打包共享同一个半行归约实现，只有后一次执行门控。
    前因：峰值遗漏尾列、补行未清零或训练后联合权重失效，都可能躲过一次随机输出比较。
    过程：检查零值、正常值和末列峰值的全量字节，捕获两种调度，再替换第0层up并重放。
    后果：两种调度都必须逐位复现独立原路径，新旧输出必须不同，原始模型参数保持不变。
    """
    plan = create(96, True, "split", True, True, batch=True)
    baseline = create(96, True)
    cases = 0
    for k in (2560, 2304):
        for mode in ("zero", "normal", "tail"):
            x = torch.randn((64, k), device="cuda", dtype=torch.bfloat16)  # [M,K | 64,2560 | bf16 | 行主序]
            up = torch.randn_like(x) if k == 2304 else None
            if mode == "zero":
                x.zero_()
            if mode == "tail":
                x[-1, -1] = 64
                if up is not None:
                    up[-1, -1] = -8
            y = F.silu(x) * up if up is not None else x
            ref = pack_1d16(F.pad(y, (0, 0, 0, 64)), plan.lib)
            for plan.decode in ("split", "grid"):
                out = pack_decode(x, up, plan)
                assert all(torch.equal(a, b) for a, b in zip(ref, out, strict=True)), f"{k}列{mode}解码打包不符"
                cases += 1
    x = torch.randn((64, 1, 2560), device="cuda", dtype=torch.bfloat16)  # [B,T,H | 64,1,2560 | bf16 | 单词]
    repack(plan, weights)
    repack(baseline, weights)
    name = "layers.0.mlp.up_proj.weight"
    changed = dict(weights)
    changed[name] = weights[name].roll(16, dims=1) * 2
    changed["layers.31.mlp.down_proj.weight"] = torch.zeros_like(weights["layers.31.mlp.down_proj.weight"])
    changed["layers.31.mlp.gate_proj.weight"] = weights["layers.31.mlp.gate_proj.weight"].clone()
    changed["layers.31.mlp.gate_proj.weight"][-1, -1] = -64
    before = mlp(x, "layers.0.", baseline)
    graphs = {}
    for plan.decode in ("split", "grid"):
        mlp(x, "layers.0.", plan)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = mlp(x, "layers.0.", plan)
        graphs[plan.decode] = graph, result
    for current in (weights, changed):
        if current is changed:
            repack(plan, current)
            repack(baseline, current)
        for key, expected in baseline.tensors.items():
            assert all(torch.equal(a, b) for a, b in zip(expected, plan.tensors[key], strict=True)), f"{key}批量刷新不符"
        ref = mlp(x, "layers.0.", baseline)
        if current is changed:
            assert not torch.equal(ref, before), "更换up分片后参考输出应变化"
        bits = ref.view(torch.int16)  # [B,T,H | 64,1,2560 | int16 | BF16原位比特]
        for mode, (graph, result) in graphs.items():
            graph.replay()
            got = result.view(torch.int16)  # [B,T,H | 64,1,2560 | int16 | BF16原位比特]
            assert torch.equal(got, bits), f"{mode}联合投影重放与独立参考不符"
    return dict(pack_cases=cases, refresh_matrices=192, replays=2 * len(graphs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="4B四卡主干、缓存和本地MLP数值复核")
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--attention", action="store_true", help="对照三种短因果预填充与原生单步")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP and rank == int(os.environ["RANK"]), "要求单机4卡"
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(2026)
    dist.init_process_group("nccl", device_id=device)
    try:
        group = dist.group.WORLD
        cfg, full = load_text(args.model_dir, device)
        local, wire = partition(full, rank)
        ids = torch.randint(0, VOCAB, (2, 144), device=device)  # [B,T | 2,144 | int64 | 全词表抽样]
        with torch.no_grad():
            cache = {}
            ref = dense_hidden(ids[:, :141], full, cfg)
            h = dense_hidden(ids[:, :141], local, cfg, group, cache)
            attention = {}
            if args.attention:
                swapped = dense_hidden(ids[:, :141], local, dict(cfg, gate_first=True), group)
                assert torch.equal(swapped, h), "原生预填充交换门乘数后4B隐藏状态改变"
                for name in (m for m in ATTN_MODES if m != "sdpa"):
                    plan = attention_plan(name)
                    plan.sample = []
                    local_cfg, state_cache = dict(cfg, prefill_attention=plan), {}
                    actual = dense_hidden(ids[:, :141], local, local_cfg, group, state_cache)
                    assert len(plan.sample) == 3 and len(state_cache) == 32, "必须命中手写预填充并建立全部层缓存"
                    delta = ((actual.float() - h.float()).norm() / h.float().norm()).item()
                    assert delta < 0.02, "注意力预填充偏差过大"
                    one = dense_hidden(ids[:, 141:142].contiguous(), local, local_cfg, group, state_cache, ids.new_tensor([141]))
                    assert torch.isfinite(one).all(), "接续原生单词解码出现非有限值"
                    if name == "shared":
                        first, second = actual, one
                    if name == "tmem":
                        assert torch.equal(first, actual) and torch.equal(second, one), "概率位置改变了4B状态"
                    attention[name] = delta
            errors = [((h.float() - ref.float()).norm() / ref.float().norm()).item()]
            assert len(cache) == 32 and wire.nbytes == 2103142528, "4B层状态或分片长度错误"
            for i in range(141, 144):
                pos = ids.new_tensor([i])
                step = dense_hidden(ids[:, i:i + 1].contiguous(), local, cfg, group, cache, pos)
                target = dense_hidden(ids[:, :i + 1], local, cfg, group)[:, -1:]
                errors.append(((step.float() - target.float()).norm() / target.float().norm()).item())
            assert all(e < 0.02 for e in errors), f"单卡与四卡或缓存与重算差异过大{errors}"
            token, logp = draw(step[:, 0], local["lm_head.weight"], group, True)
            logits = torch.mm(step[:, 0], full["lm_head.weight"].T, out_dtype=torch.float32)
            prob, label = logits.log_softmax(1).max(1)
            assert torch.equal(token, label) and (logp - prob).abs().max() < 1e-3, "分片贪心选择与原生词表不符"
        for p in local.values():
            p.requires_grad_(True)
        state = dense_hidden(ids, local, cfg, group)
        state.backward(torch.randn_like(state))
        grads = [p.grad for name, p in local.items() if name != "lm_head.weight"]
        assert len(grads) == 426 and all(g is not None for g in grads), "主干或共享词表漏梯度"
        assert torch.stack([g.norm() for g in grads]).isfinite().all().item(), "梯度出现非有限值"
        result = check_products(local)
        print(json.dumps(dict(rank=rank, attention=attention, hidden_relative=errors, mlp_relative=result, grads=len(grads), decode=check_decode(local))))
    finally:
        dist.destroy_process_group()
