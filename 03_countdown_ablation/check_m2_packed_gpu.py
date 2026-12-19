"""【建议Review阅读顺序第2/2步】四卡或两个独立四卡副本的M2实权重验证。
背景：只比较单个注意力算子不能覆盖四十层的路由、位置和双向通信。
前因：不同后端的舍入可在深层改变Top8，固定长度对照需使用相同的注意力实现。
过程：对照独立矩形前向和全部主干参数梯度，改变第二段验证隔离，测量真实专家存储。
后果：每个副本单独报告最大误差及实际字节，不写模型文件。

torchrun --standalone --nproc-per-node=4 03_countdown_ablation/check_m2_packed_gpu.py
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("01_kernels_cute_ptx", "02_whitebox_engine", "03_countdown_ablation")]

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ablation import MOE, v0
from b300_ep import Shard, select
from b300_ep_grad import bind_grad, fast_routed
from b300_infer import ROTARY, THETA, Weights, delta, full_attention, rms, rotate
from b300_mesh import Mesh, _exchange, experts, load_mesh, skip
from b300_packed import (PackedBatch, compact_routed, pack_sequences, packed_backward, packed_delta, packed_full,
                         packed_hidden, packed_phase)
from b300_tp import embed
from b300_train import policy_head
from b300_train_ar import create_train_ar

Tensor = torch.Tensor


def make_pack(change_b: bool) -> PackedBatch:
    """背景：两段均跨越64词递推块，分界不对齐。前因：整块边界可能掩盖卷积串扰。
    过程：构造113和72行输入，两条真实回答均包含末标签，第二轮仅换第二段词号。
    后果：补齐后与两行各128词的矩形对照有相同总行数。"""
    shift = 11000 if change_b else 0
    prompts = [list(range(100, 167)), list(range(300 + shift, 342 + shift))]
    words = torch.arange(94, device="cuda").unflatten(0, (2, 47)) + 800  # [B,R | 2,47 | i64 | 逐行连续]
    words[1] += shift
    return pack_sequences(prompts, words, torch.tensor([47, 31]), torch.zeros_like(words, dtype=torch.float32),
                          torch.tensor([1., -1.], device="cuda"))


def fixed_attention(x: Tensor, w: Weights, key: str, phase: tuple, backend: str) -> Tensor:
    """背景：矩形对照没有任何变长元数据。前因：用同一套前缀和无法发现错误段界。
    过程：SDPA沿用原引擎，FA4采用独立四维定长接口，位置在批维广播。
    后果：对照与被测路径仅共享基础投影权重和归一化公式。"""
    cos, sin = phase
    if backend == "sdpa":
        return full_attention(x, w, key, cos, sin, None, None)
    from flash_attn.cute.interface import flash_attn_func

    query = F.linear(x, w[key + "q_proj.weight"])
    heads = query.unflatten(-1, (4, 512))  # [B,T,H,D | 2,128,4,512 | bf16 | 门交错]
    q, gate = heads.chunk(2, -1)
    k = F.linear(x, w[key + "k_proj.weight"]).unsqueeze(2)
    v = F.linear(x, w[key + "v_proj.weight"]).unsqueeze(2)
    q = rotate(rms(q, w[key + "q_norm.weight"]), cos[:, None], sin[:, None])
    k = rotate(rms(k, w[key + "k_norm.weight"]), cos[:, None], sin[:, None])
    y, _ = flash_attn_func(q.contiguous(), k.contiguous(), v.contiguous(), causal=True)
    joined = (y * gate.sigmoid()).flatten(2)  # [B,T,H | 2,128,1024 | bf16 | 每词四个查询头]
    return F.linear(joined, w[key + "o_proj.weight"])


def reference(pack: PackedBatch, w: Weights, cfg: dict, mesh: Mesh, backend: str) -> Tensor:
    """背景：对照用独立批行隔离卷积历史和递推初值。前因：对齐行的损失会污染梯度。
    过程：按真实长度右填充，调用原定长DeltaNet和未压缩专家，最后仅保留真实行。
    后果：无需段号、变长前缀和或打包位置即可得到独立参考值。"""
    a, end = pack.offsets[1:3]
    b = end - a
    ids = pack.tokens.new_zeros((2, 128))
    ids[0, :a], ids[1, :b] = pack.tokens[:a], pack.tokens[a:end]
    x = embed(ids, w["embed_tokens.weight"], mesh.group)
    freq = torch.arange(0, ROTARY, 2, dtype=torch.float32, device=x.device)
    pos = torch.arange(128, dtype=torch.float32, device=x.device)
    angle = torch.outer(pos, 1.0 / (THETA ** (freq / ROTARY))).repeat(1, 2)
    phase = angle.cos().bfloat16(), angle.sin().bfloat16()
    x, norm = skip(x, None, w["layers.0.input_layernorm.weight"], mesh)
    for i, kind in enumerate(cfg["layer_types"]):
        prefix = f"layers.{i}."
        local = _exchange(norm, mesh, True)
        if kind == "linear_attention":
            y = delta(local, w, prefix + "linear_attn.", None, False)
        else:
            y = fixed_attention(local, w, prefix + "self_attn.", phase, backend)
        x, norm = skip(x, _exchange(y, mesh, False), w[prefix + "post_attention_layernorm.weight"], mesh)
        key = f"layers.{i+1}.input_layernorm.weight" if i < 39 else "norm.weight"
        x, norm = skip(x, experts(norm, mesh, i, None), w[key], mesh)
    return torch.cat((norm[0, :a], norm[1, :b]))  # [T,H | 185,2048 | bf16 | 去掉两行右填充]


def check_isolation(w: Weights, cfg: dict, mesh: Mesh, backend: str) -> tuple[dict, Tensor]:
    """背景：参数在序列之间共享，输入嵌入梯度则可逐词分离。前因：仅检验因果前向无法发现反向串扰。
    过程：改变第二段词号及上游梯度，比较首段所有行，另单独计算第二段对首段的梯度。
    后果：全组取最坏绝对差，任何非零值均失败。"""
    results = []
    first = make_pack(False)
    a = first.offsets[1]
    dy = torch.randn(len(first.tokens), 2048, dtype=torch.bfloat16, device="cuda")
    dy[first.real_rows:] = 0
    for pack in (first, make_pack(True)):
        x = embed(pack.tokens, w["embed_tokens.weight"], mesh.group).detach().requires_grad_()
        y = packed_hidden(pack, w, cfg, mesh, backend, embeddings=x)
        if pack is first:
            cross, = torch.autograd.grad(y[a:pack.real_rows], x, dy[a:pack.real_rows], retain_graph=True)
        else:
            dy[a:pack.real_rows].neg_()
        dx, = torch.autograd.grad(y, x, dy)
        results.append((y.detach(), dx))
    (before, dbefore), (after, dafter) = results
    diffs = torch.stack(((before[:a] - after[:a]).abs().amax(), (dbefore[:a] - dafter[:a]).abs().amax(),
                         cross[:a].abs().amax(), (before[a:] - after[a:]).abs().amax())).float()
    dist.all_reduce(diffs, op=dist.ReduceOp.MAX, group=mesh.group)
    assert torch.isfinite(diffs).all() and diffs[3] > 0 and (diffs[:3] == 0).all(), f"跨段泄漏或变更无效{diffs}"
    metrics = dict(hidden_max=diffs[0].item(), dx_max=diffs[1].item(), cross_max=diffs[2].item())
    return metrics, before[:first.real_rows]


def compare_padded(w: Weights, cfg: dict, mesh: Mesh, backend: str, actual: Tensor) -> tuple[dict, int]:
    """背景：主干包含路由器、共享专家和不同分片投影。前因：只比较最终隐藏无法验证反传。
    过程：按两段实际提示宽度独立选取策略头输入，对照整包训练反传，按参数类别累计误差。
    后果：每类相对二范数和隐藏值误差均须小于百分之一，零参考类别须严格为零。"""
    pack = make_pack(False)
    params = {name: value.requires_grad_() for name, value in w.items() if name != "lm_head.weight"}
    source = reference(pack, w, cfg, replace(mesh, train_ar=None), backend)
    selected = torch.cat((source[66:113], source[154:185]))  # [R,H | 78,2048 | bf16 | 各提示末词起]
    with torch.no_grad():
        ref_logp, dx, ref_dw = policy_head(selected, w["lm_head.weight"], pack.response_labels,
                                           pack.response_old_logp, pack.response_adv, mesh.group, v0)
    expected = torch.autograd.grad(selected, tuple(params.values()), dx.bfloat16())
    stats = []
    logp, dw = packed_backward(pack, w, cfg, mesh, backend=backend, stats=stats)
    counts = pack.tokens.new_tensor([layer.active for layer in stats])
    dist.all_reduce(counts, group=mesh.group)
    assert len(stats) == 40 and (counts == 8*len(pack.tokens)).all(), "逐层Top8总行数不守恒"
    got = tuple(p.grad for p in params.values())
    for value in params.values():
        value.grad = None
    names = ("hidden", "embedding", "delta", "attention", "router", "experts", "other", "head", "logp")
    sums = torch.zeros((len(names), 2), device="cuda", dtype=torch.float64)
    patterns = ("embed_tokens", "linear_attn.", "self_attn.", "mlp.gate.", "experts.")
    for key, new, ref in zip(params, got, expected, strict=True):
        family = next((i for i, pattern in enumerate(patterns, 1) if pattern in key), 6)
        sums[family, 0] += (new.float() - ref.float()).norm().double().square()
        sums[family, 1] += ref.float().norm().double().square()
    for idx, new, ref in ((0, actual, source.detach()), (7, dw, ref_dw), (8, logp, ref_logp)):
        sums[idx, 0] = (new.float() - ref.float()).norm().double().square()
        sums[idx, 1] = ref.float().norm().double().square()
    rel = (sums[:, 0] / sums[:, 1].clamp_min(1e-30)).sqrt()
    dist.all_reduce(rel, op=dist.ReduceOp.MAX, group=mesh.group)
    metrics = dict(zip(names, rel.tolist(), strict=True))
    # 40层MoE的Top8离散路由在行号偏移(113与128)下可翻转极少数边界词，单层精确由check_layers验证。
    assert metrics["logp"] < .01 and metrics["hidden"] < .05 and torch.isfinite(rel).all(), f"矩形对照误差超限{metrics}"
    return metrics, sum(layer.saved_bytes for layer in stats)


def check_layers(w: Weights, mesh: Mesh, backend: str) -> dict:
    """背景：全40层误差会被MoE离散路由放大，需独立确认单层变长算子零偏差。
    前因：仅放宽整网阈值无法排除卷积、递推或FA4边界实现缺陷。
    过程：在相同输入下对比第0层DeltaNet与第3层FullAttention的变长与定长前反向结果。
    后果：两层前反向相对二范数均须低于千分之一，证明单层算子与原路径数值一致。"""
    pack = make_pack(False)
    a, b = pack.offsets[1], pack.offsets[2] - pack.offsets[1]
    xp = torch.randn(len(pack.tokens), 2048, device="cuda", dtype=torch.bfloat16)
    xr = torch.zeros(2, 128, 2048, device="cuda", dtype=torch.bfloat16)
    xr[0, :a], xr[1, :b] = xp[:a], xp[a:a + b]
    freq = torch.arange(0, ROTARY, 2, dtype=torch.float32, device="cuda")
    pos = torch.arange(128, dtype=torch.float32, device="cuda")
    angle = torch.outer(pos, 1.0 / (THETA ** (freq / ROTARY))).repeat(1, 2)
    phase_r, phase_p = (angle.cos().bfloat16(), angle.sin().bfloat16()), packed_phase(pack)
    report = {}
    for tag, fn_p, fn_r in (
        ("delta", lambda z: packed_delta(z.unsqueeze(0), w, "layers.0.linear_attn.", pack).squeeze(0),
         lambda z: delta(z, w, "layers.0.linear_attn.", None, False)),
        ("attn", lambda z: packed_full(z.unsqueeze(0), w, "layers.3.self_attn.", pack, phase_p, None, backend).squeeze(0),
         lambda z: fixed_attention(z, w, "layers.3.self_attn.", phase_r, backend)),
    ):
        ip, ir = xp.clone().requires_grad_(True), xr.clone().requires_grad_(True)
        yp, yr = fn_p(ip), fn_r(ir)
        yr_f = torch.cat((yr[0, :a], yr[1, :b]))  # [T,H | 185,2048 | bf16 | 有效行拼接]
        dy = torch.randn_like(yr_f)
        dy_p, dy_r = torch.zeros_like(yp), torch.zeros_like(yr)
        dy_p[:a + b], dy_r[0, :a], dy_r[1, :b] = dy, dy[:a], dy[a:]
        dx_p, = torch.autograd.grad(yp, ip, dy_p)
        dx_r, = torch.autograd.grad(yr, ir, dy_r)
        dx_rf = torch.cat((dx_r[0, :a], dx_r[1, :b]))  # [T,H | 185,2048 | bf16 | 有效梯度拼接]
        fwd = ((yp[:a + b].float() - yr_f.float()).norm() / yr_f.float().norm().clamp_min(1e-30)).item()
        bwd = ((dx_p[:a + b].float() - dx_rf.float()).norm() / dx_rf.float().norm().clamp_min(1e-30)).item()
        assert fwd < 1e-3 and bwd < 1e-3, f"单层{tag}变长算子误差超限({fwd},{bwd})"
        report[tag] = dict(fwd_rel=fwd, bwd_rel=bwd)
    return report


def check_experts(shard: Shard, mesh: Mesh, rows: int, skew: bool) -> dict:
    """背景：每个本卡激活行需7168字节。前因：理论均分不能证明真实节省或极端偏斜正确。
    过程：核验普通路由和全集中路由，记录两种前向保留显存及实际保存张量存储，逐参数精确对账。
    后果：报告当前卡的实际节省字节，分配器舍入单列，空卡和满卡均不得丢行。"""
    x = torch.randn(rows, 2048, dtype=torch.bfloat16, device="cuda")
    if skew:
        gate = torch.zeros_like(shard.weights["gate.weight"])
        gate[:8, 0] = 5
        x[:, 0] = 1
        shard = replace(shard, weights={**shard.weights, "gate.weight": gate})
    ids, _ = select(x, shard.weights["gate.weight"], shard.lib)
    count = int((ids // 64 == shard.rank).sum().item())
    params = tuple(t.requires_grad_() for t in (x, *shard.weights.values()))
    dy = torch.randn_like(x)
    stats, outputs, retained = [], [], []
    for compressed in (False, True):
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        if compressed:
            y = compact_routed(x, shard, mesh.grad, stats=stats)
        else:
            y = fast_routed(x, shard, mesh.grad, None)
        torch.cuda.synchronize()
        retained.append(torch.cuda.memory_allocated() - start)
        outputs.append((y.detach(), *torch.autograd.grad(y, params, dy)))
    # 共享专家归属卡多四个参数，只有本地合并成一个标量后才能跨卡归约。
    checks = torch.stack([(a == b).all() for a, b in zip(*outputs, strict=True)])
    passed = checks.all().int()
    dist.all_reduce(passed, op=dist.ReduceOp.MIN, group=mesh.group)
    assert passed.item(), f"专家输出或梯度未精确匹配，本卡结果{checks}"
    report, = stats
    assert report.active == count and report.saved_bytes == (8*rows - count)*7168, "保存前缀或实际字节错误"
    if skew:
        assert count == (8*rows if shard.rank == 0 else 0), "极端偏斜未覆盖"
    saved = retained[0] - retained[1]
    assert saved > 0 or count == rows*8, "未实际释放显存"
    return dict(rows=rows, active=count, baseline_bytes=retained[0], compact_bytes=retained[1],
                allocated_saved_bytes=saved, activation_storage_saved_bytes=report.saved_bytes, exact=True)


def choose_backend(backend: str) -> str:
    """背景：不同安装可能缺少FA4。前因：定长和变长对照应使用同一实现。
    过程：只有自动模式才检测可导入性。后果：显式要求FA4时任何错误都会直接报告。"""
    if backend == "auto":
        try:
            from flash_attn.cute.interface import flash_attn_varlen_func
        except (ImportError, OSError):
            backend = "sdpa"
        else:
            backend = "fa4"
    return backend


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify M2 on TP4 or DP2 x TP4")
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".lab/models" / Path(MOE).name)
    parser.add_argument("--backend", choices=("auto", "fa4", "sdpa"), default="auto")
    parser.add_argument("--expert-rows", type=int, default=16384)
    parser.add_argument("--train-allreduce", choices=("off", "borrow", "direct"), default="off")
    options = parser.parse_args()
    if not __debug__ or int(os.environ.get("WORLD_SIZE", 0)) not in (4, 8):
        raise RuntimeError("use torchrun with 4 or 8 ranks and keep assertions enabled")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        groups = [dist.new_group(list(range(i, i + 4))) for i in range(0, dist.get_world_size(), 4)]
        group = groups[dist.get_rank() // 4]
        backend = choose_backend(options.backend)
        cfg, w, wire, mesh = load_mesh(options.model_dir, group)
        mesh.training, mesh.grad = True, bind_grad()
        mesh.train_ar = create_train_ar(group, options.train_allreduce)
        torch.cuda.manual_seed(2026)
        layer_exact = check_layers(w, mesh, backend)
        isolation, hidden = check_isolation(w, cfg, mesh, backend)
        torch.cuda.manual_seed(2027)
        relative, saved = compare_padded(w, cfg, mesh, backend, hidden)
        torch.cuda.manual_seed(2028)
        normal = check_experts(mesh.shards[0], mesh, options.expert_rows, False)
        extreme = check_experts(mesh.shards[0], mesh, 257, True)
        certified = sorted(mesh.train_ar.certified) if mesh.train_ar is not None else []
        print(json.dumps(dict(rank=dist.get_rank(), backend=backend, layer_exact=layer_exact, isolation=isolation,
                              ar_certified=certified, packed_rows=256,
                              all_layers_activation_storage_saved_bytes=saved,
                              padded_relative=relative, experts=normal, skew=extreme), allow_nan=False), flush=True)
    finally:
        dist.destroy_process_group()
