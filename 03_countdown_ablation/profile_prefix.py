"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：训练采样的64行只有8道题，减小批量会同时改变通信和局部算子的执行形状。
前因：预填充图可以与同形状前向逐位对照，缩批的分布变化须另行量化。
过程：在真实提示上检查末词和每层缓存，比较完整词表分布并分层隔离归约与投影。
后果：记录各阶段误差和计时，不以单批贪心命中率推断训练收益。
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ablation import DENSE, TP
from b300_infer import ROTARY, THETA, Cache, Weights, delta, dense_hidden, full_attention, load_text, rms
from b300_mlp import Plan, create, mlp, repack
from b300_prefill import Prefill, fanout, prepare, replay
from b300_tp import embed, partition
from countdown_loop import COUNTDOWN, GROUP, batches, prompt_batch
from prepare_assets import LAB, ROOT, check_storage


def diff(a: torch.Tensor, b: torch.Tensor) -> list:
    """背景：64行每隔8行对应8行路径中的一行。
    前因：同题相邻两行也可能因跨卡归约顺序不同而不等。
    过程：用缩批作分母，对比每组首行，并独立比较组内前两行。
    后果：每个位置记录相对范数、跨批不同比例、组内不同比例。
    """
    x, y = a[::GROUP].float(), b.float()
    rel = (x - y).norm() / y.norm().clamp_min(1e-30)
    return [rel, (x != y).float().mean(), (a[1::GROUP] != a[::GROUP]).float().mean()]


def reduce_rows(x: torch.Tensor, wide: bool) -> torch.Tensor:
    """背景：每次残差相加之前有4个局部和。
    前因：不同批量可能选取不同的归约顺序。
    过程：可选先上转FP32再归约，最终都转成BF16。
    后果：只在诊断中改变行并行求和的精度。
    """
    y = x.float() if wide else x
    dist.all_reduce(y)
    return y.bfloat16()


def trace(ids: torch.Tensor, w: Weights, cfg: dict, plan: Plan | None, wide: bool) -> dict:
    """背景：局部投影、NCCL及非线性量化均可能改变浮点结果。
    前因：用已经漂移的输入比较FP4会把上游误差归到当前内核。
    过程：按主干顺序记录32层，在第0层另取8行结果复制8份单独做归约和本地投影。
    后果：独立探针和原始路径共用输入权重，不写模型或训练缓存。
    """
    freq = torch.arange(0, ROTARY, 2, device=ids.device, dtype=torch.float32)
    pos = torch.arange(ids.size(1), device=ids.device, dtype=torch.float32)
    angles = torch.outer(pos, 1 / (THETA ** (freq / ROTARY)))
    phase = torch.cat((angles, angles), dim=1)  # [T,R | 144,64 | fp32 | 末维连续]
    cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
    xs = [embed(t, w["embed_tokens.weight"], dist.group.WORLD) for t in (ids, ids[::GROUP].contiguous())]
    caches = [{}, {}]
    logs = {"embed": diff(*xs)}
    for j, kind in enumerate(cfg["layer_types"]):
        key = f"layers.{j}."
        ns = [rms(x, w[key + "input_layernorm.weight"]) for x in xs]
        if j == 0:
            for name in ("qkv", "a", "b", "z"):
                weight = w[key + f"linear_attn.in_proj_{name}.weight"]
                logs[name] = diff(*[F.linear(n, weight) for n in ns])
        if kind == "linear_attention":
            ps = [delta(n, w, key + "linear_attn.", c, False) for n, c in zip(ns, caches, strict=True)]
        else:
            ps = [full_attention(n, w, key + "self_attn.", cos, sin, c, None) for n, c in zip(ns, caches, strict=True)]
        logs[f"{j}:attention"] = diff(*ps)
        if j == 0:
            copies = ps[1].repeat_interleave(GROUP, dim=0)
            logs["NCCL-only"] = diff(reduce_rows(copies, wide), reduce_rows(ps[1].clone(), wide))
        xs = [x + reduce_rows(y, wide) for x, y in zip(xs, ps, strict=True)]
        logs[f"{j}:resid"] = diff(*xs)
        ns = [rms(x, w[key + "post_attention_layernorm.weight"]) for x in xs]
        if plan is None:
            hidden = [F.silu(F.linear(n, w[key + "mlp.gate_proj.weight"])) * F.linear(n, w[key + "mlp.up_proj.weight"])
                      for n in ns]
            ms = [F.linear(h, w[key + "mlp.down_proj.weight"]) for h in hidden]
        else:
            ms = [mlp(n, key, plan) for n in ns]
            if j == 0:
                copies = ns[1].repeat_interleave(GROUP, dim=0)
                logs["fp4-only"] = diff(mlp(copies, key, plan), ms[1])
        logs[f"{j}:mlp"] = diff(*ms)
        xs = [x + reduce_rows(y, wide) for x, y in zip(xs, ms, strict=True)]
        logs[f"{j}:out"] = diff(*xs)
    return {k: [x.item() for x in v] for k, v in logs.items()}


def check_state(pre: Prefill, ids: torch.Tensor, w: Weights, cfg: dict, plan: Plan | None) -> torch.Tensor:
    """背景：预填充录图后需要切换实际问题并重置每条回答的初始状态。
    前因：只比较末词会漏掉缓存覆盖、广播别名或重放仍使用旧词号。
    过程：对换题序，独立执行同形状参考，核对全部缓存，修改首行后验证第2行不变。
    后果：错误的共享请求也必须在重放前被拒绝。
    """
    ids = ids.roll(GROUP, 0)
    small = ids[::pre.copies].contiguous()
    cache: Cache = {}
    hidden = dense_hidden(small, w, cfg, dist.group.WORLD, cache, plan=plan)[:, -1]
    actual = replay(pre, ids, pre.target)
    assert torch.equal(hidden.repeat_interleave(pre.copies, 0), actual), "同形状图末词不等"
    for key, states in cache.items():
        for src, dst in zip(states, pre.target[key], strict=True):
            ref = src.repeat_interleave(pre.copies, 0)
            assert torch.equal(ref, dst), f"{key}缓存不符"
            state = dst[1].clone()
            dst[0].add_(1)
            assert torch.equal(state, dst[1]), "存在可写缓存别名"
    if pre.copies > 1:
        bad = ids.clone()
        bad[1, -1] += 1
        try:
            replay(pre, bad, pre.target)
        except AssertionError as error:
            assert "连续相同" in str(error), "应当由分组不等检查拒绝"
        else:
            raise RuntimeError("错误的共享请求未被拒绝")
    return replay(pre, ids, pre.target).clone()


def compare(a: torch.Tensor, b: torch.Tensor, head: torch.Tensor) -> dict:
    """背景：末词隐藏值的范数差不能直接反映下一词分布的变化。
    前因：只取第0片的62080列会丢失词表其余部分。
    过程：以完整共享词表投影64行，统计从原批到共享批的KL、总变差和贪心差异。
    后果：64行包含重复题目，结果只描述当前8题。
    """
    x, y = [torch.mm(t, head.T, out_dtype=torch.float32).log_softmax(1) for t in (a, b)]
    kl = (x.exp() * (x - y)).sum(1)
    tv = 0.5 * (x.exp() - y.exp()).abs().sum(1)
    return dict(relative_l2=((a.float() - b.float()).norm() / a.float().norm()).item(),
                kl_mean=kl.mean().item(), kl_max=kl.max().item(), tv_mean=tv.mean().item(), tv_max=tv.max().item(),
                top1_changed=(x.argmax(1) != y.argmax(1)).sum().item())


def benchmark(ids: torch.Tensor, w: Weights, cfg: dict, head: torch.Tensor, plan: Plan | None) -> dict:
    """背景：相同真实输入分别执行完整批量和缩批量。
    前因：少算7份提示仍可能受发射限制，缓存写回本身也有开销。
    过程：同流预热并轮换4种路径及单独复制，墙钟包含同步，排除录图和抽样。
    后果：只对比提示到末词和就绪缓存，整轮成本另由训练脚本报告。
    """
    target: Cache = {}
    group = dist.group.WORLD
    dense_hidden(ids, w, cfg, group, target, plan=plan)
    graphs = {n: prepare(ids, w, cfg, group, target, plan, n) for n in (1, GROUP)}
    a, b = [check_state(p, ids, w, cfg, plan) for p in graphs.values()]
    stats = compare(a, b, head)
    samples = {k: [] for k in ("full", "graph", "compact", "shared", "copy")}
    small = ids[::GROUP].contiguous()
    source = graphs[GROUP].source
    dist.barrier()
    torch.cuda.synchronize()
    for j in range(20):
        keys = list(samples)
        offset = j % len(keys)
        for name in keys[offset:] + keys[:offset]:
            t = time.perf_counter_ns()
            if name == "full":
                dense_hidden(ids, w, cfg, group, target, plan=plan)
            elif name == "compact":
                last = dense_hidden(small, w, cfg, group, source, plan=plan)[:, -1]
                fanout(source, target, GROUP)
                last.repeat_interleave(GROUP, 0)
            elif name == "copy":
                fanout(source, target, GROUP)
            else:
                replay(graphs[1 if name == "graph" else GROUP], ids, target)
            torch.cuda.synchronize()
            if j >= 5:
                samples[name].append((time.perf_counter_ns() - t) * 1e-6)
    for p in graphs.values():
        p.graph.reset()
    return dict(samples_ms=samples, median_ms={k: statistics.median(v) for k, v in samples.items()},
                matching_states_per_graph=64, same_shape_equal=True, distribution=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="4B四卡提示复用与浮点误差分解")
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--countdown-dir", type=Path, default=LAB / "datasets" / Path(COUNTDOWN).name)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请使用run_local.sh且启用断言")
    check_storage(LAB / "runs", 1 << 30)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP and rank == int(os.environ["RANK"]), "需要单机4进程"
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    dist.init_process_group("nccl", device_id=device)
    try:
        if rank == 0:
            from transformers import AutoTokenizer

            folder = Path(tempfile.mkdtemp(prefix="profile-prefix-", dir=LAB / "runs"))
            print(folder, flush=True)
            args.steps, args.evaluate = 1, 0
            tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
            item = batches(args, tok)[0]
        else:
            item = ("end", [])
        ids, _ = prompt_batch(rank, item)
        cfg, full = load_text(args.model_dir, device)
        head = full["lm_head.weight"]
        w, wire = partition(full, rank)
        del full
        files = [ROOT / "02_whitebox_engine" / f"b300_{k}.py" for k in ("infer", "mlp", "tp", "prefill")]
        result = dict(model=DENSE, gpu=torch.cuda.get_device_name(), seed=args.seed, width=ids.size(1),
                      utc=datetime.now(timezone.utc).isoformat(), torch=torch.__version__, cuda=torch.version.cuda,
                      sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files + [Path(__file__)]})
        for mode in ("bf16", "k96"):
            plan = None
            if mode == "k96":
                plan = create(96, True, "grid", True, True, batch=True)
                repack(plan, w)
            result[mode] = benchmark(ids, w, cfg, head, plan)
            if rank == 0:
                print(mode, result[mode]["median_ms"], result[mode]["distribution"], flush=True)
            for wide in (False, True):
                key = "reduce_fp32" if wide else "reduce_bf16"
                result[mode][key] = trace(ids, w, cfg, plan, wide)
            if rank == 0:
                (folder / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    finally:
        dist.destroy_process_group()
