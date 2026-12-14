"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：单层误差会经路由和递推跨层累积，贪心生成一旦分叉会改变后续输入。
前因：在同一进程捕获多份通信图也会改变执行耗时。
过程：每次只捕获一个方案，对照原版252张量，强制回放同一份32步输入并交叉验证。
后果：两种35B各自按四卡最慢事件比较，保留逐词概率与逐张量误差。
"""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

from ablation import TP
import b300_decode
from b300_fusion import create
from b300_mesh import Mesh, load_mesh
from b300_micro_rl import TIMEOUT
from b300_peer import decode_peer
from b300_prefill import prepare
from b300_rollout import capture, rollout
from prepare_assets import LAB
from profile_mesh import forced
from verify_fusion import inputs, record


def errors(actual: dict, ref: dict, expected: int = 252) -> dict:
    """背景：参考有4个位置的41份层状态、隐藏和分数，以及40层两份缓存。
    前因：只比较差异总数会遗漏某一层的大误差。
    过程：在每卡按张量保留误差最大值、平方和、参考平方和与位差数。
    后果：可在CPU汇总全片相对误差，同时定位首个分叉。
    """
    assert actual.keys() == ref.keys() and len(ref) == expected, "状态张量不完整"
    stats, counts = [], []
    for k, t in actual.items():
        r = ref[k]
        assert t.shape == r.shape and t.dtype == r.dtype, "状态布局错误"
        diff = t.float() - r.float()
        stats.append(torch.stack((diff.abs().amax(), diff.square().sum(), r.float().square().sum())))
        dtype = torch.int16 if t.dtype == torch.bfloat16 else torch.int32
        x = t.view(dtype)  # [B,H,K,V | 64,8,128,128 | int16或int32 | 原始位模式]
        y = r.view(dtype)  # [B,H,K,V | 64,8,128,128 | int16或int32 | 参考位模式]
        counts.append((x != y).sum())
    rows = torch.stack(stats)
    assert torch.isfinite(rows).all().item(), "参考或候选含非有限状态"
    report = {}
    for name, (peak, err, base), n in zip(actual, rows.tolist(), torch.stack(counts).tolist(), strict=True):
        report[name] = dict(max_abs=peak, err_sq=err, ref_sq=base, rel_l2=(err/max(base, 1e-30))**0.5,
                            bit_diff=n, elements=ref[name].numel())
    return report


def predictions(words: torch.Tensor, scores: torch.Tensor, ref: torch.Tensor, logp: torch.Tensor) -> dict:
    """背景：32个位置共2048个贪心预测。前因：不同胜出词的概率不属于相同事件。
    过程：同一输入上比较各自胜出词与概率，同时单列胜出词相同的位置。
    后果：保留逐步统计和原始数值，便于跨进程核对。
    """
    same = words == ref
    diff = scores - logp
    assert torch.isfinite(diff).all().item(), "概率存在非有限值"
    result = []
    for i in range(len(ref)):
        err = diff[i].abs()
        result.append(dict(top1=int(same[i].sum()), max_abs=err.max().item(),
                           rel_l2=(err.norm()/logp[i].norm().clamp_min(1e-20)).item()))
    return dict(steps=result, top1=int(same.sum()), max_abs=diff.abs().max().item(),
                rel_l2=(diff.norm()/logp.norm()).item(), equal_scores=int((diff == 0).sum()),
                matched_max=diff[same].abs().max().item(), words=words.tolist(), logp=scores.tolist(),
                forced_sha256=hashlib.sha256(ref.cpu().numpy().tobytes()).hexdigest())


def measure(args: argparse.Namespace, ids: torch.Tensor, w: dict, cfg: dict, mesh: Mesh, info: dict) -> None:
    """背景：每个进程只保留一份解码图和一次全批预填充。
    前因：候选重新自由生成会使路由差异包含不同输入造成的影响。
    过程：从基线载入全部前缀，预热后测16次，每个位置仍完整计算四卡贪心词表。
    后果：各次结果须可重复，计时仅覆盖首词和31次实际解码。
    """
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    decoder = capture(ids, w, cfg, mesh.group, True, mesh)
    pre = prepare(ids, w, cfg, mesh.group, decoder.cache, mesh, 1)
    if args.baseline:
        ref = json.loads(args.baseline.read_text())
        assert ref["reference"] == info["reference"] and not ref["flags"], "参考模型或配置不匹配"
        words = torch.tensor(ref["words"], dtype=torch.long, device="cuda")
        logp = torch.tensor(ref["logp"], dtype=torch.float32, device="cuda")
    else:
        assert not info["flags"], "新路径须先指定同模型原路径的前缀"
        labels, probs = rollout(decoder, ids, w, cfg, mesh.group, 32, True, events)
        words = labels.T.contiguous()  # [S,B | 32,64 | int64 | 位置优先]
        logp = probs.T.contiguous()  # [S,B | 32,64 | fp32 | 位置优先]
    assert words.shape == logp.shape == (32, 64), "需要预填充及31次后续解码"
    samples = []
    for i in range(17):
        labels, scores, times = forced(decoder, pre, ids, w, words, events)
        if i == 0:
            initial, first = labels, scores
            if not args.baseline:
                assert torch.equal(words, initial) and torch.equal(first, logp), "基线自由生成与回放不符"
        else:
            assert torch.equal(labels, initial) and torch.equal(scores, first), "固定前缀重放不稳定"
            samples.append(times)
    info.update(predictions(initial, first, words, logp))
    info.update(samples_ms=samples, medians_ms=[median(v) for v in zip(*samples)])
    pre.graph.reset()
    decoder.graph.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    b300_decode.arguments(parser)
    args = parser.parse_args()
    assert __debug__ and os.environ.get("TMPDIR") == str(LAB/"tmp"), "需通过run_local.sh运行"
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP and rank == int(os.environ["RANK"]), "仅支持单机4卡"
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=TIMEOUT)
    try:
        group = dist.group.WORLD
        meta, ids, fixed = inputs(args.reference, rank)
        cfg, w, wire, mesh = load_mesh(LAB/"models"/Path(meta["model"]).name, group)
        mesh.fusion, mesh.side = create("all"), torch.cuda.Stream()
        mesh.peer = decode_peer(group, "multicast")
        chosen = replace(mesh, decode=b300_decode.build(args))
        info = dict(reference=meta, flags=b300_decode.flags(args))
        baseline = record(ids, fixed, mesh, w, cfg)
        rows = errors(record(ids, fixed, chosen, w, cfg), baseline)
        del baseline
        path = args.output/f"states-{rank}.json"
        path.write_text(json.dumps(rows, allow_nan=False))
        measure(args, ids, w, cfg, chosen, info)
        if rank == 0:
            (args.output/"timing.json").write_text(json.dumps(info, allow_nan=False))
            print(info["flags"], info["medians_ms"], info["top1"], info["max_abs"], info["rel_l2"], flush=True)
    finally:
        dist.destroy_process_group()
