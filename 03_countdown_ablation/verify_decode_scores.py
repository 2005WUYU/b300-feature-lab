"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：某条轨迹的候选最高分词可能与V1不同，两个最高对数概率就属于不同词。
前因：仅比较各自胜出词会漏掉V1胜出词在新分布下的概率变化。
过程：在独立的四卡复核中逐步聚齐248320列，比较同一词、分布和缓存。
后果：保留分叉行的前两名间隔，并要求逐步预测能重现先前独立计时进程的结果。
"""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from ablation import TP
import b300_decode
from b300_fusion import create
from b300_mesh import Mesh, load_mesh, mesh_hidden
from b300_micro_rl import TIMEOUT
from b300_peer import decode_peer
from prepare_assets import LAB
from profile_decode_mesh import errors
from verify_fusion import inputs
from verify_mesh import distribution, logits


def forward_steps(ids: torch.Tensor, words: torch.Tensor, w: dict, cfg: dict, mesh: Mesh) -> tuple:
    """背景：首词来自141词元提示。前因：每轮输入候选自己的上一个词会污染后续位置的对照。
    过程：反复使用V1前缀，记录32个位置的分数、每层末词状态和最终80份缓存。
    后果：每卡检查32乘43加80共1456份张量，覆盖完整31步状态演化。
    """
    cache, states, scores = {}, {}, []
    for step in range(len(words)):
        tokens = ids if not step else words[step-1, :, None]  # [B,T | 64,141或1 | int64 | 按词连续]
        pos = ids.new_tensor([ids.size(1)+step-1]) if step else None
        mesh.states = []
        y = mesh_hidden(tokens, w, cfg, mesh, cache, pos)  # [B,T,D | 64,141或1,2048 | bf16 | 隐藏末维连续]
        assert len(mesh.states) == 41, "分层状态不完整"
        for i, tensor in enumerate(mesh.states):
            states[f"layer.{step}.{i}"] = tensor
        states[f"hidden.{step}"] = y
        mesh.states = None
        final = y[:, -1]  # [B,D | 64,2048 | bf16 | 每个提示取最后一行]
        values = logits(final, w["lm_head.weight"], mesh.group)  # [B,V | 64,248320 | fp32 | 完整词表]
        scores.append(values)
        part = values.chunk(TP, 1)[mesh.group.rank()]  # [B,V/R | 64,62080 | fp32 | 词表分片视图]
        states[f"logits.{step}"] = part
    for key, pair in cache.items():
        for j, part in enumerate(pair):
            states[f"cache.{key}{j}"] = part
    assert len(states) == 1456, "末步缓存不完整"
    return states, scores


def verify(scores: list, reference: list, timed: dict, words: torch.Tensor) -> dict:
    """背景：V1胜出词固定，候选词可能不同。前因：只检查总体命中率不能定位分叉。
    过程：同时记录原词概率、两套词号与V1第一第二名分差，并计算参考到候选的KL。
    后果：每行误差和全局二范数都能复算，四卡图与逐层直接执行互相校验。
    """
    steps, changed, fixed, base = [], [], [], []
    for i, (candidate, ref) in enumerate(zip(scores, reference, strict=True)):
        winner = candidate.argmax(1)  # [B | 64 | int64 | 每行全局最高分词号]
        assert winner.tolist() == timed["words"][i], "独立进程与逐层重放的预测不符"
        step = distribution(candidate, ref)
        cols = words[i, :, None]  # [B,T | 64,1 | int64 | 每行V1胜出词列号]
        old = ref.log_softmax(1).gather(1, cols)  # [B,T | 64,1 | fp32 | 原词原分布]
        new = candidate.log_softmax(1).gather(1, cols)  # [B,T | 64,1 | fp32 | 原词新分布]
        base.append(old)
        fixed.append(new)
        step.update(max_abs=(new-old).abs().max().item(), rel_l2=((new-old).norm()/old.norm().clamp_min(1e-20)).item(),
                    ref_logp=old.tolist(), same_word_logp=new.tolist())
        steps.append(step)
        best = ref.topk(2, dim=1).values  # [B,K | 64,2 | fp32 | 降序前两名]
        margin = best[:, 0] - best[:, 1]  # [B | 64 | fp32 | 第一名减第二名]
        for row in torch.where(winner != words[i])[0].tolist():
            changed.append(dict(step=i, row=row, old=int(words[i, row]), new=int(winner[row]), margin=float(margin[row])))
    assert len(changed) == words.numel()-timed["top1"], "分叉数不一致"
    before = torch.stack(base)  # [S,B,T | 32,64,1 | fp32 | 按步连续]
    diff = torch.stack(fixed)-before  # [S,B,T | 32,64,1 | fp32 | 同一词的差]
    return dict(steps=steps, changed=changed, max_abs=diff.abs().max().item(), rel_l2=(diff.norm()/before.norm()).item(),
                kl=sum(s["kl"] for s in steps)/len(steps), worst_kl=max(s["worst_kl"] for s in steps))


def evaluate(args: argparse.Namespace, rank: int) -> None:
    """背景：每套模型单独加载一次权重。前因：不同模型不能共用参考词号。
    过程：从已计时配置恢复开关，先算V1，再用独立缓存逐组重放。
    后果：所有方案均与各自模型的V1同一批输入对照，不将复核开销计入时延。
    """
    meta, ids, _ = inputs(args.reference, rank)
    cfg, w, wire, mesh = load_mesh(LAB/"models"/Path(meta["model"]).name, dist.group.WORLD)
    mesh.fusion, mesh.side = create("all"), torch.cuda.Stream()
    mesh.peer = decode_peer(mesh.group, "multicast")
    cli = argparse.ArgumentParser()
    b300_decode.arguments(cli)
    ref = json.loads((args.baseline/"timing.json").read_text())
    assert not ref["flags"] and ref["reference"] == meta, "V1参考版本不符"
    words = ids.new_tensor(ref["words"])  # [S,B | 32,64 | int64 | V1逐步胜出词]
    baseline, original = forward_steps(ids, words, w, cfg, mesh)
    assert all(s.argmax(1).tolist() == t for s, t in zip(original, ref["words"], strict=True)), "V1回放词号不符"
    for path in args.candidates:
        timed = json.loads((path/"timing.json").read_text())
        assert timed["forced_sha256"] == ref["forced_sha256"] and timed["reference"] == meta, "候选的前缀不符"
        chosen = replace(mesh, decode=b300_decode.build(cli.parse_args(timed["flags"])))
        states, scores = forward_steps(ids, words, w, cfg, chosen)
        data = errors(states, baseline, 1456)
        (path/f"long-{rank}.json").write_text(json.dumps(data, allow_nan=False))
        if rank == 0:
            report = verify(scores, original, timed, words)
            (path/"distribution.json").write_text(json.dumps(report, allow_nan=False))
            print(path.name, len(report["changed"]), report["max_abs"], report["rel_l2"], report["kl"], report["worst_kl"], flush=True)
        del states, scores
        dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("candidates", nargs="+", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    assert __debug__ and os.environ.get("TMPDIR") == str(LAB/"tmp"), "需通过run_local.sh启动"
    assert int(os.environ["WORLD_SIZE"]) == TP and rank == int(os.environ["RANK"]), "仅支持本机四卡"
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=TIMEOUT)
    try:
        evaluate(args, rank)
    finally:
        dist.destroy_process_group()
