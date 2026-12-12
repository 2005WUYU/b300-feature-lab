"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：一项微小的归约差异可能经门控路由、递推状态与注意力缓存累积。
前因：单卡抽查或仅比对贪心胜出词不足以验收三处融合。
过程：四卡逐个比特核对末词隐藏状态、全量输出、分片词表和两类缓存，另测异序反例。
后果：每套权重单独保留首个偏差位置与逐卡不一致数。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from safetensors.torch import load_file
import torch
import torch.distributed as dist

from ablation import INFERENCE, MOE, TP
from b300_fusion import LIB, create
from b300_mesh import Mesh, load_mesh, mesh_hidden
from b300_micro_rl import TIMEOUT
from prepare_assets import LAB, REVISIONS, check_storage
from verify_mesh import distribution

CASES = ("auto", "phase", "gates", "both", "all", "tile_all", "relaxed")


def inputs(folder: Path, rank: int) -> tuple:
    """背景：两套参考都带同一组真实提示，以及各自的完整重算分数。
    前因：直接用当前候选产生的词作为输入会失去相同前缀。
    过程：核对官方张量文件、模型修订和提示摘要，取三个后续强制输入。
    后果：计时和正确性复查共用同一份输入。
    """
    meta = json.loads((folder / "summary.json").read_text())
    path = folder / "reference.safetensors"
    assert meta["model"] in (MOE, INFERENCE) and REVISIONS[meta["model"]] == meta["revision"], "模型修订不符"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"], "参考文件摘要不符"
    data = load_file(path)
    assert hashlib.sha256(data["prompt"].numpy().tobytes()).hexdigest() == meta["prompt_sha256"], "提示摘要错误"
    ids = data["prompt"].cuda(rank)
    assert ids.shape == (64, 141), "需要64条141词元的提示"
    words = [data[f"scores{i}"].argmax(1, keepdim=True).cuda(rank) for i in range(3)]
    return meta, ids, words


def record(ids: torch.Tensor, words: list, model: Mesh, w: dict, cfg: dict) -> dict:
    """背景：每个位置分属40个不同的缓存，卷积历史与递推矩阵不能漏掉。
    前因：只查最后一个词不会发现前缀中其它输入的偏差。
    过程：记录预填充全量输出、四个位置的41组状态、本卡末词词表分数及最后缓存。
    后果：保留GPU上待比较的张量，公开结果只含差异数。
    """
    cache, result = {}, {}
    for i, batch in enumerate([ids, *words]):
        model.states = []
        pos = None if not i else ids.new_tensor([ids.size(1) + i - 1])
        hidden = mesh_hidden(batch, w, cfg, model, cache, pos)
        assert len(model.states) == 41 and len(cache) == 40, "主干或状态缺失"
        for j, state in enumerate(model.states):
            result[f"layer.{i}.{j}"] = state
        result[f"hidden.{i}"] = hidden
        result[f"logits.{i}"] = torch.mm(hidden[:, -1], w["lm_head.weight"].T, out_dtype=torch.float32)
        model.states = None
    for key, pair in cache.items():
        for j, part in enumerate(pair):
            result[f"cache.{key}{j}"] = part
    return result


def inspect(actual: dict, ref: dict) -> dict:
    """背景：数值比较不能区分两种符号的零。
    前因：直接转FP32再比较会丢失原始比特模式。
    过程：用相同元素宽度的整数别名比较每份张量，同时检查候选中的非有限数。
    后果：每个差异计为一个不等的标量，绝不只比较摘要。
    """
    assert actual.keys() == ref.keys() and len(ref) == 252, "待比张量数错误"
    mismatches, bad = [], []
    for name, x in actual.items():
        y = ref[name]
        assert x.shape == y.shape and x.dtype == y.dtype, "待比形状或类型不同"
        dtype = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[x.dtype]
        a = x.view(dtype)  # [B,T,H | 64,141,2048 | int16或int32 | 按原始宽度别名]
        b = y.view(dtype)  # [B,T,H | 64,141,2048 | int16或int32 | 同一位置]
        mismatches.append(torch.count_nonzero(a != b))
        bad.append(torch.isfinite(x).all())
    assert torch.stack(bad).all().item(), "输出非有限"
    counts = torch.stack(mismatches).tolist()
    return {key: n for key, n in zip(actual, counts, strict=True) if n}


def negative(values: dict, ref: dict, group: dist.ProcessGroup) -> dict:
    """背景：异序求和的差异会从归一化传播到全词表，位差数无法表明决策改变。
    前因：每卡只持有四分之一的分数，独自取最大值会误判。
    过程：按分片编号收集全部四个位置的FP32词表，计算KL与全局最高分一致数。
    后果：单独记录反例对预测的影响，不用改变后的输出作为下一步输入。
    """
    result = []
    for i in range(4):
        matrices = []
        for source in (values, ref):
            scores = source[f"logits.{i}"]
            parts = [torch.empty_like(scores) for _ in range(TP)]
            dist.all_gather(parts, scores, group=group)
            matrices.append(torch.cat(parts, dim=1))  # [B,V | 64,248320 | fp32 | 全词表连续]
        result.append(distribution(matrices[0], matrices[1]))
    return dict(positions=result, same=sum(r["top1"] for r in result))


def compare(folder: Path | None, ids: torch.Tensor, words: list, model: Mesh, w: dict, cfg: dict, info: dict) -> None:
    """背景：四卡分别持有独立的词表列和注意力缓存。
    前因：第0卡单独验证不能证明另外三张卡的局部状态一致。
    过程：按方案聚合四卡不一致的张量及计数，立即保存并拒绝保序路径的任何差异。
    后果：异序路径只作为反例进入报告，不提供训练开关。
    """
    ref = record(ids, words, model, w, cfg)
    info.update(scalars_per_rank=sum(x.numel() for x in ref.values()), tensors_per_rank=len(ref), cases={})
    for name in CASES:
        model.fusion = create(name if name != "relaxed" else "tile")
        if name == "relaxed":
            model.fusion.norm = "relaxed"
        values = record(ids, words, model, w, cfg)
        diff = inspect(values, ref)
        reports = [None] * TP
        dist.all_gather_object(reports, diff)
        info["cases"][name] = reports
        if name == "relaxed":
            info["relaxed"] = negative(values, ref, model.group)
        if folder is not None:
            (folder / "precision.json").write_text(json.dumps(info, indent=2))
            print(name, [sum(d.values()) for d in reports], list(reports[0])[:2], flush=True)
        del values
        assert name == "relaxed" or not any(reports), f"{name}与原始四卡路径不同"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需通过run_local.sh运行且保留断言")
    check_storage(LAB / "runs", 1 << 30)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP and rank == int(os.environ["RANK"]), "单机四卡"
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=TIMEOUT)
    try:
        folder = None
        if rank == 0:
            folder = Path(tempfile.mkdtemp(prefix="fusion-check-", dir=LAB / "runs"))
            print(folder, flush=True)
        meta, ids, words = inputs(args.reference, rank)
        path = LAB / "models" / Path(meta["model"]).name
        cfg, w, wire, mesh = load_mesh(path, dist.group.WORLD)
        report = dict(reference=meta, library=hashlib.sha256(LIB.read_bytes()).hexdigest())
        compare(folder, ids, words, mesh, w, cfg, report)
    finally:
        dist.destroy_process_group()
