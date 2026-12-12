"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：35B的逐层舍入差异可能改变Top8集合，并传播至后续所有词。
前因：只核对首层或已生成的一个词号不能发现缓存和分片错误。
过程：固定官方前缀，逐层记录末词相对误差，逐位置核对248320列分数及Top1。
后果：单卡重算和四卡缓存的差异与同机四卡路由、通信原语的差异分开保存。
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
from b300_mesh import Mesh, load_mesh, mesh_hidden
from b300_micro_rl import TIMEOUT
from prepare_assets import LAB, REVISIONS, check_storage


def compare(value: torch.Tensor, ref: torch.Tensor) -> dict:
    """背景：BF16分片归约的不同加法顺序会影响大量低位。
    前因：单个最大值不能表示整个矩阵的偏差。
    过程：转换为FP32，按全部元素统计相对二范数、差异元素和最大绝对差。
    后果：出现非有限值直接失败，不忽略异常行。
    """
    assert value.shape == ref.shape and value.dtype == ref.dtype, "对照形状或精度错误"
    diff = value.float() - ref.float()
    assert torch.isfinite(diff).all().item(), "分片前向非有限"
    return dict(l2=(diff.norm() / ref.float().norm()).item(), peak=diff.abs().amax().item(),
                different=(value != ref).sum().item())


def distribution(actual: torch.Tensor, ref: torch.Tensor) -> dict:
    """背景：对所有列计算的二范数无法区分低概率偏移与答案排序变化。
    前因：只数最高分相同的行会遗漏概率改变。
    过程：按每行完整词表计算参考到候选的KL、最大逐行KL及最高分一致数。
    后果：同一份统计可用于缓存、路由器和归约的交叉对照。
    """
    stats = compare(actual, ref)
    left, right = ref.log_softmax(1), actual.log_softmax(1)
    kl = ((left - right) * left.exp()).sum(1)
    stats.update(kl=kl.mean().item(), worst_kl=kl.max().item(), top1=(ref.argmax(1) == actual.argmax(1)).sum().item())
    return stats


def logits(x: torch.Tensor, table: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """背景：每卡持有独立输出头的62080行。
    前因：只比较本卡最高分会漏掉跨分片的获胜词。
    过程：按词表顺序聚齐FP32分数，转为批次在前的二维矩阵。
    后果：仅对照脚本聚齐全词表，正式采样只交换候选和分母。
    """
    part = torch.mm(x, table.T, out_dtype=torch.float32)
    buf = part.new_empty((4 * part.size(0), part.size(1)))
    dist.all_gather_single(buf, part, group=group)
    rank = buf.view(TP, *part.shape)  # [R,B,V | 4,64,62080 | fp32 | 按卡连续]
    batch = rank.transpose(0, 1)  # [B,R,V | 64,4,62080 | fp32 | 按卡跨步]
    return batch.flatten(1)  # [B,V | 64,248320 | fp32 | 全词表连续]


def evaluate(model: Mesh, w: dict, cfg: dict, data: dict) -> tuple:
    """背景：官方参考每次从完整前缀重算，四卡先写缓存再逐词更新。
    前因：若前一步输出有差异并直接作为输入，之后比较的已是两个不同问题。
    过程：每次都使用官方最高分词继续推进，记录隐藏值和概率分布差异。
    后果：返回生成路径统计和四个位置的全词表矩阵，便于更换归约方式对照。
    """
    cache, results, native_cache = {}, [], []
    ids = data["prompt"]
    model.states = []
    hidden = mesh_hidden(ids, w, cfg, model, cache)
    assert len(model.states) == 41 and len(cache) == 40, "状态或缓存数量不符"
    layers = [compare(x, data[f"layer{i}"]) for i, x in enumerate(model.states)]
    assert layers[0]["different"] == 0, "词表嵌入分片错误"
    model.states = None
    scores = []
    for i in range(4):
        actual = logits(hidden[:, -1], w["lm_head.weight"], model.group)
        scores.append(actual)
        ref = data[f"scores{i}"]
        results.append(distribution(actual, ref))
        native_cache.append(distribution(actual, data[f"cached{i}"]))
        if i < 3:
            pos = ids.new_tensor([ids.size(1) + i])
            hidden = mesh_hidden(ref.argmax(1, keepdim=True), w, cfg, model, cache, pos)
    return dict(layers=layers, predictions=results, vs_cached=native_cache), scores


def isolate(model: Mesh, w: dict, cfg: dict, data: dict, scores: list) -> dict:
    """背景：相同权重和前缀下，递推与整段分块的加法顺序仍不同。
    前因：跨设备对比混合了分片、专家归约和缓存差异。
    过程：单卡和四卡分别比较自己缓存与重算，同时对比两边重算结果。
    后果：每个位置都能观察误差在何种对照下依然存在。
    """
    tokens = data["prompt"]
    result = dict(native_cache_vs_full=[], tp_cache_vs_full=[], tp_full_vs_native_full=[])
    for i, value in enumerate(scores):
        hidden = mesh_hidden(tokens, w, cfg, model)
        full = logits(hidden[:, -1], w["lm_head.weight"], model.group)
        ref = data[f"scores{i}"]
        result["native_cache_vs_full"].append(distribution(data[f"cached{i}"], ref))
        result["tp_cache_vs_full"].append(distribution(value, full))
        result["tp_full_vs_native_full"].append(distribution(full, ref))
        tokens = torch.cat((tokens, ref.argmax(1, keepdim=True)), 1)  # [B,T | 64,142 | int64 | 强制前缀]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 1 << 30)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP and rank == int(os.environ["RANK"]), "需要单机4卡"
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=TIMEOUT)
    try:
        meta = json.loads((args.reference / "summary.json").read_text())
        src = args.reference / "reference.safetensors"
        assert meta["model"] in (MOE, INFERENCE) and meta["revision"] == REVISIONS[meta["model"]], "模型修订错误"
        assert meta["sha256"] == hashlib.sha256(src.read_bytes()).hexdigest(), "参考张量摘要不符"
        data = load_file(src, device=rank)
        if rank == 0:
            folder = Path(tempfile.mkdtemp(prefix="mesh-check-", dir=LAB / "runs"))
            print(folder, flush=True)
        path = args.model_dir or LAB / "models" / Path(meta["model"]).name
        cfg, w, wire, mesh = load_mesh(path, dist.group.WORLD)
        print(rank, "layout", wire.nbytes, len(w), flush=True)
        report = dict(reference=meta, shard_bytes=wire.nbytes, tensors=len(w), results={})
        for name, route, method in (("native_topk", "hist", "nccl"), ("warp", "warp", "nccl"), ("mc", "warp", "mc")):
            mesh.route, mesh.method = route, method
            info, scores = evaluate(mesh, w, cfg, data)
            if name == "native_topk":
                original = scores
                report["controls"] = isolate(mesh, w, cfg, data, original)
            info["vs_tp4"] = [distribution(a, b) for a, b in zip(scores, original, strict=True)]
            if name == "warp":
                assert all(row["different"] == 0 for row in info["vs_tp4"]), "Warp与原生Top8改变了全词表输出"
            report["results"][name] = info
            if rank == 0:
                print(name, info["predictions"], info["vs_tp4"], flush=True)
                (folder / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    finally:
        dist.destroy_process_group()
