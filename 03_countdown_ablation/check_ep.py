"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/4步】
背景：真实第0层的9024个词分成72192个槽位，每次GPU重放可以改变各专家行数。
前因：静态基准中的正确结果不能排除重放后误用旧地址、漏掉空专家或重复加入共享专家。
过程：核验参考输入、稳定排序、有效行边界、独立紧凑投影与多播归约，再换分布重放。
后果：静态紧凑实现仅用于对照，动态实现不在主机读取行数。
"""

import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file

from ablation import MOE, INFERENCE, TP
from b300_ep import LOCAL, WIDTH, TOP, INNER, Exchange, Shard, count_layout, local, merge, move
from b300_ep import reduce, select, shared, sorted_layout, warp_top8
from prepare_assets import REVISIONS


def inputs(routes: Path, reference: Path, device: torch.device) -> tuple:
    """背景：两种35B共享网络结构，不能靠维度识别输入。
    前因：换错模型或混用两批Top8时，形状仍然合法。
    过程：验证模型修订、层号、题目及两个文件的摘要，加载本地张量。
    后果：每卡使用相同的隐藏值、路由、完整输出和独立共享贡献。
    """
    meta = json.loads((routes / "summary.json").read_text())
    info = json.loads((reference / "summary.json").read_text())
    assert info["model"] == meta["model"] and meta["model"] in (MOE, INFERENCE), "模型不符"
    assert info["target_revision"] == meta["target_revision"] == REVISIONS[meta["model"]], "模型版本不符"
    assert info["layer"] == meta["layer"] == 0 and info["ids_sha256"] == meta["ids_sha256"], "需同批首层"
    assert meta["native_exact"] and info["route_sha256"] == meta["sha256"], "参考绑定的路由不符"
    paths = [routes / "routes.safetensors", reference / "reference.safetensors"]
    for src, expected in zip(paths, (meta, info), strict=True):
        assert hashlib.sha256(src.read_bytes()).hexdigest() == expected["sha256"], f"{src.name}摘要不匹配"
    data, ref = [load_file(p, device=str(device)) for p in paths]
    assert data["hidden"].shape == ref["output"].shape == ref["shared"].shape == (9024, WIDTH), "首层输入输出不符"
    assert data["counts"].tolist() == meta["counts"] and sum(meta["counts"]) == 9024 * TOP, "有效行数不符"
    return data, ref, info


def error(value: torch.Tensor, truth: torch.Tensor) -> dict:
    """背景：四卡分片改变了BF16舍入与求和顺序。
    前因：仅以输出差异元素数衡量会忽略误差量级。
    过程：在FP32统计相对L2、最大绝对差、不同元素数。
    后果：任何未初始化的非有限值立即阻断该轮。
    """
    assert value.shape == truth.shape and torch.isfinite(value).all().item(), "形状不符或存在非有限值"
    delta = value.float() - truth.float()
    rel = delta.norm() / truth.float().norm().clamp_min(1e-20)
    return dict(relative_l2=rel.item(), max_abs=delta.abs().max().item(), unequal=(value != truth).sum().item())


def compact(x: torch.Tensor, shard: Shard, plan: tuple, dest: torch.Tensor) -> None:
    """背景：同一个原生分组乘法在提前知道路由时可以只分配真实行。
    前因：把容量展开到8倍后再计时会高估设备端按需派发的相对收益。
    过程：使用事先压实的行号、权重和结束偏移，做两次分组投影和FP32散加。
    后果：该对照省略router、排序和长度读取，只适用于当前固定输入。
    """
    tokens, scales, ends = plan
    w = shard.weights
    first = w["experts.gate_up_proj"].transpose(1, 2)  # [E,K,N | 64,2048,1024 | bf16 | K连续]
    second = w["experts.down_proj"].transpose(1, 2)  # [E,K,N | 64,512,2048 | bf16 | K连续]
    src = x.index_select(0, tokens)
    gate, up = F.grouped_mm(src, first, offs=ends).chunk(2, dim=1)  # [R,K | 21135,512 | bf16 | 同行两段]
    out = F.grouped_mm(F.silu(gate) * up, second, offs=ends)
    extra = shared(x, shard)
    partial = torch.zeros_like(x, dtype=torch.float32) if extra is None else extra.float()
    partial.index_add_(0, tokens, out.float() * scales)
    dest.copy_(partial)


def check_top8(x: torch.Tensor, shard: Shard) -> dict:
    """背景：BF16线性层使得不同专家经常出现相同概率。
    前因：原生Top8的同分顺序取决于具体实现，核对集合不能发现槽位变化。
    过程：对真实概率、相等输入、重复值、随机值与下溢零逐项核对，并记录稳定排序反例。
    后果：若更换框架版本导致列顺序不再一致，立即停止该实现的性能测量。
    """
    mass = F.linear(x, shard.weights["gate.weight"]).softmax(-1, dtype=torch.float32)
    rng = torch.Generator(device=x.device).manual_seed(2026)
    many = torch.randint(0, 5, (1003, 256), generator=rng, device=x.device).float()
    random = torch.rand((9025, 256), generator=rng, device=x.device)
    skew = torch.zeros_like(mass[:5])
    skew[:, -1] = 1.0
    samples = [mass, torch.full_like(mass[:33], 1 / 256), many, random, skew]
    for z in samples:
        native, idx = z.topk(TOP, dim=-1)
        values, cols = warp_top8(z, shard.lib)
        assert torch.equal(values, native) and torch.equal(cols, idx), "专用Top8概率或同分顺序不同"
    val, col = mass.topk(TOP, dim=-1)
    full, ids = mass.sort(dim=-1, descending=True, stable=True)
    changed = (col != ids[:, :TOP]).sum().item()
    diff = (col.sort().values != ids[:, :TOP].sort().values).sum().item()
    return dict(checked_rows=[z.size(0) for z in samples], boundary_ties=(full[:, 7] == full[:, 8]).sum().item(),
                within_ties=(val[:, :-1] == val[:, 1:]).any(dim=1).sum().item(), stable_changed_slots=changed,
                stable_different_members=diff, warp_value_and_index_exact=True)


def fixed(data: dict, ref: dict, shard: Shard) -> tuple:
    """背景：本卡外专家的行号与本地投影无关。
    前因：全表切片的起点必须等于本卡之前所有专家的实际行数。
    过程：以文件中的独立排序表和权重构造紧凑参考，逐项核对两套GPU布局和共享专家。
    后果：实际计时前确认每个路由槽被正确分派。
    """
    x = data["hidden"]
    ids, prob = select(x, shard.weights["gate.weight"])
    assert torch.equal(ids, data["indices"]) and torch.equal(prob.float(), data["weights"]), "路由未复现"
    fast_ids, fast_prob = select(x, shard.weights["gate.weight"], shard.lib)
    assert torch.equal(fast_ids, ids) and torch.equal(fast_prob, prob), "Warp归约与原生路由不同"
    counts = data["counts"].tolist()
    first = sum(counts[:shard.rank * LOCAL])
    n = sum(counts[shard.rank * LOCAL:(shard.rank + 1) * LOCAL])
    order = data["order"][first:first + n].long()
    a, b = sorted_layout(ids, shard.rank), count_layout(ids, shard.rank, shard.lib)
    assert torch.equal(a.ends, b.ends) and torch.equal(a.inverse, b.inverse), "GPU逆表或段结束位置错误"
    assert int(a.ends[-1]) == n and torch.equal(a.order[:n], order) and torch.equal(b.order[:n], order), "路由顺序不符"
    if shard.rank == 0:
        assert torch.equal(shared(x, shard), ref["shared"]), "共享贡献与Transformers有差异"
    else:
        assert not any(k.startswith("shared") for k in shard.weights), "共享专家重复驻留"
    tokens = order // TOP
    mass = data["weights"].flatten()  # [A | 72192 | fp32 | 由原生BF16无损转换]
    return tokens, mass.index_select(0, order)[:, None], a.ends


def poison(shard: Shard) -> int:
    """背景：测试33个词共264个槽位，最后一个块只有8个有效线程。
    前因：前一批的尾部内容不会被分组乘法自动覆盖。
    过程：对空片、满片、单一专家和不等长片重用同一张图，容量外填非有限值。
    后果：重放后只允许命中有效行，并且无效槽位不得污染局部和。
    """
    n = 33
    first = shard.rank * LOCAL
    slots = torch.arange(n * TOP, device="cuda")  # [A | 264 | int64 | 多出一行]
    ids = slots.view(n, TOP).clone()  # [T,A | 33,8 | int64 | 用于重放]
    ids.copy_(first + ids % LOCAL)
    x = torch.ones((n, WIDTH), device="cuda", dtype=torch.bfloat16)  # [T,H | 33,2048 | bf16 | 全1]
    dummy = x.new_empty((n * TOP, 2 * INNER))
    weights = x.new_full((n, TOP), 0.125)
    dest = torch.empty_like(x)
    # 独立分配的探针在重放全程保有地址，不能假设图中延后分配的内存没有被前序工作区复用。
    src = x.new_empty((n * TOP, WIDTH))  # [A,H | 264,2048 | bf16 | 对齐独立存储]
    hidden = x.new_empty((n * TOP, INNER))  # [A,I | 264,512 | bf16 | 对齐独立存储]
    count_layout(ids, shard.rank, shard.lib)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        p = count_layout(ids, shard.rank, shard.lib)
        move(x, p, shard.lib, True, src)
        both = F.grouped_mm(src, shard.weights["experts.gate_up_proj"].transpose(1, 2), offs=p.ends)  # [A,N | 264,1024 | bf16 | 有效前缀]
        move(dummy, p, shard.lib, False, hidden)
        merge(src, p, weights, None, dest, shard.lib, True)
    other = (first + LOCAL) % 256
    cases = (first + slots % LOCAL, first + slots * 0, other + slots % LOCAL, slots % 256, first + slots % LOCAL)
    for pattern in cases:
        ids.copy_(pattern.view(n, TOP))  # [T,A | 33,8 | int64 | 原始槽位]
        expected = sorted_layout(ids, shard.rank)
        size = int(expected.ends[-1])
        dummy.fill_(float("nan"))
        dummy[:size].fill_(1)
        for t in (src, hidden):
            t.fill_(float("nan"))
        graph.replay()
        assert torch.equal(p.ends, expected.ends) and torch.equal(p.inverse, expected.inverse), "换批后排列不符"
        assert torch.equal(p.order[:size], expected.order[:size]), "专家内相对次序改变"
        assert torch.isfinite(both[:size]).all().item(), "原生分组有效行含有非有限值"
        actual = ((ids >= first) & (ids < first + LOCAL)).sum(1)[:, None] * 0.125
        assert torch.equal(dest, actual.expand_as(dest)), "无效行进入了加权和"
        for t in (src, hidden):
            assert torch.isfinite(t[:size]).all().item() and t[size:].isnan().all().item(), "有效边界被破坏"
    graph.reset()
    return len(cases)


def check_reduce(partial: torch.Tensor, buf: Exchange) -> dict:
    """背景：部分和先在卡内舍入为BF16，4卡通信还可能引入第二次舍入。
    前因：不同求和顺序可能产生不同结果，不能把投影误差记在跨卡归约上。
    过程：用同一部分和的FP32求和再转回BF16作参照，逐卡核对全量一致性。
    后果：归约单独报告，并用整数小值探针验证每个实际向量和跨轮写入。
    """
    target = partial.float()
    dist.all_reduce(target, group=buf.group)
    target = target.bfloat16()
    row = buf.row
    pos = torch.arange(row.numel(), device=row.device, dtype=torch.int32)
    pattern = pos.view_as(row) % 17 - 8
    results = {}
    for kind in ("nccl", "mc", "mc4"):
        row.copy_(pattern + buf.group.rank())
        reduce(buf, kind)
        assert torch.equal(row, pattern * TP + 6), f"{kind}的值、尾组或分片覆盖错误"
        row.copy_(partial)
        reduce(buf, kind)
        results[kind] = error(row, target)
        assert results[kind]["relative_l2"] < 0.005, "部分和归约误差过大"
        mirror = row.clone()
        dist.broadcast(mirror, 0, group=buf.group)
        assert torch.equal(row, mirror), "归约后4卡结果必须相同"
    return results


def check_dynamic(x: torch.Tensor, shard: Shard, buf: Exchange, graph: torch.cuda.CUDAGraph,
                  main: torch.Tensor) -> dict:
    """背景：同一CUDA图的路由必须跟随输入变化。
    前因：只换行序无法发现实际分片长度已固定，空专家的陈旧内容可能进入新批次。
    过程：把第1行复制到整批，强制集中路由，用独立排序复算，再恢复原始输入。
    后果：每卡的有效行数取决于本次Top8，恢复原输入后重放应逐元素复现。
    """
    original = x.clone()
    x.copy_(original[:1].expand_as(x))
    ref = torch.empty_like(x)
    p = local(x, shard, "torch", ref)
    total = int(p.ends[-1])
    assert total % x.size(0) == 0, "重复同一词时专家分片行数应为整批整数倍"
    ref32 = ref.float()
    dist.all_reduce(ref32, group=buf.group)
    graph.replay()
    stats = error(buf.row, ref32.bfloat16())
    assert stats["relative_l2"] < 0.005, "动态换输入重放结果不符"
    x.copy_(original)
    graph.replay()
    assert torch.equal(buf.row, main), "恢复原始提示重放未复现初始结果"
    return dict(changed_rows=total, restored=True, errors=stats)
