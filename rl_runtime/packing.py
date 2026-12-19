"""【建议Review阅读顺序第1/4步】构造独立的因果段和右填充训练微批。
背景：每条轨迹由提示与回答组成，回答的最后一个词只作标签。
前因：切断历史或在段内插入填充都会改变真实词的前驱。
过程：整段装箱，单独标记对齐段，显式记录回答词的监督行。
后果：打包和矩形执行可共用相同的全局分母与标签顺序规则。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import accumulate

import torch
import torch.nn.functional as F

from . import Microbatch, PackedBatch, Responses, TrainPlan

T = torch.Tensor
Prompts = Sequence[Sequence[int] | T] | T


def plan_packs(spans: Sequence[int], max_rows: int, best_fit: bool = False) -> list[list[int]]:
    """背景：空轨迹不占行。前因：单条超限时另开一箱也放不下。
    过程：校验完整跨度，按原序追加或降序选最满的可用箱，并列时取最早者。
    后果：每个非空原始行号恰好进入一箱。"""
    if max_rows <= 0:
        raise ValueError("row budget must be positive")
    items = []
    for i, span in enumerate(spans):
        if not 0 <= span <= max_rows:
            raise ValueError(f"trajectory {i} span {span} outside budget {max_rows}")
        if span:
            items.append((span, i))
    if best_fit:
        items.sort(key=lambda item: -item[0])
    bins: list[list[int]] = []
    loads: list[int] = []
    for span, i in items:
        if best_fit:
            available = (j for j, used in enumerate(loads) if used + span <= max_rows)
            target = max(available, key=loads.__getitem__, default=len(bins))
        else:
            target = len(bins) - 1 if loads and loads[-1] + span <= max_rows else len(bins)
        if target == len(bins):
            bins.append([])
            loads.append(0)
        bins[target].append(i)
        loads[target] += span
    return bins


def best_fit_pack(spans: Sequence[int], max_rows: int) -> list[list[int]]:
    """背景：长短混合时可重排。前因：顺序装箱可能留下很多空行。
    过程：复用降序最优适配规划。后果：索引和并列规则与批量打包一致。"""
    return plan_packs(spans, max_rows, best_fit=True)


def _make_pack(prompts: Prompts, words: T, sizes: list[int], logp: T, advantage: T,
               indices: list[int], alignment: int) -> PackedBatch:
    """背景：每段第一条监督对应最后一个提示词。前因：填充若并入末段会继续更新其因果状态。
    过程：拼接去尾轨迹，按需增加独立补齐段，用两份前缀和定位输入行与回答列。
    后果：段内位置从零开始，填充行没有标签，各包边界存储独立。"""
    segments, pieces = [], []
    for i in indices:
        prompt = torch.as_tensor(prompts[i], device=words.device, dtype=torch.long)
        pieces.extend((prompt, words[i, :sizes[i] - 1]))
        segments.append(len(prompt) + sizes[i] - 1)
    real = sum(segments)
    pad = -real % alignment
    if pad:
        segments.append(pad)
        pieces.append(words.new_zeros(pad))
    tokens = torch.cat(pieces)  # [T | 128 | int64 | 整段连续并独立补齐]
    offsets = torch.tensor(list(accumulate(segments, initial=0)), device="cpu", dtype=torch.long)
    cu = offsets.to(device=words.device)
    idx = torch.repeat_interleave(cu.diff(), output_size=len(tokens))
    positions = torch.arange(len(tokens), device=words.device) - cu[idx]
    seq_idx = idx.int().unsqueeze(0).contiguous()
    counts = words.new_tensor([sizes[i] for i in indices])
    seq = torch.repeat_interleave(counts, output_size=sum(sizes[i] for i in indices))
    rows = words.new_tensor(indices)[seq]
    cols = torch.arange(len(seq), device=words.device) - (counts.cumsum(0) - counts)[seq]
    pred = cu[seq + 1] - counts[seq] + cols
    adv = advantage[rows] if advantage.ndim == 1 else advantage[rows, cols]
    return PackedBatch(tokens, offsets, cu, cu.int(), seq_idx, positions, pred, words[rows, cols],
                       logp[rows, cols].float(), adv.float(), real, max(segments))


@torch.no_grad()
def pack_batches(prompts: Prompts, words: T, lengths: T, logp: T, advantage: T, max_tokens: int,
                 alignment: int = 128, best_fit: bool = False) -> list[PackedBatch]:
    """背景：物理预算必须覆盖包尾对齐。前因：先装满再向上取整可能越界。
    过程：校验行数、有效长度和对齐预算，跳过无回答行，按箱构造独立批次。
    后果：逐词或逐行优势都按同一组有效回答坐标收集。"""
    if alignment <= 0 or max_tokens <= 0 or max_tokens % alignment:
        raise ValueError("token budget must be a positive multiple of alignment")
    batch, limit = words.shape
    assert len(prompts) == batch and lengths.shape == (batch,), "提示和回答行数不符"
    assert words.dtype == torch.long and lengths.dtype in (torch.int32, torch.long), "词号或长度类型错误"
    assert logp.shape == words.shape and advantage.shape in ((batch,), words.shape), "概率或优势维度错误"
    assert logp.device == advantage.device == words.device, "策略统计与回答应在同一设备"
    sizes = lengths.tolist()
    if any(not 0 <= n <= limit or (n and not len(prompts[i])) for i, n in enumerate(sizes)):
        raise ValueError("invalid response length or missing prompt")
    spans = [len(prompts[i]) + n - 1 if n else 0 for i, n in enumerate(sizes)]
    return [_make_pack(prompts, words, sizes, logp, advantage, indices, alignment)
            for indices in plan_packs(spans, max_tokens, best_fit)]


def gather_hidden(batch: PackedBatch, hidden: T) -> T:
    """背景：策略头只监督回答。前因：提示和填充也会产生隐藏行。
    过程：依标签顺序选取前驱。后果：反向梯度只散写到这些位置。"""
    assert hidden.ndim == 2 and len(hidden) == len(batch.tokens), "每个输入词须对应一行隐藏值"
    return hidden.index_select(0, batch.response_hidden_idx)


def packed_attention(batch: PackedBatch, q: T, k: T, v: T,
                     accelerated: Callable[[PackedBatch, T, T, T], T] | None = None) -> T:
    """背景：每段具有独立的因果前缀。前因：全包因果掩码会泄漏前段信息。
    过程：有外部实现时传递完整批次，否则逐段运行因果SDPA。
    后果：无需构造整包平方掩码，查询头与键值头可按组共享。"""
    assert all(x.ndim == 3 and len(x) == len(batch.tokens) for x in (q, k, v)), "注意力输入须按词、头、通道排列"
    if accelerated is not None:
        return accelerated(batch, q, k, v)
    pieces = []
    offsets = batch.offsets.tolist()
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        parts = [x[start:end].movedim(0, 1).unsqueeze(0) for x in (q, k, v)]
        y = F.scaled_dot_product_attention(*parts, is_causal=True, enable_gqa=q.size(1) != k.size(1))
        pieces.append(y[0].movedim(0, 1))
    return torch.cat(pieces)  # [T,H,D | 128,4,64 | 输入精度 | 保持原段序]


def _merge_rows(parts: list[T]) -> T:
    """背景：不同波可有不同的矩形宽度。前因：等宽波也调用填充会复制整份输入。
    过程：仅扩展较窄的行块，再沿首维连接。后果：单波直接复用原张量。"""
    if len(parts) == 1:
        return parts[0]
    width = max(t.size(1) for t in parts)
    padded = [t if t.size(1) == width else F.pad(t, (0, width - t.size(1))) for t in parts]
    return torch.cat(padded)  # [B,S | 32,64 | 输入精度 | 逐波拼接并右补零]


def _rectangular(waves: list[Responses], local: list[int], spans: list[int], starts: T, words: T,
                 lengths: T, logp: T, advantage: T, max_tokens: int, route_limit: int) -> list[Microbatch]:
    """背景：同批提示可以不同宽。前因：直接拼接矩形提示会把通信填充插入因果历史。
    过程：按逐行真实宽度写入去尾回答，按最长跨度切块，抽取有效监督坐标。
    后果：未补齐的首列均为提示开头，首个回答词由提示末位预测。"""
    from .planning import plan_microbatches

    prompts = _merge_rows([w.prompt for w in waves])
    width = prompts.size(1)
    inputs = F.pad(prompts, (0, words.size(1) - 1))
    columns = torch.arange(words.size(1), device=words.device)
    inputs[:, :width].masked_fill_(torch.arange(width, device=words.device) > starts[:, None], 0)
    inputs.scatter_(1, starts[:, None] + 1 + columns[:-1], words[:, :-1])
    batches = []
    for rows in plan_microbatches([spans[i] for i in local], max_tokens, route_limit):
        ids = starts.new_tensor([local[i] for i in rows])
        block = inputs[:, :spans[local[rows[0]]]].index_select(0, ids)
        row, col = torch.where(columns[None, :] < lengths[ids, None])
        source = ids[row]
        batches.append(Microbatch(block, row, starts[source] + col, words[source, col],
                                  logp[source, col], advantage[source]))
    return batches


@torch.no_grad()
def pack_sequences(waves: list[Responses], dp_rank: int, dp_size: int, denominator: int, max_tokens: int,
                   packed: bool = False, best_fit: bool = False, pack_alignment: int = 128,
                   route_limit: int = 32768) -> TrainPlan:
    """背景：各波的提示宽度和回答上限可以不同。前因：按矩形宽度均衡会错估真实负载。
    过程：从提示末位与回答长度计算跨度，稳定分配后仅构造本副本的微批。
    后果：空副本保留全局统计，非空副本沿相同顺序取得提示与标签。"""
    from .planning import balance_dp_sequences

    if not 0 <= dp_rank < dp_size or not 0 < max_tokens <= route_limit:
        raise ValueError("invalid data replica or token budget")
    if packed and (pack_alignment <= 0 or max_tokens % pack_alignment):
        raise ValueError("token budget must be a positive multiple of alignment")
    widths, valid = [], []
    for w in waves:
        assert w.prompt.ndim == w.words.ndim == 2 and len(w.prompt) == len(w.words), "提示与回答行数错误"
        assert w.logp.shape == w.words.shape and w.lengths.shape == w.advantage.shape == (len(w.prompt),), "回答统计错误"
        sizes = torch.full_like(w.lengths, w.prompt.size(1)) if w.prompt_lengths is None else w.prompt_lengths
        assert sizes.shape == w.lengths.shape, "逐行提示长度形状错误"
        valid.append(((sizes > 0) & (sizes <= w.prompt.size(1))
                      & (w.lengths > 0) & (w.lengths <= w.words.size(1))).all())
        widths.append(sizes)
    if not widths:
        return TrainPlan(denominator, (0,) * dp_size, (0,) * dp_size, [])
    assert torch.stack(valid).all().item(), "逐行提示或回答长度越界"
    starts = torch.cat(widths).long() - 1  # [B | 32 | int64 | 首预测列]
    lengths = torch.cat([w.lengths for w in waves])  # [B | 32 | 整数 | 按波拼接]
    spans = (starts + lengths).tolist()
    if max(spans, default=0) > max_tokens:
        raise ValueError("a complete trajectory exceeds the token budget")
    lanes = balance_dp_sequences(range(len(spans)), dp_size, spans.__getitem__)
    counts = tuple(map(len, lanes))
    loads = tuple(sum(spans[i] for i in lane) for lane in lanes)
    local = lanes[dp_rank]
    if not local:
        return TrainPlan(denominator, counts, loads, [])
    words = _merge_rows([w.words for w in waves])
    logp = _merge_rows([w.logp for w in waves])
    advantage = torch.cat([w.advantage for w in waves])  # [B | 32 | fp32 | 每行优势]
    if packed:
        prompts = [p[:n] for w, sizes in zip(waves, widths, strict=True)
                   for p, n in zip(w.prompt.unbind(), sizes.tolist(), strict=True)]
        ids = starts.new_tensor(local)
        batches = pack_batches([prompts[i] for i in local], words[ids], lengths[ids], logp[ids], advantage[ids],
                               max_tokens, pack_alignment, best_fit)
    else:
        batches = _rectangular(waves, local, spans, starts, words, lengths, logp, advantage, max_tokens, route_limit)
    return TrainPlan(denominator, counts, loads, batches)
