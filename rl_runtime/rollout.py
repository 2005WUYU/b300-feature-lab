"""【建议Review阅读顺序第1/3步】编译通用停止规则并管理单步采样图。
背景：每个词由上一步的隐藏行预测，词表可分布在多个进程。
前因：重放依赖缓存和输入输出地址，停止标记又可能跨越词边界。
过程：只交换局部候选及归一化统计，固定解码缓冲区并在设备上推进停止状态。
后果：定宽、缩批和滚动调度共享同一采样与图生命周期。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import re

import torch
import torch.distributed as dist

from . import ModelSpec, RolloutBackend, RolloutCache

T = torch.Tensor


def transition(prefix: int, piece: str, marker: str, balanced: bool | None = None) -> tuple[int, int, int]:
    """背景：标记可跨词且尾部可打开嵌套花括号。前因：同一词可能先闭合再打开。
    过程：求最长匹配后缀，进入嵌套区后记录转义状态、净深度和最低深度。
    后果：能定位首次闭合所在词，普通文本标记在匹配时立即停止。"""
    end = len(marker)
    nested = marker.endswith("{") if balanced is None else balanced
    escaped = prefix == end + 1
    depth = low = 0
    if prefix < end:
        joined = marker[:prefix] + piece
        if nested and end > 1:
            joined = re.sub(re.escape(marker[:-1]) + r"\s*(?=\{|$)", lambda match: marker[:-1], joined)
        start = joined.find(marker)
        if start < 0:
            partial = next(i for i in range(end - 1, -1, -1) if joined.endswith(marker[:i]))
            return partial, 0, 0
        if not nested:
            return end, 0, 0
        depth = low = 1
        piece = joined[start + end:]
    for char in piece:
        if not escaped:
            depth += (char == "{") - (char == "}")
            low = min(low, depth)
        escaped = char == "\\" and not escaped
    return end + int(escaped), depth, low


@dataclass(frozen=True)
class StopRules:
    """可同时使用多个终止词、精确词串与一个由调用方指定的文本标记。"""
    eos: tuple[int, ...] = ()
    sequences: tuple[tuple[int, ...], ...] = ()
    classes: T | None = None
    table: T | None = None
    end: int = 0

    def __post_init__(self) -> None:
        """背景：空词串匹配所有位置。前因：残缺查找表不能推进。
        过程：拒绝空模式与单独出现的表。后果：空规则仍可只按预算停止。"""
        if any(not seq for seq in self.sequences) or (self.classes is None) != (self.table is None):
            raise ValueError("invalid token sequence or incomplete stop table")
        if self.table is not None and (not len(self.classes) or self.classes.device != self.table.device):
            raise ValueError("invalid stop classes or table device")

    @classmethod
    def from_tokenizer(cls, tokenizer: object, eos: tuple[int, ...], marker: str | None = None,
                       device: str | torch.device = "cpu", balanced: bool | None = None) -> StopRules:
        """背景：调用方选择任务标记。前因：词表扫描不应发生在解码循环内。
        过程：一次性编译设备表。后果：未指定标记时只匹配终止词。"""
        return build_stop_rules(tokenizer, eos, marker, device, balanced=balanced)

    def advance(self, tokens: T, history: T | None, rows: T | None, cols: T | None,
                state: T, depth: T) -> tuple[T, T, T]:
        """背景：各槽的回答长度不同。前因：只看当前词无法区分跨词后缀。
        过程：并行检查终止词、已写入的词串后缀和文本状态转移。
        后果：调用方只提交存活行，命中词仍保留概率。"""
        stop = torch.zeros_like(tokens, dtype=torch.bool)
        for eos in self.eos:
            stop |= tokens == eos
        for seq in self.sequences:
            match = cols >= len(seq) - 1
            for offset, token in enumerate(reversed(seq)):
                match &= history[rows, (cols - offset).clamp_min(0)] == token
            stop |= match
        if self.table is not None:
            code = self.classes[tokens.clamp(0, len(self.classes) - 1)]
            code = code.masked_fill((tokens < 0) | (tokens >= len(self.classes)), 0)
            state, delta, low = self.table[state, code].unbind(1)
            stop |= (state >= self.end) & (depth + low <= 0)
            depth = depth + delta
        return stop, state, depth


def build_stop_rules(tokenizer: object | None = None, eos: tuple[int, ...] = (), marker: str | None = None,
                     device: str | torch.device = "cpu", sequences: tuple[tuple[int, ...], ...] = (),
                     balanced: bool | None = None) -> StopRules:
    """背景：词表中大量片段对标记具有相同作用。前因：逐步解码文本会阻塞设备重放。
    过程：按相关字符归类并为每个前缀编译转移表，花括号开头的内容可按层次闭合。
    后果：设备只需两次查表，未配置文本标记时无需分词器。"""
    if marker is None:
        return StopRules(eos, sequences)
    if not marker or tokenizer is None or (balanced and not marker.endswith("{")):
        raise ValueError("a text marker requires a tokenizer and a nonempty valid marker")
    vocab = tokenizer.get_vocab()
    classes = [0] * (max(vocab.values()) + 1)
    patterns = {"\0": 0}
    other = re.compile("[^" + re.escape(marker + "\\{}") + r"\s]+")
    for token in vocab.values():
        piece = tokenizer.decode([token], skip_special_tokens=False)
        key = other.sub("\0", piece)
        classes[token] = patterns.setdefault(key, len(patterns))
    moves = [[transition(state, text, marker, balanced) for text in patterns] for state in range(len(marker) + 2)]
    return StopRules(eos, sequences, torch.tensor(classes, device=device), torch.tensor(moves, device=device), len(marker))


@torch.no_grad()
def sample_tokens(logits_shard: T, tp_group: dist.ProcessGroup | None, greedy: bool,
                  temperature: float, vocab_size: int) -> tuple[T, T]:
    """背景：分片拥有互斥的词号区间。前因：局部归一化和大词号的单精度舍入都会改变结果。
    过程：各片独立加指数噪声，汇集候选和未扰动分母，大词表另传整型词号。
    后果：单片无需通信，多片得到相同的全局词号与对数概率。"""
    rank, size = (0, 1) if tp_group is None else (tp_group.rank(), tp_group.size())
    if logits_shard.ndim != 2 or vocab_size <= 0 or logits_shard.size(1) * size != vocab_size:
        raise ValueError("logit shards must evenly cover the vocabulary")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    scores = logits_shard.float()
    if not greedy and temperature != 1.0:
        scores = scores / temperature
    noisy = scores if greedy else scores - torch.empty_like(scores).exponential_().log_()
    best, index = noisy.max(1)
    value = scores.gather(1, index[:, None]).squeeze(1)
    token = index + scores.size(1) * rank
    normalizer = torch.logsumexp(scores, 1)
    if size == 1:
        return token, value - normalizer
    packed = vocab_size <= 1 << 24
    part = torch.stack((best, token.float(), value, normalizer) if packed else (best, value, normalizer))
    buffer = part.new_empty((size * len(part), len(token)))
    dist.all_gather_single(buffer, part, group=tp_group)
    rows = buffer.view(size, len(part), len(token))  # [R,F,B | 3,4,32 | fp32 | 先分片后字段]
    winner = rows[:, 0].argmax(0, keepdim=True)
    if packed:
        chosen = rows[:, 1].gather(0, winner).squeeze(0).long()
    else:
        ids = token.new_empty((size, len(token)))
        dist.all_gather_single(ids, token[None, :], group=tp_group)
        chosen = ids.gather(0, winner).squeeze(0)
    logp = rows[:, -2].gather(0, winner).squeeze(0) - torch.logsumexp(rows[:, -1], dim=0)
    return chosen, logp


def decoder_cache(backend: RolloutBackend, spec: ModelSpec, slots: int, capacity: int, temperature: float,
                  cache: RolloutCache | None) -> RolloutCache:
    """背景：多个解码器可串行共用缓存。前因：绑定过小的缓存会越界。
    过程：先核验外部预算，再检查现有或新分配的缓存。后果：图只引用有效的行前缀。"""
    if not 0 < slots <= spec.max_decode_rows or not 0 < capacity <= spec.max_context:
        raise ValueError("decode slots or capacity outside model limits")
    if not math.isfinite(temperature) or temperature <= 0 or spec.max_prefill_rows <= 0:
        raise ValueError("invalid sampling temperature or prefill budget")
    arena = backend.allocate(slots, capacity) if cache is None else cache
    if arena.slots < slots or arena.capacity < capacity:
        raise ValueError("rollout cache too small")
    return arena


@dataclass
class GraphSlot:
    """一张图持有一个固定缓存视图和所有输入输出，主机执行复用同一单步函数。"""
    backend: RolloutBackend
    cache: RolloutCache
    ids: T
    pos: T
    logp: T
    greedy: bool
    capacity: int
    temperature: float
    alive: T | None = None

    @torch.no_grad()
    def __post_init__(self) -> None:
        """背景：图捕获只能引用稳定的地址。前因：首次执行可能分配工作区并初始化通信。
        过程：绑定缓存视图，在专用流预热三步，重置位置后捕获并核对指针。
        后果：预填和随机流恢复均可在图就绪之后执行。"""
        self.view = self.cache.rows(0, len(self.ids))
        self.graph: torch.cuda.CUDAGraph | None = None
        self.closed = False
        self.stream = self.backend.stream
        self.fingerprint = self.pointers()
        if not self.ids.is_cuda:
            return
        device = self.ids.device
        current = torch.cuda.current_stream(device)
        if self.stream is not None and self.stream != current:
            raise RuntimeError("capture must run on the backend stream")
        self.stream = self.stream or torch.cuda.Stream(device=device)
        self.stream.wait_stream(current)
        with torch.cuda.device(device), torch.cuda.stream(self.stream):
            for _ in range(3):
                self.pos.zero_()
                self.advance()
            self.pos.zero_()
            self.stream.synchronize()
            self.check()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.advance()
        current.wait_stream(self.stream)
        self.check()

    def pointers(self) -> tuple[int, ...]:
        """背景：后端与运行时各自拥有存储。前因：替换任一张量都会留下旧地址。
        过程：合并缓存和图缓冲区指针。后果：原位更新不会改变指纹。"""
        buffers = (self.ids, self.pos, self.logp, self.alive)
        return self.cache.pointers() + tuple(t.data_ptr() for t in buffers if t is not None)

    def check(self) -> None:
        """背景：权重刷新或压缩可能发生在重放之间。前因：旧图无法自动重绑定。
        过程：检查生命周期和地址。后果：拒绝使用失效图。"""
        if self.closed or self.pointers() != self.fingerprint:
            raise RuntimeError("decoder closed or graph storage changed")
        if self.ids.is_cuda and self.backend.stream is not None and torch.cuda.current_stream(self.ids.device) != self.stream:
            raise RuntimeError("replay must run on the backend stream")

    def advance(self) -> None:
        """背景：当前位置指向尚未消费的词。前因：提前推进会错写缓存。
        过程：解码后抽样并覆盖输入词，标量位置加一或仅推进存活行。
        后果：停用槽始终留在容量内。"""
        hidden = self.backend.decode(self.ids, self.pos, self.alive, self.view)
        ids, prob = self.backend.sample(hidden, self.greedy, self.temperature)
        self.ids[:, 0].copy_(ids)
        self.logp.copy_(prob)
        if self.alive is None:
            self.pos.add_(1)
        else:
            self.pos.add_(self.alive.to(self.pos.dtype)).clamp_(max=self.capacity - 1)

    @torch.no_grad()
    def replay(self, tokens: T | None = None) -> tuple[T, T]:
        """背景：缩批可能改变下一词。前因：替换输入张量会脱离图。
        过程：原位写入可选词号并执行单步。后果：返回下一次重放前有效的视图。"""
        self.check()
        if tokens is not None:
            self.ids[:, 0].copy_(tokens)
        if self.graph is None:
            self.advance()
        else:
            self.graph.replay()
        return self.ids[:, 0], self.logp

    @torch.no_grad()
    def prefill(self, prompts: Sequence[T] | T, row_limit: int, group_size: int = 8) -> tuple[T, T]:
        """背景：等宽提示可能超过单次预填行数。前因：重复采样首词需要独立噪声。
        过程：分块预填并由后端写入目标槽，复制末隐藏行后对整波一次抽样。
        后果：所有行共享相同的待写位置。"""
        self.check()
        if len(prompts) == len(self.ids):
            group_size = 1
        if not len(prompts) or len(prompts) * group_size != len(self.ids):
            raise ValueError("prompt count and group size must cover the graph")
        width = len(prompts[0])
        if not 0 < width <= min(row_limit, self.capacity - 1) or any(len(p) != width for p in prompts):
            raise ValueError("expected equal prompt widths within the prefill budget")
        rows = [torch.as_tensor(p, device=self.ids.device, dtype=torch.long) for p in prompts]
        dest = torch.arange(len(self.ids), device=self.ids.device)
        self.cache.reset(dest)
        dest = dest.view(len(rows), group_size)  # [Q,G | 6,3 | int64 | 按题排列物理槽]
        block = row_limit // width
        for i in range(0, len(rows), block):
            chunk = rows[i:i + block]
            hidden = self.backend.prefill(chunk, dest[i:i + block], self.cache)
            if i == 0:
                last = hidden.new_empty((len(rows), hidden.size(1)))
            last[i:i + len(chunk)].copy_(hidden)
            del hidden
        if group_size > 1:
            last = last.repeat_interleave(group_size, dim=0)
        token, prob = self.backend.sample(last, self.greedy, self.temperature)
        self.pos.fill_(width)
        self.ids[:, 0].copy_(token)
        self.logp.copy_(prob)
        self.check()
        return self.ids[:, 0], self.logp

    def close(self) -> None:
        """背景：同一缓存可交给下一解码器。前因：图持有原始地址。
        过程：释放图执行资源并标记关闭。后果：重复关闭安全，后续重放被拒绝。"""
        if self.graph is not None:
            self.graph.reset()
            self.graph = None
        self.closed = True

    teardown = close


class FixedDecoder:
    """固定物理行数和提示宽度，每轮预填后逐词输出。"""

    def __init__(self, backend: RolloutBackend, spec: ModelSpec, slots: int, greedy: bool = False,
                 capacity: int | None = None, temperature: float = 1., cache: RolloutCache | None = None) -> None:
        """背景：定宽解码只需一张图。前因：预填与重放必须写同一缓存。
        过程：按模型规格分配缓冲区并绑定标量位置。后果：CPU与设备图共享接口。"""
        self.capacity = spec.max_context if capacity is None else capacity
        self.slots, self.spec = slots, spec
        self.cache = decoder_cache(backend, spec, slots, self.capacity, temperature, cache)
        self.ids = torch.zeros((slots, 1), device=spec.device, dtype=torch.long)
        self.pos = self.ids.new_zeros(1)
        self.logp = torch.empty(slots, device=spec.device, dtype=torch.float32)
        self.graph = GraphSlot(backend, self.cache, self.ids, self.pos, self.logp, greedy, self.capacity, temperature)

    @torch.no_grad()
    def rollout(self, prompts: Sequence[T] | T, steps: int, group_size: int = 8) -> tuple[T, T]:
        """背景：首词来自提示末行。前因：重放会覆盖上一步的输入输出。
        过程：预填逐行或按题展开的提示，逐列保存词号和概率。
        后果：每行恰好返回指定数量的预测。"""
        if not len(prompts) or steps < 1 or len(prompts[0]) + steps > self.capacity:
            raise ValueError("generation exceeds fixed decoder capacity")
        words = self.ids.new_empty((steps, self.slots))
        probs = self.logp.new_empty((steps, self.slots))
        words[0], probs[0] = self.graph.prefill(prompts, self.spec.max_prefill_rows, group_size)
        for i in range(1, steps):
            words[i], probs[i] = self.graph.replay()
        return words.T.contiguous(), probs.T.contiguous()

    def close(self) -> None:
        """背景：定宽图可提前结束使用。前因：后端缓存也可能被其他图复用。
        过程：仅关闭本实例的图。后果：共享缓存仍由原持有者管理。"""
        self.graph.close()

    teardown = close
