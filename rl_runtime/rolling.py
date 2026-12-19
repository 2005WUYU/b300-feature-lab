"""【建议Review阅读顺序第3/3步】按空槽连续接纳同一轮的回答组。
背景：变长回答可先后复用同一物理槽。
前因：直接按槽号保存词或在轮询前复用会破坏已完成的回答。
过程：首词独立抽样，按逻辑行记录，轮询时回收空槽，队列排空后再压缩缓存。
后果：所有轨迹终止后才返回，代号在复用和跨轮时均不重复。
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from time import perf_counter

import torch

from . import ModelSpec, RollingRollout, RolloutBackend, RolloutCache, Slot
from .rollout import GraphSlot, StopRules, decoder_cache
from .shrinking import buckets

Tensor = torch.Tensor
RUNNING, EOS, MARKER, CAP = range(4)


def detect_repetition(tokens: Sequence[int] | Tensor, length: int) -> bool:
    """背景：64词重复4次刚好覆盖256词。前因：32词重复4次只有128词。
    过程：枚举周期，取同时满足跨度和次数的最少整块，比较错开一块的两个后缀。
    后果：只读有效末尾，结果只用于统计，既不截断也不改分。"""
    if length < 256:
        return False
    tail = tokens[max(0, length - 512):length]
    if isinstance(tail, Tensor):
        tail = tail.tolist()
    for period in range(32, min(128, length // 4) + 1):
        span = max(4, (255 + period) // period) * period
        if span <= length and tail[-span:-period] == tail[period-span:]:
            return True
    return False


class RollingDecoder:
    """轮询时在主机保存槽快照，解码时所有字段与缓存始终保持原地址。"""

    @torch.no_grad()
    def __init__(self, backend: RolloutBackend, spec: ModelSpec, slots: int = 256, capacity: int = 8192,
                 temperature: float = 1.0, group_size: int = 8, max_prefill: int = 16,
                 cache: RolloutCache | None = None) -> None:
        """背景：槽位复用后位置和终止状态彼此独立。前因：替换行缓冲会让图继续读取旧地址。
        过程：为每槽分配字段与待消费词视图，从大到小绑定各个解码宽度。
        后果：缓存压缩与补入新题只需原位写入。"""
        if not 0 < group_size <= slots or max_prefill < 1:
            raise ValueError("one full response group must fit in the pool and prefill limit must be positive")
        self.backend, self.spec, self.slots = backend, spec, slots
        self.capacity, self.temperature = capacity, temperature
        self.group_size, self.max_prefill = group_size, max_prefill
        self.arena = self.cache = decoder_cache(backend, spec, slots, capacity, temperature, cache)
        self.sizes = buckets(slots, 1 if slots < 16 else 16)
        self.pos = torch.zeros(slots, dtype=torch.int64, device=spec.device)
        self.device = device = self.pos.device
        self.alive = torch.zeros(slots, dtype=torch.bool, device=device)
        self.ids = self.pos.new_zeros((slots, 1))  # [S,1 | 256,1 | int64 | 待解码词]
        self.pending_token = self.ids[:, 0]  # [S | 256 | int64 | 与解码图共用]
        self.logp = torch.empty(slots, dtype=torch.float32, device=device)
        self.fields = self.pos.new_zeros((8, slots))  # [F,S | 8,256 | int64 | 每字段连续]
        (self.logical_id, self.group_id, self.prompt_length, self.response_length,
         self.stop_state, self.stop_depth, self.finish_reason, self.generation_id) = self.fields.unbind()
        self.sinks = torch.arange(slots, device=device)
        self.generation_base = 0
        self.host: list[Slot] = []
        self.free_list = list(range(slots))
        self.drained = True
        self.graphs = {size: GraphSlot(backend, self.cache, self.ids[:size], self.pos[:size], self.logp[:size],
                                       False, capacity, temperature, self.alive[:size])
                       for size in reversed(self.sizes)}

    def record(self, index: slice | Tensor, out: RollingRollout, rules: StopRules) -> None:
        """背景：首词也可能是EOS。前因：轮询前图仍对结束槽抽样，重复写入会改变终止词。
        过程：未激活行写各自临时行，真实行先写词再按EOS、标记、长度依次裁决。
        后果：回答长度包含终止词，下一题从空的停止状态开始。"""
        live = self.alive[index]
        token = self.pending_token[index]  # [S | 256 | int64 | 下一词]
        rows = torch.where(live, self.logical_id[index], self.sinks[index] + len(out.tokens) - self.slots)
        cols = self.response_length[index].clamp_max(out.tokens.size(1) - 1)
        out.tokens[rows, cols], out.logp[rows, cols] = token, self.logp[index]
        state, depth = self.stop_state[index], self.stop_depth[index]
        stop, new_state, new_depth = rules.advance(token, out.tokens, rows, cols, state, depth)
        reason = torch.where(cols + 1 == out.tokens.size(1), CAP, RUNNING)
        reason = torch.where(stop, MARKER, reason)
        for eos in rules.eos:
            reason = torch.where(token == eos, EOS, reason)
        out.lengths[rows], out.finish_reasons[rows] = cols + 1, reason
        self.stop_state[index] = torch.where(live, new_state, state)
        self.stop_depth[index] = torch.where(live, new_depth, depth)
        self.finish_reason[index] = torch.where(live, reason, self.finish_reason[index])
        self.response_length[index] += live.long()
        self.alive[index] = live & (reason == RUNNING)

    def admission_batches(self, prompts: Sequence[Tensor], first: int, count: int) -> Iterator[Sequence[int]]:
        """背景：预填的预算按提示的真实词数计算。前因：整题跨包会丢失因果历史。
        过程：设备按原序以词数装包，主机按等宽分组并额外限制每块题数。
        后果：每题只预填一次，抽样仍可独立展开到各物理槽。"""
        stop = first + count
        limit = self.spec.max_prefill_rows
        if self.device.type == "cuda":
            start, used = first, 0
            for group in range(first, stop):
                width = len(prompts[group])
                if used + width > limit:
                    yield range(start, group)
                    start, used = group, 0
                used += width
            if used:
                yield range(start, stop)
        else:
            bins = defaultdict(list)
            for group in range(first, stop):
                bins[len(prompts[group])].append(group)
            for width, groups in bins.items():
                block = min(self.max_prefill, limit // width)
                for start in range(0, len(groups), block):
                    yield groups[start:start + block]

    def admit(self, prompts: Sequence[Tensor], first: int, count: int, out: RollingRollout, rules: StopRules) -> None:
        """背景：新题可能取得不连续的物理槽。前因：复用旧状态或复制首词都会污染组内采样。
        过程：重置目标槽并预填每题，按组宽复制末隐藏行，独立抽样后初始化槽字段。
        后果：首词就终止的行仍保存真实概率和原因。"""
        for batch in self.admission_batches(prompts, first, count):
            chunk = [torch.as_tensor(prompts[i], device=self.device, dtype=torch.long) for i in batch]
            n = len(batch) * self.group_size
            dest = self.pos.new_tensor(self.free_list[:n])
            ids, widths = self.pos.new_tensor([list(batch), list(map(len, chunk))])
            del self.free_list[:n]
            slots = dest.view(-1, self.group_size)  # [Q,G | 4,3 | int64 | 每题独立物理槽]
            self.cache.reset(dest)
            hidden = self.backend.prefill(chunk, dest, self.cache)
            last = hidden.repeat_interleave(self.group_size, dim=0)
            token, prob = self.backend.sample(last, False, self.temperature)
            self.pending_token[dest], self.logp[dest] = token, prob
            self.group_id[slots] = ids[:, None]
            self.logical_id[slots] = ids[:, None] * self.group_size + self.sinks[:self.group_size]
            self.generation_id[dest] = self.logical_id[dest] + self.generation_base + 1
            self.prompt_length[slots] = self.pos[slots] = widths[:, None]
            self.response_length[dest] = self.finish_reason[dest] = 0
            self.stop_state[dest] = self.stop_depth[dest] = 0
            self.alive[dest] = True
            self.record(dest, out, rules)
        self.graphs[self.slots].check()

    def poll(self, size: int, pending: int) -> int:
        """背景：256行只剩93行且无待采题时可改用128行图。前因：逐词读回状态会阻塞发射。
        过程：轮询时一次取回槽状态，仍有待采题则仅登记空槽，否则按存活序重排所有字段。
        后果：移动KV的上界为存活行最大待写位置，图继续引用同一地址。"""
        snapshot = torch.vstack((self.fields, self.pos, self.pending_token, self.alive))  # [F,S | 11,256 | int64 | 末行是存活位]
        self.host = [Slot(*row) for row in snapshot.T.tolist()]
        keep = [i for i, row in enumerate(self.host) if row.alive]
        self.free_list = [i for i, row in enumerate(self.host) if not row.alive]
        if pending:
            return size
        if not keep:
            return 0
        target = next(b for b in self.sizes if b >= len(keep))
        if target < size:
            source = self.pos.new_tensor(keep)
            self.arena.compact(source, max(self.host[i].position for i in keep))
            for field in (self.pos, self.ids, self.logp):
                field[:len(keep)].copy_(field.index_select(0, source))
            self.fields[:, :len(keep)].copy_(self.fields.index_select(1, source))
            self.alive[:len(keep)] = True
            self.alive[len(keep):] = False
            self.host = [self.host[i] for i in keep + self.free_list]
            self.free_list = list(range(len(keep), self.slots))
        return target

    @torch.no_grad()
    def rollout(self, prompts: Sequence[Tensor], steps: int, rules: StopRules = StopRules(), poll: int = 8,
                min_refill_groups: int | None = None) -> RollingRollout:
        """背景：每轮只用当前版本的题。前因：若抽取下一轮填空，更新后这些回答即来自旧策略。
        过程：每8步核对空槽，256槽默认等4题，512槽等8题，余题不足则全部补入。
        后果：最后一行结束才返回，按真实解码词数除以图发射行数统计占用率。"""
        assert self.drained, "上轮未结束，禁止复用采样缓存"
        if min_refill_groups is None:
            min_refill_groups = 8 if self.slots >= 512 else 4
        if not len(prompts) or min(steps, poll, min_refill_groups) < 1:
            raise ValueError("empty round or invalid generation budget")
        limit = self.spec.max_prefill_rows
        if any(not 0 < len(p) <= min(self.capacity - steps, limit) for p in prompts):
            raise ValueError("invalid prompt width or insufficient cache")
        if rules.table is not None and rules.table.device != self.device:
            raise ValueError("stop table and decoder must share a device")
        self.graphs[self.slots].check()
        self.drained = False
        self.alive.zero_()
        self.pos.zero_()
        self.fields.zero_()
        self.free_list = list(range(self.slots))
        n = len(prompts) * self.group_size
        rows = n + self.slots
        out = RollingRollout(self.pos.new_zeros((rows, steps)), self.logp.new_zeros((rows, steps)),
                             self.pos.new_zeros(rows), self.pos.new_zeros(rows), {})
        size, cursor, calls, issued, refills = self.slots, 0, 0, 0, 0
        threshold = min(min_refill_groups, size // self.group_size)
        prefill_ms = 0.
        start = perf_counter()
        while size:
            remaining = len(prompts) - cursor
            count = min(remaining, len(self.free_list) // self.group_size)
            if count and count >= min(remaining, threshold):
                begin = perf_counter()
                self.admit(prompts, cursor, count, out, rules)
                refills += int(cursor > 0)
                cursor += count
                if self.pos.is_cuda:
                    torch.cuda.current_stream(self.device).synchronize()
                prefill_ms += (perf_counter() - begin) * 1000
                if cursor == len(prompts):
                    size = self.poll(size, 0)
                    if not size:
                        break
            for _ in range(poll):
                self.graphs[size].replay()
                self.record(slice(size), out, rules)
            calls += poll
            issued += poll * size
            size = self.poll(size, len(prompts) - cursor)
        elapsed = (perf_counter() - start) * 1000
        lengths, reasons = out.lengths[:n], out.finish_reasons[:n]
        assert cursor == len(prompts) and reasons.all().item(), "每条回答都必须保留终止原因"
        useful = int(lengths.sum()) - n
        # 最大周期128词重复四次只需读末512词，长回答无需整批复制到CPU。
        repeated = 0
        if steps >= 256:
            offsets = torch.arange(-min(512, steps), 0, device=self.device)
            cols = lengths[:, None] + offsets  # [B,T | 1024,512 | int64 | 对齐各行有效末词]
            tails = out.tokens[:n].gather(1, cols.clamp_min(0)).cpu()
            for tail, length in zip(tails, lengths.tolist(), strict=True):
                valid = tail[-length:]
                repeated += detect_repetition(valid, len(valid))
        stats = dict(mean_alive=useful / max(1, calls), occupancy=useful / max(1, issued), refills=refills,
                     prefill_ms=prefill_ms, decode_ms=elapsed-prefill_ms, decode_steps=calls, issued=issued,
                     hit_cap=int((reasons == CAP).sum()), eos_stops=int((reasons == EOS).sum()),
                     marker_stops=int((reasons == MARKER).sum()), repetitions=repeated)
        self.generation_base += n
        self.drained = True
        return RollingRollout(out.tokens[:n], out.logp[:n], lengths, reasons, stats)

    def close(self) -> None:
        """背景：滚动池持有多个宽度的图。前因：只关闭最大图会遗漏排空阶段的资源。
        过程：逐一释放图。后果：共享缓存仍可供其他解码器使用。"""
        for graph in self.graphs.values():
            graph.close()

    teardown = close
