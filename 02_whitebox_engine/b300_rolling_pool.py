"""【建议Review阅读顺序第2/3步】读完CacheArena后核对同一策略版本内的连续采样。
背景：256个物理槽可分多次生成1024条回答，结束时刻和绝对位置均不相同。
前因：复用槽号写结果会覆盖上一题，移动全部缓存又会阻塞仍在解码的行。
过程：八行共享一次预填，按逻辑行写首词及后续词，队列清空后才移动缓存。
后果：整轮返回时没有未完成的回答，评估和更新才能复用缓存或改写权重。
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING

import torch

from b300_packed import PREFILL_ROWS, packed_prefill
from b300_shrink_rollout import CacheArena, buckets
from b300_stop_rules import StopRules

if TYPE_CHECKING:
    from b300_mesh import Mesh
    from b300_rollout import Decoder

Tensor = torch.Tensor
GROUP, MAX_PREFILL, ROUTE_LIMIT = 8, 16, 32768
PACK_LIMIT = min(PREFILL_ROWS, ROUTE_LIMIT)
RUNNING, EOS, MARKER, CAP = range(4)


@dataclass
class RollingRollout:
    tokens: Tensor
    logp: Tensor
    lengths: Tensor
    finish_reasons: Tensor
    stats: dict


@dataclass(slots=True)
class Slot:
    """主机在轮询点保存完整快照，generation_id在新轮和槽复用后均不重复。"""
    logical_id: int
    group_id: int
    prompt_length: int
    response_length: int
    stop_state: int
    stop_depth: int
    finish_reason: int
    generation_id: int
    position: int
    pending_token: int
    alive: int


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
    """同一TP副本只运行一轮，主机在轮询点读取设备状态，图始终绑定原地址。"""

    @torch.no_grad()
    def __init__(self, w: dict[str, Tensor], cfg: dict, mesh: Mesh, slots: int = 256,
                 arena: CacheArena | None = None) -> None:
        """背景：256行图和16行图使用同一缓存。前因：重建位置表会使图保留旧地址。
        过程：先分配行状态，再由大到小绑定每个前缀。后果：换图只需原位移动有效行。"""
        self.sizes = buckets(slots)
        self.slots, self.w, self.cfg = slots, w, cfg
        self.device = device = w["lm_head.weight"].device
        self.capacity = cfg.get("capacity", 8192)
        self.temperature = cfg.get("temperature", 1.)
        assert 0 < self.capacity <= 65536 and self.temperature > 0, "缓存容量或采样温度错误"
        self.arena = arena or CacheArena.allocate(slots, self.capacity, cfg, device)
        assert all(len(a) >= slots and a.device == device for a, _ in self.arena.cache.values()), "缓存槽数或设备错误"
        self.pos = torch.zeros(slots, dtype=torch.int64, device=device)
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
        self.graphs: dict[int, Decoder] = {}
        self.drained, self.mesh = True, mesh
        if device.type == "cuda":
            assert not mesh.training and mesh.group.size() == 4, "滚动采样需要TP4推理副本"
            decode = mesh.decode
            if decode is not None and decode.attn is not None:
                attn = replace(decode.attn, partial_o=None, partial_m=None, partial_l=None)
                decode = replace(decode, attn=attn)
            self.mesh = replace(mesh, method="nccl", buffers={}, route_ends=None, states=None,
                                decode=decode, train_ar=None, learn_norm=None)
            current = torch.cuda.current_stream(device)
            stream = torch.cuda.Stream(device=device) if mesh.peer is None else mesh.peer.stream
            assert mesh.peer is None or stream == current, "对端归约必须在绑定流重放"
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for size in reversed(self.sizes):
                    self.capture(size)
            current.wait_stream(stream)

    def capture(self, size: int) -> None:
        """背景：各行位置可分别为141与205。前因：标量位置会覆盖较长提示的KV。
        过程：预热并捕获带存活掩码的向量推进。后果：停用行不再推进到缓存之外。"""
        from b300_rollout import Decoder, advance

        if "alive" not in Decoder.__dataclass_fields__:
            raise RuntimeError("rolling CUDA graphs require vector-position Decoder.advance")
        d = Decoder(self.arena.rows(0, size), self.ids[:size], self.pos[:size], self.logp[:size],
                    torch.cuda.CUDAGraph(), self.mesh, False, None, self.capacity, self.temperature,
                    alive=self.alive[:size])
        for _ in range(3):
            advance(d, self.w, self.cfg, self.mesh.group, False)
        stream = torch.cuda.current_stream()
        stream.synchronize()
        with torch.cuda.graph(d.graph, stream=stream):
            advance(d, self.w, self.cfg, self.mesh.group, False)
        self.graphs[size] = d

    def draw_first(self, hidden: Tensor, dest: Tensor) -> None:
        """背景：64题共512条回答。前因：复制已抽样的首词会使八条回答共享噪声。
        过程：仅复制末隐藏行，每包一次抽样。后果：各槽获得独立首词与对应概率。"""
        from b300_rollout import draw

        last = hidden.repeat_interleave(GROUP, dim=0)  # [B,H | 512,2048 | bf16 | 每题末行连续八份]
        token, prob = draw(last, self.w["lm_head.weight"], self.mesh.group, False, self.temperature)
        self.ids[dest, 0], self.logp[dest] = token, prob

    def prefill(self, prompt: Tensor, dest: Tensor) -> None:
        """背景：CPU模拟两题各141词只需前向282行。前因：八份回答必须有独立可写的缓存。
        过程：临时容量设为141，通过二维槽号广播写10层KV和30层卷积及递推状态。
        后果：仅用每题末隐藏行抽样，其他槽的缓存不变。"""
        from b300_prefill import forward

        width = prompt.size(1)
        scratch = {}
        h = forward(prompt, self.w, dict(self.cfg, capacity=width), self.mesh.group, scratch, plan=self.mesh)
        assert scratch.keys() == self.arena.cache.keys(), "预填必须覆盖全部注意力和递推层"
        slots = dest.view(-1, GROUP)  # [Q,G | 2,8 | int64 | 每题八个任意槽]
        for key, pair in scratch.items():
            for src, dst in zip(pair, self.arena.cache[key], strict=True):
                target = dst[:, :, :width] if key.endswith("self_attn.") else dst  # [S,H,T,D | 256,1,141,256 | bf16 | KV前缀]
                assert src.shape[1:] == target.shape[1:] and src.dtype == target.dtype, "预填状态布局或精度不符"
                target[slots] = src[:, None]  # [Q,G,H,K,V | 2,8,8,128,128 | fp32 | 递推状态逐题广播]
        self.draw_first(h[:, -1], dest)  # [Q,H | 2,2048 | bf16 | 每题末行]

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
        """背景：64题长短不同。前因：按宽度分组会为每种长度发射整套40层算子。
        过程：CUDA按原序累加真实词数，超过16384前结束当前包，CPU保留等长模拟。
        后果：每题完整进入一包，预填与抽样共用同一题序。"""
        stop = first + count
        if self.device.type == "cuda":
            start, used = first, 0
            for group in range(first, stop):
                width = len(prompts[group])
                assert 0 < width <= PACK_LIMIT, "预填不能拆分单题或写入空段"
                if used + width > PACK_LIMIT:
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
                block = min(MAX_PREFILL, ROUTE_LIMIT // width)
                for start in range(0, len(groups), block):
                    yield groups[start:start + block]

    def admit(self, prompts: Sequence[Tensor], first: int, count: int, out: RollingRollout, rules: StopRules) -> None:
        """背景：空槽可能为0、3、9等非连续行。前因：新题不能继承旧题的停止深度或历史。
        过程：每题取八个空槽，仅复制末隐藏行并独立抽样，逐题写真实宽度并重置行字段。
        后果：逻辑行号为题号乘8加组内序号，物理顺序不影响判分。"""
        for batch in self.admission_batches(prompts, first, count):
            chunk = [prompts[i] for i in batch]
            n = len(batch) * GROUP
            dest = self.pos.new_tensor(self.free_list[:n])  # [B | 512 | int64 | 按空槽表顺序]
            ids, widths = self.pos.new_tensor([list(batch), list(map(len, chunk))])  # [F,Q | 2,64 | int64 | 题号与真实词数]
            del self.free_list[:n]
            slots = dest.view(-1, GROUP)  # [Q,G | 64,8 | int64 | 每题八个独立槽]
            if self.device.type == "cuda":
                hidden = packed_prefill(chunk, self.w, self.cfg, self.mesh, self.arena.cache, slots)
                self.draw_first(hidden, dest)
            else:
                self.prefill(torch.stack(chunk), dest)
            self.group_id[slots] = ids[:, None]  # [Q,G | 64,8 | int64 | 题号逐槽重复]
            self.logical_id[slots] = ids[:, None] * GROUP + self.sinks[:GROUP]  # [Q,G | 64,8 | int64 | 题内序号0至7]
            self.generation_id[dest] = self.logical_id[dest] + self.generation_base + 1
            self.prompt_length[slots] = self.pos[slots] = widths[:, None]  # [Q,G | 64,8 | int64 | 按题广播下一位置]
            self.response_length[dest] = self.finish_reason[dest] = 0
            self.stop_state[dest] = self.stop_depth[dest] = 0
            self.alive[dest] = True
            self.record(dest, out, rules)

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
    def rollout(self, prompts: Sequence[Tensor], steps: int, rules: StopRules, poll: int = 8,
                min_refill_groups: int | None = None) -> RollingRollout:
        """背景：每轮只用当前版本的题。前因：若抽取下一轮填空，更新后这些回答即来自旧策略。
        过程：每8步核对空槽，256槽默认等4题，512槽等8题，余题不足则全部补入。
        后果：最后一行结束才返回，按真实解码词数除以图发射行数统计占用率。"""
        assert self.drained, "上轮未结束，禁止复用采样缓存"
        if min_refill_groups is None:
            min_refill_groups = 8 if self.slots >= 512 else 4
        if not len(prompts) or min(steps, poll, min_refill_groups) < 1:
            raise ValueError("empty round or invalid generation budget")
        limit = PACK_LIMIT if self.device.type == "cuda" else ROUTE_LIMIT
        if any(not 0 < len(p) <= min(self.capacity - steps, limit) for p in prompts):
            raise ValueError("invalid prompt width or insufficient cache")
        if rules.table is not None and rules.table.device != self.device:
            raise ValueError("stop table and decoder must share a device")
        self.drained = False
        self.alive.zero_()
        self.pos.zero_()
        self.fields.zero_()
        self.free_list = list(range(self.slots))
        n = len(prompts) * GROUP
        rows = n + self.slots
        out = RollingRollout(self.pos.new_zeros((rows, steps)), self.logp.new_zeros((rows, steps)),
                             self.pos.new_zeros(rows), self.pos.new_zeros(rows), {})
        size, cursor, calls, issued, refills = self.slots, 0, 0, 0, 0
        threshold = min(min_refill_groups, size // GROUP)
        prefill_ms = 0.
        start = perf_counter()
        while size:
            remaining = len(prompts) - cursor
            count = min(remaining, len(self.free_list) // GROUP)
            if count and count >= min(remaining, threshold):
                begin = perf_counter()
                self.admit(prompts, cursor, count, out, rules)
                refills += int(cursor > 0)
                cursor += count
                if self.pos.is_cuda:
                    torch.cuda.current_stream().synchronize()
                prefill_ms += (perf_counter() - begin) * 1000
                if cursor == len(prompts):
                    size = self.poll(size, 0)
                    if not size:
                        break
            for _ in range(poll):
                self.graphs[size].graph.replay()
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
