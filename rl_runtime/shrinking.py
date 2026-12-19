"""【建议Review阅读顺序第2/3步】多波变长提示的缩批解码。
背景：逻辑轨迹数可能超过常驻物理槽数，提示和回答长度均可不同。
前因：填充提示会改变因果状态，为每个宽度创建缓存又会浪费存储。
过程：按宽度稳定切波，预填公共长度后强制输入剩余提示，轮询时按需收缩。
后果：所有图共享缓存与绝对位置，输出恢复原始逻辑顺序。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from . import ModelSpec, RolloutBackend, RolloutCache
from .rollout import GraphSlot, StopRules, decoder_cache

Tensor = torch.Tensor
Prompts = Sequence[Sequence[int] | Tensor] | Tensor


def buckets(slots: int, min_bucket: int = 16) -> tuple[int, ...]:
    """背景：图的物理行数在捕获时确定。前因：为每个存活数捕获一次会浪费图存储。
    过程：从最小宽度逐次翻倍，最后补入实际槽数。
    后果：非整倍数的物理容量也能选取覆盖存活行的最小图。"""
    if slots < 1 or min_bucket < 1:
        raise ValueError("bucket sizes must be positive")
    sizes = []
    width = min_bucket
    while width < slots:
        sizes.append(width)
        width *= 2
    return (*sizes, slots)


@dataclass
class Rollout:
    """输出按逻辑行号恢复，lengths包含命中终止条件的词。"""
    tokens: Tensor
    logp: Tensor
    lengths: Tensor


class Wave:
    """槽位对应逻辑行号。停用行写独立临时行，避免动态索引同步或覆盖历史。"""

    def __init__(self, prompts: Prompts, order: list[int], output: Rollout, sizes: tuple[int, ...]) -> None:
        """背景：末波可能不满图宽。前因：空槽不得重复计分或覆盖真实行。
        过程：建立物理到逻辑映射和各槽私有停止状态，以首行填满空槽的提示。
        后果：只有原始行活跃，提示中的填充值不会进入模型。"""
        self.output, self.sizes = output, sizes
        size = next(b for b in sizes if b >= len(order))
        device = output.tokens.device
        padded = order + [order[0]] * (size - len(order))
        rows = [torch.as_tensor(prompts[i], dtype=torch.long, device=device) for i in padded]
        widths = [len(row) for row in rows]
        self.start = min(widths)
        self.end = max(widths) + output.tokens.size(1)
        self.prompt = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        self.widths = torch.tensor(widths, device=device)
        self.logical = torch.tensor(padded, device=device)
        self.alive = torch.arange(size, device=device) < len(order)
        self.sinks = torch.arange(size, device=device) + len(prompts)
        self.state = torch.zeros_like(self.logical)
        self.depth = torch.zeros_like(self.logical)

    def record(self, position: int, sampled: Tensor, logp: Tensor, rules: StopRules) -> Tensor:
        """背景：本次抽样对应绝对位置position。前因：停止和长度截断必须发生在写入后。
        过程：静态形状写入词号和概率，仅更新真实回答状态，较长提示改用已知词。
        后果：终止词保留原概率，后续采样无法重写已完成的轨迹。"""
        out = self.output
        generated = position - self.widths
        writing = self.alive & (generated >= 0)
        rows = torch.where(writing, self.logical, self.sinks)
        cols = generated.clamp(0, out.tokens.size(1) - 1)
        out.tokens[rows, cols] = sampled
        out.logp[rows, cols] = logp
        out.lengths[rows] = cols + 1
        stop, state, depth = rules.advance(sampled, out.tokens, rows, cols, self.state, self.depth)
        self.state = torch.where(writing, state, self.state)
        self.depth = torch.where(writing, depth, self.depth)
        self.alive &= ~(writing & (stop | (cols + 1 == out.tokens.size(1))))
        if position < self.prompt.size(1):
            return torch.where(generated < 0, self.prompt[:, position], sampled)
        return sampled

    def shrink(self, arena: RolloutCache, tokens: Tensor, position: int) -> Tensor:
        """背景：存活数仅在轮询点影响主机选图。前因：每词取回所有行或搬移大缓存代价高。
        过程：只读一个标量，跨越图宽时在设备端稳定排列存活槽并同步重排所有状态。
        后果：空向量表示整波结束，其余情况保留下一步输入与缓存的一一对应。"""
        live = int(self.alive.sum().item())
        if not live:
            return tokens[:0]
        size = next(b for b in self.sizes if b >= live)
        if size == len(tokens):
            return tokens
        keep = torch.argsort((~self.alive).int(), stable=True)[:size]
        arena.compact(keep, position)
        self.logical, self.alive = self.logical[keep], self.alive[keep]
        self.widths, self.prompt = self.widths[keep], self.prompt[keep]
        self.state, self.depth = self.state[keep], self.depth[keep]
        self.sinks = self.sinks[:size]
        return tokens.index_select(0, keep)


@torch.no_grad()
def rollout(engine: ShrinkingDecoder, prompts: Prompts, steps: int, rules: StopRules = StopRules(), poll: int = 1) -> Rollout:
    """背景：任意数量的逻辑轨迹可分波使用同一解码器。
    前因：逐题等长组批浪费物理槽，同一波又需共享绝对位置。
    过程：按宽度稳定排序后连续切波，公共前缀后每次只推进一个绝对位置。
    后果：同一波无新行插入，轮询间隔只影响冗余计算，计分仍在首个停止词结束。"""
    n = len(prompts)
    if not n or steps < 1 or poll < 1 or any(not 0 < len(p) <= engine.capacity - steps for p in prompts):
        raise ValueError("invalid prompts, generation budget or polling interval")
    if rules.table is not None and rules.table.device != engine.device:
        raise ValueError("compile stop rules on the decoder device")
    slots = engine.sizes[-1]
    rows = n + slots
    out = Rollout(torch.zeros((rows, steps), dtype=torch.long, device=engine.device),
                  torch.zeros((rows, steps), dtype=torch.float32, device=engine.device),
                  torch.zeros(rows, dtype=torch.long, device=engine.device))
    order = sorted(range(n), key=lambda i: len(prompts[i]))
    for base in range(0, n, slots):
        wave = Wave(prompts, order[base:base + slots], out, engine.sizes)
        tokens, logp = engine.prefill(wave.prompt[:, :wave.start].contiguous())
        for position in range(wave.start, wave.end):
            tokens = wave.record(position, tokens, logp, rules)
            if position + 1 == wave.end:
                break
            if (position - wave.start + 1) % poll == 0:
                tokens = wave.shrink(engine.arena, tokens, position)
                if not len(tokens):
                    break
            tokens, logp = engine.decode(tokens)
    return Rollout(out.tokens[:n], out.logp[:n], out.lengths[:n])


class ShrinkingDecoder:
    """按存活行数选择缓存前缀，公共位置和输入输出在所有图间共享。"""

    @torch.no_grad()
    def __init__(self, backend: RolloutBackend, spec: ModelSpec, slots: int, greedy: bool,
                 capacity: int, temperature: float, cache: RolloutCache | None = None) -> None:
        """背景：一波内所有槽按同一位置推进。前因：换图时替换位置张量会丢失进度。
        过程：分配一份公共缓冲区，从最大宽度开始绑定每个前缀。
        后果：图切换无需重新预填，CPU也可逐步执行同一调度。"""
        self.backend, self.spec, self.slots = backend, spec, slots
        self.greedy, self.capacity, self.temperature = greedy, capacity, temperature
        self.arena = self.cache = decoder_cache(backend, spec, slots, capacity, temperature, cache)
        self.sizes = buckets(slots, 1 if slots < 16 else 16)
        self.ids = torch.zeros((slots, 1), device=spec.device, dtype=torch.long)
        self.device = self.ids.device
        self.pos = self.ids.new_zeros(1)
        self.logp = torch.empty(slots, device=self.device, dtype=torch.float32)
        self.graphs = {size: GraphSlot(backend, self.cache, self.ids[:size], self.pos, self.logp[:size],
                                       greedy, capacity, temperature) for size in reversed(self.sizes)}

    def prefill(self, prompt: Tensor) -> tuple[Tensor, Tensor]:
        """背景：每波从最短提示末尾开始生成。前因：长提示的补齐词不能进入预填。
        过程：只提交所有行共有的宽度。后果：首词分布与单行预填对齐。"""
        return self.graphs[len(prompt)].prefill(prompt, self.spec.max_prefill_rows)

    def decode(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """背景：缩批会重排待消费词。前因：上一张图的前缀可能已失效。
        过程：按当前宽度写入待消费词并重放。后果：所有图共用的位置只推进一次。"""
        return self.graphs[len(tokens)].replay(tokens)

    def rollout(self, prompts: Prompts, steps: int, rules: StopRules = StopRules(), poll: int = 1) -> Rollout:
        """背景：调用方按逻辑行请求生成。前因：物理槽数可能更小。
        过程：交给多波调度循环。后果：同一实例可反复执行不同数量的轨迹。"""
        return rollout(self, prompts, steps, rules, poll)

    def close(self) -> None:
        """背景：每个宽度都持有图资源。前因：只释放最后使用的图会遗漏其他宽度。
        过程：逐一关闭。后果：所有重放入口同时失效。"""
        for graph in self.graphs.values():
            graph.close()

    teardown = close
