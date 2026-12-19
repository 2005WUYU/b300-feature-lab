"""【建议Review阅读顺序第2/2步】每个TP4副本用一套缓存执行多波变宽提示和缩批解码。
背景：物理槽位限定常驻缓存大小，逻辑轨迹数可以更大。
前因：不同长度直接补齐会改变DeltaNet，而每种宽度独立捕获缓存会重复占用显存。
过程：每波预填到最短提示末端，剩余提示强制输入，所有行按同一个绝对位置推进。
后果：图只绑定缓存前缀，缩批时一次移动全部状态，返回值恢复原始逻辑顺序。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING

import torch

from b300_stop_rules import BOX, TAG, StopRules

if TYPE_CHECKING:
    from b300_mesh import Mesh
    from b300_rollout import Decoder

Tensor = torch.Tensor
Cache = dict[str, tuple[Tensor, Tensor]]
Prompts = Sequence[Sequence[int] | Tensor] | Tensor


def buckets(slots: int) -> tuple[int, ...]:
    """背景：图绑定物理行数。前因：任意行数捕获会浪费图存储。
    过程：从16行开始逐次翻倍。后果：每次缩批都能选取覆盖存活行的最小图。"""
    if slots < 16 or slots & (slots - 1) or slots > 512:
        raise ValueError("slots must be a power of two from 16 to 512")
    return tuple(1 << i for i in range(4, slots.bit_length()))


@dataclass
class CacheArena:
    """词表以外的40层状态只有一套物理存储，所有缓存视图都保持原始行步长。"""
    cache: Cache

    @classmethod
    def allocate(cls, slots: int, capacity: int, cfg: dict, device: torch.device) -> CacheArena:
        """背景：每卡有一个KV头和八个值头。前因：逐宽度预填图可能私有化整份缓存。
        过程：在捕获前按最大物理批量建立连续KV、卷积历史和FP32递推状态。
        后果：预填及重放均只会原位写入，不会替换底层存储。"""
        assert cfg["hidden_size"] == 2048 and 0 < capacity <= 65536, "需要35B的合法缓存容量"
        regions = {}
        for i, kind in enumerate(cfg["layer_types"]):
            if kind == "full_attention":
                kv = (slots, 1, capacity, 256), torch.bfloat16
                regions[f"layers.{i}.self_attn."] = kv, kv
            else:
                assert kind == "linear_attention", "未知缓存层类型"
                history = (slots, 2048, 3), torch.bfloat16
                state = (slots, 8, 128, 128), torch.float32
                regions[f"layers.{i}.linear_attn."] = history, state
        size = sum(prod(shape)*dtype.itemsize for pair in regions.values() for shape, dtype in pair)
        arena = torch.zeros(size, dtype=torch.uint8, device=device)
        cache, offset = {}, 0
        for key, pair in regions.items():
            views = []
            for shape, dtype in pair:
                end = offset + prod(shape)*dtype.itemsize
                values = arena[offset:end].view(dtype)  # [N | 33554432 | bf16或fp32 | 32字节对齐段]
                views.append(values.reshape(shape))  # [B,H,T,D | 256,1,4096,256 | bf16或fp32 | 槽位优先]
                offset = end
            cache[key] = views[0], views[1]
        assert offset == size, "缓存区未完全分配"
        return cls(cache)

    def rows(self, start: int, end: int) -> Cache:
        """背景：预填可分小块，解码只用前缀。前因：高级索引会创建独立副本。
        过程：沿槽位轴取连续区间。后果：Decoder和预填写入同一地址。"""
        return {key: (a[start:end], b[start:end]) for key, (a, b) in self.cache.items()}

    def compact(self, keep: Tensor, position: int) -> None:
        """背景：源槽和目标槽可能重叠。前因：原位逐行重排会覆盖尚未读取的源状态。
        过程：每次仅暂存一个张量选中的行，KV只复制已经写过的位置。
        后果：图地址固定且卷积、递推和KV均按同一置换移动。"""
        for key, pair in self.cache.items():
            for tensor in pair:
                used = tensor[:, :, :position] if key.endswith("self_attn.") else tensor
                used[:len(keep)].copy_(used.index_select(0, keep))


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

    def shrink(self, arena: CacheArena, tokens: Tensor, position: int) -> Tensor:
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
def rollout(engine: ShrinkingDecoder, prompts: Prompts, steps: int, rules: StopRules, poll: int = 1) -> Rollout:
    """背景：512至1024条逻辑轨迹可分多波使用同一解码器。
    前因：逐题等长组批浪费物理槽，逐行位置又与现有解码核不符。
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
    """每个实例由一个副本串行复用，采样和贪心模式在构造时确定。"""

    @torch.no_grad()
    def __init__(self, w: dict[str, Tensor], cfg: dict, mesh: Mesh, slots: int = 256,
                 greedy: bool = False, prefill_rows: int = 16384, arena: CacheArena | None = None) -> None:
        """背景：原有对端通信区可能只支持固定64行。前因：直接跨图复用会写错行或失效。
        过程：有对端区时沿用绑定流，仅64行图使用它。先捕获最大图固定注意力工作区。
        后果：采样与贪心图可串行复用同一缓存，原Mesh配置不改变。"""
        from b300_rl import CAPACITY

        assert not mesh.training and mesh.group.size() == 4, "需要独立TP4采样副本"
        assert 0 < prefill_rows <= 32768, "预填块不能超过专家路由上限"
        decode = mesh.decode
        if decode is not None and decode.attn is not None:
            # 分片区扩容会替换指针，原解码器可能仍有图绑定旧区。
            attn = replace(decode.attn, partial_o=None, partial_m=None, partial_l=None)
            decode = replace(decode, attn=attn)
        self.mesh = replace(mesh, method="nccl", buffers={}, route_ends=None, states=None,
                            decode=decode, train_ar=None, learn_norm=None)
        self.device = w["lm_head.weight"].device
        self.cfg, self.w, self.greedy = dict(cfg), w, greedy
        self.capacity = cfg.get("capacity", CAPACITY)
        self.temperature = cfg.get("temperature", 1.0)
        self.prefill_rows, self.sizes = prefill_rows, buckets(slots)
        assert self.device == torch.device("cuda", torch.cuda.current_device()) and self.temperature > 0, "采样设备或温度错误"
        self.arena = arena or CacheArena.allocate(slots, self.capacity, cfg, self.device)
        assert all(len(a) >= slots and a.device == self.device for a, _ in self.arena.cache.values()), "缓存槽位或设备错误"
        self.ids = torch.zeros((slots, 1), device=self.device, dtype=torch.long)
        self.logp = torch.empty(slots, device=self.device, dtype=torch.float32)
        self.pos = self.ids.new_zeros(1)
        self.graphs: dict[int, Decoder] = {}
        current = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device) if mesh.peer is None else mesh.peer.stream
        assert mesh.peer is None or stream == current, "对端解码必须在初始化流重放"
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for size in reversed(self.sizes):
                self.capture(size)
        current.wait_stream(stream)

    def capture(self, size: int) -> None:
        """背景：每张图复用advance的完整采样及位置推进。前因：缓存不能由各宽度独立创建。
        过程：在一次性预热期间绑定行前缀，重置预热位置再捕获，不捕获任何预填张量。
        后果：切换图时只需写入下一词，位置由同一个设备标量维护。"""
        from b300_rollout import Decoder, advance

        d = Decoder(self.arena.rows(0, size), self.ids[:size], self.pos, self.logp[:size],
                    torch.cuda.CUDAGraph(), self.mesh, self.greedy, None, self.capacity, self.temperature)
        for _ in range(3):
            d.pos.zero_()
            advance(d, self.w, self.cfg, self.mesh.group, self.greedy)
        d.pos.zero_()
        torch.cuda.current_stream().synchronize()
        with torch.cuda.graph(d.graph, stream=torch.cuda.current_stream()):
            advance(d, self.w, self.cfg, self.mesh.group, self.greedy)
        self.graphs[size] = d

    def prefill(self, prompt: Tensor) -> tuple[Tensor, Tensor]:
        """背景：物理槽数乘提示宽度可能大于路由行数限制。前因：一次预填超限或为每宽度保留图都不可取。
        过程：按行切小块直接覆盖缓存视图，只保留末词，再对整波独立采样。
        后果：每波第一词继承正确提示，所有解码图共用重置后的位置。"""
        from b300_prefill import forward
        from b300_rollout import draw

        size, width = prompt.shape
        if width > 32768:
            raise ValueError("a single prefill exceeds the EP kernel row limit")
        block = max(1, self.prefill_rows // width)
        last = self.w["lm_head.weight"].new_empty((size, 2048))
        for first in range(0, size, block):
            end = min(first + block, size)
            cache = self.arena.rows(first, end)
            h = forward(prompt[first:end], self.w, self.cfg, self.mesh.group, cache, plan=self.mesh)
            last[first:end].copy_(h[:, -1])
            del h
        self.pos.fill_(width)
        return draw(last, self.w["lm_head.weight"], self.mesh.group, self.greedy, self.temperature)

    def decode(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """背景：首词或强制提示来自图外。前因：重排后原输入前缀已经过期。
        过程：将待消费词写入对应宽度的图并重放。后果：返回下一词和同步产生的概率。"""
        d = self.graphs[len(tokens)]
        d.ids[:, 0].copy_(tokens)
        d.graph.replay()
        return d.ids[:, 0], d.logp
