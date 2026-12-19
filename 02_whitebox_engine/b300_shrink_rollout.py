"""【建议Review阅读顺序第2/2步】每个TP4副本用一套缓存执行多波变宽提示和缩批解码。
背景：物理槽位限定常驻缓存大小，逻辑轨迹数可以更大。
前因：不同长度直接补齐会改变DeltaNet，而每种宽度独立捕获缓存会重复占用显存。
过程：每波预填到最短提示末端，剩余提示强制输入，所有行按同一个绝对位置推进。
后果：图只绑定缓存前缀，缩批时一次移动全部状态，返回值恢复原始逻辑顺序。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

import _legacy_root
from models.qwen35_35b_a3b.backends import CacheArena
from rl_runtime import shrinking
from rl_runtime.shrinking import Rollout, Wave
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
    return shrinking.buckets(slots)


@torch.no_grad()
def rollout(engine: ShrinkingDecoder, prompts: Prompts, steps: int, rules: StopRules, poll: int = 1) -> Rollout:
    """背景：512至1024条逻辑轨迹可分多波使用同一解码器。
    前因：逐题等长组批浪费物理槽，逐行位置又与现有解码核不符。
    过程：按宽度稳定排序后连续切波，公共前缀后每次只推进一个绝对位置。
    后果：同一波无新行插入，轮询间隔只影响冗余计算，计分仍在首个停止词结束。"""
    return shrinking.rollout(engine, prompts, steps, rules, poll)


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
