"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：4B和35B训练采样把8道等长题各重复8次，解码图已绑定64行缓存。
前因：预填充中按层发射数千个内核，即使少算7份相同提示也可能仍受主机限制。
过程：按提示长度捕获全批或每题一行的前向，后者在图内复制全部状态。
后果：首词抽样保持在图外，每条回答独立写缓存。改变批量会改变浮点运算顺序。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

import _legacy_root
from models.qwen35_35b_a3b import Cache, Weights
from b300_infer import dense_hidden
from b300_mesh import Mesh, mesh_hidden

if TYPE_CHECKING:
    from b300_mlp import Plan
    from b300_linear import Projections


@dataclass
class Prefill:
    """一张图只绑定一个长度、一套权重及一个解码器的缓存。"""
    graph: torch.cuda.CUDAGraph
    ids: torch.Tensor
    last: torch.Tensor
    copies: int
    source: Cache
    target: Cache


def forward(ids: torch.Tensor, w: Weights, cfg: dict, group: dist.ProcessGroup,
            cache: Cache | None = None, position: torch.Tensor | None = None,
            plan: Plan | Projections | Mesh | None = None, switch: tuple | None = None) -> torch.Tensor:
    """背景：训练与采样在同一角色内复用词表与主干分片。
    前因：4B和35B的分片布局、专家路由与通信缓冲不同。
    过程：依据启动时建立的执行计划选择稠密或专家路径，核对通信域。
    后果：图捕获和反向都通过同一入口使用对应模型的全部层。
    """
    if isinstance(plan, Mesh):
        assert plan.group is group and switch is None, "35B通信域或缓冲归属错误"
        return mesh_hidden(ids, w, cfg, plan, cache, position)
    return dense_hidden(ids, w, cfg, group, cache, position, plan, switch)


def fanout(cache: Cache, target: Cache, copies: int) -> None:
    """背景：线性注意力有卷积历史与FP32递推状态，完整注意力有键值缓存。
    前因：广播视图会导致同一题的回答在首个不同词之后彼此覆盖。
    过程：只为目标增加题目和副本两个逻辑维度，向预分配的独立行写入初始状态。
    后果：保留解码图捕获时的地址、步幅和类型。
    """
    assert cache.keys() == target.keys() and len(cache) in (32, 40), "缓存必须覆盖相同的全部层"
    for key, pair in cache.items():
        for src, dst in zip(pair, target[key], strict=True):
            assert dst.size(0) == src.size(0) * copies and dst.shape[1:] == src.shape[1:], "缓存形状不匹配"
            assert dst.stride(0) > 0 and dst.dtype == src.dtype, "解码行需独立且同类型"
            rows = dst.unflatten(0, (src.size(0), copies))  # [Q,G,H,L,D | 8,8,1,256,256 | bf16或fp32 | 题目连续]
            rows.copy_(src[:, None])


@torch.no_grad()
def prepare(prompt: torch.Tensor, w: Weights, cfg: dict, group: dist.ProcessGroup, target: Cache,
            plan: Plan | Projections | Mesh | None, copies: int) -> Prefill:
    """背景：每个提示长度只需初始化一次通信、注意力内核和CuTe投影。
    前因：捕获期间创建外部缓存可能改变后续重复使用的指针。
    过程：先在同一流上预热，捕获从提示到末词和缓存写回的操作。
    后果：全批图直接写解码器，缩批图额外保留8行工作区。两者都不消耗随机数。
    """
    assert copies in (1, 8) and prompt.size(0) == 64 and len(target) == len(cfg["layer_types"]), "需要64行已初始化的解码器"
    ids = prompt[::copies].clone().contiguous()  # [Q,T | 8,144 | int64 | 长度专用]
    cache = target if copies == 1 else {}
    forward(ids, w, cfg, group, cache, plan=plan)
    if copies > 1:
        fanout(cache, target, copies)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        hidden = forward(ids, w, cfg, group, cache, plan=plan)  # [Q,T,H | 8,144,2560 | bf16 | 末维连续]
        last = hidden[:, -1].contiguous()  # [Q,H | 8,2560 | bf16 | 末词]
        if copies > 1:
            fanout(cache, target, copies)
            last = last.repeat_interleave(copies, dim=0)  # [B,H | 64,2560 | bf16 | 每题8行]
    graph.replay()
    torch.cuda.synchronize()
    return Prefill(graph, ids, last, copies, cache, target)


@torch.no_grad()
def replay(pre: Prefill, prompt: torch.Tensor, target: Cache) -> torch.Tensor:
    """背景：解码器只有一份可写状态，每批必须重新填充。
    前因：缩批时若连续8行不相等，取首行将悄悄替换真实提示。
    过程：先核对目标、长度和各组内容，在当前流复制新词号并重放。
    后果：只复用图和存储，每次都重新读取当前权重。
    """
    assert pre.target is target and prompt.shape == (64, pre.ids.size(1)), "预填充图和解码器不匹配"
    assert prompt.dtype == pre.ids.dtype and prompt.device == pre.ids.device, "词号须为同卡同类型"
    if pre.copies > 1:
        grouped = prompt.unflatten(0, (-1, pre.copies))  # [Q,G,T | 8,8,144 | int64 | 每题8份]
        assert torch.equal(grouped, grouped[:, :1].expand_as(grouped)), "共享预填充需要连续相同的8条提示"
    pre.ids.copy_(prompt[::pre.copies])
    pre.graph.replay()
    return pre.last
