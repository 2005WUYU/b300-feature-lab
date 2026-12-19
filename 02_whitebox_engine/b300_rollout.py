"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/4步】
背景：采样组4卡各有62080个词和模型各层本地分片。
前因：每步重放完整提示或汇集整张248320列词表会重复读取此前全部位置。
过程：首轮按提示填充缓存，随后用单步CUDA图，跨卡只交换每行局部获胜词与分母统计。
后果：缓存与权重地址固定，重复采样以原位写入的最新权重重新预填充。
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from ablation import TP
from b300_infer import CAPACITY, Cache, Weights
from b300_mesh import Mesh
from b300_train import SHARD
from b300_mlp import Plan
from b300_linear import Projections
from b300_prefill import Prefill, forward, replay


@dataclass
class Decoder:
    """背景：图捕获时确定缓存大小与采样温度。前因：首词和后续词须使用相同分布。
    过程：解码器保存图、温度与缓存。后果：多轮重放只改张量内容。
    """
    cache: Cache
    ids: torch.Tensor
    pos: torch.Tensor
    logp: torch.Tensor
    graph: torch.cuda.CUDAGraph
    plan: Plan | Projections | Mesh | None
    greedy: bool
    switch: tuple | None
    capacity: int = CAPACITY
    temperature: float = 1.0
    alive: torch.Tensor | None = None


def draw(hidden: torch.Tensor, table: torch.Tensor, group: dist.ProcessGroup, greedy: bool,
         temperature: float = 1.0) -> tuple:
    """背景：每个位置有4段各62080个互斥候选词。
    前因：分别对局部Softmax抽样再等概率选卡会高估小概率分片。
    过程：各卡使用独立指数噪声做Gumbel抽样，合并局部最大项及未扰动分母。
    后果：每卡得到同一词号及采样分布的对数概率，贪心评估时不注入噪声。
    """
    scores = torch.mm(hidden, table.T, out_dtype=torch.float32)  # [B,V/4 | 64,62080 | fp32 | 本地词表]
    if not greedy and temperature != 1.0:
        scores.div_(temperature)
    noisy = scores if greedy else scores - torch.empty_like(scores).exponential_().log_()
    best, index = noisy.max(1)
    value = scores.gather(1, index[:, None]).squeeze(1)  # [B | 64 | fp32 | 原始分数]
    token = index + SHARD * group.rank()
    part = torch.stack((best, token.float(), value, torch.logsumexp(scores, 1)))  # [F,B | 4,64 | fp32 | 每行4项]
    buffer = part.new_empty((TP * 4, hidden.size(0)))  # [RF,B | 16,64 | fp32 | 先卡后字段]
    dist.all_gather_single(buffer, part, group=group)
    all_rows = buffer.view(TP, 4, -1)  # [R,F,B | 4,4,64 | fp32 | 词号小于2的24次方]
    rank = all_rows[:, 0].argmax(0, keepdim=True)  # [1,B | 1,64 | int64 | 获胜卡号]
    chosen = all_rows[:, 1].gather(0, rank).squeeze(0).long()  # [B | 64 | int64 | 全局词号]
    logp = all_rows[:, 2].gather(0, rank).squeeze(0) - torch.logsumexp(all_rows[:, 3], dim=0)
    return chosen, logp


def advance(d: Decoder, w: Weights, cfg: dict, group: dist.ProcessGroup, greedy: bool) -> None:
    """背景：提示141个词时，首个回答词在位置141写入KV与递推状态。
    前因：提前推进位置或把同一词写两次都会改变下一词分布。
    过程：先消费当前词并记录新词与概率，共享位置加1，逐行位置只累加存活标记。
    后果：逐行解码最多推进到最后一个缓存位置，图重放无需回读设备标量。
    """
    h = forward(d.ids, w, cfg, group, d.cache, d.pos, d.plan, d.switch)  # [B,1,H | 64,1,2560或2048 | bf16 | 单位置]
    ids, prob = draw(h[:, 0], w["lm_head.weight"], group, greedy, d.temperature)
    d.ids[:, 0].copy_(ids)
    d.logp.copy_(prob)
    if d.alive is None:
        d.pos.add_(1)
    else:
        d.pos.add_(d.alive.to(d.pos.dtype))
        d.pos.clamp_(max=d.capacity - 1)


@torch.no_grad()
def capture(prompt: torch.Tensor, w: Weights, cfg: dict, group: dist.ProcessGroup, greedy: bool,
            plan: Plan | Projections | Mesh | None = None, switch: tuple | None = None) -> Decoder:
    """背景：完整注意力层与DeltaNet层都需保持状态地址不变。
    前因：捕获期首次申请模块、初始化集合通信或编译内核可能使捕获失败。
    过程：同流预热完整前向和单步，随后只捕获各层单词前向、归约、抽样及状态推进。
    后果：每批先在图外重填所有层的状态，再复用同一张图。
    """
    batch, length = prompt.shape
    capacity = cfg.get("capacity", CAPACITY)
    assert 0 < length <= capacity - 3 and batch > 0, "预热至少需要3个空闲位置"
    d = Decoder({}, prompt[:, -1:].clone().contiguous(), prompt.new_tensor([length]),
                torch.empty(batch, dtype=torch.float32, device=prompt.device), torch.cuda.CUDAGraph(), plan, greedy, switch,
                capacity, cfg.get("temperature", 1.0))
    forward(prompt, w, cfg, group, d.cache, plan=d.plan)
    assert len(d.cache) == len(cfg["layer_types"]), "所有层都必须创建缓存"
    for _ in range(3):
        advance(d, w, cfg, group, greedy)
    torch.cuda.synchronize()
    with torch.cuda.graph(d.graph, stream=torch.cuda.current_stream()):
        advance(d, w, cfg, group, greedy)
    return d


@torch.no_grad()
def rollout(d: Decoder, prompt: torch.Tensor, w: Weights, cfg: dict, group: dist.ProcessGroup,
            steps: int, greedy: bool, events: list[torch.cuda.Event],
            pre: Prefill | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """背景：64条轨迹各输出32个Token，首词来自提示最后一个隐藏状态。
    前因：同一提示的8条轨迹共享首词分布，但必须独立抽样。
    过程：重写缓存和位置，把首词写入固定输入，后续31步逐次重放并复制结果。
    后果：回答词与其当步的概率逐列对应，提前结束部分由判分器统一屏蔽。
    """
    batch, length = prompt.shape
    assert d.greedy == greedy, "贪心评估和随机采样各自使用独立的图"
    assert d.ids.size(0) == batch and steps >= 1 and length + steps <= d.capacity == cfg.get("capacity", CAPACITY), "批量或生成长度超过采样图容量"
    labels = prompt.new_empty((steps, batch))  # [S,B | 32,64 | int64 | 按步写入]
    logp = d.logp.new_empty((steps, batch))  # [S,B | 32,64 | fp32 | 与词号同序]
    events[0].record()
    if pre is None:
        h = forward(prompt, w, cfg, group, d.cache, plan=d.plan)[:, -1, :]  # [B,H | 64,2560或2048 | bf16 | 提示末词]
    else:
        assert not greedy, "独立评估沿用全批预填充"
        h = replay(pre, prompt, d.cache)
    labels[0], logp[0] = draw(h, w["lm_head.weight"], group, greedy, d.temperature)
    d.ids[:, 0].copy_(labels[0])
    d.pos.fill_(length)
    events[1].record()
    for i in range(1, steps):
        d.graph.replay()
        labels[i].copy_(d.ids[:, 0])
        logp[i].copy_(d.logp)
    events[2].record()
    return labels.T.contiguous(), logp.T.contiguous()
