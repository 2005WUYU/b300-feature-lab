"""【建议Review阅读顺序第1/2步】用独立双层因果专家模型实现运行时的全部回调。
背景：运行时只知道张量批次、缓存视图和有序优化器状态。
前因：共享模型插件会使层名、路由和物理缓存的隐式依赖逃过验证。
过程：手写两层注意力和专家、分槽缓存及Adam，设备模式接入三个通用算子。
后果：同一训练和采样流程能在纯CPU环境执行，也能在设备上验证融合路径。
"""
from __future__ import annotations

from collections.abc import Sequence
import math
import torch
import torch.distributed as dist
import torch.nn.functional as F

from b300_ops import ExpertWeights, Mxfp8MoESpec, ParamSpec, VocabSpec
from rl_runtime import (Batch, Microbatch, ModelSpec, OptimizerAdapter, Policy, RolloutBackend,
                        RolloutCache, RuntimeBundle, Topology, TrainBackend, ppo_active)
from rl_runtime.rollout import sample_tokens

T = torch.Tensor
H, I, E, K, V, D, GROUP = 512, 384, 8, 2, 32000, 64, 3
HEADS = H // D
MOE = Mxfp8MoESpec(H, I, E, K)


def routed(x: T, router: T, up: T, down: T, context: object | None) -> T:
    """背景：训练和采样都需按词选择两个专家，门和值各占一半。
    前因：动态图路由的有效行数无法在采样图内同步到主机。
    过程：训练可使用原生路由，参考路径并行计算各专家并只归并选中的输出。
    后果：路由权重参与反传，采样路径保持静态张量大小。
    """
    scores, ids = F.linear(x, router).float().topk(K, dim=-1)
    prob = scores.softmax(-1).to(x.dtype)
    if context is not None:
        from b300_ops.mxfp8_moe import mxfp8_moe_apply
        from b300_ops.routing import build_layout
        return mxfp8_moe_apply(x, prob, up, down, build_layout(ids, E, 0), MOE, context=context)
    gate, value = (x @ up.mT).chunk(2, dim=-1)
    outputs = (F.silu(gate) * value) @ down.mT
    rows = torch.arange(len(x), device=x.device)[:, None]
    return (outputs[ids, rows] * prob[..., None]).sum(1)


def attention(q: T, k: T, v: T, cache: T | None, slots: T | None, pos: T | None,
              alive: T | None, mask: T | None) -> T:
    """背景：预填可能一题多槽，解码可能各行位置不同。
    前因：死槽写入或读取尾部旧值会污染复用后的回答。
    过程：预填按槽号复制前缀，解码在各自位置写入并屏蔽未来键。
    后果：预填与增量解码共享同一因果定义，缓存原址不变。
    """
    if cache is not None and slots is not None:
        copies = slots.numel() // len(q)
        prefix = torch.stack((k, v)).repeat_interleave(copies, dim=1)
        cache[:, slots, :q.size(1)] = prefix
    if pos is not None:
        rows = torch.arange(len(q), device=q.device)
        col = pos.ravel().expand_as(rows).clamp(0, cache.size(2) - 1)
        update = torch.stack((k[:, 0], v[:, 0]))
        if alive is not None:
            update = torch.where(alive[None, :, None, None], update, cache[:, rows, col])
        cache[:, rows, col] = update
        k, v = cache.unbind()
        mask = torch.arange(k.size(1), device=q.device) <= col[:, None, None, None]
    y = F.scaled_dot_product_attention(q.movedim(2, 1), k.movedim(2, 1), v.movedim(2, 1),
                                       attn_mask=mask, is_causal=mask is None)
    return y.movedim(1, 2).reshape(-1, H)  # [B*T,H | 16,512 | float | 按词合并查询头]


class ToyModel:
    """参数字典、采样投影和优化器均归模型实例所有。"""

    def __init__(self, device: torch.device, dp: dist.ProcessGroup | None) -> None:
        """背景：训练参数和采样图必须独立重建。
        前因：恢复时替换张量会破坏描述符和已捕获图。
        过程：按插入顺序创建全部权重、主副本、动量及独立的采样投影。
        后果：优化器按同一顺序暴露可原位写入的张量。
        """
        self.device, self.dp = device, dp
        self.gpu = device.type == "cuda"
        self.dtype = torch.bfloat16 if self.gpu else torch.float32
        shapes = {"tok_emb": (V, H)}
        for i in range(2):
            prefix = f"blocks.{i}."
            shapes[prefix + "attn_qkv"] = (3 * H, H)
            shapes[prefix + "attn_out"] = (H, H)
            shapes[prefix + "router"] = (E, H)
            shapes[prefix + "moe_up"] = (E, 2 * I, H)
            shapes[prefix + "moe_down"] = (E, H, I)
        shapes["readout"] = (V, H)
        self.weights = {}
        for name, shape in shapes.items():
            std = 1.0 if name == "tok_emb" else 0.6 / math.sqrt(shape[-1])
            p = torch.empty(shape, device=device, dtype=self.dtype).normal_(std=std)
            self.weights[name] = p.requires_grad_(True)
        self.head = self.weights["readout"].detach().clone()
        self.masters = [v.detach().float() for v in self.weights.values()]
        self.step, self.lr = 0, 0.0001
        self.context = None
        if self.gpu:
            from b300_ops.mxfp8_moe import Mxfp8Context
            from b300_ops.optim import build_wire_adam
            pairs = [ExpertWeights(self.weights[f"blocks.{i}.moe_up"], self.weights[f"blocks.{i}.moe_down"])
                     for i in range(2)]
            self.context = Mxfp8Context(MOE, pairs, max_tokens=64)
            specs = [ParamSpec(w, m, 2 if name == "readout" else 0, None, 1.0, 1)
                     for (name, w), m in zip(self.weights.items(), self.masters, strict=True)]
            self.opt = build_wire_adam(specs, self.lr)
            self.moments = self.opt.moments
        else:
            self.moments = [(torch.zeros_like(m), torch.zeros_like(m)) for m in self.masters]

    def forward(self, ids: T, cache: T | None = None, slots: T | None = None,
                pos: T | None = None, alive: T | None = None, mask: T | None = None) -> T:
        """背景：两层独立的预归一化残差块共享输入序列布局。
        前因：打包边界不能通过位置索引或左填充推断。
        过程：逐层执行因果注意力和路由专家，按外部掩码隔离打包序列。
        后果：输出每个输入位置的最终隐藏值，不包含词表投影。
        """
        b, t = ids.shape
        w = self.weights
        x = F.embedding(ids, w["tok_emb"]).reshape(-1, H)  # [B*T,H | 16,512 | float | 词优先]
        for i in range(2):
            prefix = f"blocks.{i}."
            qkv = F.linear(F.layer_norm(x, (H,)), w[prefix + "attn_qkv"])
            parts = qkv.reshape(b, t, 3, HEADS, D)  # [B,T,3,N,D | 2,8,3,8,64 | float | 头内连续]
            layer = None if cache is None else cache[i]
            y = attention(*parts.unbind(2), layer, slots, pos, alive, mask)
            x = x + F.linear(y, w[prefix + "attn_out"])
            x = x + routed(F.layer_norm(x, (H,)), w[prefix + "router"], w[prefix + "moe_up"],
                           w[prefix + "moe_down"], self.context if cache is None else None)
        return F.layer_norm(x, (H,)).reshape(b, t, H)  # [B,T,H | 2,8,512 | float | 每词隐藏行]

    def allocate(self, slots: int, capacity: int) -> RolloutCache:
        """背景：不同解码器有独立缓存和各层键值。
        前因：重排存活槽时源行可能与目标重叠。
        过程：先按索引收集到独立张量，再写回原缓存前缀并提供原位清零。
        后果：压缩、槽位复用和图重放期间基地址稳定。
        """
        kv = torch.zeros(2, 2, slots, capacity, HEADS, D, device=self.device, dtype=self.dtype)

        def compact(keep: T, position: int) -> None:
            """背景：存活槽可能不连续。前因：旧行可被覆盖。
            过程：先收集再写入整个槽。后果：各层前缀同步迁移。"""
            kv[:, :, :len(keep)].copy_(kv.index_select(2, keep))

        def reset(idx: T) -> None:
            """背景：槽位会重用。前因：旧键值不能泄漏。
            过程：按物理行号清零。后果：其他行保持不变。"""
            kv.index_fill_(2, idx.ravel(), 0)

        return RolloutCache(slots, capacity, lambda a, b: kv[:, :, a:b], compact, reset,
                            lambda: tuple(t.data_ptr() for pair in kv for t in pair))

    @torch.no_grad()
    def prefill(self, prompts: Sequence[T], dest: T, cache: RolloutCache) -> T:
        """背景：每个变长提示只需计算一次。
        前因：右侧填充末行不是最后一个真实词。
        过程：复制目标槽前缀并按原长度取末行。
        后果：每题只返回一个可供独立抽样的向量。
        """
        batch = torch.nn.utils.rnn.pad_sequence(list(prompts), batch_first=True)
        slots = dest.ravel()
        cache.reset(slots)
        x = self.forward(batch, cache.rows(0, cache.slots), slots)
        last = slots.new_tensor([len(p) - 1 for p in prompts])
        return x[torch.arange(len(prompts), device=self.device), last]

    @torch.no_grad()
    def decode(self, ids: T, pos: T, alive: T | None, view: object) -> T:
        """背景：一步只消费一个待处理词。前因：图可能含停用槽。
        过程：带位置和存活掩码执行前向。后果：输出按槽排列的末行。"""
        return self.forward(ids.ravel()[:, None], view, pos=pos, alive=alive)[:, 0]

    @torch.no_grad()
    def sample(self, hidden: T, greedy: bool, temperature: float) -> tuple[T, T]:
        """背景：解码器支持贪心与有温度的随机抽样。
        前因：采样概率必须对应同一个归一化分布。
        过程：使用独立指数噪声抽样并取命中词概率。
        后果：恢复生成器状态足以重现随机路径。
        """
        return sample_tokens(F.linear(hidden, self.head), None, greedy, temperature, V)

    def targets(self, batch: Batch) -> tuple[T, T, T, T]:
        """背景：两种批次的标签都监督前驱词。
        前因：紧凑行不能看到其他段的键值。
        过程：对段号相同的下三角执行注意力，按各自布局抽取监督行。
        后果：冻结和反传使用相同的标签顺序。
        """
        if isinstance(batch, Microbatch):
            h = self.forward(batch.inputs)[batch.row, batch.position]
            return h, batch.labels, batch.old, batch.advantage
        seq = batch.seq_idx.ravel()
        mask = (seq[:, None] == seq).tril()
        h = self.forward(batch.tokens[None], mask=mask)[0, batch.response_hidden_idx]
        return h, batch.response_labels, batch.response_old_logp, batch.response_adv

    @torch.no_grad()
    def freeze(self, batch: Batch, policy: Policy) -> T:
        """背景：多次更新前固定行为基线。前因：生成时可能采用不同精度。
        过程：从训练投影取目标词对数概率。后果：冻结结果不持有计算图。"""
        hidden, labels, _, _ = self.targets(batch)
        head = self.weights["readout"]
        if self.gpu:
            from b300_ops.grpo_head.fused import selected_logpi
            return selected_logpi(hidden, head, labels, VocabSpec(V), policy.temperature)
        pi = (F.linear(hidden, head) / policy.temperature).log_softmax(-1)
        return pi.gather(1, labels[:, None])[:, 0]

    def backward(self, batch: Batch, denominator: int, tis: bool, policy: Policy,
                 frozen: T | None) -> tuple[T, T | None]:
        """背景：高侧单边宽度也会激活比率目标。
        前因：将采样概率误作冻结基线会改变第二次更新。
        过程：参考路径直接求目标导数，设备路径反传融合头返回的隐藏梯度。
        后果：普通叶子累积梯度，独立词表梯度交给运行时汇总。
        """
        h, labels, rollout, adv = self.targets(batch)
        head = self.weights["readout"]
        if self.gpu:
            from b300_ops.grpo_head.fused import policy_head_fast
            with torch.no_grad():
                pi, dx, dw = policy_head_fast(h, head, labels, rollout, adv, VocabSpec(V), tis,
                                              denominator, policy.temperature, frozen, policy.low, policy.high)
            h.backward(dx.to(h.dtype))
            return pi, dw
        scores = F.linear(h, head) / policy.temperature
        pi = scores.log_softmax(-1).gather(1, labels[:, None])[:, 0]
        if ppo_active(policy.low, policy.high, frozen):
            old = rollout if frozen is None else frozen
            if tis and frozen is not None:
                adv = adv * (old - rollout).exp().clamp(0.5, 2)
            ratio = (pi - old).exp()
            reward = ratio * adv
            if policy.low or policy.high:
                reward = torch.minimum(reward, adv * ratio.clamp(1 - policy.low, 1 + policy.high))
        else:
            scale = (pi.detach() - rollout).exp().clamp(0.5, 2) if tis else 1
            reward = pi * adv * scale
        (-reward.sum() / denominator).backward()
        return pi.detach(), None

    def zero_grad(self) -> None:
        """背景：跳过的更新也可能已反传。前因：残余梯度影响下一批。
        过程：释放所有叶子梯度。后果：空副本可贡献全零张量。"""
        for p in self.weights.values():
            p.grad = None

    def restore(self, step: int, lr: float) -> None:
        """背景：步号参与偏差校正。前因：只恢复动量会改变学习轨迹。
        过程：同步两个后端的进度。后果：下一步使用正确的指数。"""
        self.step, self.lr = step, lr
        if self.gpu:
            self.opt.step, self.opt.lr = step, lr

    @torch.no_grad()
    def apply(self, head_grad: T | None, lr: float, limit: float) -> float:
        """背景：分母覆盖全部副本，局部批次可能为空。
        前因：未参与反传的副本也必须进入相同的归约。
        过程：按序求和、裁剪，再用无衰减Adam更新并同步主副本。
        后果：只有实际提交推进步号，所有副本得到一致的参数。
        """
        from rl_runtime.training import global_clip
        grads = []
        for key, p in self.weights.items():
            explicit = self.gpu and key == "readout"
            g = head_grad if explicit else p.grad
            if g is None:
                g = torch.zeros_like(p, dtype=torch.float32 if explicit else p.dtype)
            if self.dp is not None:
                dist.all_reduce(g, group=self.dp)
            grads.append(g.contiguous())
        norm = global_clip([(g, 1) for g in grads], None, limit)
        if self.gpu:
            from b300_ops.optim import pack_gradients, step_wire
            self.opt.lr = lr
            pack_gradients(self.opt, grads)
            step_wire(self.opt)
        else:
            n = self.step + 1
            for w, (m, v), g in zip(self.masters, self.moments, grads, strict=True):
                m.lerp_(g, 0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                denom = v.sqrt().div_(math.sqrt(1 - 0.999**n)).add_(1e-8)
                w.addcdiv_(m, denom, value=-lr / (1 - 0.9**n))
        self.step, self.lr = self.step + 1, lr
        self.zero_grad()
        return norm

    @torch.no_grad()
    def refresh(self) -> float:
        """背景：采样图引用独立投影。前因：重新绑定地址不会更新捕获图。
        过程：原位复制训练投影。后果：后续抽样立即反映新权重。"""
        self.head.copy_(self.weights["readout"])
        return 0.0 if self.context is None else self.context.refresh()


def build_bundle(gpu: bool = False, dp: dist.ProcessGroup | None = None) -> RuntimeBundle:
    """背景：运行时只接收冻结的接口集合。前因：测试不能向调度器暴露模型细节。
    过程：绑定同一实例的回调并明确通信组和对齐边界。后果：重建时获得完全独立的状态。"""
    device = torch.device("cuda", torch.cuda.current_device()) if gpu else torch.device("cpu")
    model = ToyModel(device, dp)
    spec = ModelSpec(H, V, device, model.dtype, 32, 64, 128, 32, 8)
    train = TrainBackend(model.freeze, model.backward, model.refresh, model.zero_grad)
    rollout = RolloutBackend(model.allocate, model.prefill, model.decode, model.sample, model.refresh)
    optimizer = OptimizerAdapter(lambda: list(model.weights.items()), lambda: model.masters, lambda: model.moments,
                                 lambda: model.step, lambda: model.lr, model.restore, model.apply,
                                 lambda: None, model.zero_grad)
    return RuntimeBundle(spec, Topology(None, None, dp, dp), train, rollout, optimizer)
