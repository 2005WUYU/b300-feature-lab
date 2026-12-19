"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：4B和35B词表都有248320项，TP4后每卡62080项。
前因：32768个位置一次生成完整FP32词表会占用约30.31GiB。
过程：每次只处理2048行和本地词表，归约行统计后立即计算选中Token的两路梯度。
后果：最大单份局部FP32投影为485MiB，全词表只在独立的正确性测试中物化。
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

from safetensors import safe_open
import torch
import torch.distributed as dist
import torch.nn.functional as F

import _legacy_root
from models.qwen35_35b_a3b.blocks import VOCAB
from rl_runtime import ppo_active
from ablation import AblationConfig, DENSE, TP, v0, v8, v9
from b300_infer import Weights
from b300_grpo_head import LOWER, UPPER, policy_head_fast, policy_metrics, policy_weight, validate_policy
from b300_mesh import Mesh
from b300_optim import WireAdam, apply_wire, wire_adam
from b300_prefill import forward
from b300_tp import KV, PER_HEAD, copies
from b300_rl import advantages, clip_gradients
from prepare_assets import LAB

if TYPE_CHECKING:
    from b300_linear import Projections

SHARD = VOCAB // TP
CHUNK = 2048
WIDTH = 2560


def policy_head(hidden: torch.Tensor, head: torch.Tensor, labels: torch.Tensor, rollout: torch.Tensor,
                advantage: torch.Tensor, group: dist.ProcessGroup, cfg: AblationConfig,
                total_tokens: int | None = None, temperature: float = 1.0, old_logpi: torch.Tensor | None = None,
                ppo_clip_low: float = 0.0, ppo_clip_high: float = 0.0) -> tuple[torch.Tensor, ...]:
    """背景：2049个有效Token分为2048行和最后1行，每卡独立持有62080行词表。
    前因：单卡Softmax分母不完整，标签也可能属于其他3张卡。
    过程：按指定温度求全组最大值与指数分母，用逐词TIS或有符号PPO权重直接反传。
    后果：返回每Token对数概率、全组隐藏层梯度和本地输出头梯度，调用者负责共享词表的嵌入梯度。
    """
    assert not torch.is_grad_enabled(), "此入口显式返回两路梯度，应在no_grad中调用以释放分块临时量"
    assert group.size() == TP and head.shape == (SHARD, hidden.size(-1)), "每卡必须持有独立62080行词表"
    assert head.dtype == hidden.dtype == torch.bfloat16, "敏感输出头只接收BF16，禁止INT8与FP64"
    assert hidden.is_cuda and hidden.ndim == 2, "仅处理无填充的二维GPU隐藏状态"
    assert labels.dtype == torch.long and rollout.dtype == advantage.dtype == torch.float32, "标签为int64，策略统计为FP32"
    tokens = hidden.size(0)
    assert tokens and labels.shape == rollout.shape == advantage.shape == (tokens,), "标签与优势必须逐有效Token对齐"
    assert all(t.device == hidden.device for t in (head, labels, rollout, advantage)), "所有输入必须位于同一张训练卡"
    assert torch.isfinite(rollout).all().item() and torch.isfinite(advantage).all().item(), "采样概率和优势必须有限"
    assert ((labels >= 0) & (labels < VOCAB)).all().item(), "标签越界会导致没有任何卡持有目标词"
    validate_policy(temperature, ppo_clip_low, ppo_clip_high)
    if old_logpi is not None:
        assert old_logpi.shape == rollout.shape and old_logpi.device == rollout.device, "旧策略必须与采样逐词对齐"
        assert old_logpi.dtype == torch.float32 and torch.isfinite(old_logpi).all().item(), "旧策略需为有限FP32"
    offset = group.rank() * SHARD
    logpi = torch.empty_like(rollout)  # [T | 32768 | fp32 | 有效Token连续]
    dx = torch.empty_like(hidden, dtype=torch.float32)  # [T,H | 32768,2048 | fp32 | 行主序]
    dw = torch.zeros_like(head, dtype=torch.float32)  # [V/4,H | 62080,2048 | fp32 | 行主序]
    for begin in range(0, tokens, CHUNK):
        part = slice(begin, begin + CHUNK)
        x = hidden[part]  # [C,H | 2048,2048 | bf16 | 行主序]
        local = labels[part] - offset  # [C | 2048 | int64 | 局部词号]
        owns = (local >= 0) & (local < SHARD)  # [C | 2048 | bool | 连续]
        index = local.clamp(0, SHARD - 1).unsqueeze(1)  # [C,1 | 2048,1 | int64 | 列向量]
        # 背景：第62080号词属于第1张卡，第0张卡是其相邻分片。
        # 前因：先在本卡减本地最大值再跨卡求和会混用四个不同基准。
        # 过程：各卡统一减全局最大值，只有拥有目标词的卡贡献移位后的目标分数。
        # 后果：用两次小向量归约即可求全局概率，不需要跨卡汇集词表。
        scores = torch.mm(x, head.T, out_dtype=torch.float32)  # [C,V/4 | 2048,62080 | fp32 | 词表连续]
        if temperature != 1.0:
            scores.div_(temperature)
        maximum = scores.amax(1)  # [C | 2048 | fp32 | 连续]
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
        scores.sub_(maximum[:, None])  # [C,V/4 | 2048,62080 | fp32 | 每行共用最大值]
        chosen = scores.gather(1, index).squeeze(1) * owns  # [C | 2048 | fp32 | 目标分数]
        probs = scores.exp_()  # [C,V/4 | 2048,62080 | fp32 | 原地复用]
        stats = torch.stack((probs.sum(1), chosen))  # [2,C | 2,2048 | fp32 | 行主序]
        dist.all_reduce(stats, group=group)
        logpi[part] = stats[1] - stats[0].log()  # [C | 2048 | fp32 | 有效Token连续]
        frozen = None if old_logpi is None else old_logpi[part]  # [C | 2048 | fp32 | 同块旧策略]
        weight = policy_weight(logpi[part], rollout[part], advantage[part], total_tokens or tokens,
                               cfg.use_grpo_tis_clip, temperature, frozen, ppo_clip_low, ppo_clip_high)
        probs.div_(stats[0, :, None])  # [C,V/4 | 2048,62080 | fp32 | 行分母广播]
        probs.scatter_add_(1, index, -owns.float()[:, None])  # [C,V/4 | 2048,62080 | fp32 | 原地减独热值]
        grad = probs.mul_(weight[:, None]).bfloat16()  # [C,V/4 | 2048,62080 | bf16 | 行主序]
        torch.mm(grad, head, out_dtype=torch.float32, out=dx[part])
        torch.addmm(dw, grad.T, x, out_dtype=torch.float32, out=dw)
        del scores, probs, grad
    dist.all_reduce(dx, group=group)
    return logpi, dx, dw


def optimizer_tp(w: Weights, learning_rate: float, fast: bool = False) -> torch.optim.AdamW | WireAdam:
    """背景：4B共享词表有426个独立参数，35B独立输出头有573个。
    前因：每轮重建优化器会丢失FP32主权重和两个动量。
    过程：只在启动时为独立参数建立可导视图与主权重，重复词表只分配一次。
    后果：主权重和优化器状态跨题常驻，原始模型文件保持只读。
    """
    tied = w["embed_tokens.weight"] is w["lm_head.weight"]
    masters = []
    for name, p in w.items():
        if not tied or name != "lm_head.weight":
            p.requires_grad_(True)
            masters.append(p.detach().to(dtype=torch.float32, copy=True))
    assert len(masters) == (426 if tied else 573) and learning_rate > 0, "独立参数或学习率异常"
    if fast:
        return wire_adam(w, masters, learning_rate)
    return torch.optim.AdamW(masters, lr=learning_rate, weight_decay=0, fused=True)


@torch.no_grad()
def apply_tp(w: Weights, group: dist.ProcessGroup, optimizer: torch.optim.AdamW | WireAdam,
             dw: torch.Tensor, pair: dist.ProcessGroup | None = None,
             trace: bool = False, grad_clip: float = 0.0) -> tuple[float, float | None]:
    """背景：每层的输入归一化看见完整梯度，但每头的归一化只看见本卡的4或8个头。
    前因：缺失后者的求和会使复制权重从第二轮开始分裂。
    过程：头归一化和路由器全组求和，两个KV头各自对子求和，共享词表另加输出梯度。
    后果：主权重更新一次，结果按BF16或FP32原位回写到对应的IPC传输分片。
    """
    tied = w["embed_tokens.weight"] is w["lm_head.weight"]
    assert tied or pair is not None and pair.size() == 2, "独立双KV头需要对应的两卡组"
    if isinstance(optimizer, WireAdam):
        assert not tied and group.size() == TP, "融合优化器只用于35B四卡分片"
        return apply_wire(optimizer, group, pair, dw, trace, grad_clip)
    return master_step(w, group, optimizer, dw, pair, trace, grad_clip)


@torch.no_grad()
def apply_master(w: Weights, group: dist.ProcessGroup, optimizer: torch.optim.AdamW,
                 dw: torch.Tensor, pair: dist.ProcessGroup | None, trace: bool = False) -> float:
    """背景：已有回放工具只消费一个范数。前因：裁剪还要返回去重后的全局范数。
    过程：沿用无裁剪入口并只取第一个结果。后果：原调用签名与统计口径保持不变。
    """
    return master_step(w, group, optimizer, dw, pair, trace, 0.0)[0]


@torch.no_grad()
def master_step(w: Weights, group: dist.ProcessGroup, optimizer: torch.optim.AdamW, dw: torch.Tensor,
                pair: dist.ProcessGroup | None, trace: bool, grad_clip: float) -> tuple[float, float | None]:
    """背景：原路径分配一份完整FP32梯度。
    前因：对比实验需要区分梯度准备与更新写回。
    过程：仅采集批标记两段NVTX，保留相同的通信、数学与权重复制。
    后果：返回原有四卡分片范数之和供逐批比较。
    """
    if trace:
        torch.cuda.nvtx.range_push("P3")
    tied = w["embed_tokens.weight"] is w["lm_head.weight"]
    params = [(name, p) for name, p in w.items() if not tied or name != "lm_head.weight"]
    masters = optimizer.param_groups[0]["params"]
    for (name, p), m in zip(params, masters, strict=True):
        if name == "lm_head.weight":
            assert p.grad is None and dw.shape == m.shape, "独立输出头只使用分块计算的梯度"
            m.grad = dw
            continue
        assert p.grad is not None, f"{name}缺少梯度"
        m.grad = p.grad.float()
        p.grad = None
        if name.endswith(PER_HEAD + (".mlp.gate.weight",)):
            dist.all_reduce(m.grad, group=group)
        if not tied and name.endswith(KV):
            dist.all_reduce(m.grad, group=pair)
        if tied and name == "embed_tokens.weight":
            m.grad.add_(dw)
    norm = torch.stack([m.grad.norm() for m in masters]).norm()
    dist.all_reduce(norm, group=group)
    value = norm.item()
    assert torch.isfinite(norm).item() and value > 0, "分片梯度非有限或全部为0"
    global_l2 = None
    if grad_clip:
        grads = [(m.grad, copies(name, tied)) for (name, _), m in zip(params, masters, strict=True)]
        global_l2 = clip_gradients(grads, group, grad_clip)
    if trace:
        torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push("P4")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for (_, p), m in zip(params, masters, strict=True):
        p.copy_(m)
    if trace:
        torch.cuda.nvtx.range_pop()
    return value, global_l2


def _micro_backward(hidden: torch.Tensor, dx: torch.Tensor, trace: bool, resume: bool) -> None:
    """背景：长轨迹每微批都要反传。前因：沿用单批范围会把反传计入前向。
    过程：反传前后切换时间线范围。后果：每个微批的前反向均可定位。"""
    if trace:
        torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push("P2")
    hidden.backward(dx.bfloat16())
    if trace:
        torch.cuda.nvtx.range_pop()
        if resume:
            torch.cuda.nvtx.range_push("P1")


def _step_number(optimizer: torch.optim.AdamW | WireAdam) -> int:
    """背景：首批可能没有梯度。前因：AdamW首次更新前没有状态张量。
    过程：按优化器读取实际步号，缺少状态时返回0。后果：截断整批也不会多记一次更新。
    """
    if isinstance(optimizer, WireAdam):
        return optimizer.step
    master = optimizer.param_groups[0]["params"][0]
    return int(optimizer.state[master]["step"].item()) if master in optimizer.state else 0


def train_tp(w: Weights, cfg: dict, group: dist.ProcessGroup, optimizer: torch.optim.AdamW | WireAdam,
             prompt: torch.Tensor, words: torch.Tensor, logp: torch.Tensor, lengths: torch.Tensor, advantage: torch.Tensor,
             projections: Projections | Mesh | None = None, tis: bool = False, trace: bool = False,
             grad_clip: float = 0.0, lr: float | None = None, temperature: float = 1.0,
             old_logpi: torch.Tensor | None = None, ppo_clip_low: float = 0.0, ppo_clip_high: float = 0.0) -> dict:
    """背景：8题各8条回答，第141个位置的目标来自第140个位置的隐藏状态。
    前因：包含终止后的词或按本卡词表计算分母都会改变策略梯度。
    过程：旧策略接受逐回答矩阵或去填充向量，按整批有效词数归一化梯度，累计完再更新一次。
    后果：全同分或全部截断时跳过AdamW，其他批次返回实际更新次数和有效词的概率差。
    """
    if trace:
        torch.cuda.nvtx.range_push("P1")
    inputs = torch.cat((prompt, words[:, :-1]), dim=1)  # [B,T | 64,最多767 | int64 | 最后1列不参与输入]
    valid = torch.arange(words.size(1), device=words.device)[None, :] < lengths[:, None]
    adv = advantage[:, None].expand_as(words)[valid]  # [E | 896 | fp32 | 仅有效回答]
    rollout = logp[valid]  # [E | 896 | fp32 | 每个词自己的采样概率对数]
    if old_logpi is not None:
        if old_logpi.shape == logp.shape:
            old_logpi = old_logpi.detach()[valid]  # [E | 20067 | fp32 | 按相同掩码去填充]
        assert old_logpi.shape == rollout.shape, "旧策略必须逐词覆盖整批有效回答"
    update = adv.any().item()
    # 专家和归一化核最多处理32768行。限制每次激活规模，保留整条轨迹及原组内优势。
    rows = batch = inputs.size(0)
    if isinstance(projections, Mesh) and inputs.numel() > 16384:
        rows = 32 if inputs.size(1) <= 512 else 16
    head_lib = projections.head_lib if isinstance(projections, Mesh) else None
    head_cfg = v9 if tis else v0
    logs, offset, dw = [], 0, None
    for start in range(0, batch, rows):
        block = slice(start, start + rows)
        mask = valid[block]
        with torch.set_grad_enabled(update):
            hidden = forward(inputs[block], w, cfg, group, plan=projections)[:, -words.size(1):][mask]  # [E,H | 有效词,2048或2560 | bf16 | 行连续]
        with torch.no_grad():
            part = slice(offset, offset + len(hidden))
            labels = words[block][mask]  # [E | 有效词 | int64 | 保持整批词序]
            frozen = None if old_logpi is None else old_logpi[part]  # [E | 16条最多6144 | fp32 | 微批旧策略]
            if head_lib is not None:
                pi, dx, grad = policy_head_fast(hidden, w["lm_head.weight"], labels, rollout[part], adv[part], group,
                                                head_cfg, head_lib, len(rollout), temperature, frozen, ppo_clip_low, ppo_clip_high)
            elif temperature != 1.0 or ppo_clip_low or ppo_clip_high or frozen is not None:
                pi, dx, grad = policy_head(hidden, w["lm_head.weight"], labels, rollout[part], adv[part], group,
                                           head_cfg, len(rollout), temperature, frozen, ppo_clip_low, ppo_clip_high)
            else:
                pi, dx, grad = policy_head(hidden, w["lm_head.weight"], labels, rollout[part], adv[part],
                                           group, head_cfg, len(rollout))
            logs.append(pi)
            offset += len(hidden)
            dw = grad if dw is None else dw.add_(grad)
        if rows < batch and update:
            _micro_backward(hidden, dx, trace, True)
        elif not update:
            assert not dx.any().item() and not grad.any().item(), "零优势仍有梯度"
    current = logs[0] if len(logs) == 1 else torch.cat(logs)  # [E | 896 | fp32 | 按原批顺序]
    drift = (current - rollout.detach()).abs()  # [E | 896 | fp32 | 每个有效词]
    metrics = policy_metrics(current, rollout, adv, tis, old_logpi, ppo_clip_low, ppo_clip_high)
    if update and ppo_active(ppo_clip_low, ppo_clip_high, old_logpi) and not metrics["ppo_active"]:
        update = False
        for param in w.values():
            param.grad = None
    if update and rows == batch:
        _micro_backward(hidden, dx, trace, False)
    elif trace:
        torch.cuda.nvtx.range_pop()
    grad_norm, global_l2 = 0.0, None
    if update:
        if lr is not None:
            if isinstance(optimizer, WireAdam):
                optimizer.lr = lr
            else:
                optimizer.param_groups[0]["lr"] = lr
        pair = projections.pair if isinstance(projections, Mesh) else None
        grad_norm, global_l2 = apply_tp(w, group, optimizer, dw, pair, trace, grad_clip)
    steps = _step_number(optimizer)
    pool = projections.train_ar if isinstance(projections, Mesh) else None
    row = dict(microbatches=len(logs), ar_certified=pool is not None and rows * inputs.size(1) in pool.certified,
               loss=metrics["loss"], grad_norm=grad_norm, global_l2=global_l2, outside=metrics["outside"], active=len(rollout),
               updated=update, optimizer_step=steps, drift_max=drift.max().item(), drift_mean=drift.mean().item())
    row.update(metrics)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="四卡输出头与全词表FP32自动微分对账")
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP and rank == int(os.environ["RANK"]), "单机四进程足以验证训练侧TP4"
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        key = "model.language_model.embed_tokens.weight"
        index = json.loads((args.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        shard = Path(index[key])
        assert shard.name == str(shard) and shard.suffix == ".safetensors", "词表必须由同目录安全张量分片提供"
        with safe_open(args.model_dir / shard, framework="pt", device=rank) as file:
            full = file.get_tensor(key)  # [V,H | 248320,2560 | bf16 | 仅测试使用全量词表]
        assert full.shape == (VOCAB, WIDTH), "需要4B的共享词表"
        owned = slice(rank * SHARD, (rank + 1) * SHARD)
        local_head = full[owned]  # [V/4,H | 62080,2560 | bf16 | 词表行切分]
        # 背景：2049行可同时触发完整块与1行尾块。
        # 前因：随机标签不一定覆盖分片边界，随机策略比率也可能遗漏两端截断。
        # 过程：循环使用四个分片的首尾词，交替构造0.25与4的概率比。
        # 后果：独立自动微分验证正常路径、TIS两端与尾块梯度。
        ids = torch.arange(CHUNK + 1, device=device)  # [T | 2049 | int64 | 连续]
        labels = (ids // 2 % TP) * SHARD + ids % 2 * (SHARD - 1)  # [T | 2049 | int64 | 连续]
        x = full[ids].float().requires_grad_()  # [T,H | 2049,2560 | fp32 | 行主序]
        w = full.float().requires_grad_()  # [V,H | 248320,2560 | fp32 | 行主序]
        reward = torch.tensor([[0.0, 1.0], [0.1, 0.1]], device=device)  # [B,G | 2,2 | fp32 | 轨迹连续]
        adv = advantages(reward)[0, ids % 2]  # [T | 2049 | fp32 | 连续]
        assert not advantages(reward)[1].any().item(), "同分组不应更新策略"
        ref = -F.cross_entropy(x @ w.T, labels, reduction="none")  # [T | 2049 | fp32 | 全词表对照]
        rollout = ref.detach() + adv * math.log(4.0)  # [T | 2049 | fp32 | 构造策略分布差]
        for mode in (v8, v9):
            factor = torch.ones_like(ref)  # [T | 2049 | fp32 | 连续]
            if mode.use_grpo_tis_clip:
                factor = (ref.detach() - rollout).exp().clamp(LOWER, UPPER)
            loss = -(adv * factor * ref).mean()
            ref_dx, ref_dw = torch.autograd.grad(loss, (x, w), retain_graph=True)
            with torch.no_grad():
                logpi, dx, dw = policy_head(x.bfloat16(), local_head, labels, rollout, adv, dist.group.WORLD, mode)
                metrics = torch.stack(((ref - logpi).abs().amax(), (dx - ref_dx).norm() / ref_dx.norm(),
                                       (dw - ref_dw[owned]).norm() / ref_dw[owned].norm()))
                dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
                absolute, dx_rel, dw_rel = metrics.tolist()
                if rank == 0:
                    print(json.dumps({"tis": mode.use_grpo_tis_clip, "rows": len(ids),
                                      "logpi_max_abs": absolute, "dx_relative": dx_rel, "dw_relative": dw_rel}))
                assert absolute < 1e-3 and max(dx_rel, dw_rel) < 0.005, "分块概率或BF16梯度超出FP32参考容差"
            del ref_dx, ref_dw
    finally:
        dist.destroy_process_group()
