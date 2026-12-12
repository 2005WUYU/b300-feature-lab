"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：4B和35B词表都有248320项，TP4后每卡62080项。
前因：32768个位置一次生成完整FP32词表会占用约30.31GiB。
过程：每次只处理2048行和本地词表，归约行统计后立即计算选中Token的两路梯度。
后果：最大单份局部FP32投影为485MiB，全词表只在独立的正确性测试中物化。
"""

import argparse
import json
import math
import os
from pathlib import Path

from safetensors import safe_open
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ablation import AblationConfig, DENSE, TP, v8, v9
from prepare_assets import LAB

VOCAB = 248320
SHARD = VOCAB // TP
CHUNK = 2048
WIDTH = 2560
LOWER, UPPER = 0.5, 2.0


def advantages(rewards: torch.Tensor) -> torch.Tensor:
    """背景：16道题各有8条采样轨迹。
    前因：所有轨迹同分时组内方差为0，直接相除会产生非数。
    过程：逐题减均值，再除以组内总体标准差，分母至少1e-6。
    后果：同分组的优势全为0，题目之间不混合奖励。
    """
    assert rewards.ndim == 2 and rewards.size(1) > 1, "奖励必须按问题和同组多条轨迹排布"
    assert rewards.dtype == torch.float32, "GRPO奖励统计必须使用FP32"
    centered = rewards - rewards.mean(1, keepdim=True)  # [B,G | 16,8 | fp32 | 轨迹连续]
    deviation = centered.square().mean(1, keepdim=True).sqrt()  # [B,1 | 16,1 | fp32 | 组内广播]
    return centered / deviation.clamp_min(1e-6)


def policy_head(hidden: torch.Tensor, head: torch.Tensor, labels: torch.Tensor, rollout: torch.Tensor,
                advantage: torch.Tensor, group: dist.ProcessGroup, cfg: AblationConfig) -> tuple[torch.Tensor, ...]:
    """背景：2049个有效Token分为2048行和最后1行，每卡独立持有62080行词表。
    前因：单卡Softmax分母不完整，标签也可能属于其他3张卡。
    过程：先求全组最大值，再同时求和指数分母与目标分数，按停止梯度的TIS权重直接反传。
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
        maximum = scores.amax(1)  # [C | 2048 | fp32 | 连续]
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
        scores.sub_(maximum[:, None])  # [C,V/4 | 2048,62080 | fp32 | 每行共用最大值]
        chosen = scores.gather(1, index).squeeze(1) * owns  # [C | 2048 | fp32 | 目标分数]
        probs = scores.exp_()  # [C,V/4 | 2048,62080 | fp32 | 原地复用]
        stats = torch.stack((probs.sum(1), chosen))  # [2,C | 2,2048 | fp32 | 行主序]
        dist.all_reduce(stats, group=group)
        logpi[part] = stats[1] - stats[0].log()  # [C | 2048 | fp32 | 有效Token连续]
        # 背景：最小与最大校正系数为0.5和2。
        # 前因：直接对很大的对数比取指数会溢出。
        # 过程：先在对数域截断，再把系数视为常量，计算负加权对数概率梯度。
        # 后果：局部梯度为权重乘概率减独热向量，权重梯度累加到FP32缓冲区。
        weight = advantage[part] / tokens  # [C | 2048 | fp32 | 连续]
        if cfg.use_grpo_tis_clip:
            drift = logpi[part] - rollout[part]  # [C | 2048 | fp32 | 有效Token连续]
            weight = weight * drift.clamp(math.log(LOWER), math.log(UPPER)).exp()
        probs.div_(stats[0, :, None])  # [C,V/4 | 2048,62080 | fp32 | 行分母广播]
        probs.scatter_add_(1, index, -owns.float()[:, None])  # [C,V/4 | 2048,62080 | fp32 | 原地减独热值]
        grad = probs.mul_(weight[:, None]).bfloat16()  # [C,V/4 | 2048,62080 | bf16 | 行主序]
        torch.mm(grad, head, out_dtype=torch.float32, out=dx[part])
        torch.addmm(dw, grad.T, x, out_dtype=torch.float32, out=dw)
        del scores, probs, grad
    dist.all_reduce(dx, group=group)
    return logpi, dx, dw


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
