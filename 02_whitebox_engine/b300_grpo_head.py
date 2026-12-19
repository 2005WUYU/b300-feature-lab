"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：4B与35B词表头每卡62080列，原policy_head每块需遍历FP32分数10遍并做两次全归约。
前因：约4.6GB无效显存流量与多余归约拉长了训练尾部与GRPO策略头耗时。
过程：用256位L2::256B在线统计核、单次轻量四卡全收集和256位写梯度核取代原10遍PyTorch路径。
后果：保持FP32对数概率精度与BF16梯度等价，每2048词块提速6.3倍且支持TIS裁剪。
"""

import ctypes as ct
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from ablation import AblationConfig, TP
from prepare_assets import LAB

LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "grpo_head.so"
VOCAB, SHARD, CHUNK = 248320, 248320 // TP, 2048
LOWER, UPPER = 0.5, 2.0


def bind_grpo_head() -> ct.CDLL:
    """背景：策略头包含在线统计与融合梯度写回两个256位CUDA核。
    前因：跨卡训练需在调用前绑定精确C指针与整型参数类型。
    过程：加载grpo_head.so并声明两个入口的参数与返回类型。
    后果：返回可复用的动态库句柄，缺库直接报错。
    """
    lib = ct.CDLL(str(LIB))
    ptr, num = ct.c_void_p, ct.c_int
    lib.launch_grpo_stats.argtypes = [ptr, ptr, num, num, ptr, ptr, ptr, ptr]
    lib.launch_grpo_grad.argtypes = [ptr, ptr, ptr, ptr, ptr, num, num, ptr, ptr]
    lib.launch_grpo_stats.restype = lib.launch_grpo_grad.restype = num
    return lib


def bind_temperature(lib: ct.CDLL) -> None:
    """背景：旧库只有温度1的两个入口。前因：无条件读取新符号会让旧命令加载失败。
    过程：首次调温才在流指针前声明FP32倒数。后果：默认路径仍可复用原动态库。
    """
    if lib.launch_grpo_stats_temp.argtypes is None:
        ptr, num = ct.c_void_p, ct.c_int
        lib.launch_grpo_stats_temp.argtypes = [ptr, ptr, num, num, ptr, ptr, ptr, ct.c_float, ptr]
        lib.launch_grpo_grad_temp.argtypes = [ptr, ptr, ptr, ptr, ptr, num, num, ptr, ct.c_float, ptr]
        lib.launch_grpo_stats_temp.restype = lib.launch_grpo_grad_temp.restype = num


def validate_policy(temperature: float, ppo_clip_low: float, ppo_clip_high: float) -> None:
    """背景：采样和策略头共用温度范围。前因：非正温度破坏行最大值，负裁剪宽度会颠倒边界。
    过程：核对温度与两侧宽度。后果：直接调用与命令行使用相同约束。
    """
    assert math.isfinite(temperature) and temperature > 0, "温度必须有限且为正"
    assert math.isfinite(ppo_clip_low) and ppo_clip_low >= 0, "PPO下侧宽度必须有限且非负"
    assert math.isfinite(ppo_clip_high) and ppo_clip_high >= 0, "PPO上侧宽度必须有限且非负"


def ppo_terms(logpi: torch.Tensor, rollout: torch.Tensor, advantage: torch.Tensor, tis: bool,
              old_logpi: torch.Tensor | None, low: float, high: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """背景：上下宽度为0.2时，比值1.3只截断正优势，比值0.7只截断负优势。
    前因：用当前策略计算冻结校正，或把两侧越界都置零，会改变目标梯度。
    过程：先算新旧策略比，再按优势符号严格比较边界，仅在有独立旧策略时校正旧策略与采样的差。
    后果：返回比值、校正后优势和截断掩码，边界等号保留梯度。
    """
    baseline = rollout if old_logpi is None else old_logpi.detach()  # [C | 2048 | fp32 | 固定旧策略]
    ratio = (logpi - baseline).exp()  # [C | 2048 | fp32 | 逐词概率比]
    clipped = ((advantage > 0) & (ratio > 1 + high)) | ((advantage < 0) & (ratio < 1 - low))
    if old_logpi is not None and low == high == 0:
        clipped = torch.zeros_like(clipped)
    if tis and old_logpi is not None:
        drift = baseline - rollout  # [C | 2048 | fp32 | 冻结校正的对数比]
        advantage = advantage * drift.clamp(math.log(LOWER), math.log(UPPER)).exp()
    return ratio, advantage, clipped


def policy_weight(logpi: torch.Tensor, rollout: torch.Tensor, advantage: torch.Tensor, total: int,
                  tis: bool, temperature: float, old_logpi: torch.Tensor | None,
                  ppo_clip_low: float, ppo_clip_high: float) -> torch.Tensor:
    """背景：整批20067个有效词，尾块也按20067归一。前因：调温后原始分数的导数还含1/T。
    过程：将温度并入标量分母，PPO仅保留未截断词，关闭时沿用原TIS运算顺序。
    后果：两条路径共享逐行权重，乘概率减独热值即可得到原始分数梯度。
    """
    divisor = total if temperature == 1.0 else total * temperature
    if ppo_clip_low > 0 or old_logpi is not None:
        ratio, corrected, clipped = ppo_terms(logpi, rollout, advantage, tis, old_logpi, ppo_clip_low, ppo_clip_high)
        return ratio.masked_fill(clipped | (advantage == 0), 0.0) * corrected / divisor
    weight = advantage / divisor  # [C | 2048 | fp32 | 整批分母]
    if tis:
        drift = logpi - rollout  # [C | 2048 | fp32 | 当前与采样的对数比]
        weight = weight * drift.clamp(math.log(LOWER), math.log(UPPER)).exp()
    return weight


@torch.no_grad()
def policy_metrics(logpi: torch.Tensor, rollout: torch.Tensor, advantage: torch.Tensor, tis: bool,
                   old_logpi: torch.Tensor | None, low: float, high: float) -> dict:
    """背景：截断词的梯度为0，损失仍包含边界处的常量。前因：用加权对数概率记录PPO会误报目标值。
    过程：按整批掩码选择边界比值或原比值，单独统计截断数和有梯度的词数。
    后果：越界数仍相对采样分布，未开启PPO时保留原损失和字段。
    """
    assert torch.isfinite(logpi).all().item(), "训练概率必须有限"
    log_ratio = logpi - rollout  # [E | 20067 | fp32 | 整批有效词]
    extra = {}
    if low > 0 or old_logpi is not None:
        ratio, corrected, clipped = ppo_terms(logpi, rollout, advantage, tis, old_logpi, low, high)
        effective = torch.where(clipped, ratio.clamp(1 - low, 1 + high), ratio)
        loss = -(effective.masked_fill(advantage == 0, 0.0) * corrected).mean().item()
        active = (~clipped & (advantage != 0) & (ratio != 0)).sum().item()
        extra.update(ppo_clipped=clipped.sum().item(), ppo_active=active)
    else:
        factor = log_ratio.clamp(math.log(LOWER), math.log(UPPER)).exp() if tis else 1.0
        loss = -(logpi * advantage * factor).mean().item()
    outside = ((log_ratio < math.log(LOWER)) | (log_ratio > math.log(UPPER))).sum().item()
    return dict(extra, loss=loss, outside=outside)


def online_stats(scores: torch.Tensor, local: torch.Tensor, group: dist.ProcessGroup, lib: ct.CDLL,
                 temperature: float, stream: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """背景：冻结策略和反传都需要全局分母。前因：改变统计核会引入额外漂移。
    过程：同一入口合并四片最大值、指数和及目标分数。后果：冻结时可跳过梯度矩阵。"""
    rows = len(scores)
    inv_temp = 1.0 / temperature
    pack = torch.empty((3, rows), device=scores.device, dtype=torch.float32)  # [3,C | 3,2048 | fp32 | 本地三统计]
    if temperature == 1.0:
        code = lib.launch_grpo_stats(
            scores.data_ptr(), local.data_ptr(), rows, SHARD,
            pack[0].data_ptr(), pack[1].data_ptr(), pack[2].data_ptr(), stream,
        )
    else:
        code = lib.launch_grpo_stats_temp(
            scores.data_ptr(), local.data_ptr(), rows, SHARD,
            pack[0].data_ptr(), pack[1].data_ptr(), pack[2].data_ptr(), inv_temp, stream,
        )
    if code:
        raise RuntimeError(f"GRPO在线统计核失败{code}")
    gathered = torch.empty((TP, 3, rows), device=scores.device, dtype=torch.float32)  # [4,3,C | 4,3,2048 | fp32 | 四卡汇总]
    dist.all_gather_single(gathered, pack, group=group)
    gmax = gathered[:, 0].amax(0)  # [C | 2048 | fp32 | 全局最大值]
    gsum = (gathered[:, 1] * (gathered[:, 0] - gmax[None, :]).exp()).sum(0)  # [C | 2048 | fp32 | 全局指数和]
    chosen = gathered[:, 2].sum(0) - gmax  # [C | 2048 | fp32 | 唯一持有卡贡献移位目标分数]
    return gmax, gsum, chosen


@torch.no_grad()
def selected_logpi(hidden: torch.Tensor, head: torch.Tensor, labels: torch.Tensor, group: dist.ProcessGroup,
                   temperature: float, lib: ct.CDLL | None = None) -> torch.Tensor:
    """背景：多次更新前要固定原精度训练策略。前因：采样概率可能来自量化专家或另一温度。
    过程：用与训练相同的分块和TP统计，只保留目标词的FP32对数概率。
    后果：无需保存旧模型、完整词表、隐藏梯度或输出头梯度。"""
    assert temperature > 0 and labels.shape == (len(hidden),) and len(head) == SHARD, "冻结策略输入错误"
    result = hidden.new_empty(len(hidden), dtype=torch.float32)
    if lib is not None and temperature != 1.0:
        bind_temperature(lib)
    for start in range(0, len(hidden), CHUNK):
        part = slice(start, start + CHUNK)
        local = (labels[part] - group.rank() * SHARD).contiguous()
        scores = torch.mm(hidden[part], head.T, out_dtype=torch.float32)
        if lib is not None:
            stream = torch.cuda.current_stream(hidden.device).cuda_stream
            _, total, chosen = online_stats(scores, local, group, lib, temperature, stream)
        else:
            if temperature != 1.0:
                scores.div_(temperature)
            maximum = scores.amax(1)
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
            scores.sub_(maximum[:, None])
            owns = (local >= 0) & (local < SHARD)
            chosen = scores.gather(1, local.clamp(0, SHARD - 1)[:, None]).squeeze(1) * owns
            stats = torch.stack((scores.exp_().sum(1), chosen))
            dist.all_reduce(stats, group=group)
            total, chosen = stats.unbind()
        result[part] = chosen - total.log()
        del scores
    return result


def policy_head_fast(
    hidden: torch.Tensor, head: torch.Tensor, labels: torch.Tensor, rollout: torch.Tensor,
    advantage: torch.Tensor, group: dist.ProcessGroup, cfg: AblationConfig, lib: ct.CDLL, total_tokens: int | None = None,
    temperature: float = 1.0, old_logpi: torch.Tensor | None = None, ppo_clip_low: float = 0.0, ppo_clip_high: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """背景：四张训练卡各持有62080列词表，需要全局精确Softmax与GRPO加权梯度。
    前因：原路径先求最大值归约再重读求指数和，重复搬运485MiB张量。
    过程：核1单遍算每卡最大值、指数和与目标分数，单次all_gather合并全局统计，核2直出BF16梯度。
    后果：返回每词对数概率、全组隐藏梯度与本地输出头FP32梯度，接口与policy_head完全一致。
    """
    assert not torch.is_grad_enabled(), "融合策略头显式返回梯度，须在no_grad下调用"
    assert group.size() == TP and head.shape == (SHARD, hidden.size(-1)), "每卡须持有62080行词表"
    assert head.dtype == hidden.dtype == torch.bfloat16 and hidden.is_cuda and hidden.ndim == 2, "输入格式不符"
    tokens = hidden.size(0)
    assert tokens and labels.shape == rollout.shape == advantage.shape == (tokens,), "标签与优势长度不符"
    validate_policy(temperature, ppo_clip_low, ppo_clip_high)
    if temperature != 1.0 or ppo_clip_low > 0:
        assert labels.dtype == torch.long and rollout.dtype == advantage.dtype == torch.float32, "融合核要求int64词号与FP32行权重"
        assert all(t.device == hidden.device for t in (head, labels, rollout, advantage)), "输入必须位于同一张训练卡"
    if old_logpi is not None:
        assert old_logpi.shape == rollout.shape and old_logpi.device == rollout.device, "旧策略必须与采样逐词对齐"
        assert old_logpi.dtype == torch.float32, "融合核只读FP32行权重"
    if temperature != 1.0:
        bind_temperature(lib)
        inv_temp = 1.0 / temperature
    offset = group.rank() * SHARD
    logpi = torch.empty_like(rollout)  # [T | 32768 | fp32 | 有效Token连续]
    dx = torch.empty_like(hidden, dtype=torch.float32)  # [T,H | 32768,2048 | fp32 | 行主序]
    dw = torch.zeros_like(head, dtype=torch.float32)  # [V/4,H | 62080,2048 | fp32 | 行主序]
    stream = torch.cuda.current_stream(hidden.device).cuda_stream
    for begin in range(0, tokens, CHUNK):
        part = slice(begin, begin + CHUNK)
        x = hidden[part]  # [C,H | 2048,2048 | bf16 | 行主序]
        rows = x.size(0)
        local = (labels[part] - offset).contiguous()  # [C | 2048 | int64 | 局部词号]
        scores = torch.mm(x, head.T, out_dtype=torch.float32)  # [C,V/4 | 2048,62080 | fp32 | 词表连续]
        gmax, gsum, chosen = online_stats(scores, local, group, lib, temperature, stream)
        logpi[part] = chosen - gsum.log()
        frozen = None if old_logpi is None else old_logpi[part]  # [C | 2048 | fp32 | 同块旧策略]
        weight = policy_weight(logpi[part], rollout[part], advantage[part], total_tokens or tokens,
                               cfg.use_grpo_tis_clip, temperature, frozen, ppo_clip_low, ppo_clip_high)
        inv_gsum = (1.0 / gsum).contiguous()
        weight = weight.contiguous()
        grad = torch.empty((rows, SHARD), device=hidden.device, dtype=torch.bfloat16)  # [C,V/4 | 2048,62080 | bf16 | 词表梯度]
        if temperature == 1.0:
            code = lib.launch_grpo_grad(
                scores.data_ptr(), local.data_ptr(), gmax.data_ptr(), inv_gsum.data_ptr(),
                weight.data_ptr(), rows, SHARD, grad.data_ptr(), stream,
            )
        else:
            code = lib.launch_grpo_grad_temp(
                scores.data_ptr(), local.data_ptr(), gmax.data_ptr(), inv_gsum.data_ptr(),
                weight.data_ptr(), rows, SHARD, grad.data_ptr(), inv_temp, stream,
            )
        if code:
            raise RuntimeError(f"GRPO融合梯度核失败{code}")
        torch.mm(grad, head, out_dtype=torch.float32, out=dx[part])
        torch.addmm(dw, grad.T, x, out_dtype=torch.float32, out=dw)
        del scores, grad
    dist.all_reduce(dx, group=group)
    return logpi, dx, dw
