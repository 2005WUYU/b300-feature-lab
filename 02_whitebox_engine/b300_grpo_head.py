"""【建议Review阅读顺序第1/1步】从实时分片配置构造词表规格，复用双侧策略数学与融合核。"""

import ctypes as ct

import torch
import torch.distributed as dist

from _legacy_root import CACHE
from ablation import AblationConfig, TP
from b300_ops import VocabSpec, grpo_head
from b300_ops.grpo_head import LOWER, UPPER, policy_metrics, policy_weight, ppo_active, ppo_terms
from b300_ops.grpo_head.fused import _stats, bind_temperature
from models.qwen35_35b_a3b.blocks import VOCAB

LIB = CACHE / "grpo_head.so"
SHARD, CHUNK = VOCAB // TP, 2048


def bind_grpo_head() -> ct.CDLL:
    """背景：旧脚本按历史文件名加载。前因：融合头与冻结路径共用统计核。
    过程：指定缓存文件并复用通用绑定。后果：入口签名只配置一次。"""
    return grpo_head.bind_grpo_head(explicit=LIB)


def validate_policy(temperature: float, ppo_clip_low: float, ppo_clip_high: float) -> None:
    """背景：旧命令行用断言报告非法输入。前因：通用校验使用值错误。
    过程：保留校验消息并转换异常类型。后果：两处宽度独立校验。"""
    try:
        grpo_head.validate_policy(temperature, ppo_clip_low, ppo_clip_high)
    except ValueError as error:
        raise AssertionError(str(error)) from error


def online_stats(scores: torch.Tensor, local: torch.Tensor, group: dist.ProcessGroup, lib: ct.CDLL,
                 temperature: float, stream: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """背景：冻结策略和反传都需要全局分母。前因：改变统计核会引入额外漂移。
    过程：同一入口合并四片最大值、指数和及目标分数。后果：冻结时可跳过梯度矩阵。"""
    rows = len(scores)
    assert scores.size(1) == SHARD, "本地分数必须覆盖词表分片"
    pack = _stats(scores, local, temperature, lib, stream)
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
    spec = VocabSpec(TP * SHARD, group, CHUNK)
    if lib is None:
        return grpo_head.selected_logpi_ref(hidden, head, labels, spec, temperature)
    return grpo_head.selected_logpi(hidden, head, labels, spec, temperature, lib)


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
    spec = VocabSpec(TP * SHARD, group, CHUNK)
    return grpo_head.policy_head_fast(hidden, head, labels, rollout, advantage, spec, cfg.use_grpo_tis_clip,
                                      total_tokens, temperature, old_logpi, ppo_clip_low, ppo_clip_high, lib)
