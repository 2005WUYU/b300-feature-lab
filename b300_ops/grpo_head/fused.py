"""【建议Review阅读顺序第2/3步】分块计算分片词表的策略概率与显式梯度。
背景：冻结与反传需要相同的温度、词号归属及整批分母。
前因：本地分数不能直接用于跨片归一，零宽度也可能是有效的裁剪边界。
过程：共享策略数学与分块循环，分别实现张量参考和原生两遍读写。
后果：单片可在分布式初始化前使用，多片只交换行统计及隐藏梯度。
"""
from __future__ import annotations

import ctypes as ct
from contextlib import nullcontext
import math
from pathlib import Path

import torch
import torch.distributed as dist

from b300_ops import VocabSpec
from b300_ops.libraries import load_library

LOWER, UPPER = 0.5, 2.0
T = torch.Tensor


def ppo_active(low: float, high: float, old_logpi: T | None) -> bool:
    """背景：两端可独立启用。前因：仅判断下界会漏掉单侧上界。
    过程：同时检查两端和冻结策略。后果：权重和指标选择同一目标。
    """
    return low > 0 or high > 0 or old_logpi is not None


def validate_policy(temperature: float, ppo_clip_low: float, ppo_clip_high: float) -> None:
    """背景：温度影响分数次序。前因：负宽度会颠倒裁剪边界。
    过程：检查三个标量的符号与有限性。后果：在计算概率前拒绝无效策略。
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("温度必须有限且为正")
    if not all(math.isfinite(x) and x >= 0 for x in (ppo_clip_low, ppo_clip_high)):
        raise ValueError("PPO裁剪宽度必须有限且非负")


def ppo_terms(logpi: T, rollout: T, advantage: T, tis: bool, old_logpi: T | None,
              low: float, high: float) -> tuple[T, T, T]:
    """背景：冻结策略与采样分布可能不同。前因：用当前策略做旧策略校正会重复计入比值。
    过程：先算新旧比，再按优势符号严格比较边界。后果：等号保留梯度，双零宽度保留原比值。
    """
    baseline = rollout if old_logpi is None else old_logpi.detach()
    ratio = (logpi - baseline).exp()
    clipped = ((advantage > 0) & (ratio > 1 + high)) | ((advantage < 0) & (ratio < 1 - low))
    if low == high == 0:
        clipped = torch.zeros_like(clipped)
    if tis and old_logpi is not None:
        advantage = advantage * (baseline - rollout).clamp(math.log(LOWER), math.log(UPPER)).exp()
    return ratio, advantage, clipped


def policy_weight(logpi: T, rollout: T, advantage: T, total: int, tis: bool, temperature: float,
                  old_logpi: T | None, ppo_clip_low: float, ppo_clip_high: float) -> T:
    """背景：尾块也按剪枝前的整批词数归一。前因：原始分数梯度含温度倒数。
    过程：将温度并入分母，先屏蔽零优势行再乘优势。后果：极端比值不会在零权重行产生非数。
    """
    validate_policy(temperature, ppo_clip_low, ppo_clip_high)
    if not isinstance(total, int) or total < len(logpi) or total <= 0:
        raise ValueError("梯度分母必须覆盖本地词数")
    divisor = total if temperature == 1.0 else total * temperature
    if ppo_active(ppo_clip_low, ppo_clip_high, old_logpi):
        ratio, corrected, clipped = ppo_terms(logpi, rollout, advantage, tis, old_logpi, ppo_clip_low, ppo_clip_high)
        return ratio.masked_fill(clipped | (advantage == 0), 0.0) * corrected / divisor
    weight = advantage / divisor
    if tis:
        weight = weight * (logpi - rollout).clamp(math.log(LOWER), math.log(UPPER)).exp()
    return weight


@torch.no_grad()
def policy_metrics(logpi: T, rollout: T, advantage: T, tis: bool, old_logpi: T | None,
                   low: float, high: float) -> dict[str, float | int]:
    """背景：截断行仍贡献常数损失。前因：梯度权重不等于目标值。
    过程：保留被截断的边界收益，单独统计有效行。后果：越界仍以采样分布为准。
    """
    validate_policy(1.0, low, high)
    if not torch.isfinite(logpi).all().item():
        raise ValueError("训练概率必须有限")
    drift = logpi - rollout
    extra = {}
    if ppo_active(low, high, old_logpi):
        ratio, corrected, clipped = ppo_terms(logpi, rollout, advantage, tis, old_logpi, low, high)
        effective = torch.where(clipped, ratio.clamp(1 - low, 1 + high), ratio)
        loss = -(effective.masked_fill(advantage == 0, 0.0) * corrected).mean().item()
        active = (~clipped & (advantage != 0) & (ratio != 0)).sum().item()
        extra.update(ppo_clipped=clipped.sum().item(), ppo_active=active)
    else:
        factor = drift.clamp(math.log(LOWER), math.log(UPPER)).exp() if tis else 1.0
        loss = -(logpi * advantage * factor).mean().item()
    outside = ((drift < math.log(LOWER)) | (drift > math.log(UPPER))).sum().item()
    return dict(extra, loss=loss, outside=outside)


def bind_temperature(lib: ct.CDLL) -> None:
    """背景：调温入口多一个浮点参数。前因：错序会把温度倒数当成流地址。
    过程：将FP32倒数放在流前。后果：两种发射的末项始终为流指针。
    """
    ptr, num = ct.c_void_p, ct.c_int
    lib.launch_grpo_stats_temp.argtypes = [ptr, ptr, num, num, ptr, ptr, ptr, ct.c_float, ptr]
    lib.launch_grpo_grad_temp.argtypes = [ptr, ptr, ptr, ptr, ptr, num, num, ptr, ct.c_float, ptr]
    lib.launch_grpo_stats_temp.restype = lib.launch_grpo_grad_temp.restype = num


def _configure(lib: ct.CDLL) -> None:
    """背景：统计与写回共用一个库。前因：默认整数会截断设备地址。
    过程：声明各入口的指针和整数宽度。后果：缓存的句柄可直接复用。
    """
    ptr, num = ct.c_void_p, ct.c_int
    lib.launch_grpo_stats.argtypes = [ptr, ptr, num, num, ptr, ptr, ptr, ptr]
    lib.launch_grpo_grad.argtypes = [ptr, ptr, ptr, ptr, ptr, num, num, ptr, ptr]
    lib.launch_grpo_stats.restype = lib.launch_grpo_grad.restype = num
    bind_temperature(lib)


def bind_grpo_head(lib_dir: Path | None = None, *, explicit: Path | None = None) -> ct.CDLL:
    """背景：库路径由应用选择。前因：参考实现无需CUDA。
    过程：首次请求时绑定四个入口。后果：同一路径复用同一份签名。
    """
    return load_library("grpo_head", "grpo_head_v1", _configure, explicit, lib_dir)


def _stats(scores: T, local: T, temperature: float, lib: ct.CDLL | None, stream: int) -> T:
    """背景：本地最大值只是临时基准。前因：其他片可能持有目标词。
    过程：计算本地最大值、移位指数和与未移位目标分数。后果：无归属行对目标贡献零。
    """
    rows, shard = scores.shape
    if lib is None:
        if temperature != 1.0:
            scores.div_(temperature)
        high = scores.amax(1)
        chosen = scores.gather(1, local.clamp(0, shard - 1)[:, None]).squeeze(1)
        chosen.masked_fill_((local < 0) | (local >= shard), 0)
        total = scores.sub_(high[:, None]).exp_().sum(1)
        return torch.stack((high, total, chosen))
    if isinstance(lib, ct.CDLL) and (scores.data_ptr() % 32 or not scores.is_contiguous()):
        raise ValueError("原生分数须连续并对齐32字节")
    pack = scores.new_empty((3, rows))
    args = (scores.data_ptr(), local.data_ptr(), rows, shard, pack[0].data_ptr(), pack[1].data_ptr(), pack[2].data_ptr())
    if temperature == 1.0:
        code = lib.launch_grpo_stats(*args, stream)
    else:
        code = lib.launch_grpo_stats_temp(*args, 1.0 / temperature, stream)
    if code:
        raise RuntimeError(f"在线统计发射失败{code}")
    return pack


def _gradient(scores: T, local: T, high: T, total: T, weight: T, temperature: float,
              lib: ct.CDLL | None, stream: int) -> T:
    """背景：每片仅写自己的分数梯度。前因：独热扣除必须匹配目标归属。
    过程：参考分支复用指数缓冲，原生分支重新读取未调温分数。后果：两者均只在矩阵乘前舍入一次。
    """
    rows, shard = scores.shape
    if lib is None:
        owns = (local >= 0) & (local < shard)
        scores.div_(total[:, None])
        scores.scatter_add_(1, local.clamp(0, shard - 1)[:, None], -owns.float()[:, None])
        return scores.mul_(weight[:, None]).bfloat16()
    grad = torch.empty_like(scores, dtype=torch.bfloat16)
    if isinstance(lib, ct.CDLL) and grad.data_ptr() % 32:
        raise ValueError("原生梯度须对齐32字节")
    inverse, weight = (1.0 / total).contiguous(), weight.contiguous()
    args = (scores.data_ptr(), local.data_ptr(), high.data_ptr(), inverse.data_ptr(),
            weight.data_ptr(), rows, shard, grad.data_ptr())
    if temperature == 1.0:
        code = lib.launch_grpo_grad(*args, stream)
    else:
        code = lib.launch_grpo_grad_temp(*args, 1.0 / temperature, stream)
    if code:
        raise RuntimeError(f"融合梯度发射失败{code}")
    return grad


class _Projection:
    """一次调用的词表分区与原生发射配置，分块之间不保留完整分数。"""

    def __init__(self, hidden: T, head: T, labels: T, spec: VocabSpec, temperature: float,
                 lib: ct.CDLL | None) -> None:
        """背景：分片编号只在调用方的组内有效。前因：默认世界组可能还未建立。
        过程：核对分片、设备、词号及向量核的索引范围。后果：任意宽度仍可使用张量参考实现。
        """
        self.group, self.chunk = spec.tp_group, spec.chunk_rows
        if not isinstance(spec.vocab_size, int) or not isinstance(self.chunk, int):
            raise ValueError("词表和分块长度必须是整数")
        size = 1 if self.group is None else self.group.size()
        rank = 0 if self.group is None else self.group.rank()
        if not 0 <= rank < size or spec.vocab_size <= 0 or spec.vocab_size % size or self.chunk <= 0:
            raise ValueError("进程组、词表或分块长度无效")
        shard = spec.vocab_size // size
        if hidden.ndim != 2 or not hidden.numel() or head.shape != (shard, hidden.size(1)):
            raise ValueError("隐藏行与本地词表的维度不符")
        if head.dtype != torch.bfloat16 or hidden.dtype != torch.bfloat16 or head.device != hidden.device:
            raise ValueError("投影输入必须为同设备BF16")
        if labels.shape != (len(hidden),) or labels.dtype != torch.long or labels.device != hidden.device:
            raise ValueError("标签必须是同设备的逐词INT64向量")
        if isinstance(lib, ct.CDLL):
            if not hidden.is_cuda or shard % 16 or shard > 2**31 - 4096 or min(self.chunk, len(hidden)) >= 2**31:
                raise ValueError("原生分片需要CUDA、16列对齐及安全的INT32循环范围")
            inv = ct.c_float(1 / temperature).value
            if not math.isfinite(inv) or inv <= 0:
                raise ValueError("温度倒数无法用FP32表示")
        if lib is not None and temperature != 1.0 and lib.launch_grpo_stats_temp.argtypes is None:
            bind_temperature(lib)
        self.rank, self.offset, self.size = rank, rank * shard, size
        self.temperature, self.lib = temperature, lib
        self.hidden, self.head, self.labels = hidden, head, labels
        self.valid = ((labels >= 0) & (labels < spec.vocab_size)).all()

    @torch.no_grad()
    def run(self, gradients: bool, rollout: T | None = None, advantage: T | None = None, tis: bool = False,
            total_tokens: int | None = None, old_logpi: T | None = None, low: float = 0.0,
            high: float = 0.0) -> tuple[T, ...]:
        """背景：冻结和训练需使用相同的分块。前因：局部指数和基准不同，直接相加会改变概率。
        过程：合并三项统计并重标指数和，训练时用BF16梯度累加FP32矩阵乘。
        后果：只归约隐藏梯度，单片路径跳过全部集合通信。
        """
        hidden, head, lib = self.hidden, self.head, self.lib
        tokens, temperature = len(hidden), self.temperature
        total = tokens if total_tokens is None else total_tokens
        if not isinstance(total, int) or total < tokens:
            raise ValueError("整批分母必须覆盖本地有效词")
        if gradients and (rollout is None or advantage is None):
            raise ValueError("策略梯度需要采样概率和优势")
        valid = self.valid
        for vector in (rollout, advantage, old_logpi):
            if vector is not None:
                if vector.shape != (tokens,) or vector.device != hidden.device or vector.dtype != torch.float32:
                    raise ValueError("概率与优势需要同设备逐词FP32向量")
                valid = valid & torch.isfinite(vector).all()
        if not valid.item():
            raise ValueError("词号越界或概率与优势非有限")
        logpi = hidden.new_empty(tokens, dtype=torch.float32)
        if gradients:
            dx = torch.empty_like(hidden, dtype=torch.float32)
            dw = torch.zeros_like(head, dtype=torch.float32)
        stream = torch.cuda.current_stream(hidden.device).cuda_stream if lib is not None else 0
        scope = torch.cuda.device(hidden.device) if hidden.device.type == "cuda" else nullcontext()
        with scope:
            for begin in range(0, tokens, self.chunk):
                part = slice(begin, begin + self.chunk)
                x = hidden[part]
                local = (self.labels[part] - self.offset).contiguous()
                scores = torch.mm(x, head.T, out_dtype=torch.float32) if x.is_cuda else x.float() @ head.float().T
                pack = _stats(scores, local, temperature, lib, stream)
                maximum, denom, chosen = pack.unbind()
                if self.size > 1:
                    gathered = pack.new_empty((self.size, 3, len(x)))
                    # Gloo按首维拼接，输入显式保留长度为1的分片轴。
                    local_stats = pack if pack.is_cuda else pack.unsqueeze(0)
                    dist.all_gather_single(gathered, local_stats, group=self.group)
                    maximum = gathered[:, 0].amax(0)
                    ratio = (gathered[:, 0] - maximum[None, :]).exp()
                    denom = (gathered[:, 1] * ratio).sum(0)
                    chosen = gathered[:, 2].sum(0)
                    if lib is None and gradients:
                        scores.mul_(ratio[self.rank, :, None])
                logpi[part] = chosen - maximum - denom.log()
                if gradients:
                    frozen = None if old_logpi is None else old_logpi[part]
                    weight = policy_weight(logpi[part], rollout[part], advantage[part], total,
                                           tis, temperature, frozen, low, high)
                    grad = _gradient(scores, local, maximum, denom, weight, temperature, lib, stream)
                    if x.is_cuda:
                        torch.mm(grad, head, out_dtype=torch.float32, out=dx[part])
                        torch.addmm(dw, grad.T, x, out_dtype=torch.float32, out=dw)
                    else:
                        torch.mm(grad.float(), head.float(), out=dx[part])
                        torch.addmm(dw, grad.float().T, x.float(), out=dw)
                    del grad
                del scores
        if not gradients:
            return (logpi,)
        if self.size > 1:
            dist.all_reduce(dx, group=self.group)
        return logpi, dx, dw


def selected_logpi_ref(hidden: T, head: T, labels: T, spec: VocabSpec, temperature: float = 1.0) -> T:
    """背景：参考冻结无需反传。前因：小分片不满足向量核对齐。
    过程：用张量运算求目标对数概率。后果：CPU与CUDA均可使用。
    """
    validate_policy(temperature, 0.0, 0.0)
    return _Projection(hidden, head, labels, spec, temperature, None).run(False)[0]


def selected_logpi(hidden: T, head: T, labels: T, spec: VocabSpec, temperature: float = 1.0,
                   lib: ct.CDLL | None = None) -> T:
    """背景：旧策略应与训练使用同一统计实现。前因：冻结无需生成两路梯度。
    过程：在CUDA上复用融合统计核，CPU使用张量参考。后果：仅返回逐词FP32概率对数。
    """
    validate_policy(temperature, 0.0, 0.0)
    if lib is None and hidden.device.type == "cuda":
        lib = bind_grpo_head()
    return _Projection(hidden, head, labels, spec, temperature, lib).run(False)[0]


def policy_head_ref(hidden: T, head: T, labels: T, rollout: T, advantage: T, spec: VocabSpec,
                    tis: bool = False, total_tokens: int | None = None, temperature: float = 1.0,
                    old_logpi: T | None = None, ppo_clip_low: float = 0.0, ppo_clip_high: float = 0.0) -> tuple[T, T, T]:
    """背景：分片反传需要两路梯度。前因：CPU不支持BF16矩阵乘直接输出FP32。
    过程：参考路径先无损扩展CPU操作数。后果：保留分块累加与梯度舍入位置。
    """
    validate_policy(temperature, ppo_clip_low, ppo_clip_high)
    projection = _Projection(hidden, head, labels, spec, temperature, None)
    return projection.run(True, rollout, advantage, tis, total_tokens, old_logpi, ppo_clip_low, ppo_clip_high)


def policy_head_fast(hidden: T, head: T, labels: T, rollout: T, advantage: T, spec: VocabSpec,
                     tis: bool = False, total_tokens: int | None = None,
                     temperature: float = 1.0, old_logpi: T | None = None, ppo_clip_low: float = 0.0,
                     ppo_clip_high: float = 0.0, lib: ct.CDLL | None = None) -> tuple[T, T, T]:
    """背景：大分片重复读写成本高。前因：行统计与写梯度均可在寄存器中合并。
    过程：选用原生两遍核及同一组策略参数。后果：返回对数概率、全组隐藏梯度及本地词表梯度。
    """
    validate_policy(temperature, ppo_clip_low, ppo_clip_high)
    projection = _Projection(hidden, head, labels, spec, temperature, lib if lib is not None else bind_grpo_head())
    return projection.run(True, rollout, advantage, tis, total_tokens, old_logpi, ppo_clip_low, ppo_clip_high)
