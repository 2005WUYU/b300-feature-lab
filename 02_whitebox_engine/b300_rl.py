"""【建议Review阅读顺序第1/1步】保留旧容量与学习率参数名，复用运行时数值策略。"""

import _legacy_root
from rl_runtime.training import advantages, clip_gradients, learning_rate as _learning_rate

CAPACITY = 256


def learning_rate(update: int, total: int, peak: float, schedule: str = "constant",
                  warmup: int = 0, minimum: float = 0.0) -> float:
    """背景：旧调度按更新步计数。前因：原脚本使用minimum关键字。
    过程：将步号与下限传给运行时。后果：跳过的批次不影响学习率。"""
    return _learning_rate(update, total, peak, schedule, warmup, minimum)
