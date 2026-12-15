"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：slime框架通过custom-rm-path回调外部判分函数，且可能按单条或整批两种形式传入样本。
前因：若直接复用slime内置数学判分，会与白盒Countdown规则产生严重偏差。
过程：先按首个</answer>截断响应，再调用rewards.countdown计算1.0、0.1或0.0奖励。
后果：slime与白盒引擎共享逐字节一致的判分标准，兼顾训练批与1024题评估。
"""

import json

from rewards import countdown


def _truncate_answer(text: str) -> str:
    """背景：白盒判分在首个</answer>标签处停止解码并截断后缀。
    前因：若SGLang生成超过首个答案标签的续写，不截断会导致final_answer拒判。
    过程：定位首个</answer>位置并保留包含该标签的最短前缀。
    后果：无论是否启用stop词，截断口径与countdown_data.judge完全一致。
    """
    end_tag = "</answer>"
    pos = text.find(end_tag)
    return text[:pos + len(end_tag)] if pos != -1 else text


def _score_one(sample: object) -> float:
    """背景：单条slime样本包含response字符串及label字典或JSON文本。
    前因：评估或序列化可能将字典转为字符串，需兼容两种形态。
    过程：解析nums与target字段并对截断后的回答调用rewards.countdown。
    后果：返回标准浮点奖励，异常标签立即报错避免静默零分。
    """
    label = sample.label
    if isinstance(label, str):
        label = json.loads(label)
    assert isinstance(label, dict) and "nums" in label and "target" in label, "Countdown标签缺少nums或target"
    text = _truncate_answer(sample.response or "")
    return float(countdown(text, label["nums"], int(label["target"])))


async def countdown_rm(args: object, sample_or_samples: object) -> float | list[float]:
    """背景：slime的async_rm传单样本，batched_async_rm则传样本列表。
    前因：仅实现其中一种签名会在另一路径触发TypeError。
    过程：检查入参类型，列表逐条打分返回浮点列表，单样本直接返回单个浮点。
    后果：训练与1024题评估均无缝复用同一判分入口。
    """
    assert args is not None, "缺少slime运行参数对象"
    if isinstance(sample_or_samples, list):
        return [_score_one(item) for item in sample_or_samples]
    return _score_one(sample_or_samples)


def _no_processor(name_or_path: str, trust_remote_code: bool = False) -> None:
    """背景：纯文本Countdown提示无需加载视觉处理器。
    前因：Qwen3.5目录附带多模态配置，slime默认会强制要求对话列表格式。
    过程：接收路径与远程代码标志后直接返回空值，走纯文本Tokenizer直通路径。
    后果：确保原始字符串提示在训练与评估两侧逐字节一致。
    """
    assert isinstance(name_or_path, str) and isinstance(trust_remote_code, bool), "纯文本处理器桩仅接受路径与布尔标志"
    return None


def text_only_data_source(args: object) -> object:
    """背景：Qwen3.5-35B-A3B-Base目录含多模态处理器配置，但Countdown是纯文本基础模型提示。
    前因：slime默认load_processor非空时会强制断言prompt必须为对话列表，导致原始字符串提示崩溃。
    过程：在创建RolloutDataSourceWithBuffer前置空数据源与评估路径的processor加载器并返回原生实例。
    后果：零修改slime源码即可用逐字节一致的原始字符串提示完成训练与1024题评估。
    """
    import slime.data.data_source as ds_mod
    import slime.rollout.sglang_rollout as sr_mod

    ds_mod.load_processor = _no_processor
    sr_mod.load_processor = _no_processor
    return ds_mod.RolloutDataSourceWithBuffer(args)
