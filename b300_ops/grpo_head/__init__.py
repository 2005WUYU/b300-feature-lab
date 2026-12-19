"""【建议Review阅读顺序第1/3步】公开分片词表策略头、冻结概率与策略数学。
背景：冻结和训练共用词表规格。前因：两条路径需一致处理单侧裁剪。
过程：导出同一组参考与融合实现。后果：导入包时不加载原生库。
"""
from b300_ops import VocabSpec
from b300_ops.grpo_head.fused import (
    LOWER, UPPER, bind_grpo_head, policy_head_fast, policy_head_ref, policy_metrics,
    policy_weight, ppo_active, ppo_terms, selected_logpi, selected_logpi_ref, validate_policy,
)

__all__ = [
    "LOWER", "UPPER", "VocabSpec", "bind_grpo_head", "policy_head_fast", "policy_head_ref",
    "policy_metrics", "policy_weight", "ppo_active", "ppo_terms", "selected_logpi",
    "selected_logpi_ref", "validate_policy",
]
