"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：基线加13次物理变化共14档，开发提交可以更多。
前因：把采样精度和K步长写进同一个条件会混淆v3与v4的收益。
过程：固定13个布尔字段，逐个替换，逐档核对变化字段与方向。
后果：运行前即可审查4B与35B的有效配置，输出计划不填实测值。
"""

import argparse
from dataclasses import asdict, dataclass, fields, replace
import json
import subprocess

from prepare_assets import REVISIONS, ROOT

TP = 4
CTA_ROWS = 256
DENSE = "Qwen/Qwen3.5-4B-Base"
MOE = "Qwen/Qwen3.5-35B-A3B-Base"
INFERENCE = "Qwen/Qwen3.6-35B-A3B"


@dataclass(frozen=True)
class AblationConfig:
    """v0全部关闭，v3启用采样NVFP4，v4只改变采样内核的K步长与对应尾块。"""
    use_cta_group_two: bool = False
    use_moe_clc_scheduler: bool = False
    use_sampler_nvfp4: bool = False
    use_sampler_k96_early_exit: bool = False
    use_trainer_nvfp4: bool = False
    use_weight_2d_16x16_scale: bool = False
    use_bwd_stochastic_rounding_cvtrs: bool = False
    use_wgrad_hadamard_16x16: bool = False
    use_grpo_tis_clip: bool = False
    use_attn_tmem_resident_p: bool = False
    use_attn_b300_double_ex2: bool = False
    use_nvswitch4_multimem_reduce: bool = False
    use_nvlink5_ipc_weight_sync: bool = False


v0 = AblationConfig()
v1 = replace(v0, use_cta_group_two=True)
v2 = replace(v1, use_moe_clc_scheduler=True)
v3 = replace(v2, use_sampler_nvfp4=True)
v4 = replace(v3, use_sampler_k96_early_exit=True)
v5 = replace(v4, use_trainer_nvfp4=True)
v6 = replace(v5, use_weight_2d_16x16_scale=True)
v7 = replace(v6, use_bwd_stochastic_rounding_cvtrs=True)
v8 = replace(v7, use_wgrad_hadamard_16x16=True)
v9 = replace(v8, use_grpo_tis_clip=True)
v10 = replace(v9, use_attn_tmem_resident_p=True)
v11 = replace(v10, use_attn_b300_double_ex2=True)
v12 = replace(v11, use_nvswitch4_multimem_reduce=True)
v13 = replace(v12, use_nvlink5_ipc_weight_sync=True)
V0_TO_V13 = (v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)


def verify_single_variable_ladder(ladder: tuple[AblationConfig, ...]) -> None:
    """背景：v6只改变权重缩放，v7只改变反向舍入。
    前因：只检查相邻差值个数无法识别先开后关或顺序错误。
    过程：先核对全关基线，再对照字段定义顺序检查每次唯一的关闭到开启变化。
    后果：即使使用python优化模式，零变化、跨档和错序都显式失败。
    """
    order = [field.name for field in fields(AblationConfig)]
    if len(ladder) != 14 or len(order) != 13 or ladder[0] != AblationConfig():
        raise ValueError("消融必须由纯BF16全关基线开始，14档共13个开关")
    for i, expected in enumerate(order, start=1):
        before = asdict(ladder[i - 1])
        after = asdict(ladder[i])
        changed = [key for key in order if before[key] != after[key]]
        if changed != [expected] or after[expected] is not True:
            raise ValueError(f"v{i}必须仅开启{expected}，实际变化{changed}")


def model_ladder(model: str) -> dict[str, AblationConfig]:
    """背景：35B有256个路由专家，4B使用稠密MLP。
    前因：4B执行v2没有可调度的专家，保留CLC标志会造成虚假对照。
    过程：去除4B的v2，并在其余档位固定关闭CLC。3.6只作推理验证。
    后果：4B从v1直接到v3只改变采样精度，3.5稀疏模型保留全部14档。
    """
    rows = {f"v{i}": cfg for i, cfg in enumerate(V0_TO_V13)}
    if model == DENSE:
        del rows["v2"]
        rows = {tag: replace(cfg, use_moe_clc_scheduler=False) for tag, cfg in rows.items()}
    elif model == INFERENCE:
        rows = {"v0": v0}
    elif model != MOE:
        raise ValueError(f"缺少模型{model}的实测层形状契约")
    previous = None
    for tag, current in rows.items():
        active = {field for field, enabled in asdict(current).items() if enabled}
        if previous is not None and (len(active - previous) != 1 or previous - active):
            raise ValueError(f"{model}筛选后{tag}必须只增加1个有效开关")
        previous = active
    return rows


def gemm_policy(cfg: AblationConfig, phase: str, tokens: int, expert: bool) -> dict:
    """背景：Decode有64行，Prefill可达32768行。
    前因：256行双CTA处理64行会浪费192行，动态抢占还会干扰静态图。
    过程：只给大矩阵Prefill或训练开放双CTA，只给非Decode的专家矩阵开放CLC。
    后果：每个输出字段标记请求的执行方式，是否真正命中须在对应内核中核验。
    """
    if tokens <= 0 or phase not in {"decode", "prefill", "train"}:
        raise ValueError("需要正整数Token行数及合法阶段")
    cluster = 1
    if cfg.use_cta_group_two and phase != "decode" and tokens >= CTA_ROWS:
        cluster = 2
    assert cluster in (1, 2), "扩大至4个CTA后10个SM的GPC会剩余2个SM"
    clc = cfg.use_moe_clc_scheduler and expert and phase != "decode"
    mode = "bf16"
    if phase == "train":
        if cfg.use_trainer_nvfp4:
            mode = "sm_103a_k96_early_exit"
    elif cfg.use_sampler_nvfp4:
        mode = "sm_100f_k64"
        if cfg.use_sampler_k96_early_exit:
            mode = "sm_103a_k96_early_exit"
    return {"mode": mode, "cluster_size": cluster, "expert_clc": clc}


verify_single_variable_ladder(V0_TO_V13)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="只打印消融计划，不启动训练或填充性能数据")
    parser.add_argument("--model", choices=(DENSE, MOE, INFERENCE), default=DENSE)
    parser.add_argument("--stage", default="all")
    parser.add_argument("--tokens", type=int, default=32768)
    args = parser.parse_args()
    stages = model_ladder(args.model)
    if args.stage != "all" and args.stage not in stages:
        parser.error(f"{args.model}不适用{args.stage}，可选{list(stages)}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    plan = {"status": "planned", "commit": commit, "model": args.model,
            "target_revision": REVISIONS[args.model], "tp": TP, "prefill_rows": args.tokens,
            "inference_only": args.model == INFERENCE, "stages": {}}
    previous = asdict(v0)
    for tag, config in stages.items():
        options = asdict(config)
        changed = [key for key in options if options[key] != previous[key]]
        previous = options
        if args.stage not in ("all", tag):
            continue
        expert = args.model != DENSE
        row = {"changed": changed, "options": options,
               "prefill": gemm_policy(config, "prefill", args.tokens, expert),
               "decode": gemm_policy(config, "decode", 64, expert)}
        if args.model != INFERENCE:
            row["train"] = gemm_policy(config, "train", args.tokens, expert)
        plan["stages"][tag] = row
    print(json.dumps(plan, indent=2))
