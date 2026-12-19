"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/4步】
背景：常驻闭环可切换题集、提示、回答长度和优化规则。
前因：若分布式初始化后才发现静态参数冲突，其他进程会等不到通信。
过程：集中注册训练选项，在启动前核验切分、调度和导出条件。
后果：采集和实跑沿用相同默认值，参数组合也可在CPU上独立测试。
"""

import argparse
import math
from pathlib import Path

from ablation import DENSE, MOE
from grpo_log import BATCH
from b300_grpo_head import validate_policy
from b300_rl import CAPACITY
from countdown_data import GSM_TEST, QUESTIONS, STEPS
from prepare_assets import LAB
from rewards import COUNTDOWN, GSM8K, TEST, TRAIN

MATH_SPLITS = {"val": 512, "math500": 500, "aime24": 30, "aime25": 30}


def publish_arguments(parser: argparse.ArgumentParser) -> None:
    """背景：训练与采集共用发布规则。前因：分段更新与跳过未变版本相互独立。
    过程：分别注册调度与跳过开关。后果：默认仍逐批串行刷新。
    """
    parser.add_argument("--publish-schedule", choices=("serial", "adam-chunk8"), default="serial",
                        help="串行发布或在AdamW写回期间按八层直推")
    parser.add_argument("--skip-unchanged", action="store_true", help="八卡确认同分跳步后复用已核验版本")


def publish_flags(args: argparse.Namespace) -> list[str]:
    """背景：分段更新依赖采样卡反向导出。前因：原精度或其他分段无法共用六段事件。
    过程：启动前校验融合优化器、专家量化、流水方向与层数。后果：采集进程传递相同的有效选项。
    """
    flags = ["--skip-unchanged"] if args.skip_unchanged else []
    if args.publish_schedule == "adam-chunk8":
        assert args.fast_optim and args.ep_nvfp4 and args.compact_ipc == "pipelined" and args.ipc_chunk == 8, (
            "分段发布需要--fast-optim --ep-nvfp4 --compact-ipc pipelined --ipc-chunk 8")
        flags.extend(["--publish-schedule", args.publish_schedule])
    return flags


def policy_arguments(parser: argparse.ArgumentParser) -> None:
    """背景：V8.1采样温度为0.9，训练温度为1。前因：单步对账和常驻闭环需要相同的开关。
    过程：分别声明温度匹配与PPO两侧宽度。后果：只指定采样温度时保留原行为。
    """
    parser.add_argument("--temperature", type=float, default=1.0, help="非贪心采样温度")
    parser.add_argument("--match-temperature", action="store_true", help="训练策略头也使用采样温度")
    parser.add_argument("--ppo-clip-low", type=float, default=0.0, help="正值开启PPO，负优势下界为1减此值")
    parser.add_argument("--ppo-clip-high", type=float, default=0.0, help="开启PPO时正优势上界为1加此值")


def arguments(parser: argparse.ArgumentParser, lr: float) -> None:
    """背景：默认闭环使用短答Countdown和恒定学习率。
    前因：多个选项共享一个提示或一条更新序列。
    过程：互斥注册两种长提示，单独声明训练、评估与保存控制项。
    后果：旧命令不启用新的优化规则或文件写入。
    """
    publish_arguments(parser)
    parser.add_argument("--direct-ipc", action="store_true", help="35B训练分片直接驻留在独立导出区")
    parser.add_argument("--compare-ipc", action="store_true", help="训练前对同一分片交替计时两种IPC路径")
    parser.add_argument("--fast-optim", action="store_true", help="35B直读梯度融合AdamW与原位写回")
    training_arguments(parser, lr)


def training_arguments(parser: argparse.ArgumentParser, lr: float, *, colocate: bool = False) -> None:
    """背景：两个入口共享判分、学习率与检查点选项。前因：同址训练没有跨角色发布。
    过程：单独注册任务选项，只有独立同址入口放开长回答并限定35B。
    后果：旧入口保留原模型、长度枚举及所有默认值。
    """
    parser.add_argument("--fast-moe", action="store_true", help="35B训练以设备端偏移和逆表计算专家梯度")
    parser.add_argument("--train-norm", action="store_true", help="35B训练的残差归一化前反向融合")
    parser.add_argument("--model", choices=(MOE,) if colocate else (DENSE, MOE), default=MOE if colocate else DENSE)
    parser.add_argument("--model-dir", type=Path)
    tasks = ("countdown", "gsm8k")
    parser.add_argument("--task", choices=tasks + ("hard_math",) if colocate else tasks, default="countdown")
    if colocate:
        parser.add_argument("--eval-split", choices=tuple(MATH_SPLITS), default="val", help="竞赛数学默认仅评估内部验证集")
    parser.add_argument("--countdown-dir", type=Path, default=LAB / "datasets" / Path(COUNTDOWN).name)
    parser.add_argument("--gsm-dir", type=Path, default=LAB / "datasets" / Path(GSM8K).name)
    capacities = None if colocate else (256, 512, 768)
    responses = None if colocate else (32, 64, 96, 128, 256, 384)
    parser.add_argument("--capacity", type=int, choices=capacities, default=CAPACITY, help="提示与回答总词数上限")
    parser.add_argument("--response", type=int, choices=responses, default=STEPS, help="每条回答生成上限")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--equations", action="store_true", help="用中间等式示例替换原短答提示")
    mode.add_argument("--cot", action="store_true", help="Countdown使用三道逐步搜索示例，GSM8K默认分步解题")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--updates", type=int, default=0, help="真实更新目标，0表示按steps指定的批数停止")
    parser.add_argument("--eval-every", type=int, default=0, help="按真实更新数做中测，0表示只做前后测")
    parser.add_argument("--evaluate", type=int, default=0, help="训练前后各评估测试切分的前N题")
    parser.add_argument("--max-eval-prompts", type=int, help="限制每轮真实评估题数，单独指定时启用评估")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lr", type=float, default=lr)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-updates", type=int, default=0)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=0.0, help="全局二范数上限，0关闭")
    parser.add_argument("--adv-mode", choices=("grpo", "dr_grpo"), default="grpo")
    policy_arguments(parser)
    parser.add_argument("--save-dir", type=Path, help="35B检查点目录，未评估时仅保存最终更新")
    parser.add_argument("--save-best-only", action=argparse.BooleanOptionalAction, default=True,
                        help="只保留最佳已训练版本，关闭时保留每轮评估的不同版本")


def colocate_arguments(parser: argparse.ArgumentParser) -> None:
    """背景：只有同址入口使用槽池。前因：共享解析会改变旧入口可接受的选项。
    过程：单独注册采样、训练和恢复参数。后果：旧入口仍只支持原任务和原批量。"""
    import b300_decode
    from b300_peer import MODES as PEER_MODES

    parser.add_argument("--expert-zero1", action="store_true", help="按层奇偶划分路由专家的FP32状态")
    parser.add_argument("--prune-zero-adv", action="store_true", help="保留原分母，移除零优势回答")
    parser.add_argument("--max-train-tokens", type=int, default=16384, help="每微批含提示和右填充的输入上限")
    parser.add_argument("--logical-batch", type=int, choices=(64, 128, 256, 512, 1024, 2048, 4096), default=BATCH)
    parser.add_argument("--check-replicas", action="store_true", help="启动及每次更新后检查完整分片的双通道指纹")
    parser.add_argument("--tis", action="store_true", help="使用与原策略头一致的截断重要性权重")
    b300_decode.arguments(parser, colocate=True)
    parser.add_argument("--decode-reduce", choices=PEER_MODES, default="nccl", help="仅64行图使用对端归约")
    parser.add_argument("--ep-fp8-v10", action="store_true", help="解码使用原位刷新的逐通道E4M3专家")
    parser.add_argument("--packed-train", action="store_true", help="变长打包并仅保存有效专家行")
    parser.add_argument("--packed-attn", choices=("auto", "fa4", "sdpa"), default="auto")
    parser.add_argument("--ppo-minibatches", type=int, default=1, help="每轮按题分批，多批冻结旧策略并校正行为概率")
    parser.add_argument("--shrink-rollout", action="store_true", help="按终止标记缩批，评估与采样共享缓存")
    parser.add_argument("--decode-slots", type=int, default=None, choices=(16, 32, 64, 128, 256, 512))
    parser.add_argument("--save-state-dir", type=Path, help="中测及结束时轮换保存每卡优化器和数据游标")
    parser.add_argument("--resume-state", type=Path, help="从状态目录按累计采样批数续训")
    parser.add_argument("--run-dir", type=Path, help="运行目录的父目录，默认使用本地实验目录")
    parser.add_argument("--rolling-pool", action="store_true", help="整轮按八条回答补入空槽")
    parser.add_argument("--clean-v11", action="store_true", help="使用去污染的竞赛数学题集")
    parser.add_argument("--epochs", type=int, default=0, help="按完整训练集洗牌轮数运行，保留每轮尾批")
    parser.add_argument("--state-every", type=int, default=0, help="每N次更新保存状态，0沿用中测间隔")
    parser.add_argument("--best-fit-pack", action="store_true", help="变长训练采用降序最优适配装包减少微批数")
    parser.add_argument("--trainer-side", action="store_true", help="训练期启用共享专家侧流重叠")
    parser.add_argument("--train-moe", choices=("bf16", "mxfp8", "mxfp8-sr"), default="bf16",
                        help="路由专家训练精度：原精度BF16或自研sm_103a MXFP8与随机舍入")
    parser.add_argument("--no-save-x-panel", action="store_true", help="MXFP8训练在反向重算输入面板以节省显存")


def validate(args: argparse.Namespace) -> None:
    """背景：GSM8K使用独立测试文件，训练可跨多轮，Countdown保持原切分。
    前因：题号上界和调度分母不能由单个切分推断。
    过程：按任务约束评估题数，核对真实更新上限、温度与优化器参数。
    后果：无效运行在启动设备前报错，未指定中测时保留前后测流程。
    """
    size = GSM_TEST if args.task == "gsm8k" else TEST
    if args.task == "hard_math":
        size = MATH_SPLITS[args.eval_split]
    epochs = vars(args).get("epochs", 0)
    assert epochs or args.steps > 0 and (args.task != "countdown" or args.steps <= TRAIN // QUESTIONS), "训练批数超出数据切分"
    assert args.task == "countdown" or not args.equations, "中间等式示例仅用于Countdown"
    assert 0 <= args.evaluate and args.response < args.capacity, "评估数不能为负，回答上限必须为提示预留位置"
    if args.max_eval_prompts is not None:
        assert args.max_eval_prompts >= 0, "评估上限不能为负"
        args.evaluate = min(args.evaluate or size, args.max_eval_prompts, size)
    assert args.evaluate <= size, f"测试切分只有{size}题"
    maximum = args.steps * vars(args).get("ppo_minibatches", 1)
    if "rolling_pool" in vars(args):
        assert args.epochs >= 0 and args.state_every >= 0, "轮数和状态间隔不得为负"
        assert args.task == "hard_math" or not (args.rolling_pool or args.clean_v11 or args.epochs), "这些选项仅用于竞赛数学"
        assert not args.rolling_pool or args.packed_train, "滚动采样需要--packed-train"
        assert not (args.rolling_pool or args.epochs) or args.capacity <= 65536, "变长采样缓存最多65536词"
        assert not args.epochs or not args.updates, "指定整轮训练时不能按更新数提前结束"
        if args.decode_slots is None:
            args.decode_slots = 256 if args.rolling_pool else 64
    assert (epochs or 0 <= args.updates <= maximum) and args.eval_every >= 0, "更新目标与批数不匹配"
    assert not args.eval_every or args.evaluate, "中测需要指定评估题数"
    # 整轮的尾批可能少于指定小批数，真实上限待分词和切批后核对。
    assert args.warmup_updates >= 0 and (epochs or args.warmup_updates <= (args.updates or maximum)), "预热长度超出更新目标"
    assert math.isfinite(args.lr) and args.lr > 0 and 0 <= args.min_lr <= args.lr, "学习率范围无效"
    validate_policy(args.temperature, args.ppo_clip_low, args.ppo_clip_high)
    assert math.isfinite(args.grad_clip) and args.grad_clip >= 0, "裁剪上限必须有限且非负"
    args.model_dir = args.model_dir or LAB / "models" / Path(args.model).name
    if args.save_dir is not None:
        assert args.model == MOE, "检查点导出仅支持35B训练分片"
        assert not args.save_dir.resolve().is_relative_to(args.model_dir.resolve()), "导出目录不能写入源模型"
        best = args.save_dir / "best"
        if best.exists() or best.is_symlink():
            assert vars(args).get("resume_state") and best.is_symlink(), "仅续训可复用已有最佳链接"


def validate_engine(args: argparse.Namespace) -> None:
    """背景：硬件选项对大投影、采集和重打包有独立约束。
    前因：误开依赖项会改变原对照的物理路径。
    过程：在训练选项核验之后逐项检查旧开关的使用范围。
    后果：新的训练模式沿用原本的硬件限制。
    """
    publish_flags(args)
    custom = args.fused_pack or args.decode_pack != "plain" or args.join_gate_up or args.inline_gain
    assert not custom or args.mlp_step, "解码优化和融合打包需要开启采样侧NVFP4投影"
    assert not args.batch_repack or args.fused_pack, "批量权重刷新需要融合打包"
    assert 0 <= args.trace_batch <= args.steps, "采集批号不符"
    assert not args.trace_batch or not args.evaluate and not args.updates, "时间线独立进程只运行固定训练批"
    assert args.projections == "off" or not args.mlp_step, "完整投影与仅采样MLP不能并用"
    assert args.projections != "off" or args.backend == "cute", "原生FP4对照需要指定大投影规则"
    assert not (args.pow2_activation or args.reuse_pack) or args.projections != "off", "打包对照需要NVFP4大投影"
