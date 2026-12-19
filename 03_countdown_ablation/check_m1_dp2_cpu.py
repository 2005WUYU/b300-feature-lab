"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：同址双副本改变了优化器归属、逻辑批和实际前向行数。
前因：只核对参数数量不能证明节省的字节、有效词分母和单条回答的预测位置正确。
过程：读取真实权重头和V8.1训练长度，用八个CPU线程核验归约，再对照解析梯度和装批结果。
后果：无需启动任何GPU即可覆盖两个任务、长回答、空批与单侧空批。
"""

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("01_kernels_cute_ptx", "02_whitebox_engine")]

import torch
import torch.distributed as dist

import b300_colocate as m1
from b300_colocate_train import accumulate, pack_sequences, plan_training
from b300_rl import advantages
from b300_tp import Weights
from check_m1_collectives_cpu import check_collectives
from check_v8_cpu import Codec
from check_v9_p4_cpu import model_parts
import colocate_loop as loop
import countdown_options
from countdown_data import batches
from grpo_log import schedule
from prepare_assets import LAB


def check_memory(parts: list[Weights]) -> None:
    """背景：模型中60个敏感张量保留FP32，不能按总字节除二估算状态量。
    前因：只有路由专家去掉一半状态，共享专家仍须两边保留。
    过程：按四套真实分片分别取交并集、层号、元素数和三个FP32状态字节数。
    后果：验证实际字节数及可选指纹覆盖范围，统计不含激活、梯度或临时区。
    """
    for w in parts:
        a, b = [m1.owned_parameters(w, rank, True) for rank in (0, 1)]
        dense = {k for k in w if ".mlp.experts." not in k}
        assert len(dense) == 493 and a.keys() & b.keys() == dense and a.keys() | b.keys() == w.keys(), "归属交并集错误"
        for rank, owned in enumerate((a, b)):
            experts = {f"layers.{i}.mlp.experts.{p}" for i in range(rank, 40, 2) for p in ("gate_up_proj", "down_proj")}
            assert len(owned) == 533 and owned.keys() - dense == experts, "偶数或奇数层归属错误"
            assert m1.owned_parameters(w, rank, False).keys() == w.keys(), "默认应保留全部参数"
            assert all(w[k] is p for k, p in owned.items()), "筛选时不允许复制模型"
            wire = sum(t.nbytes for t in w.values())
            elements = sum(t.numel() for t in owned.values())
            saved = 12 * sum(t.numel() for k, t in w.items() if k not in owned)
            static = wire + 12 * elements
            assert wire == 17_372_518_816 and elements == 4_659_723_488, "原精度字节或归属元素数错误"
            assert static == 73_289_200_672 and saved == 45 << 30, "主权重和动量字节数错误"
    fake = torch.empty(wire, dtype=torch.uint8, device="meta")
    with patch.object(m1, "FastVerifier", side_effect=lambda x, n: (x.storage_offset(), x.numel(), n)):
        end = 0
        for start, length, count in m1.replica_checks(fake, 7):
            assert start <= end and start % 32 == 0 and count == 8, "指纹出现缺口、错位或少初次验证"
            end = start + length
        assert end == wire, "末段未覆盖到分片末尾"
    print(f"TP0..3 owned=493+40 wire={wire} state={12*elements} static={static} ({static/2**30:.6f} GiB) saved=45 GiB")


def make_wave(width: int, mode: str) -> m1.Responses:
    """背景：组内均值对应的回答可以单独具有零优势。
    前因：只测试同分组无法保证其他回答的标签与采样概率仍对齐。
    过程：构造同分组、含均值的组和偏斜组，每个词号和长度都能追溯到原始行。
    后果：两种优势模式都能验证混合批中的逐行剪枝。
    """
    rewards = torch.tensor([[0.] * 8, [0., 1.] * 3 + [0.5, 0.5], [0.] * 7 + [1.]])
    adv = advantages(rewards, mode).flatten()  # [B | 24 | fp32 | 逐题连续]
    prompt = torch.arange(24 * width).unflatten(0, (24, width))  # [B,P | 24,3或7 | int64 | 提示列连续]
    words = torch.arange(168).unflatten(0, (24, 7)) + 1000 * width  # [B,S | 24,7 | int64 | 回答列连续]
    lengths = (torch.arange(24) * 3 + width) % 7 + 1
    return m1.Responses(prompt, words, -words.float() / 2048, lengths, adv)


def objective(data: m1.Responses, total: int, tis: bool) -> torch.Tensor:
    """背景：策略梯度按有效回答词加权。前因：直接比较总损失可能掩盖逐词梯度对消。
    过程：用词号和提示构造独立的双精度特征，计算带停止梯度的两路解析导数与损失。
    后果：去掉任何非零项或换用活动词分母都会改变结果。
    """
    features = torch.stack((data.words.double() / 1000, data.prompt[:, -1, None].expand_as(data.words).double()), dim=2)
    pi = -features[:, :, 0] * .42 - features[:, :, 1] * .01
    factor = (pi - data.logp).exp().clamp(.5, 2.) if tis else 1.
    valid = torch.arange(data.words.size(1))[None, :] < data.lengths[:, None]
    weight = -data.advantage.double()[:, None] * factor * valid / total
    return torch.stack(((weight * pi).sum(), (weight * features[:, :, 0]).sum(), (weight * features[:, :, 1]).sum()))


def check_pruning() -> None:
    """背景：同一分母必须覆盖被删掉的有效词。前因：仅验证活动序列数不能发现重新归一化。
    过程：四种模式组合均与整批比较，另以错误分母作为反例并验证全空返回。
    后果：两种优势与TIS开关下，正确分母都保持原目标与梯度。
    """
    worst = 0.
    for mode in ("grpo", "dr_grpo"):
        raw = make_wave(3, mode)
        kept, total = m1.prune_zero_advantage(raw.prompt, raw.words, raw.logp, raw.lengths, raw.advantage)
        assert total == raw.lengths.sum().item() and len(kept.prompt) == 14, "分母或零优势行数错误"
        for tis in (True, False):
            ref = objective(raw, total, tis)
            actual = objective(kept, total, tis)
            worst = max(worst, (actual - ref).abs().max().item())
            wrong = objective(kept, int(kept.lengths.sum()), tis)
            assert not torch.allclose(ref, wrong), "反例未检测出分母改变"
        empty, same = m1.prune_zero_advantage(raw.prompt, raw.words, raw.logp, raw.lengths, torch.zeros(24))
        assert not len(empty.prompt) and same == total, "全空批丢失完整分母"
    assert worst < 1e-12, "剪枝改变了目标或梯度"
    print(f"GRPO/Dr.GRPO, TIS off/on, 24->14 sequences, D={total}, max loss/gradient error={worst:.3g}")


def check_replay() -> None:
    """背景：V8.1的真实训练日志含691个64行批次。前因：只抽平均长度会忽略长尾和同分跳步。
    过程：按每题八行还原优势，逐批计算有效回答与包含提示的两种负载。
    后果：总利用率按总工作量除以各批双倍较大负载之和，零负载批单独计数。
    """
    trace = LAB / "runs/35b-loop-ztml5jot/batches.jsonl"
    count = skipped = active = 0
    work, capacity = [0, 0, 0], [0, 0, 0]
    with trace.open() as f:
        for batch in map(json.loads, f):
            if batch["phase"] != "train":
                continue
            count += 1
            rewards = torch.tensor([item["reward"] for item in batch["items"]])
            groups = rewards.unflatten(0, (8, 8))  # [Q,G | 8,8 | fp32 | 同题相邻]
            adv = advantages(groups, "dr_grpo").flatten()  # [B | 64 | fp32 | 逐回答对齐]
            lengths = [item["length"] for item, a in zip(batch["items"], adv.tolist(), strict=True) if a != 0]
            assert bool(lengths) == batch["updated"], "还原的优势与V8.1实际步号不符"
            skipped += int(not lengths)
            active += len(lengths)
            for i, extra in enumerate((0, batch["width"] - 1)):
                a, b = m1.balance_dp2_sequences(lengths, lambda n: n + extra)
                assert sorted(a + b) == sorted(lengths), "丢失或重复回答"
                costs = [sum(side) + extra * len(side) for side in (a, b)]
                work[i] += sum(costs)
                capacity[i] += 2 * max(costs)
            padded = []
            for side in (a, b):
                spans = [length + batch["width"] - 1 for length in side]
                padded.append(sum(len(mb) * max(spans[j] for j in mb) for mb in m1.plan_microbatches(spans)))
            work[2] += sum(padded)
            capacity[2] += 2 * max(padded)
    util = [num / denom for num, denom in zip(work, capacity, strict=True)]
    assert (count, skipped, active) == (691, 191, 10872) and min(util) > .98, "训练日志或均衡利用率错误"
    assert m1.balance_dp2_sequences([]) == ([], []) and m1.balance_dp2_sequences([4]) == ([4], []), "不足两行时错误"
    print(f"V8.1 batches={count} skipped={skipped} active={active} DP2 utilization "
          f"response={util[0]:.4%} input={util[1]:.4%} padded={util[2]:.4%}")


def check_budget() -> None:
    """背景：专家路由按物理输入行计数。前因：长尾和混合长度可能使右填充超过预算。
    过程：逐序列核对覆盖，逐微批核对最长行乘批量，验证单行越界与空输入。
    后果：长回答不会通过截断或超额装批来满足检查。
    """
    sizes = (384, 2048, 4096, 6144)
    counts = []
    for lengths in [[size] * 64 for size in sizes] + [list(sizes) * 32, [1, 16384, 1]]:
        batches = m1.plan_microbatches(lengths)
        counts.append(len(batches))
        assert sorted(i for b in batches for i in b) == list(range(len(lengths))), "微批遗漏或重复"
        assert all(len(b) * max(lengths[i] for i in b) <= 16384 for b in batches), "微批物理行数超限"
    assert m1.plan_microbatches([]) == [] and counts[:4] == [2, 8, 16, 32], "长回答微批数不符"
    for bad, budget in (([7], 6), ([0], 8), ([1], 32769), ([1], 0)):
        try:
            m1.plan_microbatches(bad, budget)
        except ValueError:
            continue
        raise AssertionError("非法预算或超长单行静默通过")
    print(f"max_tokens=16384, 64 sequences L={sizes}, microbatches={counts[:4]}, mixed padding OK")


def check_accumulation() -> None:
    """背景：两波提示宽度不同且每侧都要拆批。前因：只比较规划结果检不出实际策略头收到的分母。
    过程：用可导CPU标量主干与解析策略头，核对词号、输入错位、全局分母与累计梯度。
    后果：快速头和原头都在最后一批之前完成反传，单侧空时没有模型调用。
    """
    waves = [make_wave(width, "dr_grpo") for width in (3, 7)]
    total = sum(int(b.lengths.sum()) for b in waves)
    expected = {}
    for b in waves:
        for i, length in enumerate(b.lengths.tolist()):
            for j in range(length):
                previous = b.words[i, j-1] if j else b.prompt[i, -1]
                expected[int(b.words[i, j])] = (float(previous.bfloat16()), float(b.logp[i, j]), float(b.advantage[i]))
    calls, seen = [], []

    def forward(ids: torch.Tensor, w: dict, cfg: dict, group: object, plan: object) -> torch.Tensor:
        """背景：输入已包含右尾。前因：仅有效词数不反映路由行数。
        过程：检查物理预算并保留可导标量。后果：反传次数可以直接验证。
        """
        assert ids.numel() <= 32, "实际前向超过预算"
        calls.append(ids.numel())
        return ids.bfloat16().unsqueeze(-1) + w["bias"]

    def policy(h: torch.Tensor, head: torch.Tensor, labels: torch.Tensor, old: torch.Tensor,
               adv: torch.Tensor, group: object, cfg: object, lib: object, tokens: int | None = None) -> tuple:
        """背景：两种策略头的最后一个参数均为总词数。前因：单微批分母会改变累计值。
        过程：逐词验证因果输入、标签、采样概率和优势，返回可加的解析梯度。
        后果：同时检查输出头和主干的累计。
        """
        assert (tokens if tokens is not None else lib) == total, "策略头使用了局部分母"
        for label, x, y, z in zip(labels.tolist(), h[:, 0].tolist(), old.tolist(), adv.tolist(), strict=True):
            assert (x, y, z) == expected[label], "前一词、对数概率或优势未随行号移动"
            seen.append(label)
        return old, torch.ones_like(h), head.new_tensor([len(labels) / total])

    stubs = SimpleNamespace(LOWER=.5, UPPER=2., forward=forward, policy_head=policy, policy_head_fast=policy)
    with patch.dict(sys.modules, {"b300_train": stubs}):
        for prune in (False, True):
            seen.clear()
            for rank in (0, 1):
                dp = Mock()
                dp.rank.return_value, dp.size.return_value = rank, 2
                with patch.object(dist, "all_reduce", side_effect=lambda value, group: value.fill_(total)):
                    plan = plan_training(waves, dp, prune, 32)
                w = {"bias": torch.zeros(1, requires_grad=True), "lm_head.weight": torch.ones(1)}
                mesh = SimpleNamespace(group=None, head_lib=object() if rank else None)
                dw, metrics = accumulate(plan, w, {}, mesh, True)
                n = int(metrics[3])
                assert w["bias"].grad.item() == n and abs(dw.item() - n / total) < 1e-6, "微批累计错误"
            assert sorted(seen) == sorted(k for k, v in expected.items() if not prune or v[2]), "跨波监督词丢失"
        one = m1.Responses(waves[0].prompt[:1], waves[0].words[:1], waves[0].logp[:1], torch.tensor([1]), torch.ones(1))
        empty = pack_sequences([one], 1, 1, 32)
        before = len(calls)
        dw, metrics = accumulate(empty, w, {}, mesh, False)
        assert dw is None and not metrics.any() and len(calls) == before, "空侧仍调用主干或策略头"
    print(f"Mixed prompt widths, both policy heads, D={total}, forward/backward microbatches={len(calls)} OK")


def check_options() -> None:
    """背景：旧入口不应接受同址参数。前因：按更新数调度时每波单独计数会提前结束。
    过程：核对命令行默认值、真实题目顺序和四种逻辑批大小的调度。
    后果：两个题集的评估仍按原大小进行，一次逻辑批只消耗一个版本。
    """
    old = argparse.ArgumentParser()
    countdown_options.arguments(old, 1e-6)
    assert "expert_zero1" not in vars(old.parse_args([])), "旧入口不应包含同址选项"
    base = loop.options(["--steps", "1", "--evaluate", "3"])
    assert not (base.expert_zero1 or base.prune_zero_adv or base.check_replicas), "新特性必须显式启用"
    assert base.max_train_tokens == 16384 and base.logical_batch == 64, "默认训练预算或逻辑批错误"
    codec = Codec()
    original = batches(base, codec)
    for size in (64, 128, 256, 512):
        task = "gsm8k" if size == 512 else "countdown"
        args = loop.options(["--steps", "1", "--logical-batch", str(size), "--task", task, "--evaluate", "3",
                             "--capacity", "6656", "--response", "6144", "--expert-zero1", "--prune-zero-adv"])
        records = []
        jobs = loop.logical_jobs(base if size == 64 else args, codec)
        phases = []
        for phase, group in schedule(jobs, records, args):
            phases.append(phase)
            if phase == "train":
                assert sum(len(batch) * 8 for batch in group) == size, "逻辑批漏题"
                records.append(dict(phase=phase, updated=True, version=0, optimizer_step=1))
            else:
                assert len(group) == 1, "不应合并评估批"
            if size == 64:
                assert (phase, group[0]) == original[len(phases) - 1], "64行基准题目顺序改变"
        assert phases.count("train") == 1 and phases.count("before") == phases.count("after") > 0, "调度错误"
    print("Countdown/GSM8K, logical_batch=64/128/256/512, schedule and legacy defaults OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("CPU检查必须启用断言")
    torch.set_num_threads(1)
    with patch.object(torch.cuda, "is_available", return_value=False):
        parts = model_parts()
        check_memory(parts)
        check_pruning()
        check_replay()
        check_budget()
        check_accumulation()
        check_options()
        check_collectives(parts)
    print("M1 DP2 CPU PASS")
