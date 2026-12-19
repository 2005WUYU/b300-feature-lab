"""【建议Review阅读顺序第2/2步】验证双层模型的分组采样、同址更新和精确续训。
背景：生成版本、优化器步号和随机流需要共同恢复。
前因：只核对载入瞬间的权重无法发现缓存、采样图或动量偏差。
过程：在隔离环境执行真实采样和多次更新，从断点另建模型重放下一轮。
后果：逐词、逐微批和逐参数比较两条轨迹，单独核对空副本与全局跳步。

Run this file directly for CPU isolation. Add --gpu for native training or --dp 2 for two replicas.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TESTS = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    with tempfile.TemporaryDirectory(dir=TESTS) as stage:
        room = Path(stage)
        (room / "tests").mkdir()
        for name in ("rl_runtime", "b300_ops", "tests/__init__.py", "tests/rl_runtime"):
            (room / name).symlink_to(TESTS.parent / name)
        env = dict(os.environ, PYTHONPATH="", TMPDIR=stage)
        if env.get("B300_KERNEL_DIR"):
            env["B300_KERNEL_DIR"] = str(Path(env["B300_KERNEL_DIR"]).resolve())
        command = [sys.executable, "-s", "-B", "-m", "tests.rl_runtime.test_toy_e2e", *sys.argv[1:]]
        result = subprocess.run(command, cwd=room, env=env, check=False)
    raise SystemExit(result.returncode)

import torch
import torch.distributed as dist
from rl_runtime import Microbatch, Policy, Responses, RollingRollout, RuntimeBundle
from rl_runtime import packing, planning, rolling, state, training
from rl_runtime.rollout import FixedDecoder, StopRules
from rl_runtime.shrinking import ShrinkingDecoder
from .toy_moe_model import GROUP, H, V, build_bundle

T = torch.Tensor
PPO = Policy(temperature=0.9, low=0., high=0.2, backend="sdpa")
PROMPTS = ([11, 24], [18, 62, 3], [4, 9, 23, 44, 17], [2, 3, 19, 15])
DATA = dict(prompts=[list(p) for p in PROMPTS], group_size=GROUP, steps=4)


def decoder_checks(bundle: RuntimeBundle, prompts: list[T]) -> None:
    """背景：贪心基线可以在不修改模型输出的条件下构造确定的停词和跨词标记。
    前因：只有多种长度和中途停词并存时才会发生压缩与复用。
    过程：以固定图逐题生成基线，再对缩批和滚动路径检查每个有效词及其概率。
    后果：停止词计入长度，物理行的重排不改变逻辑行顺序。"""
    backend, spec = bundle.rollout, bundle.spec
    fixed = FixedDecoder(backend, spec, 1, greedy=True, capacity=16)
    outputs = [fixed.rollout([p], 4, GROUP) for p in prompts[:3]]
    tokens, scores = (torch.vstack(rows) for rows in zip(*outputs, strict=True))
    assert (fixed.graph.graph is not None) == (spec.device.type == "cuda"), "missing fixed capture"
    fixed.close()
    with unittest.TestCase().assertRaises(RuntimeError):
        fixed.graph.replay()
    rules = StopRules(eos=(int(tokens[0, 0]),), sequences=(tuple(tokens[1, :2].tolist()),))
    cache = backend.allocate(6, 16)
    pointers = cache.pointers()
    compactions = []

    def compact(keep: T, position: int) -> None:
        """背景：不同宽度共享同一缓存池。前因：仅检查词号无法证明发生压缩。
        过程：记录保留行并委托真实缓存迁移。后果：可以核验压缩次数和顺序。"""
        compactions.append(keep.tolist())
        cache.compact(keep, position)

    tracked = replace(cache, compact=compact)
    shrink = ShrinkingDecoder(backend, spec, 3, True, 16, 1., tracked)
    result = shrink.rollout(prompts[:3], 4, rules)
    assert compactions and compactions[0] == [1, 2], compactions
    shrink.close()
    greedy = replace(backend, sample=lambda h, greedy, t: backend.sample(h, True, t))
    pool = rolling.RollingDecoder(greedy, spec, slots=6, capacity=16, group_size=GROUP, cache=tracked)
    for turn in range(2):
        out = pool.rollout(prompts[:3], 4, rules, poll=1, min_refill_groups=1)
        assert out.stats["refills"] > 0 and pool.drained, out.stats
        reasons = [rolling.EOS, rolling.MARKER, rolling.CAP]
        assert out.finish_reasons.tolist() == [r for r in reasons for _ in range(GROUP)], out.finish_reasons
        assert pool.generation_base == 9 * (turn + 1), "generation counter did not advance"
        assert pool.generation_id.min() > 9 * turn and pool.generation_id.max() == 9 * (turn + 1), pool.generation_id
    assert len(compactions) >= 3 and pointers == cache.pointers(), compactions
    for output, replicas in ((result, 1), (out, GROUP)):
        for row, length in enumerate(output.lengths.tolist()):
            i = row // replicas
            assert length == (1, 2, 4)[i], (row, length)
            assert torch.equal(output.tokens[row, :length], tokens[i, :length]), (i, row)
            torch.testing.assert_close(output.logp[row, :length], scores[i, :length], rtol=0,
                                       atol=0.04 if tokens.is_cuda else 5e-6)
    pool.close()


def score(prompts: list[T], output: RollingRollout) -> Responses:
    """背景：每题三条回答按首词编号排序奖励，第一题故意同分。
    前因：同分组没有梯度但仍计入全局分母。
    过程：选择每组首词编号最大的回答，独立核验标准化结果，再恢复提示有效宽度。
    后果：一个逻辑批同时包含正负优势和整组零优势。"""
    winners = output.tokens[:, 0].unflatten(0, (-1, GROUP)).argmax(1)  # [Q,G | 4,3 | i64 | 题内排序]
    rewards = torch.nn.functional.one_hot(winners, GROUP).float()
    rewards[0].zero_()
    adv = training.advantages(rewards)
    expected = (rewards - rewards.mean(1, keepdim=True)) / rewards.std(1, correction=0, keepdim=True).clamp_min(1e-6)
    torch.testing.assert_close(adv, expected)
    assert adv[0].count_nonzero() == 0 and adv[1:].count_nonzero() == 9, adv
    padded = torch.nn.utils.rnn.pad_sequence(prompts, batch_first=True)
    widths = padded.new_tensor(list(map(len, prompts)))
    return Responses(padded.repeat_interleave(GROUP, 0), output.tokens, output.logp, output.lengths,
                     adv.ravel(), widths.repeat_interleave(GROUP))


def check_packing(w: Responses) -> None:
    """背景：变长提示和回答必须整段保留。
    前因：最佳适配可能改变箱序，直接比较物理顺序无法验证对齐。
    过程：对两种装箱分别恢复每个监督词的完整前缀、标签、行为概率和优势。
    后果：重复、遗漏、跨段泄漏及剪枝后分母变化均可定位。"""
    kept, total = planning.prune_zero_advantage(w.prompt, w.words, w.logp, w.lengths, w.advantage, w.prompt_lengths)
    assert total == w.lengths.sum().item() and len(kept.prompt) == 9, (total, len(kept.prompt))
    prompts = [p[:n] for p, n in zip(kept.prompt, kept.prompt_lengths.tolist(), strict=True)]
    expected = []
    for i, prompt in enumerate(prompts):
        history = prompt.tolist()
        for j in range(int(kept.lengths[i])):
            word = int(kept.words[i, j])
            expected.append((tuple(history), word, float(kept.logp[i, j]), float(kept.advantage[i])))
            history.append(word)
    for best in (False, True):
        packs = packing.pack_batches(prompts, kept.words, kept.lengths, kept.logp, kept.advantage, 16, 8, best)
        actual = []
        for b in packs:
            assert len(b.tokens) % 8 == 0 and len(b.tokens) <= 16, "alignment or budget"
            if b.real_rows < len(b.tokens):
                assert b.offsets[-2] == b.real_rows, "padding merged with last sequence"
            for j, row in enumerate(b.response_hidden_idx.tolist()):
                start = int(b.offsets[b.seq_idx.ravel()[row]])
                prefix = tuple(b.tokens[start:row + 1].tolist())
                actual.append((prefix, int(b.response_labels[j]), float(b.response_old_logp[j]), float(b.response_adv[j])))
        assert sorted(actual) == sorted(expected), ("packed supervision changed", best)


def skip_checks(b: RuntimeBundle, wave: Responses) -> None:
    """背景：全局无信号包括全零优势与单边截断两种情况。
    前因：错误提交零梯度仍会衰减已有动量。
    过程：令正优势概率比大于上界，负优势比低于一，分别测试有无冻结的高侧裁剪。
    后果：步号、参数、动量和梯度均保持跳步语义。"""
    dp, opt = b.topology.dp_group, b.optimizer
    before = (opt.step(), opt.learning_rate())
    tracked = [*opt.masters(), *(v for pair in opt.moments() for v in pair)]
    versions = [v._version for v in tracked]
    zero = replace(wave, advantage=torch.zeros_like(wave.advantage))
    plan = planning.plan_training([zero], dp, True, 32)
    skipped = training.train_colocated(plan, b.train, opt, dp, True, 0.001, 1., PPO)
    assert not skipped["updated"] and skipped["active"] == 0 and not plan.batches, skipped
    plan = planning.plan_training([wave], dp, True, 64)
    frozen = training.freeze_logpi(plan, b.train, PPO)
    clipped = [p - m.advantage.sign() for p, m in zip(frozen, plan.batches, strict=True)]
    forced = [replace(m, old=p) for m, p in zip(plan.batches, clipped, strict=True)]
    for old in (clipped, None):
        row = training.train_colocated(replace(plan, batches=forced), b.train, opt, dp, True, 0.001, 1., PPO, old)
        assert row["clip_frac"] == 1 and not row["updated"] and row["active"] > 0, row
    assert before == (opt.step(), opt.learning_rate()) and versions == [v._version for v in tracked], "skip mutated state"
    assert all(p.grad is None for _, p in opt.parameters()), "discarded gradients retained"


class Trial:
    """同一轨迹分支持有独立的模型、采样图及逐步观测。"""

    def __init__(self, gpu: bool, dp: dist.ProcessGroup | None, resume: Path | None = None) -> None:
        """背景：续训先重建模型，再恢复参数和采样随机流。
        前因：预热图也消耗随机数，过早恢复会错位。
        过程：核验原位恢复和进度，在首次图构建后再恢复生成器。
        后果：未中断和新建两个实例从同一采样状态出发。"""
        self.bundle = b = build_bundle(gpu, dp)
        self.opt, self.dp = b.optimizer, dp
        self.generator = torch.cuda if gpu else torch
        self.prompts = [torch.tensor(p, device=b.spec.device) for p in PROMPTS]
        assert b.spec.hidden_size == H and b.spec.vocab_size == V, b.spec
        names = [name for name, _ in self.opt.parameters()]
        assert {"tok_emb", "blocks.0.attn_qkv", "blocks.1.moe_up", "readout"} <= set(names), names
        self.pointers = [v.data_ptr() for v in self.tensors()]
        if resume is None:
            decoder_checks(b, self.prompts)
        else:
            cursor, rng, best, checkpoint = state.load_state(resume, self.opt, dp, DATA, 2, 2)
            assert (cursor, best, checkpoint, self.opt.step()) == (1, 0.75, 1, 2), "checkpoint progress changed"
            assert self.pointers == [v.data_ptr() for v in self.tensors()], "load replaced storage"
            b.train.refresh()
            b.rollout.refresh()
        self.pool = rolling.RollingDecoder(b.rollout, b.spec, 6, 16, PPO.temperature, GROUP)
        if resume is not None:
            self.generator.set_rng_state(rng)
        self.observed = []

    def tensors(self) -> list[T]:
        """背景：权重、主副本和动量均需逐位比较。前因：遗漏状态会掩盖后续漂移。
        过程：按描述符顺序展开。后果：可同时比较存储地址与内容。"""
        return ([p for _, p in self.opt.parameters()] + self.opt.masters()
                + [v for pair in self.opt.moments() for v in pair])

    def cycle(self, first: bool) -> Responses:
        """背景：同一采样版本的两批必须在任何更新之前共同冻结。
        前因：裁剪结果对分母、词序和旧概率都敏感。
        过程：重放前导抽样构造真实停词，按题分批后执行两次提交，记录每步梯度与概率。
        后果：可逐词复现生成、打包、梯度及学习率调度。"""
        b, opt = self.bundle, self.opt
        rng = self.generator.get_rng_state()
        probe = self.pool.rollout(self.prompts[:2], 2, StopRules(), poll=1)
        rules = StopRules((int(probe.tokens[3, 0]),), (tuple(probe.tokens[4].tolist()),))
        self.generator.set_rng_state(rng)
        out = self.pool.rollout(self.prompts, 4, rules, poll=1, min_refill_groups=1)
        assert out.lengths[3:5].tolist() == [1, 2] and out.stats["hit_cap"] > 0, out.stats
        wave = score(self.prompts, out)
        check_packing(wave)
        batches = planning.split_minibatches([wave], 2, GROUP)
        assert [len(part[0].prompt) for part in batches] == [6, 6], "split broke a response group"
        plans = [planning.plan_training(part, self.dp, True, 24, packed=i == 1 or not first,
                                        best_fit=not first, pack_alignment=b.spec.pack_alignment)
                 for i, part in enumerate(batches)]
        old = [training.freeze_logpi(p, b.train, PPO) for p in plans]
        if not out.tokens.is_cuda:
            for plan, values in zip(plans, old, strict=True):
                for batch, pi in zip(plan.batches, values, strict=True):
                    rollout = batch.old if isinstance(batch, Microbatch) else batch.response_old_logp
                    torch.testing.assert_close(pi, rollout, rtol=0, atol=1e-5)
        self.observed = [out.tokens, out.logp, out.lengths, out.finish_reasons, wave.advantage]
        self.observed.extend(t for group in old for t in group)

        def commit(head: T | None, lr: float, clip: float) -> float:
            """背景：提交会释放梯度。前因：只对比参数可能遗漏低位偏差。
            过程：提交前保存各叶子与显式梯度。后果：两次重放可逐批核验。"""
            if not first:
                self.observed.extend(p.grad.clone() for _, p in opt.parameters() if p.grad is not None)
                if head is not None:
                    self.observed.append(head.clone())
            return opt.apply(head, lr, clip)

        router = dict(opt.parameters())["blocks.1.router"]
        previous = router.detach().clone()
        rows = []
        for plan, frozen in zip(plans, old, strict=True):
            lr = training.learning_rate(opt.step() + 1, 6, 2e-5, "cosine", 1, 1e-6)
            row = training.train_colocated(plan, b.train, replace(opt, apply=commit), self.dp, True, lr, 1., PPO, frozen)
            assert row["updated"] and row["global_l2"] > 0 and row["optimizer_step"] == opt.step(), row
            rows.append(row)
        self.summary = training.minibatch_summary(rows)
        assert self.summary["num_updates"] == 2 and self.summary["denominator"] == wave.lengths.sum(), self.summary
        assert not torch.equal(router, previous), "expert router did not learn"
        assert self.pointers == [t.data_ptr() for t in self.tensors()], "update replaced storage"
        self.observed.append(self.generator.get_rng_state())
        return wave

    def empty_replica(self, wave: Responses) -> None:
        """背景：剪枝后可能仅有一行。前因：局部无梯度不能导致独立跳步。
        过程：先检查空侧累计值，再用真实双进程组提交并比较更新。
        后果：空侧与有信号一侧按同一分母推进同一步。"""
        adv = torch.zeros_like(wave.advantage)
        adv[0] = 1
        sparse = replace(wave, advantage=adv)
        kept, total = planning.prune_zero_advantage(wave.prompt, wave.words, wave.logp, wave.lengths, adv, wave.prompt_lengths)
        vacant = packing.pack_sequences([kept], 1, 2, total, 16)
        assert vacant.counts == (1, 0) and not vacant.batches, vacant
        dw, stats = training.accumulate(vacant, self.bundle.train, True, PPO, [], self.bundle.spec.device)
        assert dw is None and not stats.any(), "empty replica contributed gradients"
        if self.dp is not None:
            plan = planning.plan_training([sparse], self.dp, True, 16)
            old = training.freeze_logpi(plan, self.bundle.train, PPO)
            row = training.train_colocated(plan, self.bundle.train, self.opt, self.dp, True, 1e-5, 1., PPO, old)
            assert row["updated"] and row["microbatches"] == [1, 0] and self.opt.step() == 5, row
            for p in self.opt.masters():
                root = p.clone()
                dist.broadcast(root, 0, group=self.dp)
                assert torch.equal(root, p), "replicas diverged after empty local plan"


def run(rank: int, world: int, gpu: bool, folder: Path) -> None:
    """背景：分布式和单机测试使用相同逻辑批和参数种子。
    前因：仅检查断点载入并不能证明下一轮与连续训练相同。
    过程：训练、保存、连续执行第二轮，再另建实例载入并执行相同第二轮。
    后果：精确比较梯度、概率、状态和指标，核查没有模型或旧模块泄漏。"""
    torch.set_num_threads(4)
    if gpu:
        torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl" if gpu else "gloo", init_method=(folder / "rendezvous").as_uri(),
                                rank=rank, world_size=world)
    dp = dist.group.WORLD if world > 1 else None
    torch.manual_seed(47)
    live = Trial(gpu, dp)
    first = live.cycle(True)
    skip_checks(live.bundle, first)
    state.save_state(folder, live.opt, dp, 1, DATA, 0.75, 1)
    meta = json.loads((folder / "latest.json").read_text())
    assert meta["world"] == world and meta["step"] == 2 and meta["data"] == DATA, meta
    live.cycle(False)
    live.pool.close()
    resumed = Trial(gpu, dp, folder)
    wave = resumed.cycle(False)
    resumed.pool.close()
    assert live.summary == resumed.summary and live.opt.step() == resumed.opt.step() == 4, "trajectory metrics changed"
    assert live.opt.learning_rate() == resumed.opt.learning_rate(), "learning rate diverged"
    for i, (a, b) in enumerate(zip(live.observed + live.tensors(), resumed.observed + resumed.tensors(), strict=True)):
        assert a.dtype == b.dtype and a.shape == b.shape, ("trajectory layout mismatch", i)
        actual = a.contiguous().view(torch.uint8)  # [bytes | 1 | u8 | 连续运行的原始字节]
        restored = b.contiguous().view(torch.uint8)  # [bytes | 1 | u8 | 断点恢复后的原始字节]
        assert torch.equal(actual, restored), ("trajectory tensor mismatch", i, a.shape)
    resumed.empty_replica(wave)
    for name in sys.modules:
        top = name.partition(".")[0]
        assert top != "models" and (top == "b300_ops" or not top.startswith("b300_")), name
    if world > 1:
        dist.destroy_process_group()
    if rank == 0:
        print(json.dumps(dict(device="cuda" if gpu else "cpu", dp=world, optimizer_step=4, replayed_updates=2,
                              exact_match=True, compared_tensors=len(live.observed) + len(live.tensors()))))


def test_toy_e2e() -> None:
    """背景：默认测试不需要设备。前因：断点不能污染训练目录。
    过程：用独立临时目录执行单卡逻辑。后果：测试结束自动清理状态。"""
    with tempfile.TemporaryDirectory(dir=TESTS) as tmp:
        run(0, 1, False, Path(tmp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--dp", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=TESTS) as tmp:
        if args.dp == 2:
            torch.multiprocessing.spawn(run, args=(2, args.gpu, Path(tmp)), nprocs=2, join=True)
        else:
            run(0, 1, args.gpu, Path(tmp))
