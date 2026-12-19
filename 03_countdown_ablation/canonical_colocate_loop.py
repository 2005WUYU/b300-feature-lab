"""【建议Review阅读顺序第2/2步】V13纯规范三层架构八卡同驻竞赛数学RL训练入口，零旧模块导入。
背景：V13已将通用B300算子、模型无关RL运行时与Qwen3.5插件物理拆分为三层。
前因：验证解耦价值必须在长程R=4096真实RL训练中脱离全部旧扁平入口独立运行。
过程：经build_qwen_bundle装配RuntimeBundle，复用单一共享RolloutCache驱动滚动训练与缩批评估，
      用rl_runtime完成变长打包、多小批冻结、MXFP8或BF16训练、双槽断点、副本指纹与67GB导出。
后果：全程断言sys.modules零旧模块泄漏，可直接与V11做严格同起点对照或独立长程训练。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path[:] = [p for p in sys.path if not Path(p).name.startswith(("01_", "02_", "04_"))]
ROOT = Path(__file__).resolve().parents[1]
APP = Path(__file__).resolve().parent
for _p in (str(APP), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.distributed as dist

from b300_ops.libraries import KernelLibraries
from canonical_math_data import (
    GROUP, assert_zero_legacy_modules, broadcast_prompt_tensor, canonical_provenance,
    canonical_stop_rules, data_fingerprint, judge_hard_math, prepare_math_jobs,
    run_eval_wave, run_rolling_round, sanitize_sys_path, schedule_jobs,
)
from models.qwen35_35b_a3b import QWEN35_SPEC, SHARD_BYTES, WORLD, create_topology
from models.qwen35_35b_a3b.backends import build_qwen_bundle
from models.qwen35_35b_a3b.checkpoint import Checkpoints, qwen_bundle_handles, restore_checkpoints
from models.qwen35_35b_a3b.verifier import replica_checks
from models.qwen35_35b_a3b.weights import check_replicas
from rl_runtime import NumericsPolicy, Policy, Responses
from rl_runtime.planning import plan_training, split_minibatches
from rl_runtime.rolling import RollingDecoder
from rl_runtime.shrinking import ShrinkingDecoder
from rl_runtime.state import load_state, save_state
from rl_runtime.training import freeze_logpi, learning_rate, minibatch_summary, train_colocated


def parse_args(argv: list[str]) -> argparse.Namespace:
    """背景：规范入口只保留竞赛数学滚动同址训练所需开关并显式绑定产物目录。
    前因：缺少校验或沿用默认16384训练行预算会导致32K装箱在运行期越界。
    过程：解析模型、训练精度、PPO超参、隔离库路径与保存续训参数并执行边界校验。
    后果：返回可直接驱动CanonicalRunner的完整配置对象。
    """
    p = argparse.ArgumentParser(description="V13纯规范三层8xB300竞赛数学RL入口")
    for flag in (
        "--clean-v11", "--best-fit-pack", "--trainer-side", "--no-save-x-panel", "--ep-fp8-v10",
        "--expert-zero1", "--prune-zero-adv", "--check-replicas", "--tis", "--fast-moe", "--train-norm",
        "--fast-grpo-head", "--decode-ab-fuse", "--decode-shared-fuse", "--match-temperature",
    ):
        p.add_argument(flag, action="store_true")
    for flag, typ, default, choices in (
        ("--model-dir", Path, None, None), ("--ops-lib-dir", Path, None, None), ("--qwen-lib-dir", Path, None, None),
        ("--resume-state", Path, None, None), ("--save-state-dir", Path, None, None), ("--save-dir", Path, None, None),
        ("--run-dir", Path, None, None), ("--epochs", int, 1, None), ("--stop-cursor", int, 0, None),
        ("--updates", int, 0, None), ("--evaluate", int, 128, None), ("--eval-every", int, 160, None),
        ("--state-every", int, 80, None), ("--capacity", int, 8192, None), ("--response", int, 4096, None),
        ("--decode-slots", int, 512, None), ("--logical-batch", int, 4096, None), ("--max-train-tokens", int, 32768, None),
        ("--ppo-minibatches", int, 8, None), ("--warmup-updates", int, 24, None), ("--seed", int, 2026, None),
        ("--temperature", float, 0.9, None), ("--ppo-clip-low", float, 0.2, None), ("--ppo-clip-high", float, 0.28, None),
        ("--lr", float, 1.5e-7, None), ("--min-lr", float, 3e-8, None), ("--grad-clip", float, 1.0, None),
        ("--decode-delta", str, "conv_l2", None), ("--decode-attn", str, "split4", None), ("--train-allreduce", str, "direct", None),
        ("--decode-reduce", str, "fused_uc", None), ("--eval-split", str, "val", ("val", "math500", "aime24", "aime25")),
        ("--train-moe", str, "mxfp8", ("bf16", "mxfp8", "mxfp8-sr")), ("--packed-attn", str, "fa4", ("auto", "fa4", "sdpa")),
        ("--adv-mode", str, "dr_grpo", ("grpo", "dr_grpo")), ("--lr-schedule", str, "cosine", ("constant", "cosine")),
        ("--clip-mode", str, "foreach_fp32", ("foreach_fp32", "per_tensor_fp64")), ("--frozen-ar-mode", str, "pool", ("pool", "nccl")),
    ):
        p.add_argument(flag, type=typ, default=default, choices=choices, required=flag in ("--model-dir", "--run-dir"))
    p.add_argument("--save-best-only", action=argparse.BooleanOptionalAction, default=False)
    args = p.parse_args(argv)
    args.steps, args.task = 0, "hard_math"
    assert args.epochs > 0 and args.response < args.capacity <= 65536, "轮数或上下文容量非法"
    assert 0 < args.max_train_tokens <= 32768 and args.max_train_tokens % 128 == 0, "训练行预算须为128的倍数且不超过32768"
    assert args.save_state_dir is None or args.resume_state is None or args.save_state_dir.resolve() != args.resume_state.resolve(), "禁止覆写只读源断点目录"
    assert args.save_dir is None or not args.save_dir.resolve().is_relative_to(args.model_dir.resolve()), "导出目录不能写入源模型"
    return args


class CanonicalRunner:
    """严格经由RuntimeBundle与Qwen规范工厂驱动全流程的八卡同驻训练器。"""

    def __init__(self, args: argparse.Namespace) -> None:
        """背景：采样图与训练核共享同一份17.37GB原精度分片与单一47.7GB缓存。
        前因：恢复断点必须在构建FP8和MXFP8影子前完成，随机流须在首图捕获后恢复。
        过程：构造拓扑与题单，经恢复回调同步恢复优化器并建好共享缓存、验证器与日志目录。
        后果：全程不触碰任何旧扁平模块即可进入主循环。
        """
        self.args = args
        self.rank = dist.get_rank()
        self.device = torch.device("cuda", self.rank)
        self.topo = create_topology()
        self.tokenizer, jobs = prepare_math_jobs(args, self.rank)
        self.cursor, self.resume_rng = 0, None
        self._restored: dict = {}
        spec = replace(QWEN35_SPEC, max_context=args.capacity, max_decode_rows=args.decode_slots,
                       max_train_rows=args.max_train_tokens, max_prefill_rows=16384)
        libs = KernelLibraries(lib_dir=args.ops_lib_dir)
        numerics = NumericsPolicy(clip_mode=args.clip_mode, frozen_ar_mode=args.frozen_ar_mode)
        self.bundle = build_qwen_bundle(
            args.model_dir, self.topo, lr=args.lr, expert_zero1=args.expert_zero1, numerics=numerics,
            libraries=libs, qwen_lib_dir=args.qwen_lib_dir, spec=spec, train_allreduce=args.train_allreduce,
            trainer_side=args.trainer_side, train_norm=args.train_norm, fast_moe=args.fast_moe,
            fast_grpo_head=args.fast_grpo_head, train_moe=args.train_moe, save_x_panel=not args.no_save_x_panel,
            use_m4_pair=True, ep_fp8_v10=args.ep_fp8_v10, decode_attn=args.decode_attn,
            decode_delta=args.decode_delta, decode_ab_fuse=args.decode_ab_fuse,
            decode_shared_fuse=args.decode_shared_fuse, decode_reduce=args.decode_reduce, restore=self._restore_cb,
        )
        if self._restored:
            self.cursor, self.resume_rng = self._restored["cursor"], self._restored["rng"]
            args.best_score, args.last_checkpoint = self._restored["best_score"], self._restored["last_checkpoint"]
        self.weights, self.wire, self.trainer_mesh = qwen_bundle_handles(self.bundle)
        assert self.wire.nbytes == SHARD_BYTES, "连续原精度分片字节数不匹配"
        self.total = args.updates or args.manifest_updates
        self.checks = replica_checks(self.wire, self.total, args.qwen_lib_dir) if args.check_replicas else []
        for check in self.checks:
            check.check(1)
        self.cache = self.bundle.rollout.allocate(args.decode_slots, args.capacity)
        self.eos = int(self.bundle.train.freeze.__self__.cfg["eos_token_id"])
        self.rules = canonical_stop_rules(args.model_dir, self.eos, self.device)
        self.rolling, self.evaluator, self.checkpoints = None, None, None
        if args.save_dir is not None and self.topo.dp_group.rank() == 0:
            self.checkpoints = restore_checkpoints(args) if self.rank == 0 else Checkpoints(args)
        self.records, self.pending, self.evaluation = [], [], {}
        if self.rank == 0:
            args.run_dir.mkdir(parents=True, exist_ok=True)
            self.folder = Path(tempfile.mkdtemp(dir=args.run_dir, prefix="v13-canonical-"))
            print(self.folder, flush=True)
            self.info = canonical_provenance(self.folder, args.model_dir)
            self.jobs = schedule_jobs(jobs, self.records, args, self.cursor, self.bundle.optimizer.step())
        assert_zero_legacy_modules()

    def _restore_cb(self, opt: object) -> None:
        """背景：量化影子必须在恢复并同步专家权重之后构造。
        前因：build_qwen_bundle在建影前提供显式恢复回调。
        过程：若指定只读断点目录，全组校验并原位恢复主权重与动量。
        后果：返回游标、随机流与历史评分并暂存供主循环使用。
        """
        args = self.args
        if args.resume_state is None:
            return
        cur, rng, best_score, last_ckpt = load_state(
            args.resume_state, opt, self.topo.world_group, data_fingerprint(args),
            args.steps, args.ppo_minibatches, args.updates,
            dict(dataset_digest=None, epochs=0, rolling_pool=False, clean_v11=False),
        )
        self._restored.update(cursor=cur, rng=rng, best_score=best_score, last_checkpoint=last_ckpt)

    def generate(self, prompt: torch.Tensor, greedy: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, dict]:
        """背景：训练用512槽滚动池，评估复用同一份共享缓存以32槽贪心缩批运行。
        前因：两套解码器若各自申请缓存会多占47.7GiB显存，续训随机流须在首图预热后注入。
        过程：按需懒捕获图，严格确认滚动池已排空才允许贪心评估共享缓存。
        后果：返回完整词号、概率、有效长度、图建立耗时与滚动占用统计。
        """
        setup, stats = 0.0, {}
        if greedy:
            assert self.rolling is None or self.rolling.drained, "滚动训练槽仍存活，禁止评估覆盖共享缓存"
            if self.evaluator is None:
                t0 = time.perf_counter()
                eval_slots = min(self.args.decode_slots, 32)
                self.evaluator = ShrinkingDecoder(self.bundle.rollout, self.bundle.spec, eval_slots, True,
                                                  self.args.capacity, 1.0, cache=self.cache)
                torch.cuda.synchronize()
                setup = (time.perf_counter() - t0) * 1000.0
            words, logp, lengths = run_eval_wave(self.evaluator, prompt, self.topo.dp_group, self.args.response, self.rules)
            return words, logp, lengths, setup, stats
        if self.rolling is None:
            t0 = time.perf_counter()
            self.rolling = RollingDecoder(self.bundle.rollout, self.bundle.spec, self.args.decode_slots,
                                          self.args.capacity, self.args.temperature, GROUP, cache=self.cache)
            if self.resume_rng is not None:
                torch.cuda.set_rng_state(self.resume_rng)
                self.resume_rng = None
            torch.cuda.synchronize()
            setup = (time.perf_counter() - t0) * 1000.0
        words, logp, lengths, stats = run_rolling_round(self.rolling, prompt, self.topo.dp_group, self.args.response, self.rules)
        torch.cuda.synchronize()
        return words, logp, lengths, setup, stats

    def train_round(self, prompt: torch.Tensor, words: torch.Tensor, logp: torch.Tensor,
                    lengths: torch.Tensor, adv: torch.Tensor, row: dict) -> None:
        """背景：每轮4096条轨迹拆为8个PPO小批，须先冻结全部旧策略再逐批更新。
        前因：train_colocated更新后自动刷新MXFP8影子，W8A16解码影子需在轮末显式刷新一次。
        过程：构造Responses、按题拆批并全部冻结，逐小批执行更新与副本指纹检查，轮末刷新解码影子。
        后果：完整记录全部8小批明细、汇总指标、核验耗时与解码刷新耗时。
        """
        args = self.args
        t0 = time.perf_counter()
        widths = (prompt >= 0).sum(1)
        waves = [Responses(prompt, words, logp, lengths, adv, widths)]
        groups = split_minibatches(waves, args.ppo_minibatches, GROUP)
        plans = [plan_training(g, self.topo.dp_group, args.prune_zero_adv, args.max_train_tokens,
                               True, args.best_fit_pack) for g in groups]
        train_temp = args.temperature if args.match_temperature else 1.0
        policy = Policy(train_temp, args.ppo_clip_low, args.ppo_clip_high, args.packed_attn)
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        frozen = [freeze_logpi(p, self.bundle.train, policy) for p in plans] if len(plans) > 1 else [None]
        rows, verify = [], 0.0
        for plan, old in zip(plans, frozen, strict=True):
            step = self.bundle.optimizer.step()
            if step >= self.total:
                break
            lr = learning_rate(step + 1, self.total, args.lr, args.lr_schedule, args.warmup_updates, args.min_lr)
            stats = train_colocated(plan, self.bundle.train, self.bundle.optimizer, self.topo.dp_group,
                                    args.tis or len(plans) > 1, lr, args.grad_clip, policy, old)
            assert stats["optimizer_step"] == step + int(stats["updated"]), "更新步号不连续"
            rows.append(stats)
            if stats["updated"] and self.checks:
                torch.cuda.synchronize()
                verify += sum(check.check(check.seq + 1) for check in self.checks)
        torch.cuda.synchronize()
        summary = minibatch_summary(rows) if len(rows) > 1 else rows[0]
        elapsed = (time.perf_counter() - t_start) * 1000.0 - verify if summary["active"] else 0.0
        fp8_ms = self.bundle.rollout.refresh() if (args.ep_fp8_v10 and summary["updated"]) else 0.0
        row.update(summary, plan_ms=(t_start - t0) * 1000.0, train_ms=elapsed, verify_ms=verify,
                   fp8_refresh_ms=fp8_ms, valid_generated_tokens=int(lengths.sum().item()))

    def export_hf(self, phase: str, scores: dict | None) -> None:
        """背景：仅0至3号卡组成的首个TP4副本参加67GiB检查点导出。
        前因：重复导出或跨副本参与会破坏文件完整性。
        过程：主卡按步号请求元数据，0至3号卡原子写入并按需更新best软链。
        后果：导出检查点可直接被外部原生SGLang加载评测。
        """
        if self.checkpoints is not None:
            step = self.bundle.optimizer.step()
            req = self.rank == 0 and (scores is not None or not self.args.evaluate or self.args.eval_split != "val")
            meta = self.checkpoints.request(step, phase, scores) if req else None
            self.checkpoints.save(self.weights, self.topo.tp_group, meta)
            self.args.last_checkpoint, self.args.best_score = self.checkpoints.last, self.checkpoints.best
        elif scores and self.bundle.optimizer.step():
            self.args.best_score = max(vars(self.args).get("best_score", -1.0), scores["pass_at_1"])

    def run(self) -> None:
        """背景：所有进程在完整逻辑批边界同步推进采样、判分、更新、评估和双槽状态存盘。
        前因：在评估未结束前提前提交状态会让续训游标与检查点错位。
        过程：逐轮广播题批并执行训练或评估，每轮核对零旧模块泄漏，结束时做全量副本核验。
        后果：写入summary.json、batches.jsonl与双槽断点，干净释放解码图。
        """
        due = False
        while True:
            item = next(self.jobs, ("end", [])) if self.rank == 0 else ("end", [])
            prompt, greedy = broadcast_prompt_tensor(self.rank, item, self.device)
            if prompt is None and (not self.args.evaluate or self.args.eval_split != "val"):
                self.export_hf("after", None)
            if due and not greedy:
                save_state(self.args.save_state_dir, self.bundle.optimizer, self.topo.world_group, self.cursor,
                           data_fingerprint(self.args), vars(self.args).get("best_score", -1.0),
                           vars(self.args).get("last_checkpoint", 0))
                due = False
            if prompt is None:
                break
            t0, version = time.perf_counter(), self.bundle.optimizer.step()
            words, logp, limits, setup, roll_stats = self.generate(prompt, greedy)
            t_gen = time.perf_counter()
            items, lengths, adv = [], None, None
            if self.rank == 0:
                items, lengths, adv = judge_hard_math(self.tokenizer, words, limits, item[1], greedy, self.eos, self.args.adv_mode)
            elif not greedy:
                lengths = words.new_empty(len(words), dtype=torch.long)
                adv = logp.new_empty(len(words), dtype=torch.float32)
            if not greedy:
                dist.broadcast(lengths, 0)
                dist.broadcast(adv, 0)
            row = dict(phase=item[0], version=version, setup_ms=setup, rollout_ms=(t_gen - t0) * 1000.0 - setup,
                       judge_ms=(time.perf_counter() - t_gen) * 1000.0)
            if not greedy:
                row.update(roll_stats)
                self.train_round(prompt, words, logp, lengths, adv, row)
                self.cursor += 1
                assert_zero_legacy_modules()
            scores = None
            if self.rank == 0:
                row.update(reward=sum(x["reward"] for x in items) / max(len(items), 1),
                           total_ms=(time.perf_counter() - t0) * 1000.0 - setup)
                if not greedy:
                    print(json.dumps(row, allow_nan=False), flush=True)
                self.records.append(row)
                with (self.folder / "batches.jsonl").open("a") as f:
                    f.write(json.dumps(dict(row, items=items), allow_nan=False) + "\n")
                if greedy:
                    self.pending.extend(items)
                    if len(self.pending) == self.args.evaluate:
                        correct = sum(x["reward"] == 1.0 for x in self.pending)
                        fresh = [x for x in self.pending if not x["overlap"]]
                        novel_ok = sum(x["reward"] == 1.0 for x in fresh)
                        scores = dict(total=len(self.pending), correct=correct, novel=len(fresh), novel_correct=novel_ok,
                                      pass_at_1=correct / len(self.pending), novel_score=novel_ok / max(len(fresh), 1))
                        self.evaluation[item[0]] = scores
                        print(json.dumps(dict(eval_phase=item[0], version=version, pass_at_1=scores["pass_at_1"],
                                              correct=correct, total=len(self.pending)), allow_nan=False), flush=True)
                        self.pending.clear()
            if greedy and self.args.eval_split == "val":
                self.export_hf(item[0], scores)
            if not greedy and self.args.save_state_dir is not None:
                interval = self.args.state_every or self.args.eval_every
                last = self.cursor == self.args.steps or self.cursor == self.args.stop_cursor or self.bundle.optimizer.step() >= self.total
                due = last or (interval > 0 and self.bundle.optimizer.step() // interval > version // interval)
        self.finish()

    def finish(self) -> None:
        """背景：运行收尾必须核验全部副本权重、收集八卡峰值显存并显式关闭解码图。
        前因：未关闭解码图就销毁通信组可能触发设备资源等待。
        过程：执行最终副本核验、收集峰值、释放滚动与评估解码器并落盘summary.json。
        后果：记录zero_legacy_modules_verified=True与完整训练统计。
        """
        import hard_math_data as hm

        replicas = check_replicas(self.weights, self.trainer_mesh)
        peak = self.wire.new_tensor([torch.cuda.max_memory_allocated()], dtype=torch.long)
        peaks = peak.new_empty(WORLD)
        dist.all_gather_single(peaks, peak)
        if self.rolling is not None:
            self.rolling.close()
        if self.evaluator is not None:
            self.evaluator.close()
        assert_zero_legacy_modules()
        if self.rank == 0:
            self.info.update(flags=vars(self.args), steps=self.cursor, updates=self.bundle.optimizer.step(),
                             evaluation=self.evaluation, shard_bytes=self.wire.nbytes, peak_bytes=peaks.tolist(),
                             replicas=replicas, owned=len(self.bundle.optimizer.parameters()),
                             verifier=hm.verifier_stats(), zero_legacy_modules_verified=True)
            (self.folder / "summary.json").write_text(json.dumps(self.info, default=str, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("V13规范入口必须启用断言")
    sanitize_sys_path()
    opts = parse_args(sys.argv[1:])
    local_rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == WORLD and local_rank == int(os.environ["RANK"]), "需要单机八进程"
    dev = torch.device("cuda", local_rank)
    torch.cuda.set_device(dev); torch.cuda.set_stream(torch.cuda.Stream()); torch.manual_seed(opts.seed + local_rank)
    dist.init_process_group("nccl", device_id=dev, timeout=timedelta(minutes=10))
    try:
        CanonicalRunner(opts).run()
    finally:
        torch.cuda.synchronize(); dist.destroy_process_group()
