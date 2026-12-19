"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：两个TP4加EP4副本轮流执行原精度采样和本地训练。
前因：原闭环按64条判分和分桶，直接增大行数会破坏组内奖励与图的缓存布局。
过程：旧任务汇合等长波，整轮任务在两个副本都结束后按题分批，可在同一采样版本上执行多次更新。
后果：八卡都直接复用本地模型，只有首个完整副本参加原有检查点导出。
"""

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), *(str(ROOT / name) for name in ("01_kernels_cute_ptx", "02_whitebox_engine"))]

from b300_checkpoint import Checkpoints
from b300_colocate import (ROUTE_LIMIT, ColocateAdam, Responses, Topology,
                           create_topology, load_colocated, replica_checks, split_minibatches)
from b300_colocate_state import load_state, restore_checkpoints, save_state
from b300_colocate_train import Policy, freeze_logpi, minibatch_summary, plan_training, train_colocated
import b300_decode
from b300_micro_rl import TIMEOUT, WORLD
from b300_peer import decode_peer
from b300_rolling_pool import RollingDecoder
from b300_rl import learning_rate
from b300_shrink_rollout import CacheArena, ShrinkingDecoder
from colocate_data import gather_responses, logical_jobs, prepare_jobs, prompts, shrink_outputs, stop_rules, variable_outputs
from countdown_data import GROUP, QUESTIONS, judge
from countdown_options import colocate_arguments, training_arguments, validate
import hard_math_data
from grpo_log import BATCH, provenance, record_eval, schedule
from prepare_assets import LAB, check_storage
from rewards import TRAIN


def options(argv: list[str]) -> argparse.Namespace:
    """背景：同址执行由独立入口选择，原有发布与压缩模式不适用。
    前因：长回答需要足够的上下文和训练行预算，扩大逻辑批也会消耗更多题目。
    过程：复用任务参数，仅在这里注册双副本选项，提前核对单机运行条件。
    后果：旧命令行不新增任何开关或默认行为。
    """
    parser = argparse.ArgumentParser(description="torchrun --standalone --nproc-per-node=8 同址35B训练与贪心评估")
    training_arguments(parser, 1e-6, colocate=True)
    colocate_arguments(parser)
    parser.add_argument("--clip-mode", choices=("foreach_fp32", "per_tensor_fp64"), default="foreach_fp32")
    parser.add_argument("--frozen-ar-mode", choices=("pool", "nccl"), default="pool")
    args = parser.parse_args(argv)
    validate(args)
    waves = args.logical_batch // BATCH
    assert args.task != "countdown" or args.steps * waves * QUESTIONS <= TRAIN, "逻辑批次超过Countdown训练切分"
    assert 3 <= args.response and 0 < args.max_train_tokens <= ROUTE_LIMIT, "解码预热至少需要三词，训练最多32768行"
    assert 1 <= args.ppo_minibatches <= args.logical_batch // GROUP, "每个小批至少包含一道题"
    assert not args.packed_train or args.max_train_tokens % 128 == 0, "变长包预算必须为128的倍数"
    assert args.task == "hard_math" or args.eval_split == "val", "外部数学测试集仅用于竞赛数学"
    assert not args.shrink_rollout or args.capacity <= 65536, "缩批缓存容量最多65536词"
    assert args.save_state_dir is None or not args.save_state_dir.resolve().is_relative_to(args.model_dir.resolve()), "状态目录不能写入源模型"
    return args


class ColocateRun:
    """两个执行计划和一份优化器持有同一组模型视图，解码图按贪心模式分开缓存。"""

    def __init__(self, args: argparse.Namespace, groups: Topology) -> None:
        """背景：同一进程必须隔离采样缓存与可导训练状态。前因：再次加载模型会重复分配整片。
        过程：只加载一次，按同一字典另建训练计划，原计划只做采样。
        后果：写回后无需跨角色复制或替换图中的指针。
        """
        from b300_ep_grad import bind_grad
        from b300_grpo_head import bind_grpo_head
        from b300_mesh import refresh_fp8
        from b300_norm_grad import bind_train_norm
        from b300_train_ar import create_train_ar

        self.args, self.groups, self.rank = args, groups, dist.get_rank()
        self.tokenizer, jobs = prepare_jobs(args, self.rank)
        self.variable = bool(args.rolling_pool or args.epochs)
        self.cfg, self.w, self.wire, self.sampler, self.trainer = load_colocated(args.model_dir, groups)
        self.cfg.update(capacity=args.capacity, temperature=args.temperature)
        limit = args.decode_slots if args.shrink_rollout else BATCH
        self.slots = args.decode_slots if self.variable else min(args.logical_batch // 2, limit)
        decode = copy.copy(args)
        if self.slots < BATCH:
            decode.decode_shared_fuse, decode.decode_reduce = False, "nccl"
        self.sampler.decode = b300_decode.build(decode)
        self.sampler.peer = decode_peer(groups.tp_group, decode.decode_reduce)
        ar_args = (groups.tp_group, args.train_allreduce)
        self.trainer.train_ar = create_train_ar(*ar_args, max_rows=args.max_train_tokens) if args.max_train_tokens > 16384 else create_train_ar(*ar_args)
        if self.trainer.train_ar is not None and vars(args).get("frozen_ar_mode", "pool") != "pool":
            self.trainer.train_ar.frozen_ar_mode = args.frozen_ar_mode
        if vars(args).get("trainer_side", False):
            self.trainer.side = torch.cuda.Stream()
        self.trainer.learn_norm = bind_train_norm() if args.train_norm else None
        self.trainer.grad = bind_grad() if args.fast_moe or args.train_allreduce == "direct" else None
        self.trainer.head_lib = bind_grpo_head() if args.fast_grpo_head else None
        self.optimizer = ColocateAdam(self.w, groups, args.lr, args.expert_zero1)
        if vars(args).get("clip_mode", "foreach_fp32") != "foreach_fp32":
            self.optimizer.clip_mode = args.clip_mode
        self.cursor, self.resume_rng = 0, None
        if args.resume_state:
            self.cursor, self.resume_rng = load_state(args.resume_state, self.optimizer, args)
        self.total = args.updates or vars(args).get("manifest_updates") or args.steps * args.ppo_minibatches
        self.checks = replica_checks(self.wire, self.total) if args.check_replicas else []
        for check in self.checks:
            check.check(1)
        initial_ms = refresh_fp8(self.sampler) if args.ep_fp8_v10 else 0.
        if vars(args).get("train_moe", "bf16") != "bf16":
            from b300_mxfp8_weights import Mxfp8TrainContext
            self.trainer.mxfp8 = Mxfp8TrainContext(
                self.trainer.shards, max_tokens=max(16384, args.max_train_tokens),
                use_sr=(args.train_moe == "mxfp8-sr"), save_x_panel=not vars(args).get("no_save_x_panel", False),
            )
        self.graphs, self.arena = {}, None
        if args.shrink_rollout or self.variable:
            self.arena = CacheArena.allocate(self.slots, args.capacity, self.cfg, self.wire.device)
            self.rules = stop_rules(args, self.cfg["eos_token_id"], self.wire.device)
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        self.checkpoints = None
        if args.save_dir is not None and groups.dp_group.rank() == 0:
            self.checkpoints = restore_checkpoints(args) if self.rank == 0 else Checkpoints(args)
        self.records, self.pending, self.evaluation = [], [], {}
        if self.rank == 0:
            root = args.run_dir or LAB / "runs"
            if args.run_dir is None:
                check_storage(root, 3 << 30)
            root.mkdir(parents=True, exist_ok=True)
            self.folder = Path(tempfile.mkdtemp(dir=root, prefix="35b-colocate-"))
            print(self.folder, flush=True)
            self.info = provenance(self.folder, args.model, args.task)
            if args.ep_fp8_v10:
                self.info["initial_fp8_refresh_ms"] = initial_ms
            self.jobs = schedule(jobs, self.records, args, self.cursor, self.optimizer.opt.step)

    def generate(self, prompts: list[torch.Tensor], greedy: bool) -> tuple[list[tuple], float]:
        """背景：64条逻辑批每副本采32条，较大逻辑批每副本每波采64条。
        前因：不同提示长度不能在递推前左填充，训练也不能在波之间修改权重。
        过程：固定图按原批运行，缩批图在同一缓存上串行运行两种模式。
        后果：每次采样均恢复原始判分顺序，重建图的预热不消耗续训随机流。
        """
        if greedy and self.args.rolling_pool and False in self.graphs:
            assert self.graphs[False].drained, "训练槽仍存活，禁止评估覆盖共享缓存"
        from b300_rollout import capture, rollout

        dp, tp = self.groups.dp_group, self.groups.tp_group
        stride = 1 if len(prompts) == 1 else 2
        local = prompts[0].chunk(2)[dp.rank()] if stride == 1 else prompts[dp.rank()]
        results, setup, self.rollout_stats = [], 0., {}
        if greedy not in self.graphs:
            start = time.perf_counter()
            if self.args.rolling_pool and not greedy:
                self.graphs[False] = RollingDecoder(self.w, self.cfg, self.sampler, self.slots, self.arena)
            elif self.arena is not None:
                slots = min(self.slots, len(local)) if greedy else self.slots
                self.graphs[greedy] = ShrinkingDecoder(self.w, self.cfg, self.sampler, slots, greedy, arena=self.arena)
            else:
                self.graphs[greedy] = capture(local, self.w, self.cfg, tp, greedy, self.sampler)
            if not greedy and self.resume_rng is not None:
                torch.cuda.set_rng_state(self.resume_rng)
                self.resume_rng = None
            torch.cuda.synchronize()
            setup = (time.perf_counter() - start) * 1000
        decoder = self.graphs[greedy]
        if self.variable and not greedy:
            results, self.rollout_stats = variable_outputs(decoder, prompts[0], dp, self.args, self.rules)
        elif self.arena is not None:
            results = shrink_outputs(decoder, prompts, dp, self.args, self.rules)
        else:
            for i in range(0, len(prompts), stride):
                wave = local if stride == 1 else prompts[i + dp.rank()]
                ids, old = rollout(decoder, wave, self.w, self.cfg, tp, self.args.response, greedy, self.events)
                words = gather_responses(ids, dp).chunk(stride)
                logp = gather_responses(old, dp).chunk(stride)
                results.extend((x, y, None) for x, y in zip(words, logp, strict=True))
        torch.cuda.synchronize()
        return results, setup

    def score(self, prompts: list[torch.Tensor], outputs: list[tuple], groups: list, greedy: bool) -> tuple[list, list]:
        """背景：每题的八行共享题目索引。前因：过早打散会混合不同题目的奖励。
        过程：先由全局零号进程判分并广播长度与优势，再允许按单条回答分配训练。
        后果：留出集补齐行不计分，评估不建立训练微批。
        """
        items, waves = [], []
        for i, (prompt, (words, logp, limits)) in enumerate(zip(prompts, outputs, strict=True)):
            if self.rank == 0:
                result, lengths, adv = judge(self.tokenizer, words, groups[i], greedy, self.cfg["eos_token_id"],
                                             self.args.task, self.args.adv_mode, limits)
                items.extend(result)
            elif not greedy:
                lengths, adv = words.new_empty(len(words)), logp.new_empty(len(words))
            if not greedy:
                dist.broadcast(lengths, 0)
                dist.broadcast(adv, 0)
                widths = (prompt >= 0).sum(1) if self.variable else None
                waves.append(Responses(prompt, words, logp, lengths, adv, widths))
        return items, waves

    def step(self, waves: list[Responses], row: dict) -> None:
        """背景：同一次采样的所有题使用同一旧策略。前因：先更新再冻结会污染后续概率比。
        过程：先按题拆分并冻结全部计划，按提交步号调度学习率，每次写回后检查原精度分片。
        后果：同分或全截断批不推进版本，最后一次有效更新后只需刷新一次采样影子。"""
        from b300_mesh import refresh_fp8

        args = self.args
        before = time.perf_counter()
        groups = split_minibatches(waves, args.ppo_minibatches, GROUP)
        plans = [plan_training(g, self.groups.dp_group, args.prune_zero_adv, args.max_train_tokens,
                               args.packed_train, best_fit=vars(args).get("best_fit_pack", False))
                 for g in groups]
        train_temp = args.temperature if args.match_temperature else 1.0
        policy = Policy(train_temp, args.ppo_clip_low, args.ppo_clip_high, args.packed_attn)
        torch.cuda.synchronize()
        start = time.perf_counter()
        multi = len(plans) > 1
        frozen = [freeze_logpi(p, self.w, self.cfg, self.trainer, policy) for p in plans] if multi else [None]
        rows, verify = [], 0.
        for plan, old in zip(plans, frozen, strict=True):
            step = self.optimizer.opt.step
            if step == self.total:
                break
            lr = learning_rate(step + 1, self.total, args.lr, args.lr_schedule, args.warmup_updates, args.min_lr)
            stats = train_colocated(plan, self.optimizer, self.cfg, self.trainer, args.tis or multi, lr,
                                    args.grad_clip, policy, old)
            assert stats["optimizer_step"] == step + int(stats["updated"]), "更新步号不连续"
            rows.append(stats)
            if stats["updated"] and self.checks:
                torch.cuda.synchronize()
                verify += sum(check.check(check.seq + 1) for check in self.checks)
        torch.cuda.synchronize()
        stats = minibatch_summary(rows) if multi else rows[0]
        elapsed = (time.perf_counter() - start) * 1000 - verify if stats["active"] else 0.
        row.update(stats, plan_ms=(start - before) * 1000, train_ms=elapsed, refresh_ms=0., verify_ms=verify)
        if args.ep_fp8_v10:
            row["fp8_refresh_ms"] = refresh_fp8(self.sampler) if stats["updated"] else 0.

    def save(self, phase: str, scores: dict | None) -> None:
        """背景：零号副本有完整四卡模型，只有全局零号进程有评分。
        前因：第二个副本加入导出会重复收集专家分片。
        过程：沿用原逻辑在首组四卡广播是否保存，未评估时只保存最后一次有效更新。
        后果：检查点仍采用原始索引和文本分片布局。
        """
        if self.checkpoints is not None:
            step = self.optimizer.opt.step
            request = self.rank == 0 and (scores is not None or not self.args.evaluate or self.args.eval_split != "val")
            meta = self.checkpoints.request(step, phase, scores) if request else None
            self.checkpoints.save(self.w, self.groups.tp_group, meta)
            self.args.last_checkpoint = self.checkpoints.last
            self.args.best_score = self.checkpoints.best
        elif scores and self.optimizer.opt.step:
            self.args.best_score = max(vars(self.args).get("best_score", -1.), scores["pass_at_1"])

    def run(self) -> None:
        """背景：所有进程必须同时进入下一次采样。前因：仅主进程知道中测时机和停止条件。
        过程：逐批广播任务、判分和可选训练，记录整轮评估后通知首组保存。
        后果：下一批解码读取同步后的原地址，全空批不推进版本。
        """
        due = False
        while True:
            item = next(self.jobs, ("end", [])) if self.rank == 0 else ("end", [])
            batch, greedy = prompts(self.rank, item, self.args.logical_batch, self.variable)
            # 同步等待当前版本的整轮评估和最佳链接发布，下一轮抽样前才提交状态。
            if not batch and (not self.args.evaluate or self.args.eval_split != "val"):
                self.save("after", None)
            if due and not greedy:
                save_state(self.args.save_state_dir, self.optimizer, self.cursor, self.args)
                due = False
            if not batch:
                break
            start = time.perf_counter()
            version = self.optimizer.opt.step
            outputs, setup = self.generate(batch, greedy)
            generated = time.perf_counter()
            items, waves = self.score(batch, outputs, item[1], greedy)
            row = dict(phase=item[0], version=version, setup_ms=setup, widths=[p.size(1) for p in batch],
                       rollout_ms=(generated - start) * 1000 - setup, judge_ms=(time.perf_counter() - generated) * 1000)
            if not greedy:
                row.update(self.rollout_stats)
                self.step(waves, row)
                self.cursor += 1
            scores = None
            if self.rank == 0:
                row.update(reward=sum(x["reward"] for x in items) / len(items), total_ms=(time.perf_counter() - start) * 1000 - setup)
                if not greedy:
                    print(json.dumps(row, allow_nan=False), flush=True)
                self.records.append(row)
                with (self.folder / "batches.jsonl").open("a") as file:
                    file.write(json.dumps(dict(row, items=items), allow_nan=False) + "\n")
                if greedy:
                    scores = record_eval(self.pending, dict(row, items=items), self.args)
                    if scores is not None:
                        self.evaluation[item[0]] = scores
            if greedy and self.args.eval_split == "val":
                self.save(item[0], scores)
            if not greedy and self.args.save_state_dir:
                interval = self.args.state_every or self.args.eval_every
                last = self.cursor == self.args.steps or self.optimizer.opt.step == self.total
                due = last or (interval > 0 and self.optimizer.opt.step // interval > version // interval)
        self.finish()

    def finish(self) -> None:
        """背景：训练批数和有效更新数可能不同。前因：短跑也需要保留评估、峰值和版本依据。
        过程：核验组内复制权重，汇总显存与运行选项，释放解码图。
        后果：未达到指定更新次数时保留日志并显式报告失败。
        """
        from b300_mesh import check_replicas

        replicas = check_replicas(self.w, self.trainer)
        peak = self.wire.new_tensor([torch.cuda.max_memory_allocated()], dtype=torch.long)
        peaks = peak.new_empty(WORLD)
        dist.all_gather_single(peaks, peak)
        for decoder in self.graphs.values():
            if self.arena is None:
                decoder.graph.reset()
            else:
                for bucket in decoder.graphs.values():
                    bucket.graph.reset()
        if self.rank == 0:
            if self.args.task == "hard_math" and hasattr(hard_math_data, "verifier_stats"):
                self.info["verifier"] = hard_math_data.verifier_stats()
            steps = self.cursor
            updates = self.optimizer.opt.step
            self.info.update(flags=vars(self.args), steps=steps, updates=updates, evaluation=self.evaluation,
                             shard_bytes=self.wire.nbytes, peak_bytes=peaks.tolist(), replicas=replicas,
                             owned=len(self.optimizer.opt.params), refresh_ms=0.)
            (self.folder / "summary.json").write_text(json.dumps(self.info, default=str, indent=2, allow_nan=False))
            if self.args.updates and updates < self.args.updates:
                raise RuntimeError(f"已用完{steps}个逻辑批，只完成{updates}次更新")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("同址训练必须启用断言")
    args = options(sys.argv[1:])
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == WORLD and rank == int(os.environ["RANK"]), "需要单机八进程"
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(args.seed + rank)
    dist.init_process_group("nccl", device_id=device, timeout=TIMEOUT)
    try:
        ColocateRun(args, create_topology()).run()
    finally:
        dist.destroy_process_group()
