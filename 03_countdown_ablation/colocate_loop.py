"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：两个TP4加EP4副本轮流执行原精度采样和本地训练。
前因：原闭环按64条判分和分桶，直接增大行数会破坏组内奖励与图的缓存布局。
过程：保留每次判分的64行，汇合多波后再分配训练序列，每个逻辑批最多更新一次。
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
sys.path[:0] = [str(ROOT / name) for name in ("01_kernels_cute_ptx", "02_whitebox_engine")]

from b300_checkpoint import Checkpoints
from b300_colocate import ROUTE_LIMIT, ColocateAdam, Responses, Topology, create_topology, load_colocated, replica_checks
from b300_colocate_train import plan_training, train_colocated
from b300_micro_rl import TIMEOUT, WORLD
from b300_rl import learning_rate
from countdown_data import QUESTIONS, batches, judge, prompt_batch
from countdown_options import training_arguments, validate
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
    parser.add_argument("--expert-zero1", action="store_true", help="按层奇偶划分路由专家的FP32状态")
    parser.add_argument("--prune-zero-adv", action="store_true", help="保留原分母，移除零优势回答")
    parser.add_argument("--max-train-tokens", type=int, default=16384, help="每微批含提示和右填充的输入上限")
    parser.add_argument("--logical-batch", type=int, choices=(64, 128, 256, 512), default=BATCH)
    parser.add_argument("--check-replicas", action="store_true", help="启动及每次更新后检查完整分片的双通道指纹")
    parser.add_argument("--tis", action="store_true", help="使用与原策略头一致的截断重要性权重")
    parser.add_argument("--fast-grpo-head", action="store_true", help="启用分块融合策略头")
    parser.add_argument("--run-dir", type=Path, help="运行目录的父目录，默认使用本地实验目录")
    args = parser.parse_args(argv)
    validate(args)
    waves = args.logical_batch // BATCH
    assert args.task == "gsm8k" or args.steps * waves * QUESTIONS <= TRAIN, "逻辑批次超过Countdown训练切分"
    assert 3 <= args.response and 0 < args.max_train_tokens <= ROUTE_LIMIT, "解码预热至少需要三词，训练最多32768行"
    return args


def logical_jobs(args: argparse.Namespace, tokenizer: object) -> list[tuple]:
    """背景：每次原始训练判分只接受8题，每题8条相邻回答。
    前因：GSM8K相邻的两批提示长度可以不同，评估尾批也不一定满64题。
    过程：按原顺序把训练批组成逻辑批，评估批单独保留给原有调度器。
    后果：逻辑批为64时题目与原入口相同，更大的批也不跨越评估边界。
    """
    waves = args.logical_batch // BATCH
    expanded = copy.copy(args)
    expanded.steps *= waves
    jobs = batches(expanded, tokenizer)
    train = [batch for phase, batch in jobs if phase == "train"]
    assert len(train) == expanded.steps, "训练波数不足"
    result = [("before", [batch]) for phase, batch in jobs if phase == "before"]
    result.extend(("train", train[i:i + waves]) for i in range(0, len(train), waves))
    return result


def prompts(rank: int, item: tuple, logical_batch: int) -> tuple[list[torch.Tensor], bool]:
    """背景：仅主进程持有任务表。前因：其他进程在首个元数据到达前不知道阶段或波数。
    过程：先用原协议广播第一批，再按阶段补足本次训练的其他提示。
    后果：空哨兵结束八个进程，评估始终只处理原来的64行。
    """
    phase, groups = item
    first, greedy = prompt_batch(rank, (phase, groups[0] if groups else []))
    if first is None:
        return [], False
    result = [first]
    if not greedy:
        for i in range(1, logical_batch // BATCH):
            part, evaluation = prompt_batch(rank, (phase, groups[i] if groups else []))
            assert part is not None and not evaluation, "同一逻辑批不能跨训练阶段"
            result.append(part)
    return result, greedy


def gather_responses(local: torch.Tensor, dp: dist.ProcessGroup) -> torch.Tensor:
    """背景：同一TP4中的采样结果相同。前因：八卡拼接会重复每条回答四次。
    过程：每对同号分片独立按副本编号收集两半。后果：所有进程都能按原顺序索引回答。
    """
    output = local.new_empty((2 * len(local), local.size(1)))
    dist.all_gather_single(output, local, group=dp)
    return output


class ColocateRun:
    """两个执行计划和一份优化器持有同一组模型视图，解码图按贪心模式分开缓存。"""

    def __init__(self, args: argparse.Namespace, groups: Topology) -> None:
        """背景：同一进程必须隔离采样缓存与可导训练状态。前因：再次加载模型会重复分配整片。
        过程：只加载一次，按同一字典另建训练计划，原计划只做采样。
        后果：写回后无需跨角色复制或替换图中的指针。
        """
        from b300_ep_grad import bind_grad
        from b300_grpo_head import bind_grpo_head
        from b300_norm_grad import bind_train_norm

        self.args, self.groups, self.rank = args, groups, dist.get_rank()
        self.cfg, self.w, self.wire, self.sampler, self.trainer = load_colocated(args.model_dir, groups)
        self.cfg.update(capacity=args.capacity, temperature=args.temperature)
        if args.train_norm:
            self.trainer.learn_norm = bind_train_norm()
        if args.fast_moe:
            self.trainer.grad = bind_grad()
        if args.fast_grpo_head:
            self.trainer.head_lib = bind_grpo_head()
        self.optimizer = ColocateAdam(self.w, groups, args.lr, args.expert_zero1)
        self.checks = replica_checks(self.wire, args.steps) if args.check_replicas else []
        for check in self.checks:
            check.check(1)
        self.graphs = {}
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        self.checkpoints = Checkpoints(args) if args.save_dir is not None and groups.dp_group.rank() == 0 else None
        self.tokenizer, self.jobs = None, None
        self.records, self.pending, self.evaluation = [], [], {}
        if self.rank == 0:
            from transformers import AutoTokenizer

            root = args.run_dir or LAB / "runs"
            if args.run_dir is None:
                check_storage(root, 3 << 30)
            root.mkdir(parents=True, exist_ok=True)
            self.folder = Path(tempfile.mkdtemp(dir=root, prefix="35b-colocate-"))
            print(self.folder, flush=True)
            self.info = provenance(self.folder, args.model, args.task)
            self.tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
            self.jobs = schedule(logical_jobs(args, self.tokenizer), self.records, args)

    def generate(self, prompts: list[torch.Tensor], greedy: bool) -> tuple[list[tuple], float]:
        """背景：64条逻辑批每副本采32条，较大逻辑批每副本每波采64条。
        前因：不同提示长度不能在递推前左填充，训练也不能在波之间修改权重。
        过程：单批按行均分，多批按相邻两批分配，按原批边界收集词号和概率。
        后果：每个模式只捕获一张固定行数的图，原始判分行序保持不变。
        """
        from b300_rollout import capture, rollout

        dp, tp = self.groups.dp_group, self.groups.tp_group
        stride = 1 if len(prompts) == 1 else 2
        results, setup = [], 0.
        for i in range(0, len(prompts), stride):
            local = prompts[i].chunk(2)[dp.rank()] if stride == 1 else prompts[i + dp.rank()]
            if greedy not in self.graphs:
                start = time.perf_counter()
                self.graphs[greedy] = capture(local, self.w, self.cfg, tp, greedy, self.sampler)
                torch.cuda.synchronize()
                setup = (time.perf_counter() - start) * 1000
            ids, old = rollout(self.graphs[greedy], local, self.w, self.cfg, tp, self.args.response, greedy, self.events)
            words = gather_responses(ids, dp).chunk(stride)
            logp = gather_responses(old, dp).chunk(stride)
            results.extend(zip(words, logp, strict=True))
        torch.cuda.synchronize()
        return results, setup

    def score(self, prompts: list[torch.Tensor], outputs: list[tuple], groups: list, greedy: bool) -> tuple[list, list]:
        """背景：每64行对应一份独立的题目索引。前因：过早打散会混合不同题目的奖励。
        过程：先由全局零号进程判分并广播长度与优势，再允许按单条回答分配训练。
        后果：留出集补齐行不计分，评估不建立训练微批。
        """
        items, waves = [], []
        for i, (prompt, (words, logp)) in enumerate(zip(prompts, outputs, strict=True)):
            if self.rank == 0:
                result, lengths, adv = judge(self.tokenizer, words, groups[i], greedy, self.cfg["eos_token_id"],
                                             self.args.task, self.args.adv_mode)
                items.extend(result)
            elif not greedy:
                lengths, adv = words.new_empty(BATCH), logp.new_empty(BATCH)
            if not greedy:
                dist.broadcast(lengths, 0)
                dist.broadcast(adv, 0)
                waves.append(Responses(prompt, words, logp, lengths, adv))
        return items, waves

    def step(self, waves: list[Responses], row: dict) -> None:
        """背景：同一策略版本的所有波共享一次学习率和梯度裁剪。
        前因：跳步不能推进学习率，也不应计入前反向或权重刷新时间。
        过程：先汇合并规划，按真实版本号训练，更新后才执行可选的指纹检查。
        后果：日志同时报告原始分母、实际有效词、两侧负载和零跨角色刷新耗时。
        """
        args = self.args
        before = time.perf_counter()
        plan = plan_training(waves, self.groups.dp_group, args.prune_zero_adv, args.max_train_tokens)
        lr = learning_rate(row["version"] + 1, args.updates or args.steps, args.lr, args.lr_schedule,
                           args.warmup_updates, args.min_lr)
        torch.cuda.synchronize()
        start = time.perf_counter()
        stats = train_colocated(plan, self.optimizer, self.cfg, self.trainer, args.tis, lr, args.grad_clip)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000 if stats["updated"] else 0.
        assert stats["optimizer_step"] == row["version"] + int(stats["updated"]), "采样与更新步号不连续"
        verify = 0.
        if stats["updated"]:
            verify = sum(check.check(stats["optimizer_step"] + 1) for check in self.checks)
        row.update(stats, plan_ms=(start - before) * 1000, train_ms=elapsed, refresh_ms=0., verify_ms=verify)

    def save(self, phase: str, scores: dict | None) -> None:
        """背景：零号副本有完整四卡模型，只有全局零号进程有评分。
        前因：第二个副本加入导出会重复收集专家分片。
        过程：沿用原逻辑在首组四卡广播是否保存，未评估时只保存最后一次有效更新。
        后果：检查点仍采用原始索引和文本分片布局。
        """
        if self.checkpoints is not None:
            step = self.optimizer.opt.step
            request = self.rank == 0 and (scores is not None or not self.args.evaluate)
            meta = self.checkpoints.request(step, phase, scores) if request else None
            self.checkpoints.save(self.w, self.groups.tp_group, meta)

    def run(self) -> None:
        """背景：所有进程必须同时进入下一次采样。前因：仅主进程知道中测时机和停止条件。
        过程：逐批广播任务、判分和可选训练，记录整轮评估后通知首组保存。
        后果：下一批解码读取同步后的原地址，全空批不推进版本。
        """
        while True:
            item = next(self.jobs, ("end", [])) if self.rank == 0 else ("end", [])
            batch, greedy = prompts(self.rank, item, self.args.logical_batch)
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
                self.step(waves, row)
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
            if greedy:
                self.save(item[0], scores)
        if not self.args.evaluate:
            self.save("after", None)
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
            decoder.graph.reset()
        if self.rank == 0:
            steps = sum(r["phase"] == "train" for r in self.records)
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
