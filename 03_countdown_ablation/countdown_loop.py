"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第4/4步】
背景：4张训练卡和4张采样卡分别持有4B的TP4分片，每题8条回答。
前因：单轮训练不能证明下一轮采样实际读到了新参数，训练奖励也无法替代独立测试。
过程：按提示长度分批，图采样后回传有效词，单步更新并同步，按相同索引做前后贪心评估。
后果：保留时延、漂移、更新次数及轨迹。只更新显存中的模型，源权重只读。
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time

import pyarrow.parquet as pq
import torch
import torch.distributed as dist

from ablation import DENSE, TP
from b300_infer import CAPACITY, dense_hidden, load_text
from b300_mlp import create, repack
from b300_micro_rl import TIMEOUT, WORLD, close_pair, local_group, open_pair, refresh
from b300_prefill import Prefill, prepare
from b300_rollout import Decoder, capture, rollout
from b300_tp import partition, switch_buffer
from b300_train import advantages, optimizer_tp, train_tp
from countdown_step import EXAMPLES, GROUP, LEARNING_RATE, STEPS
from prepare_assets import DATA, LAB, ROOT, check_storage
from rewards import COUNTDOWN, TEST, TRAIN, countdown

BATCH = 64
QUESTIONS = BATCH // GROUP


def batches(args: argparse.Namespace, tokenizer: object) -> list[tuple]:
    """背景：训练每批8题各8条，贪心评估每批64个独立提示。
    前因：给DeltaNet随意补词会改变递推状态，按奖励筛题又会引入偏差。
    过程：训练索引固定种子不放回抽取，仅按词数分组。测试尾批重复填满，计分时只取真实行。
    后果：前后使用同一批测试题，单独标记与训练切分等价的题目。
    """
    path = args.countdown_dir / next(iter(DATA[COUNTDOWN]))
    rows = pq.read_table(path, columns=["nums", "target"]).slice(0, TRAIN + TEST).to_pylist()
    assert len(rows) == TRAIN + TEST, "Countdown切分不足"
    seen = {(r["target"], tuple(sorted(r["nums"]))) for r in rows[:TRAIN]} if args.evaluate else set()
    train, test = [], []
    order = random.Random(args.seed).sample(range(TRAIN), min(TRAIN, args.steps * QUESTIONS + 512))
    for evaluation, indices in ((True, range(TRAIN, TRAIN + args.evaluate)), (False, order)):
        bins = defaultdict(list)
        size = BATCH if evaluation else QUESTIONS
        for i in indices:
            row = rows[i]
            nums = ", ".join(map(str, row["nums"]))
            prompt = EXAMPLES + f"Numbers: {nums}. Target: {row['target']}.\n"
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            assert 0 < len(ids) <= CAPACITY - STEPS, "提示与回答超过缓存容量"
            overlap = (row["target"], tuple(sorted(row["nums"]))) in seen
            bucket = bins[len(ids)]
            bucket.append((i, ids, row, overlap))
            if len(bucket) == size:
                if evaluation:
                    test.append(bucket)
                else:
                    train.append(bucket)
                bins[len(ids)] = []
            if not evaluation and len(train) == args.steps:
                break
        if evaluation:
            test.extend(batch for batch in bins.values() if batch)
    assert len(train) == args.steps, "训练切分无法组成指定数量的无填充批次"
    return [("before", b) for b in test] + [("train", b) for b in train] + [("after", b) for b in test]


def judge(tokenizer: object, tokens: torch.Tensor, batch: list, greedy: bool, eos: int) -> tuple:
    """背景：64×32个词中有若干位于答案结束标签之后。
    前因：把截断后的新问题一起判分会误判，并且污染该组的优势。
    过程：保留第一个结束标记所在的最短前缀，逐行记录索引和奖励，仅训练计算组内优势。
    后果：尾批重复项不入评估分母，同分训练组的每个位置梯度为0。
    """
    items, lengths, rewards = [], [], []
    for i, ids in enumerate(tokens.tolist()):
        j = i if greedy else i // GROUP
        if j >= len(batch):
            break
        index, _, row, overlap = batch[j]
        for length in range(1, len(ids) + 1):
            text = tokenizer.decode(ids[:length], skip_special_tokens=False)
            if "</answer>" in text or ids[length - 1] == eos:
                break
        reward = countdown(text, row["nums"], row["target"])
        items.append(dict(index=index, reward=reward, text=text, length=length, overlap=overlap))
        lengths.append(length)
        rewards.append(reward)
    if greedy:
        return items, None, None
    reward = torch.tensor(rewards, device="cuda").view(QUESTIONS, GROUP)  # [Q,G | 8,8 | fp32 | 同题相邻]
    adv = advantages(reward).flatten()  # [B | 64 | fp32 | 题目优先]
    return items, torch.tensor(lengths, device="cuda"), adv


def prompt_batch(rank: int, item: tuple) -> tuple:
    """背景：仅第0卡读取题目与分词器，所有卡都要知道当轮提示的准确长度。
    前因：每轮长度可变，分布式通信两端的分配必须相同。
    过程：先广播阶段与长度，长度0表示结束，再广播整数编号。
    后果：各卡使用完全相同的连续提示，训练时同题连续复制8次。
    """
    phase, batch = item
    size = len(batch[0][1]) if batch else 0
    meta = torch.tensor([size, int(phase != "train")], device="cuda")
    dist.broadcast(meta, 0)
    width, greedy = meta.tolist()
    if not width:
        return None, False
    if rank == 0:
        rows = [b[1] for b in batch]
        if greedy:
            rows += [rows[0]] * (BATCH - len(rows))
        else:
            rows = [r for r in rows for _ in range(GROUP)]
        prompt = torch.tensor(rows, device="cuda")  # [B,P | 64,141 | int64 | 每批等长]
    else:
        prompt = torch.empty((BATCH, width), dtype=torch.long, device="cuda")
    dist.broadcast(prompt, 0)
    return prompt, bool(greedy)


def summarize(folder: Path, rows: list[dict], args: argparse.Namespace, size: int, peaks: list[int],
              manifests: list) -> None:
    """背景：贪心评估每题1条，训练每题8条，两者的统计口径不同。
    前因：只算训练奖励或把第一轮编译时间混进稳态均值会误导优化方向。
    过程：分阶段汇总，保留每条轨迹和每步时间。评估索引精确覆盖且不重复。
    后果：一份账本可以核对采样时的版本、更新次数及训练前后独立分数。
    """
    train = [r for r in rows if r["phase"] == "train"]
    results = {}
    for phase in ("before", "after"):
        items = [item for row in rows if row["phase"] == phase for item in row["items"]]
        assert sorted(x["index"] for x in items) == list(range(TRAIN, TRAIN + args.evaluate)), "评估题索引不完整"
        fresh = [x for x in items if not x["overlap"]]
        results[phase] = dict(total=len(items), correct=sum(x["reward"] == 1 for x in items),
                              novel=len(fresh), novel_correct=sum(x["reward"] == 1 for x in fresh))
    steady = train[1:]
    keys = ("prefill_ms", "decode_ms", "rollout_ms", "judge_ms", "train_ms", "refresh_ms", "verify_ms", "repack_ms", "total_ms")
    means = {key: sum(r[key] for r in steady) / len(steady) for key in keys} if steady else {}
    setup = {r["width"]: r["setup_ms"] for r in train if r["setup_ms"] > 0}
    info = dict(prefill_mode=args.prefill, batch_repack=args.batch_repack, setup_by_width_ms=setup,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
                utc=datetime.now(timezone.utc).isoformat(), seed=args.seed, model=DENSE, steps=len(train),
                updates=train[-1]["optimizer_step"], shard_bytes=size, peak_bytes=peaks, learning_rate=args.lr,
                multimem=args.multimem, mlp_step=args.mlp_step, fused_pack=args.fused_pack,
                decode_pack=args.decode_pack, join_gate_up=args.join_gate_up, inline_gain=args.inline_gain,
                mean_after_first=means, evaluation=results, max_drift=max(r["drift_max"] for r in train))
    files = ("b300_tp.py", "b300_infer.py", "b300_micro_rl.py", "b300_mlp.py", "b300_rollout.py", "b300_train.py", "b300_prefill.py")
    refs = [ROOT / "02_whitebox_engine" / name for name in files] + [Path(__file__)]
    refs.extend(ROOT / "01_kernels_cute_ptx" / name for name in ("blackwell_gemm.py", "multimem.py", "nvfp4.py", "round_fp4.cu", "refresh_fp4.cuh", "multimem.cu"))
    info["sources"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in refs}
    info.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                mlp_directories=manifests, width=BATCH, generated=STEPS, ipc_verified=True)
    notes = ["# 4B常驻采样与训练", "", f"{info['utc']}，{info['commit']}，工作区有修改={info['dirty']}。",
             f"{info['gpu']}，CUDA{info['cuda']}，PyTorch{info['torch']}，种子{args.seed}。",
             f"采样MLP步长{args.mlp_step}，0代表BF16。融合打包={args.fused_pack}，解码多播={args.multimem}，训练使用BF16。",
             f"单词解码打包={args.decode_pack}，合并gate与up={args.join_gate_up}，投影内缩放={args.inline_gain}。",
             f"采样预填充={args.prefill}，批量刷新={args.batch_repack}，分长度准备合计{sum(setup.values()):.2f}毫秒。",
             f"每批{BATCH}条，每条生成{STEPS}个词。{len(train)}批，实际更新{info['updates']}次。",
             f"每对卡传输{size}字节，另以NCCL逐字节验证。训练前后贪心评估各{args.evaluate}题。",
             "首批、按长度预热及编译不计入以下均值。生成包含预填充、31次解码和广播。",
             "原始轨迹与每批结果见batches.jsonl，题目准确率、分片及源码摘要见summary.json。", "",
             "|阶段|均值/毫秒|", "|---|---:|"]
    notes.extend(f"|{name}|{value:.3f}|" for name, value in means.items())
    (folder / "record.md").write_text("\n".join(notes) + "\n")
    (folder / "summary.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in info.items() if k != "sources"}, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="4B的4+4常驻Countdown训练与独立贪心评估")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--evaluate", type=int, default=0, help="训练前后各评估测试切分的前N题")
    parser.add_argument("--multimem", action="store_true", help="仅在单步解码残差上使用NVSwitch多播归约")
    parser.add_argument("--mlp-step", type=int, choices=(0, 64, 96), default=0, help="0为BF16，64和96仅替换采样MLP")
    parser.add_argument("--fused-pack", action="store_true", help="仅对NVFP4前向使用256位读取融合打包")
    parser.add_argument("--decode-pack", choices=("plain", "split", "grid"), default="plain", help="64行解码打包，分别为原路径、双核和协作单核")
    parser.add_argument("--join-gate-up", action="store_true", help="解码合并gate和up投影，分块写回")
    parser.add_argument("--inline-gain", action="store_true", help="解码在投影写回时合并全局增益")
    parser.add_argument("--prefill", choices=("eager", "graph", "shared"), default="eager",
                        help="训练采样提示使用逐层发射、全批图或每题一行图。缩批会改变浮点结果")
    parser.add_argument("--batch-repack", action="store_true", help="IPC后批量原位刷新96个采样权重")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--countdown-dir", type=Path, default=LAB / "datasets" / Path(COUNTDOWN).name)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请通过run_local.sh启动且启用断言")
    assert 0 < args.steps <= TRAIN // QUESTIONS and 0 <= args.evaluate <= TEST, "训练或评估范围超出数据切分"
    custom = args.fused_pack or args.decode_pack != "plain" or args.join_gate_up or args.inline_gain
    assert not custom or args.mlp_step, "解码优化和融合打包需要开启采样侧NVFP4投影"
    assert not args.batch_repack or args.fused_pack, "批量权重刷新需要融合打包"
    check_storage(LAB / "runs", 1 << 30)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == WORLD and rank == int(os.environ["RANK"]), "4+4需要单机8进程"
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(args.seed + rank)
    dist.init_process_group("nccl", device_id=device, timeout=TIMEOUT)
    graphs: dict[bool, Decoder] = {}
    try:
        group = local_group(rank)
        cfg, full = load_text(args.model_dir, device)
        weights, wire = partition(full, group.rank())
        del full
        training = rank < TP
        if training:
            optimizer = optimizer_tp(weights, args.lr)
        if rank == 0:
            from transformers import AutoTokenizer
            folder = Path(tempfile.mkdtemp(prefix="4b-loop-", dir=LAB / "runs"))
            print(folder, flush=True)
            tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
            jobs = iter(batches(args, tokenizer))
            records, version = [], 0
        plan = None
        if not training and args.mlp_step:
            plan = create(args.mlp_step, args.fused_pack, args.decode_pack, args.join_gate_up, args.inline_gain, args.batch_repack)
        if plan is not None:
            print(f"rank={rank} {plan.directory}", flush=True)
        switch = switch_buffer(group) if not training and args.multimem else None
        warmed = set()
        prefills: dict[int, Prefill] = {}
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        source = open_pair(rank, device, wire.nbytes)
        refresh(rank, source, wire, True)
        if plan is not None:
            repack(plan, weights)
        while True:
            item = next(jobs, ("end", [])) if rank == 0 else ("end", [])
            prompt, greedy = prompt_batch(rank, item)
            if prompt is None:
                break
            if not training and greedy not in graphs:
                graphs[greedy] = capture(prompt, weights, cfg, group, greedy, plan, switch)
            width = prompt.size(1)
            setup_ms = 0.0
            if not training and (greedy, width) not in warmed:
                torch.cuda.synchronize()
                start = time.perf_counter()
                target = graphs[greedy].cache
                if not greedy and args.prefill != "eager":
                    copies = GROUP if args.prefill == "shared" else 1
                    prefills[width] = prepare(prompt, weights, cfg, group, target, plan, copies)
                else:
                    with torch.no_grad():
                        dense_hidden(prompt, weights, cfg, group, target, plan=plan)
                torch.cuda.synchronize()
                setup_ms = (time.perf_counter() - start) * 1000
                warmed.add((greedy, width))
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            if training:
                words = prompt.new_empty((BATCH, STEPS))  # [B,S | 64,32 | int64 | 回答编号]
                logp = torch.empty_like(words, dtype=torch.float32)  # [B,S | 64,32 | fp32 | 对数概率]
            else:
                pre = None if greedy else prefills.get(width)
                words, logp = rollout(graphs[greedy], prompt, weights, cfg, group, STEPS, greedy, events, pre)
            dist.broadcast(words, TP)
            dist.broadcast(logp, TP)
            torch.cuda.synchronize()
            generated = time.perf_counter()
            timings = torch.zeros(3, dtype=torch.float32, device=device)
            if rank == TP:
                timings[0] = events[0].elapsed_time(events[1])
                timings[1] = events[1].elapsed_time(events[2])
                timings[2] = setup_ms
            dist.broadcast(timings, TP)
            if rank == 0:
                items, lengths, adv = judge(tokenizer, words, item[1], greedy, cfg["eos_token_id"])
                prefill_ms, decode_ms, setup_ms = timings.tolist()
                row = dict(phase=item[0], items=items, version=version, setup_ms=setup_ms, prefill_ms=prefill_ms,
                           decode_ms=decode_ms, rollout_ms=(generated - start) * 1000,
                           width=prompt.size(1), reward=sum(x["reward"] for x in items) / len(items))
            if not greedy:
                if training:
                    if rank != 0:
                        lengths = torch.empty(BATCH, dtype=torch.long, device=device)
                        adv = torch.empty(BATCH, dtype=torch.float32, device=device)
                    dist.broadcast(lengths, 0, group=group)
                    dist.broadcast(adv, 0, group=group)
                    torch.cuda.synchronize()
                    scored = time.perf_counter()
                    stats = train_tp(weights, cfg, group, optimizer, prompt, words, logp, lengths, adv)
                    torch.cuda.synchronize()
                    trained = time.perf_counter()
                dist.barrier()
                copied = refresh(rank, source, wire, True)
                verified = time.perf_counter()
                if args.mlp_step:
                    if plan is not None:
                        repack(plan, weights)
                    dist.barrier()
                    torch.cuda.synchronize()
                if rank == 0:
                    total = (time.perf_counter() - start) * 1000
                    assert stats["optimizer_step"] == version + int(stats["updated"]), "优化器与采样版本不连续"
                    version = stats["optimizer_step"]
                    row.update(stats, judge_ms=(scored - generated) * 1000, train_ms=(trained - scored) * 1000,
                               refresh_ms=copied, verify_ms=(verified - trained) * 1000 - copied,
                               repack_ms=total - (verified - start) * 1000, total_ms=total)
                    print(json.dumps({k: v for k, v in row.items() if k != "items"}), flush=True)
            if rank == 0:
                records.append(row)
                with (folder / "batches.jsonl").open("a") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
        peak = torch.tensor([torch.cuda.max_memory_allocated()], device=device)
        peaks = peak.new_empty(WORLD)
        dist.all_gather_single(peaks, peak)
        manifests = [None] * WORLD
        dist.all_gather_object(manifests, plan.directory.name if plan is not None else None)
        for pre in prefills.values():
            pre.graph.reset()
        for decoder in graphs.values():
            decoder.graph.reset()
        close_pair(rank, source)
        if rank == 0:
            summarize(folder, records, args, wire.nbytes, peaks.tolist(), manifests)
    finally:
        dist.destroy_process_group()
