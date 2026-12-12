"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：训练批次与AdamW真实更新次数可能不同，模型版本应由后者决定。
前因：固定批次数时全同分组不提供梯度，若将它记为更新会让学习曲线横轴错位。
过程：按已提交版本触发独立评估，保留有效词、实际耗时、版本和启动时的源码摘要。
后果：两条链路可按相同更新次数比较准确率，也可按相同题目序列分析跳步差异。
"""

import argparse
from collections.abc import Iterator
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import torch

from ablation import DENSE
from prepare_assets import ROOT, REVISIONS
from rewards import COUNTDOWN, TRAIN

BATCH = 64


def schedule(jobs: list[tuple], records: list[dict], args: argparse.Namespace) -> Iterator[tuple]:
    """背景：采样、判分和真实更新跨8个进程完成，只有第0卡持有题目表。
    前因：同分批次不能触发下一次评估或推进策略版本。
    过程：每次返回训练批后核对新增记录，以更新数进行中测或结束，保留原始后测。
    后果：若在规定批数内未达到目标，保留全部已完成记录并明确退出。
    """
    test = [batch for phase, batch in jobs if phase == "before"]
    done = 0
    for batch in test:
        yield "before", batch
    for phase, batch in jobs:
        if phase != "train":
            continue
        yield phase, batch
        last = records[-1]
        assert last["phase"] == "train" and last["version"] == done, "评估前策略版本错误"
        done += int(last["updated"])
        assert done == last["optimizer_step"], "未完成更新不得推进版本"
        if args.updates and done == args.updates:
            break
        if last["updated"] and args.eval_every and done % args.eval_every == 0:
            for check in test:
                yield f"update-{done}", check
    for batch in test:
        yield "after", batch


def provenance(folder: Path, model: str = DENSE) -> dict:
    """背景：一次长跑中其它工作可能继续修改工作区的脚本。
    前因：结束时才对源码求摘要可能把后续更改混入基线。
    过程：第0卡在启动时保存核心源码副本、内容摘要、模型修订和数据集修订。
    后果：隐私数据保存在运行目录，公开摘要不包含本机绝对路径。
    """
    archive = folder / "sources"
    archive.mkdir()
    hashes = {}
    paths = [p for d in sorted(ROOT.glob("0[1-3]_*")) for p in sorted(d.iterdir())
             if p.is_file() and p.suffix in {".py", ".cu", ".cuh", ".sh"}]
    for src in paths:
        assert src.name not in hashes, "归档源码不能重名"
        raw = src.read_bytes()
        (archive / src.name).write_bytes(raw)
        hashes[src.name] = hashlib.sha256(raw).hexdigest()
    return dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), sources=hashes,
                dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
                model_revision=REVISIONS[model], task_revision=REVISIONS[COUNTDOWN])


def summarize(folder: Path, rows: list[dict], args: argparse.Namespace, size: int, peaks: list[int],
              manifests: list, start_info: dict) -> None:
    """背景：贪心评估每题1条，训练每题8条，两者的统计口径不同。
    前因：只算训练奖励或把第一轮编译时间混进稳态均值会误导优化方向。
    过程：分阶段汇总，保留每条轨迹和每步时间。评估索引精确覆盖且不重复。
    后果：一份账本可以核对采样时的版本、更新次数及训练前后独立分数。
    """
    train = [r for r in rows if r["phase"] == "train"]
    results = {}
    phases = list(dict.fromkeys(r["phase"] for r in rows if r["phase"] != "train"))
    for phase in phases or ("before", "after"):
        items = [item for row in rows if row["phase"] == phase for item in row["items"]]
        assert sorted(x["index"] for x in items) == list(range(TRAIN, TRAIN + args.evaluate)), "评估题索引不完整"
        fresh = [x for x in items if not x["overlap"]]
        versions = {r["version"] for r in rows if r["phase"] == phase}
        expected = int(phase[7:]) if phase.startswith("update-") else (0 if phase == "before" else train[-1]["optimizer_step"])
        assert not versions or versions == {expected}, "评估期间版本发生改变"
        results[phase] = dict(version=expected, total=len(items), correct=sum(x["reward"] == 1 for x in items),
                              novel=len(fresh), novel_correct=sum(x["reward"] == 1 for x in fresh))
    steady = train[1:]
    keys = ("prefill_ms", "decode_ms", "rollout_ms", "judge_ms", "train_ms", "refresh_ms", "verify_ms", "repack_ms", "total_ms")
    means = {key: sum(r[key] for r in steady) / len(steady) for key in keys} if steady else {}
    setup = {r["width"]: r["setup_ms"] for r in train if r["setup_ms"] > 0}
    info = dict(prefill_mode=args.prefill, batch_repack=args.batch_repack, setup_by_width_ms=setup,
                requested_updates=args.updates, eval_every=args.eval_every, batch_limit=args.steps,
                utc=datetime.now(timezone.utc).isoformat(), seed=args.seed, model=args.model, steps=len(train),
                updates=train[-1]["optimizer_step"], shard_bytes=size, peak_bytes=peaks, learning_rate=args.lr,
                projections=args.projections, backend=args.backend, tis=args.tis, trace_batch=args.trace_batch,
                pow2_activation=args.pow2_activation, reuse_pack=args.reuse_pack,
                multimem=args.multimem, mlp_step=args.mlp_step, fused_pack=args.fused_pack,
                decode_pack=args.decode_pack, join_gate_up=args.join_gate_up, inline_gain=args.inline_gain,
                mean_after_first=means, evaluation=results, max_drift=max(r["drift_max"] for r in train))
    info["completed"] = args.updates == 0 or args.updates == info["updates"]
    info.update(start_info)
    for rank, hits in enumerate(info["projection_counts"]):
        if rank >= 4 and args.projections != "off":
            assert hits == {"refresh": 1 + len(train), "verified": 2}, "采样权重刷新次数不符"
        elif rank < 4 and args.projections not in ("off", "sampler"):
            assert hits.get("y") == 200 * len(train), "训练前向投影数不符"
            expected = 200 * info["updates"] if args.projections == "rht" else 0
            assert hits.get("rht", 0) == expected, "权重梯度正交变换次数不符"
            assert hits.get("dx", 0) == hits.get("dw", 0) == 200 * info["updates"], "训练反向投影数不符"
        else:
            assert not hits, "BF16组不应执行FP4训练或采样"
    info.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                mlp_directories=manifests, width=BATCH, generated=args.response, equations=args.equations, ipc_verified=True)
    notes = [f"# {args.model}常驻采样与训练", "", f"{info['utc']}，{info['commit']}，工作区有修改={info['dirty']}。",
             f"{info['gpu']}，CUDA{info['cuda']}，PyTorch{info['torch']}，种子{args.seed}。",
             f"大投影规则={args.projections}，后端={args.backend}，激活指数增益={args.pow2_activation}，复用打包={args.reuse_pack}，TIS={args.tis}。仅采样MLP步长={args.mlp_step}。",
             f"融合打包={args.fused_pack}，解码多播={args.multimem}。",
             f"单词解码打包={args.decode_pack}，合并gate与up={args.join_gate_up}，投影内缩放={args.inline_gain}。",
             f"采样预填充={args.prefill}，批量刷新={args.batch_repack}，分长度准备合计{sum(setup.values()):.2f}毫秒。",
             f"每批{BATCH}条，每条生成{args.response}个词。{len(train)}批，实际更新{info['updates']}次。",
             f"每对卡传输{size}字节，另以NCCL逐字节验证。训练前后贪心评估各{args.evaluate}题。",
             f"以下均值排除首批与独立准备时间，仍可能包含新形状的首次编译。生成包含预填充、{args.response-1}次解码和广播。",
             "原始轨迹与每批结果见batches.jsonl，题目准确率、分片及源码摘要见summary.json。", "",
             "|阶段|均值/毫秒|", "|---|---:|"]
    notes.extend(f"|{name}|{value:.3f}|" for name, value in means.items())
    (folder / "record.md").write_text("\n".join(notes) + "\n")
    (folder / "summary.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in info.items() if k != "sources"}, allow_nan=False), flush=True)
    if not info["completed"]:
        raise RuntimeError(f"批次已用完，实际完成{info['updates']}次更新，目标{args.updates}")
