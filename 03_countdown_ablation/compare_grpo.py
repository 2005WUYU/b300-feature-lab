"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：不同后端各自采样时，题序相同也不能保证词序相同。
前因：短矩阵验证通过仍可能在长提示中出现末位差异，且峰值缩放依赖同批其它行。
过程：固定首批BF16回答，对6条前向路径逐词强制相同输入，分别比较投影与策略概率。
后果：相同输入下的差异与自由采样后模型训练轨迹的差异分开解释，仅独立图交替重放用于计时。
"""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist

from ablation import DENSE, TP, v0
from b300_infer import dense_hidden, load_text
from b300_linear import Projections, create_projections, refresh, verify_refresh
from b300_micro_rl import TIMEOUT
from b300_prefill import fanout, prepare
from b300_rollout import capture, rollout
from b300_tp import partition
from b300_train import policy_head
from countdown_loop import BATCH, GROUP, STEPS, batches, judge
from prepare_assets import LAB, check_storage
from rewards import COUNTDOWN


def get_prompts(args: argparse.Namespace, rank: int, device: torch.device) -> tuple:
    """背景：正式运行首批有8个等长训练题，按题连续复制8次。
    前因：改用独立随机张量不能恢复真实归一化激活与重复的前缀。
    过程：复用正式分桶和种子，只保留首个训练批，再向另3张卡广播。
    后果：可以与正式BF16组核对有效词数和逐条回答的摘要。
    """
    tokenizer, group = None, None
    prompt = torch.empty((BATCH, 144), device=device, dtype=torch.long)
    if rank == 0:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
        _, group = batches(args, tokenizer)[0]
        rows = [r[1] for r in group for _ in range(GROUP)]
        prompt.copy_(torch.tensor(rows, device=device))
    dist.broadcast(prompt, 0)
    return prompt, tokenizer, group


def projections(checks: list) -> dict:
    """背景：投影输入为白盒上游实际产生的激活，两个后端在同一卡读取相同字节。
    前因：每层独立观察不该让参考输出进入下一层。
    过程：以有效元素计数，保留每个投影的差异数和两种范数，排除补齐行。
    后果：查找首个差异及其相对量级时可追溯具体层号与矩阵名。
    """
    assert len(checks) == 200 and len({x[0] for x in checks}) == 200, "投影数量不符"
    result = {}
    for key, total, diff, norm, ref in checks:
        assert ref.item() > 0, "投影参考为零"
        relative = norm.item() / ref.item()
        assert relative < 0.003, f"投影相对误差过大{key}"
        result[key] = dict(elements=total, different=diff.item(), relative_l2=relative)
    return result


def evaluate(plan: Projections | None, w: dict, cfg: dict, inputs: tuple, cache: dict) -> tuple:
    """背景：重算看到提示和回答前31个词，采样图从共享提示和每次1个新词更新状态。
    前因：只比较首次预填充看不出逐词激活的全局增益和缓存递推对概率的共同影响。
    过程：同一组标签分别执行逐词解码与整段计算，对两者使用相同有效掩码和相同词表头。
    后果：量化乘法逐层核验只在预填充、首个解码和整段重算进行，不改变递推输入。
    """
    prompt, words, valid = inputs
    group = dist.group.WORLD
    check = plan is not None and plan.backend == "cute" and not plan.reuse
    records, temp = {}, {}
    if check:
        plan.comparison = []
    small = prompt[::GROUP].contiguous()  # [Q,P | 8,144 | int64 | 同组只取1行]
    h = dense_hidden(small, w, cfg, group, temp, plan=plan)
    first = h[:, -1].repeat_interleave(GROUP, dim=0)  # [B,H | 64,2560 | bf16 | 每题连续8行]
    fanout(temp, cache, GROUP)
    if check:
        records["prefill"] = projections(plan.comparison)
        plan.comparison = []
    pos = prompt.new_tensor([prompt.size(1)])
    columns = [first]
    for i in range(STEPS - 1):
        token = words[:, i:i + 1].contiguous()  # [B,T | 64,1 | int64 | 同一位置]
        hidden = dense_hidden(token, w, cfg, group, cache, pos, plan)
        columns.append(hidden[:, 0])
        pos.add_(1)
        if check and i == 0:
            records["decode"] = projections(plan.comparison)
            plan.comparison = None
    sampled = torch.stack(columns, 1)  # [B,S,H | 64,32,2560 | bf16 | 时间次序]
    if check:
        plan.comparison = []
    ids = torch.cat((prompt, words[:, :-1]), dim=1)  # [B,T | 64,175 | int64 | 不含末个回答词]
    trained = dense_hidden(ids, w, cfg, group, plan=plan)[:, -STEPS:]
    if check:
        records["full"] = projections(plan.comparison)
        plan.comparison = None
    labels = words[valid]
    zero = torch.zeros_like(labels, dtype=torch.float32)
    scores = []
    for x in (sampled, trained):
        current, _, _ = policy_head(x[valid], w["lm_head.weight"], labels, zero, zero, group, v0)
        scores.append(current)
    return scores, records


def distance(x: torch.Tensor, y: torch.Tensor) -> dict:
    """背景：有效词数固定，目标词在各路径完全相同。
    前因：平均绝对差不能单独反映概率比的极端值。
    过程：对数域统计均值、峰值及概率比跨过两倍界限的数量。
    后果：这组结果仅代表冻结的初始模型和首批64条回答。
    """
    delta = (x - y).abs()
    assert torch.isfinite(delta).all().item(), "对数概率差非有限"
    return dict(mean=delta.mean().item(), peak=delta.max().item(), outside=(delta > 0.6931471805599453).sum().item())


@torch.no_grad()
def replay_pairs(prompt: torch.Tensor, w: dict, cfg: dict, plan: Projections, repeats: int) -> dict:
    """背景：两次独立更新即使固定训练题序，也不能保证之后每个词都来自同一条件分布。
    前因：要隔离打包复用，需要保持权重、提示、随机流和物理卡一致。
    过程：捕获两组独立图，每对交替先后并重设各卡种子，逐词比较原始词号和对数概率。
    后果：计时取4卡事件最大值，不含捕获、重设种子、比对与主机判分。
    """
    assert repeats >= 2 and repeats % 2 == 0 and not plan.training, "交替对照要有偶数个测量对"
    group = dist.group.WORLD
    paths = {"separate": plan, "shared": replace(plan, reuse=True)}
    graphs, rows = {}, []
    for name, path in paths.items():
        decoder = capture(prompt, w, cfg, group, False, path)
        pre = prepare(prompt, w, cfg, group, decoder.cache, path, GROUP)
        graphs[name] = (decoder, pre)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for trial in range(-2, repeats):
        order = list(paths) if trial % 2 == 0 else list(reversed(paths))
        samples, timing = {}, {}
        for name in order:
            decoder, pre = graphs[name]
            torch.cuda.manual_seed(5000 + 8 * trial + group.rank())
            dist.barrier()
            torch.cuda.synchronize()
            samples[name] = rollout(decoder, prompt, w, cfg, group, STEPS, False, events, pre)
            events[2].synchronize()
            begin, middle, end = events
            values = [begin.elapsed_time(middle), middle.elapsed_time(end), begin.elapsed_time(end)]
            all_times = torch.empty((TP, 3), device=prompt.device)  # [R,E | 4,3 | fp32 | 每卡三项]
            dist.all_gather_single(all_times, torch.tensor([values], device=prompt.device))
            timing[name] = all_times.tolist()
        a, b = samples["separate"], samples["shared"]
        same = [torch.equal(x, y) for x, y in zip(a, b, strict=True)]
        assert all(same), f"配对{trial}词号或概率改变{same}"
        if trial >= 0:
            rows.append(dict(trial=trial, first=order[0], ms=timing, same_ids=same[0], same_logp=same[1]))
    for decoder, pre in graphs.values():
        decoder.graph.reset()
        pre.graph.reset()
    return dict(warmup=2, repeats=repeats, tokens=prompt.size(0) * STEPS, measurements=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=0, help="附加独立图的固定权重交替测量次数")
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--countdown-dir", type=Path, default=LAB / "datasets" / Path(COUNTDOWN).name)
    parser.set_defaults(seed=2026, steps=1024, evaluate=0)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 2 << 30)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP and int(os.environ["RANK"]) == rank, "需要单机4卡"
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed + TP + rank)
    dist.init_process_group("nccl", device_id=device, timeout=TIMEOUT)
    try:
        cfg, full = load_text(args.model_dir, device)
        w, wire = partition(full, rank)
        del full
        if rank == 0:
            folder = Path(tempfile.mkdtemp(prefix="fixed-grpo-", dir=LAB / "runs"))
            print(folder, flush=True)
        prompt, tokenizer, batch = get_prompts(args, rank, device)
        group = dist.group.WORLD
        d = capture(prompt, w, cfg, group, False)
        pre = prepare(prompt, w, cfg, group, d.cache, None, GROUP)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        words, old = rollout(d, prompt, w, cfg, group, STEPS, False, events, pre)
        lengths = prompt.new_empty(BATCH)
        if rank == 0:
            items, lengths, _ = judge(tokenizer, words, batch, False, cfg["eos_token_id"])
            (folder / "answers.json").write_text(json.dumps(items))
            answer_hash = hashlib.sha256(json.dumps([x["text"] for x in items]).encode()).hexdigest()
        dist.broadcast(lengths, 0)
        valid = torch.arange(STEPS, device=device)[None, :] < lengths[:, None]
        pre.graph.reset()
        d.graph.reset()
        sample = create_projections("sr", "cute", False)
        refresh(sample, w)
        verify_refresh(sample, w)
        paths = {"bf16": None, "cute": sample, "native": replace(sample, backend="native"),
                 "reuse": replace(sample, reuse=True),
                 "power": replace(sample, pow2=True), "power_native": replace(sample, pow2=True, backend="native")}
        checks, scores, report = {}, {}, {}
        for label, plan in paths.items():
            pair, details = evaluate(plan, w, cfg, (prompt, words, valid), d.cache)
            scores[label] = pair
            if label == "reuse":
                assert all(torch.equal(x, y) for x, y in zip(pair, scores["cute"], strict=True)), "复用打包改变了概率"
            if details:
                checks[label] = details
            report[label] = dict(recompute=distance(*pair), sample_vs_bf16=distance(pair[0], scores["bf16"][0]))
            if rank == 0:
                print(label, report[label], flush=True)
        times = replay_pairs(prompt, w, cfg, sample, args.pairs) if args.pairs else None
        projection_shards = [None] * TP
        dist.all_gather_object(projection_shards, checks)
        if rank == 0:
            match = distance(old[valid], scores["bf16"][0])
            assert match["peak"] < 0.001, "冻结序列的词表重算与采样概率不一致"
            backend = {a: distance(scores[a][0], scores[b][0]) for a, b in (("cute", "native"), ("power", "power_native"))}
            result = dict(shapes=projection_shards, paths=report, paired=times, active=valid.sum().item(), replay=match,
                          answer_sha256=answer_hash, backends=backend, compiler=sample.engine.directory.name)
            (folder / "comparison.json").write_text(json.dumps(result, allow_nan=False))
        sample.refresh.reset()
    finally:
        dist.destroy_process_group()
