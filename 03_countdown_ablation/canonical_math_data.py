"""【建议Review阅读顺序第1/2步】V13规范三层竞赛数学数据清单、通信收集、判分与零旧依赖审计。
背景：纯规范三层入口不能导入含b300_*旧模块的数据和日志脚本。
前因：若直接复用colocate_data或grpo_log会连带导入旧扁平兼容层，破坏纯规范验证。
过程：仅基于hard_math_data与rl_runtime实现等序洗牌、DP收集、SymPy批量判分、来源摘要与零旧模块断言。
后果：与V11题序和断点指纹逐字节一致，且运行全程不加载任何01_/02_/b300_*旧模块。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator
import hashlib
from pathlib import Path
import random
import subprocess
import sys

import torch
import torch.distributed as dist

from rl_runtime.rollout import StopRules, build_stop_rules
from rl_runtime.rolling import RollingDecoder
from rl_runtime.shrinking import ShrinkingDecoder
from rl_runtime.training import advantages

GROUP = 8
EVAL_BATCH = 64
NEXT_PROBLEM = "\nProblem:"
ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = {"math500": "MATH-500", "aime24": "AIME_2024", "aime25": "AIME_2025"}


def sanitize_sys_path() -> None:
    """背景：运行脚本可能预先在PYTHONPATH中写入旧数字目录。
    前因：残留旧目录会让隐式导入静默回退到兼容垫片。
    过程：移除全部01_、02_与04_路径，仅保留仓库根目录与当前脚本目录。
    后果：本进程只解析b300_ops、rl_runtime、models与纯数据脚本。
    """
    keep = [p for p in sys.path if not Path(p).name.startswith(("01_", "02_", "04_"))]
    app_dir = str(Path(__file__).resolve().parent)
    root_dir = str(ROOT)
    for item in (app_dir, root_dir):
        if item in keep:
            keep.remove(item)
        keep.insert(0, item)
    sys.path[:] = keep


def assert_zero_legacy_modules() -> None:
    """背景：延迟导入可能在采样或训练中途才拉入旧兼容模块。
    前因：仅在启动时检查导入表无法覆盖运行期动态加载。
    过程：扫描sys.modules中所有顶层模块名，拒绝任何01_、02_、04_或非b300_ops的b300_前缀模块。
    后果：任何旧层泄漏都会立即中止并列出完整违规模块清单。
    """
    bad = []
    for name in sorted(sys.modules):
        top = name.split(".", 1)[0]
        if top.startswith(("01_", "02_", "04_")):
            bad.append(name)
        elif top.startswith("b300_") and top != "b300_ops":
            bad.append(name)
        elif top in ("colocate_loop", "colocate_data", "countdown_loop", "countdown_data",
                     "countdown_options", "grpo_log", "ablation", "prepare_assets"):
            bad.append(name)
    assert not bad, f"规范三层入口检测到旧模块泄漏:{bad}"


def data_fingerprint(args: argparse.Namespace) -> dict:
    """背景：断点续训必须核对题序、上下文预算与参数归属策略。
    前因：指纹任一字段偏离都会导致游标指向错误题批或拒绝恢复。
    过程：按V11双槽清单的固定字段集合构造字典，保留decode_slots与dataset_digest。
    后果：可直接只读恢复.lab/state/v11_deepscaler_e1并写入兼容新断点。
    """
    return dict(
        task="hard_math",
        seed=args.seed,
        logical_batch=args.logical_batch,
        capacity=args.capacity,
        response=args.response,
        ppo_minibatches=args.ppo_minibatches,
        expert_zero1=args.expert_zero1,
        cot=False,
        equations=False,
        dataset_digest=args.dataset_digest,
        epochs=args.epochs,
        rolling_pool=True,
        clean_v11=args.clean_v11,
        decode_slots=args.decode_slots,
    )


def prepare_math_jobs(args: argparse.Namespace, rank: int) -> tuple[object, list[tuple[str, list]]]:
    """背景：仅第0卡读取39094道竞赛题和分词器，其余卡只需整轮摘要和批数。
    前因：必须与V11的epoch_manifest使用完全一致的筛选和Random(seed)洗牌次序。
    过程：筛选能容纳在capacity-response内的合格题，按轮洗牌切批，并按宽度构造评估批。
    后果：所有卡同步获得dataset_digest、总批数与清单最大更新数。
    """
    import hard_math_data as hm

    tokenizer, jobs = None, []
    if rank == 0:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
        data = hm.load_dataset(clean_v11=args.clean_v11)
        args.dataset_digest = hm.dataset_digest(data)
        hm.run_verifier_canaries()
        rows = data.validation if args.eval_split == "val" else data.held_out[EXTERNAL[args.eval_split]]
        bins: dict[int, list] = defaultdict(list)
        for i, row in enumerate(rows[:args.evaluate]):
            ids = hm.build_prompt(row, tokenizer, args.capacity - args.response)
            bins[len(ids)].append((i, ids, row, False))
        ordered = [entry for width in sorted(bins) for entry in bins[width]]
        checks = []
        for i in range(0, len(ordered), EVAL_BATCH):
            chunk = ordered[i:i + EVAL_BATCH]
            width = len(chunk[-1][1])
            checks.append([(j, ids + [-1] * (width - len(ids)), row, False) for j, ids, row, _ in chunk])
        eligible = []
        for row in data.train:
            ids = hm.build_prompt(row, tokenizer)
            if len(ids) <= args.capacity - args.response:
                eligible.append((row.index, ids, row, False))
        assert eligible, "没有符合容量预算的竞赛数学训练题"
        rng = random.Random(args.seed)
        size = args.logical_batch // GROUP
        train_rounds = []
        for _ in range(args.epochs):
            rng.shuffle(eligible)
            train_rounds.extend(eligible[i:i + size] for i in range(0, len(eligible), size))
        args.steps = len(train_rounds)
        args.manifest_updates = sum(min(len(b), args.ppo_minibatches) for b in train_rounds)
        jobs = [("before", b) for b in checks] + [("train", b) for b in train_rounds]
    meta = [vars(args).get("dataset_digest"), args.steps, vars(args).get("manifest_updates")]
    dist.broadcast_object_list(meta, src=0)
    args.dataset_digest, args.steps, args.manifest_updates = meta
    return tokenizer, jobs


def schedule_jobs(jobs: list[tuple[str, list]], records: list[dict], args: argparse.Namespace,
                  cursor: int, optimizer_step: int) -> Iterator[tuple[str, list]]:
    """背景：续训跳过已消费逻辑批，并在指定更新间隔和终点触发验证评估。
    前因：停步可按逻辑批游标或优化器更新数触发，均须保留终测与保存机会。
    过程：跳过前cursor批，每次完成训练后校验更新步号并决定中测或结束。
    后果：主卡生成的阶段序列与V11调度语义完全一致。
    """
    test = [batch for phase, batch in jobs if phase == "before"]
    done, attempted = optimizer_step, 0
    if not cursor:
        for batch in test:
            yield "before", batch
    for phase, batch in jobs:
        if phase != "train":
            continue
        attempted += 1
        if attempted <= cursor:
            continue
        if (args.stop_cursor and attempted > args.stop_cursor) or (args.updates and done >= args.updates):
            break
        yield phase, batch
        last = records[-1]
        assert last["phase"] == "train" and last["version"] == done, "评估前策略版本错误"
        done += last.get("num_updates", int(last["updated"]))
        assert done == last["optimizer_step"], "未完成更新不得推进版本"
        if (args.updates and done >= args.updates) or (args.stop_cursor and attempted >= args.stop_cursor) or attempted == args.steps:
            break
        if args.eval_every and done // args.eval_every > last["version"] // args.eval_every:
            for check in test:
                yield f"update-{done}", check
    for batch in test:
        yield "after", batch


def broadcast_prompt_tensor(rank: int, item: tuple[str, list], device: torch.device) -> tuple[torch.Tensor | None, bool]:
    """背景：仅第0卡持有当前批题目列表，其余卡须收到同形状二维词号矩阵。
    前因：不同题长度不等，需以负一右对齐传输再由各副本去除负一。
    过程：广播长度、贪心标志和题数，训练批将每题连续复制GROUP次，结束时广播零长度哨兵。
    后果：所有八卡同步进入同一阶段，空哨兵干净结束主循环。
    """
    phase, batch = item
    size = max((len(entry[1]) for entry in batch), default=0) if rank == 0 else 0
    meta = torch.tensor([size, int(phase != "train"), len(batch) if rank == 0 else 0], device=device, dtype=torch.long)
    dist.broadcast(meta, 0)
    width, greedy_i, count = meta.tolist()
    if not width:
        return None, False
    greedy = bool(greedy_i)
    rows_n = count if greedy else count * GROUP
    if rank == 0:
        padded = [entry[1] + [-1] * (width - len(entry[1])) for entry in batch]
        flat = padded if greedy else [row for row in padded for _ in range(GROUP)]
        tensor = torch.tensor(flat, device=device, dtype=torch.long)  # [B,P | 4096,1024 | int64 | 负一右补齐]
    else:
        tensor = torch.empty((rows_n, width), device=device, dtype=torch.long)  # [B,P | 4096,1024 | int64 | 接收缓冲]
    dist.broadcast(tensor, 0)
    return tensor, greedy


def gather_dp(local: torch.Tensor, dp: dist.ProcessGroup) -> torch.Tensor:
    """背景：两个DP副本各自生成一半题目。前因：所有进程需要按完整题序判分和装包。
    过程：同号TP分片沿DP通信组拼接两半张量。后果：返回按副本序排列的完整结果。
    """
    output = local.new_empty((dp.size() * len(local), *local.shape[1:]))
    dist.all_gather_single(output, local.contiguous(), group=dp)
    return output


def run_rolling_round(engine: RollingDecoder, prompt: torch.Tensor, dp: dist.ProcessGroup,
                      response: int, rules: StopRules) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """背景：尾批可能含奇数题，两副本须按完整八条轨迹切分。
    前因：拆分同一道题会破坏组内奖励归一化，不对称题数又无法直接all_gather。
    过程：副本按整题切分并去掉负一补齐，滚动生成后仅在通信边界补零并在收集后裁回真实行数。
    后果：返回完整词号、对数概率、有效长度以及八卡汇总的滚动槽位占用率指标。
    """
    total = len(prompt)
    assert total % GROUP == 0, "训练提示必须为GROUP的整数倍"
    half = ((total // GROUP + 1) // 2) * GROUP
    start = dp.rank() * half
    local = prompt[start:start + half:GROUP]  # [Q,P | 256,1024 | int64 | 每题首行]
    widths = (local >= 0).sum(1).tolist()
    rows = [p[:n] for p, n in zip(local.unbind(), widths, strict=True)]
    if not rows:
        fields = (prompt.new_empty((0, response)), prompt.new_empty((0, response), dtype=torch.float32), prompt.new_empty(0))
        stats: dict = {}
    else:
        out = engine.rollout(rows, response, rules, poll=8)
        fields, stats = (out.tokens, out.logp, out.lengths), out.stats
    gathered = []
    for field in fields:
        if len(field) < half:
            pad = field.new_zeros((half - len(field), *field.shape[1:]))
            field = torch.cat((field, pad))  # [B,T | 2048,4096 | int64或fp32 | 通信尾补齐]
        gathered.append(gather_dp(field, dp)[:total])
    keys = ("refills", "prefill_ms", "decode_ms", "decode_steps", "issued", "hit_cap",
            "eos_stops", "marker_stops", "repetitions")
    vec = prompt.new_tensor([stats.get(k, 0) for k in keys], dtype=torch.float64)
    merged = dict(zip(keys, gather_dp(vec[None, :], dp).sum(0).tolist(), strict=True))
    useful = int(gathered[2].sum()) - total
    merged.update(mean_alive=useful / max(1, merged["decode_steps"]), occupancy=useful / max(1, merged["issued"]))
    return gathered[0], gathered[1], gathered[2], merged


def run_eval_wave(engine: ShrinkingDecoder, prompt: torch.Tensor, dp: dist.ProcessGroup,
                  response: int, rules: StopRules) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """背景：贪心评估每批64题均分给两个DP副本各32题。
    前因：评估题长度差异大且存在负一补齐，不能原样送入递推预填。
    过程：按副本切半并截取真实提示宽度，调用共享缓存缩批解码器后沿DP收集。
    后果：返回完整64题的贪心输出、概率与终止长度，不重新分配显存缓存。
    """
    half = (len(prompt) + 1) // 2
    local = prompt[dp.rank() * half:(dp.rank() + 1) * half]
    widths = (local >= 0).sum(1).tolist()
    rows = [p[:n] for p, n in zip(local.unbind(), widths, strict=True)]
    out = engine.rollout(rows, response, rules, poll=8)
    result = []
    for field in (out.tokens, out.logp, out.lengths):
        if len(field) < half:
            pad = field.new_zeros((half - len(field), *field.shape[1:]))
            field = torch.cat((field, pad))  # [B,T | 32,4096 | int64或fp32 | 评估尾补齐]
        result.append(gather_dp(field, dp)[:len(prompt)])
    return result[0], result[1], result[2]


def judge_hard_math(tokenizer: object, words: torch.Tensor, limits: torch.Tensor, batch: list,
                    greedy: bool, eos: int, adv_mode: str) -> tuple[list[dict], torch.Tensor | None, torch.Tensor | None]:
    """背景：仅第0卡持有题干答案并运行SymPy子进程批量判分。
    前因：末尾EOS或下一题标记后的词不能进入答案提取。
    过程：按limits截取有效前缀、去掉尾EOS与下一题标记，批量判分后计算Dr.GRPO组内优势。
    后果：评估返回逐题得分明细，训练返回有效长度与组内优势张量。
    """
    import hard_math_data as hm

    items, lengths, pairs = [], [], []
    sizes = limits.tolist()
    for i, row_ids in enumerate(words.cpu().unbind()):
        j = i if greedy else i // GROUP
        if j >= len(batch):
            break
        index, _, row, overlap = batch[j]
        ids = row_ids[:sizes[i]].tolist()
        length = len(ids)
        answer = ids[:-1] if ids and ids[-1] == eos else ids
        text = tokenizer.decode(answer, skip_special_tokens=False).partition(NEXT_PROBLEM)[0]
        pairs.append((text, row.answer))
        items.append(dict(index=index, reward=0.0, text=text, length=length, overlap=overlap,
                          source=row.source, source_index=row.index))
        lengths.append(length)
    rewards = list(map(float, hm.verify_batch(pairs, timeout=2.0)))
    for item, value in zip(items, rewards, strict=True):
        item["reward"] = value
    if greedy:
        return items, None, None
    reward_t = torch.tensor(rewards, device=words.device, dtype=torch.float32).view(len(batch), GROUP)  # [Q,G | 512,8 | fp32 | 同题相邻]
    adv = advantages(reward_t, adv_mode).flatten()  # [B | 4096 | fp32 | 题目优先]
    return items, torch.tensor(lengths, device=words.device, dtype=torch.long), adv


def canonical_stop_rules(model_dir: Path, eos: int, device: torch.device) -> StopRules:
    """背景：停词状态机在设备端核内匹配EOS与下一题换行前缀。
    前因：空StopRules会让模型一直写到4096上限浪费算力。
    过程：从本地tokenizer.json编译含EOS和下一题标记的设备端转移表。
    后果：与V11滚动和缩批采样的停词语义完全一致。
    """
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    return build_stop_rules(tok, (eos,), NEXT_PROBLEM, device)


def canonical_provenance(folder: Path, model_dir: Path) -> dict:
    """背景：长程运行需记录启动瞬间的精确源码摘要与Git提交号。
    前因：训练期间外部文件变动不应污染本次实验溯源。
    过程：归档b300_ops、rl_runtime、models与当前规范入口的SHA-256摘要。
    后果：返回可落盘到summary.json的完整溯源字典。
    """
    hashes = {}
    for top in ("b300_ops", "rl_runtime", "models"):
        for src in sorted((ROOT / top).rglob("*")):
            if src.is_file() and src.suffix in {".py", ".cu", ".cuh"} and "__pycache__" not in src.parts:
                hashes[src.relative_to(ROOT).as_posix()] = hashlib.sha256(src.read_bytes()).hexdigest()
    for name in ("03_countdown_ablation/canonical_colocate_loop.py", "03_countdown_ablation/canonical_math_data.py",
                 "03_countdown_ablation/hard_math_data.py"):
        p = ROOT / name
        if p.is_file():
            hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
    return dict(commit=commit, dirty=dirty, model_dir=str(model_dir), folder=str(folder), canonical_sources=hashes)
