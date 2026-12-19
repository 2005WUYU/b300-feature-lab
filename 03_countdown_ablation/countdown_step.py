"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：4B有32层，输入嵌入和输出投影共用248320行词表。
前因：分别通过前向、规则判分和合成梯度测试，仍可能漏掉真实轨迹的错位或共享梯度。
过程：从训练集取1题，真实采样8条回复，四卡处理输出头，第0卡更新完整BF16主干并重算。
后果：只验证单步数据流与数值，全部更新仅在显存生效，不写检查点，不计为收敛或吞吐结果。
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile

import pyarrow.parquet as pq
import torch
import torch.distributed as dist

from ablation import DENSE, TP, v0
from b300_grpo_head import policy_metrics, validate_policy
from b300_infer import Weights, dense_hidden, load_text
from b300_train import SHARD, WIDTH, advantages, policy_head
from countdown_data import EXAMPLES, GROUP, STEPS
from countdown_options import policy_arguments
from prepare_assets import DATA, LAB, ROOT, check_storage
from rewards import COUNTDOWN, TRAIN, countdown

LEARNING_RATE = 1e-6


@torch.no_grad()
def sample(args: argparse.Namespace, w: Weights, cfg: dict) -> tuple:
    """背景：训练集第0题有44、19、35三个数，目标是98。
    前因：采样越过答案终止标签会生成下一题，既改变判分也会误计额外梯度。
    过程：按原分布采样，取含首个终止标记的最短Token前缀，仅为有效回答分配优势。
    后果：返回无填充的整批编号及有效位置，记录的对数概率只来自采样当时的分布。
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    path = args.countdown_dir / next(iter(DATA[COUNTDOWN]))
    row = pq.read_table(path, columns=["nums", "target"]).slice(args.row, 1).to_pylist()[0]
    numbers = ", ".join(map(str, row["nums"]))
    prompt = EXAMPLES + f"Numbers: {numbers}. Target: {row['target']}.\n"
    text = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
    tokens = text.cuda().expand(GROUP, -1).contiguous()  # [G,P | 8,141 | int64 | 各行相同前缀]
    history = []
    for _ in range(STEPS):
        last = dense_hidden(tokens, w, cfg)[:, -1, :]  # [G,H | 8,2560 | bf16 | 每行最后一项]
        scores = torch.mm(last, w["lm_head.weight"].T, out_dtype=torch.float32)  # [G,V | 8,248320 | fp32 | 词表连续]
        if args.temperature != 1.0:
            scores.div_(args.temperature)
        choice = torch.multinomial(scores.softmax(-1), 1)  # [G,1 | 8,1 | int64 | 无截断采样]
        history.append(scores.log_softmax(-1).gather(1, choice).squeeze(1))
        tokens = torch.cat((tokens, choice), dim=1)  # [G,P+S | 8,173 | int64 | 末尾逐项追加]
    answers, rewards, lengths = [], [], []
    for ids in tokens[:, -STEPS:].tolist():
        for end in range(1, STEPS + 1):
            reply = tokenizer.decode(ids[:end], skip_special_tokens=False)
            if "</answer>" in reply or ids[end - 1] == cfg["eos_token_id"]:
                break
        lengths.append(end)
        answers.append(reply)
        rewards.append(countdown(reply, row["nums"], row["target"]))
    valid = torch.arange(STEPS, device="cuda")[None, :] < torch.tensor(lengths, device="cuda")[:, None]
    logp = torch.stack(history, dim=1)[valid]  # [T | 128 | fp32 | 仅回答前缀]
    reward = torch.tensor([rewards], dtype=torch.float32, device="cuda")  # [B,G | 1,8 | fp32 | 每题独立]
    adv = advantages(reward)[0, :, None].expand(-1, STEPS)[valid]  # [T | 128 | fp32 | 逐回答广播]
    record = dict(row=row, prompt=prompt, replies=answers, rewards=rewards, lengths=lengths, rollout=logp.tolist())
    return tokens, valid, logp, adv, record


@torch.no_grad()
def vocab_step(rank: int, device: torch.device, inputs: tuple, temperature: float = 1.0,
               ppo_clip_low: float = 0.0, ppo_clip_high: float = 0.0) -> tuple:
    """背景：一次只更新一组轨迹，每卡持有62080行输出权重。
    前因：输出头按词表切分后，4份梯度对应不同行，不能逐元素相加。
    过程：分发有效隐藏状态、标签和权重，执行TP4分块概率及梯度，再按词表顺序收回梯度。
    后果：第0卡获得共享参数的输出梯度以及已经求和的隐藏状态梯度。
    """
    size = torch.tensor([inputs[0].size(0) if rank == 0 else 0], device=device, dtype=torch.long)
    dist.broadcast(size, 0)
    count = int(size.item())
    assert 0 < count <= GROUP * STEPS, "仅允许一组有效回答"
    local = torch.empty((SHARD, WIDTH), device=device, dtype=torch.bfloat16)  # [V/4,H | 62080,2560 | bf16 | 行主序]
    slices, grads, combined = None, None, None
    if rank == 0:
        x, labels, logp, adv, head = inputs
        slices = [head[r * SHARD:(r + 1) * SHARD] for r in range(TP)]  # [V/4,H | 62080,2560 | bf16 | 按卡连续切分]
        combined = torch.empty_like(head, dtype=torch.float32)  # [V,H | 248320,2560 | fp32 | 输出梯度]
        grads = [combined[r * SHARD:(r + 1) * SHARD] for r in range(TP)]  # [V/4,H | 62080,2560 | fp32 | 行分片]
    else:
        x = torch.empty((count, WIDTH), device=device, dtype=torch.bfloat16)  # [T,H | 128,2560 | bf16 | 行主序]
        labels = torch.empty(count, device=device, dtype=torch.long)  # [T | 128 | int64 | 目标词号]
        logp = torch.empty(count, device=device, dtype=torch.float32)  # [T | 128 | fp32 | 采样概率对数]
        adv = torch.empty_like(logp)  # [T | 128 | fp32 | 优势]
    for value in (x, labels, logp, adv):
        dist.broadcast(value, 0)
    dist.scatter(local, slices, src=0)
    current, dx, dw = policy_head(x, local, labels, logp, adv, dist.group.WORLD, v0, temperature=temperature,
                                  ppo_clip_low=ppo_clip_low, ppo_clip_high=ppo_clip_high)
    dist.gather(dw, grads, dst=0)
    return current, dx, combined


@torch.no_grad()
def update(w: Weights, output_grad: torch.Tensor) -> dict:
    """背景：4B的426个独立参数中只有1份共享词表。
    前因：只更新输出梯度会丢掉嵌入路径，按两个名字分别更新又会重复应用AdamW。
    过程：以FP32合并两路梯度，验证全部梯度，执行一次融合AdamW，再回写各自的原始精度。
    后果：共享地址保持不变，原始文件不受影响，重跑从完全相同的模型开始。
    """
    tied = w["embed_tokens.weight"]
    assert tied is w["lm_head.weight"], "4B的输入与输出词表必须同址"
    params = [tensor for key, tensor in w.items() if key != "lm_head.weight"]
    assert len(params) == len({p.data_ptr() for p in params}) == 426, "只能更新每个独立文本参数一次"
    assert all(p.grad is not None for p in params), "主干存在未参与反向的参数"
    embedding_norm = tied.grad.float().norm().item()
    output_norm = output_grad.norm().item()
    masters = []
    for param in params:
        master = param.detach().to(dtype=torch.float32, copy=True)
        master.grad = param.grad.float()
        if param is tied:
            master.grad.add_(output_grad)
        masters.append(master)
    norm = torch.stack([m.grad.norm() for m in masters]).norm()
    assert torch.isfinite(norm).item() and min(embedding_norm, output_norm) > 0, "梯度非有限或词表任一路径缺失"
    optimizer = torch.optim.AdamW(masters, lr=LEARNING_RATE, weight_decay=0.0, fused=True)
    optimizer.step()
    assert torch.isfinite(torch.stack([m.norm() for m in masters])).all().item(), "更新后的权重非有限"
    for param, master in zip(params, masters, strict=True):
        param.copy_(master)
    return dict(parameters=len(params), grad_norm=norm.item(), embedding_norm=embedding_norm, head_norm=output_norm)


def run_step(args: argparse.Namespace, device: torch.device) -> dict:
    """背景：提示长141时，第140列隐藏状态预测第141列的第一个回答词。
    前因：使用同位置状态会泄漏目标词，使用提示词或终止后的词会改变损失分母。
    过程：用前一列预测下一个词，在同一掩码下核对词表分片并反传，更新后再对原轨迹计算概率。
    后果：分开记录采样漂移、TP4对账误差、更新前后变化，同分组跳过更新。
    """
    cfg, w = load_text(args.model_dir, device)
    torch.manual_seed(args.seed)
    ids, mask, old, adv, record = sample(args, w, cfg)
    labels = ids[:, -STEPS:][mask]  # [T | 128 | int64 | 仅有效回答]
    inputs = ids[:, :-1].contiguous()  # [G,P+S-1 | 8,172 | int64 | 移去最后一个目标]
    for tensor in w.values():
        tensor.requires_grad_(True)
    hidden = dense_hidden(inputs, w, cfg)[:, -STEPS:, :][mask]  # [T,H | 128,2560 | bf16 | 逐位置左移一格]
    head = w["lm_head.weight"]
    train_temp = args.temperature if args.match_temperature else 1.0
    current, dx, dw = vocab_step(0, device, (hidden.detach().clone(), labels, old, adv, head),
                                 train_temp, args.ppo_clip_low, args.ppo_clip_high)
    with torch.no_grad():
        full = torch.mm(hidden, head.T, out_dtype=torch.float32)  # [T,V | 128,248320 | fp32 | 仅短轨迹核验]
        if train_temp != 1.0:
            full.div_(train_temp)
        reference = full.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
        error = (reference - current).abs().max().item()
        assert error < 1e-3, f"TP4与同一隐藏状态下全词表概率对账失败{error}"
    record.update(labels=labels.tolist(), train=current.tolist(), valid_tokens=labels.numel(), tp4_error=error,
                  rollout_drift=(current - old).abs().max().item(), updated=False,
                  loss_before=-(adv * reference).mean().item())
    if args.temperature != 1.0 or args.match_temperature or args.ppo_clip_low > 0 or args.ppo_clip_high > 0:
        record.update(temperature=args.temperature, train_temperature=train_temp,
                      ppo_clip_low=args.ppo_clip_low, ppo_clip_high=args.ppo_clip_high)
    should_update = adv.any().item()
    if args.ppo_clip_low > 0 or args.ppo_clip_high > 0:
        metrics = policy_metrics(current, old, adv, False, None, args.ppo_clip_low, args.ppo_clip_high)
        record.update(loss_before=metrics["loss"], ppo_clipped=metrics["ppo_clipped"], ppo_active=metrics["ppo_active"])
        should_update = metrics["ppo_active"] > 0
    if not should_update:
        assert not dx.any().item() and not dw.any().item(), "同分或全部截断后仍有非零梯度"
        return record
    hidden.backward(dx.bfloat16())
    record.update(update(w, dw))
    with torch.no_grad():
        later = dense_hidden(inputs, w, cfg)[:, -STEPS:, :][mask]  # [T,H | 128,2560 | bf16 | 同一轨迹]
        scores = torch.mm(later, head.T, out_dtype=torch.float32)  # [T,V | 128,248320 | fp32 | 更新后全词表]
        if train_temp != 1.0:
            scores.div_(train_temp)
        after = scores.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
        change = (after - reference).abs().max()
        assert torch.isfinite(change).item() and change.item() > 0, "参数更新后概率应有限且有变化"
        record.update(updated=True, after=after.tolist(), logp_change=change.item(), loss_after=-(adv * after).mean().item())
        if args.ppo_clip_low > 0 or args.ppo_clip_high > 0:
            record["loss_after"] = policy_metrics(after, old, adv, False, None, args.ppo_clip_low, args.ppo_clip_high)["loss"]
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="4B真实采样至单次更新的四卡连通验证")
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--countdown-dir", type=Path, default=LAB / "datasets" / Path(COUNTDOWN).name)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    policy_arguments(parser)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请通过run_local.sh启动且启用断言")
    assert 0 <= args.row < TRAIN, "仅允许读取训练切分中的一题"
    validate_policy(args.temperature, args.ppo_clip_low, args.ppo_clip_high)
    check_storage(LAB / "runs", 0)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == TP and rank == int(os.environ["RANK"]), "仅支持单机4卡"
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        if rank == 0:
            folder = Path(tempfile.mkdtemp(dir=LAB / "runs", prefix="countdown-step-"))
            print(folder, flush=True)
            record = run_step(args, device)
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            record.update(commit=commit, dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
                          utc=datetime.now(timezone.utc).isoformat(), model=DENSE, seed=args.seed, index=args.row,
                          learning_rate=LEARNING_RATE, rank0_peak_bytes=torch.cuda.max_memory_allocated())
            (folder / "step.json").write_text(json.dumps(record, indent=2, allow_nan=False))
            print(json.dumps({k: v for k, v in record.items() if k not in ("prompt", "labels", "rollout", "train", "after")}))
        else:
            train_temp = args.temperature if args.match_temperature else 1.0
            vocab_step(rank, device, (), train_temp, args.ppo_clip_low, args.ppo_clip_high)
        dist.barrier()
    finally:
        dist.destroy_process_group()
