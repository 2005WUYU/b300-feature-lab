"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/4步】
背景：4B的首层MLP下投影按TP4切分输入列。
前因：独立高斯矩阵不含Countdown的零优势组、截断和共享前缀。
过程：在单卡采样后重算策略损失，截取首层下投影的输入、权重和上游梯度。
后果：三组乘法共享同一批真实数值，公开记录仅含摘要，张量留在数据盘。
"""

import argparse
import hashlib
import json
from pathlib import Path

from safetensors.torch import save_file
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from ablation import DENSE
from b300_infer import dense_hidden, load_text
from countdown_loop import batches, judge
from countdown_step import GROUP, STEPS
from prepare_assets import LAB, check_storage
from rewards import COUNTDOWN

SEED = 2026
WIDTH = 2304


@torch.no_grad()
def sample(ids: torch.Tensor, cfg: dict, w: dict) -> torch.Tensor:
    """背景：原始TP4路径合并4段词表上的极值。
    前因：测量单层时不希望占用其他七卡或改变主训练进程。
    过程：在同一张卡上对整张词表加Gumbel噪声，逐词更新32层缓存。
    后果：采样分布沿用未截断策略，随机数分配和部分和顺序与四卡不同。
    """
    cache = {}
    hidden = dense_hidden(ids, w, cfg, cache=cache)[:, -1]  # [B,H | 64,2560 | bf16 | 末位置]
    output = []
    for i in range(STEPS):
        scores = torch.mm(hidden, w["lm_head.weight"].T, out_dtype=torch.float32)
        noisy = scores - torch.empty_like(scores).exponential_().log_()
        token = noisy.argmax(1, keepdim=True)  # [B,1 | 64,1 | int64 | 行主序]
        output.append(token)
        if i + 1 < STEPS:
            pos = ids.new_tensor([ids.size(1) + i])
            hidden = dense_hidden(token, w, cfg, cache=cache, position=pos)[:, 0]
    return torch.cat(output, 1)  # [B,S | 64,32 | int64 | 每条回答一行]


def extract(folder: Path, w: dict, ids: torch.Tensor, words: torch.Tensor,
            lengths: torch.Tensor, adv: torch.Tensor) -> tuple[dict, float]:
    """背景：单卡完整MLP输出的梯度等于行切分后每个部分和收到的梯度。
    前因：仅截取第一分片做完整网络前向会遗漏其余三份部分和。
    过程：保留原生FP32参数，用官方主干和有效位置的策略损失反传至首层下投影。
    后果：输出单卡数值参考的第0分片，量化前没有补词，也没有执行优化器。
    """
    captured = []

    def capture(layer: torch.nn.Module, args: tuple, result: torch.Tensor) -> None:
        """背景：下投影前的输入已包含门控乘积。
        前因：单独重算激活可能偏离反传时实际使用的张量。
        过程：记录本次前向的输入和输出引用。
        后果：梯度可以直接对实际输出求导。
        """
        captured.append((args[0], result))

    device = ids.device
    cfg = Qwen3_5TextConfig.from_pretrained(folder, local_files_only=True)
    model = Qwen3_5ForCausalLM.from_pretrained(
        folder, config=cfg, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device},
    ).eval()
    keys = {k: t for k, t in w.items() if k != "lm_head.weight"}
    model.model.load_state_dict(keys, strict=True, assign=True)
    model.requires_grad_(False)
    proj = model.model.layers[0].mlp.down_proj
    proj.weight.requires_grad_(True)
    handle = proj.register_forward_hook(capture)
    inputs = torch.cat((ids, words[:, :-1]), 1)  # [B,T | 64,172 | int64 | 因果输入]
    hidden = model.model(inputs, use_cache=False).last_hidden_state
    handle.remove()
    valid = torch.arange(STEPS, device=device)[None, :] < lengths[:, None]
    selected = hidden[:, -STEPS:][valid]  # [E,H | 998,2560 | bf16 | 仅有效回答]
    table = w["lm_head.weight"]
    scores = torch.mm(selected.detach(), table.T, out_dtype=torch.float32).requires_grad_()
    losses = F.cross_entropy(scores, words[valid], reduction="none")
    loss = (losses * adv[:, None].expand_as(words)[valid]).mean()
    (x, y), = captured
    # 带out_dtype的词表乘法没有自动求导，沿用policy_head的BF16梯度和FP32累加。
    grad, = torch.autograd.grad(loss, scores)
    dh = torch.mm(grad.bfloat16(), table, out_dtype=torch.float32)
    dy, = torch.autograd.grad(selected, y, grad_outputs=dh.bfloat16())
    x = x[..., :WIDTH].reshape(-1, WIDTH).contiguous()  # [M,K | 11008,2304 | bf16 | 第0分片]
    weight = proj.weight.detach()[:, :WIDTH].contiguous()  # [N,K | 2560,2304 | bf16 | 第0分片]
    dy = dy.reshape(-1, weight.size(0)).contiguous()  # [M,N | 11008,2560 | bf16 | 共享梯度]
    return {"x": x, "w": weight, "dy": dy}, loss.item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="采集单卡4B首层下投影的真实训练张量")
    parser.add_argument("--name", default="countdown")
    options = parser.parse_args()
    assert options.name.isidentifier(), "只允许单个目录名"
    run = LAB / "runs" / "fp4-train" / options.name
    check_storage(run, 1 << 29)
    run.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(SEED)
    folder = LAB / "models" / Path(DENSE).name
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    params = argparse.Namespace(countdown_dir=LAB / "datasets" / Path(COUNTDOWN).name, steps=16, evaluate=0, seed=SEED)
    chosen = next(b for _, b in batches(params, tokenizer) if len(b[0][1]) == 141)
    prompt = torch.tensor([q[1] for q in chosen], device="cuda").repeat_interleave(GROUP, 0)
    config, weights = load_text(folder, prompt.device)
    generated = sample(prompt, config, weights)
    answers, lengths, advantages = judge(tokenizer, generated, chosen, False, config["eos_token_id"])
    assert advantages.any().item(), "全组同分无法观察非零梯度"
    payload, loss = extract(folder, weights, prompt, generated, lengths, advantages)
    for value in payload.values():
        assert value.dtype == torch.bfloat16 and value.isfinite().all().item() and value.any().item(), "训练张量无效"
    target = run / "batch.safetensors"
    save_file(payload, target)
    meta = dict(model=DENSE, seed=SEED, prompt_indices=[q[0] for q in chosen],
                layer=0, tp4_slice=0, prompts=list(prompt.shape), responses=list(generated.shape),
                targets=int(lengths.sum()), nonzero_advantages=int(advantages.count_nonzero()), loss=loss,
                shapes={k: list(t.shape) for k, t in payload.items()}, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (run / "batch.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))
