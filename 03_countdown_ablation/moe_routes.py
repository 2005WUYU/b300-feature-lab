"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：Qwen3.5和3.6的35B模型中每个Token投给256个专家中的8个。
前因：均匀生成专家编号会掩盖同一批提示的路由倾斜、空专家和不完整分块。
过程：用64个真实Countdown提示计算第0层DeltaNet、残差、归一化和Top8，再与Transformers核对。
后果：只在本地保存真实预填充负载，不执行专家、共享专家或其余39层。
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import pyarrow.parquet as pq
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeGatedDeltaNet, Qwen3_5MoeRMSNorm, Qwen3_5MoeTopKRouter,
)

from ablation import INFERENCE, MOE
from b300_infer import PREFIX, Weights, delta, rms
from countdown_step import EXAMPLES
from prepare_assets import DATA, LAB, REVISIONS, ROOT, check_storage
from rewards import COUNTDOWN

BATCH, WIDTH = 64, 141
EXPERTS, TOP, HIDDEN = 256, 8, 2048


def prompts(model: Path, data: Path) -> tuple[torch.Tensor, list[int]]:
    """背景：64条相同长度的提示共9024行，不能把填充词也送给专家。
    前因：同一个问题复制64遍会高估路由集中程度。
    过程：按训练集原始顺序扫描前512题，取64条不同且长度恰为141的提示，不按答案筛选。
    后果：保留原始行号，使用与4B相同的三例模板，分词使用35B本地词表。
    """
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    table = pq.ParquetFile(data / next(iter(DATA[COUNTDOWN])))
    rows = next(table.iter_batches(batch_size=512, columns=["nums", "target"]))
    inputs, selected = [], []
    for i, row in enumerate(rows.to_pylist()):
        nums = ", ".join(map(str, row["nums"]))
        prompt = EXAMPLES + f"Numbers: {nums}. Target: {row['target']}.\n"
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) == WIDTH and ids not in inputs:
            inputs.append(ids)
            selected.append(i)
        if len(inputs) == BATCH:
            break
    assert len(inputs) == BATCH, "未找到64个不同的等长训练提示"
    return torch.tensor(inputs, dtype=torch.long), selected


def load_first(model: Path, ids: torch.Tensor, device: torch.device, repo: str = MOE) -> tuple[torch.Tensor, Weights]:
    """背景：35B索引跨多个文件，词嵌入本身占约1GB。
    前因：生成第0层路由不需要加载完整专家表或其余层。
    过程：只读嵌入命中的行、两组归一化、线性注意力和router参数，保留文件原生精度。
    后果：A_log与门控归一化权重在3.5为FP32，在3.6为BF16，保留源精度供原生对照。
    """
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = PREFIX + "layers.0."
    names = ["input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate.weight"]
    names += [key.removeprefix(prefix) for key in index if key.startswith(prefix + "linear_attn.")]
    weights = {}
    embed = PREFIX + "embed_tokens.weight"
    for key in [embed] + [prefix + name for name in names]:
        part = index[key]
        assert Path(part).name == part and part.endswith(".safetensors"), "只接受模型目录下的安全张量文件"
        with safe_open(model / part, framework="pt", device="cpu") as f:
            value = f.get_tensor(key)
            if key == embed:
                x = F.embedding(ids, value).to(device)  # [B,T,H | 64,141,2048 | bf16 | 逐题连续]
            else:
                name = key.removeprefix(prefix)
                fp32 = repo == MOE and name in ("linear_attn.norm.weight", "linear_attn.A_log")
                assert value.dtype == (torch.float32 if fp32 else torch.bfloat16), f"{name}原始精度错误"
                weights[name] = value.to(device)
    assert x.dtype == torch.bfloat16 and x.shape == (BATCH, WIDTH, HIDDEN), "35B嵌入规格错误"
    assert weights["mlp.gate.weight"].shape == (EXPERTS, HIDDEN), "35B路由投影形状错误"
    return x, weights


def reference(x: torch.Tensor, w: Weights, cfg: Qwen3_5MoeTextConfig) -> tuple:
    """背景：Top8第8与第9名可能非常接近，隐藏值很小的变化也会切换专家。
    前因：只校验每个词分给8个专家会漏掉层顺序、门控或舍入偏差。
    过程：为Transformers的4个原生模块直接装入相同精度的参数，独立计算注意力、残差和专家选择。
    后果：共享词嵌入与底层FLA实现，分别核对隐藏值、路由分数、概率和专家编号。
    """
    pre = Qwen3_5MoeRMSNorm(HIDDEN, cfg.rms_norm_eps)
    post = Qwen3_5MoeRMSNorm(HIDDEN, cfg.rms_norm_eps)
    attn = Qwen3_5MoeGatedDeltaNet(cfg, layer_idx=0)
    gate = Qwen3_5MoeTopKRouter(cfg)
    pre.load_state_dict({"weight": w["input_layernorm.weight"]}, assign=True)
    post.load_state_dict({"weight": w["post_attention_layernorm.weight"]}, assign=True)
    attn.load_state_dict({k.removeprefix("linear_attn."): v for k, v in w.items() if k.startswith("linear_attn.")}, assign=True)
    gate.load_state_dict({"weight": w["mlp.gate.weight"]}, assign=True)
    hidden = post(x + attn(pre(x)))
    return hidden, gate(hidden)


def routes(hidden: torch.Tensor, gate: torch.Tensor, ref: tuple) -> dict[str, torch.Tensor]:
    """背景：9024行隐藏值共形成72192份任务，专家内需要稳定的Token顺序。
    前因：直接对BF16分数排序可能改变并列项，或遗漏Top8内部概率重归一化。
    过程：先做FP32全词专家Softmax，再取Top8、重归一化并按原生规则舍入BF16，按专家稳定排序。
    后果：order除以8得到源行，模8得到该行的专家槽位。输出权重以FP32精确保存原生BF16值。
    """
    x = hidden.reshape(-1, HIDDEN)  # [T,H | 9024,2048 | bf16 | 逐题逐词]
    logits = F.linear(x, gate)  # [T,E | 9024,256 | bf16 | 专家编号连续]
    values, indices = logits.softmax(-1, dtype=torch.float32).topk(TOP, dim=-1)
    scores = (values / values.sum(-1, keepdim=True)).to(logits.dtype)
    assert torch.equal(logits, ref[0]) and torch.equal(scores, ref[1]), "路由分数或归一化权重与原生实现不符"
    assert torch.equal(indices, ref[2]), "路由专家编号或顺序与原生实现不符"
    flat = indices.flatten()  # [R | 72192 | int64 | 每行按Top8顺序连续]
    order = flat.argsort(stable=True)
    counts = torch.bincount(flat, minlength=EXPERTS)
    grouped = torch.arange(EXPERTS, device=x.device).repeat_interleave(counts)
    assert grouped.numel() == x.size(0) * TOP and torch.equal(flat[order], grouped), "专家分段与路由顺序不符"
    return dict(hidden=x.cpu(), indices=indices.int().cpu(), weights=scores.float().cpu(),
                order=order.int().cpu(), counts=counts.int().cpu())


def verify_batch(source: Path, selected: list[int], digest: str) -> str:
    """背景：不同词表可能使等长样本筛选结果或实际输入发生变化。
    前因：两个模型的路由差异需要在问题编号和词元序列完全一致时解释。
    过程：比对历史路由的行号、输入摘要、形状、数据集及原始张量摘要。
    后果：校验通过后记录基准路由的摘要，历史目录全程只读。
    """
    previous = json.loads((source / "summary.json").read_text())
    assert previous["dataset"] == COUNTDOWN and previous["native_exact"], "基准路由来源错误"
    assert previous["batch"] == BATCH and previous["width"] == WIDTH, "基准提示尺寸不符"
    assert previous["selected"] == selected and previous["ids_sha256"] == digest, "问题或实际词元序列不同"
    assert previous["sha256"] == hashlib.sha256((source / "routes.safetensors").read_bytes()).hexdigest(), "基准路由损坏"
    return previous["sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="提取35B第0层64个等长提示的真实专家负载")
    parser.add_argument("--model", choices=(MOE, INFERENCE), default=MOE)
    parser.add_argument("--model-dir", type=Path, help="同一模型的本地目录，默认按模型ID定位")
    parser.add_argument("--same-batch", type=Path, help="核对已有路由的题号和词元序列")
    parser.add_argument("--countdown-dir", type=Path, default=LAB / "datasets" / Path(COUNTDOWN).name)
    args = parser.parse_args()
    args.model_dir = args.model_dir or LAB / "models" / Path(args.model).name
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请通过run_local.sh运行且开启断言")
    check_storage(LAB / "runs", 1 << 30)
    folder = Path(tempfile.mkdtemp(prefix="moe-routes-", dir=LAB / "runs"))
    print(folder, flush=True)
    stamp = datetime.now(timezone.utc).isoformat()
    record = folder / "record.md"
    record.write_text(f"# 35B第0层路由\n\n{stamp}，采集未完成。\n")
    cfg = Qwen3_5MoeTextConfig.from_pretrained(args.model_dir, local_files_only=True)
    assert cfg.model_type == "qwen3_5_moe_text" and cfg.layer_types[0] == "linear_attention", "首层必须使用DeltaNet"
    assert (cfg.hidden_size, cfg.num_experts, cfg.num_experts_per_tok) == (HIDDEN, EXPERTS, TOP), "路由配置不符"
    ids, selected = prompts(args.model_dir, args.countdown_dir)
    digest = hashlib.sha256(ids.numpy()).hexdigest()
    paired = verify_batch(args.same_batch, selected, digest) if args.same_batch else None
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.inference_mode():
        x, weights = load_first(args.model_dir, ids, device, args.model)
        # 原生A_log先升为FP32再取指数。门控归一化的白盒接口也要求FP32，BF16扩展不改变权重值。
        compute = weights.copy()
        for name in ("linear_attn.norm.weight", "linear_attn.A_log"):
            compute[name] = weights[name].float()
        norm = rms(x, weights["input_layernorm.weight"])
        residual = x + delta(norm, compute, "linear_attn.", None, False)
        hidden = rms(residual, weights["post_attention_layernorm.weight"])
        native, router = reference(x, weights, cfg)
        assert torch.equal(hidden, native), f"原生路由前隐藏值不符，最大差{(hidden - native).abs().max().item()}"
        tensors = routes(hidden, weights["mlp.gate.weight"], router)
    path = folder / "routes.safetensors"
    save_file(tensors, path)
    counts = tensors["counts"]
    rows = counts.sum().item()
    active = counts.count_nonzero().item()
    peak = counts.max().item()
    files = [Path(__file__), ROOT / "02_whitebox_engine/b300_infer.py", ROOT / "03_countdown_ablation/countdown_step.py"]
    summary = dict(utc=stamp, model=args.model, target_revision=REVISIONS[args.model], layer=0, phase="prefill", batch=BATCH,
                   width=WIDTH, tokens=ids.numel(), top_k=TOP, experts=EXPERTS, assignments=rows, counts=counts.tolist(),
                   active_experts=active, max_rows=peak, mean_rows=rows / EXPERTS, max_over_mean=peak * EXPERTS / rows,
                   native_exact=True, dataset=COUNTDOWN, selected=selected, ids_sha256=digest,
                   batch_reference_sha256=paired, source_dtypes={k: str(v.dtype) for k, v in weights.items()},
                   gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda, torch=torch.__version__,
                   transformers=transformers.__version__, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                   dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
                   sources={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# 35B第0层路由", "", f"{stamp}，{args.model}，{summary['gpu']}，Transformers{transformers.__version__}。",
             f"Countdown前512题中首{BATCH}条不同的{WIDTH}词提示，共{ids.numel()}个词，Top{TOP}产生{rows}条任务。",
             f"共{EXPERTS}个路由专家，{active}个非空，平均{rows / EXPERTS:.2f}行，最繁忙专家{peak}行。",
             "隐藏值、分数、权重与编号均通过同精度Transformers模块的逐元素对照。两者共用底层FLA。",
             "仅包含首层预填充路由。原始张量见routes.safetensors，来源与逐专家计数见summary.json。"]
    record.write_text("\n".join(lines) + "\n")
    print(record.read_text())
