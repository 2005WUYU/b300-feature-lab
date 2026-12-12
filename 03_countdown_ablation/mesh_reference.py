"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
背景：单层专家结果正确仍无法证明40层、独立输出头和递推状态正确。
前因：用分片引擎自己的输出作参考会漏掉KV分组或专家遗漏。
过程：在单卡调用完整Transformers文本模型，恢复敏感FP32参数，同时测完整重算和原生缓存。
后果：为四卡提供首词及后续强制前缀的全词表参考，本机只读源检查点。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import transformers
from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

from ablation import MOE, INFERENCE
from b300_infer import PREFIX, VOCAB
from moe_routes import prompts
from prepare_assets import LAB, REVISIONS, check_storage
from rewards import COUNTDOWN


def reference(path: Path) -> torch.nn.Module:
    """背景：两个基座的30层DeltaNet包含共60个衰减或门控归一化参数。
    前因：直接用BF16载入全部权重会丢掉3.5的检查点精度。
    过程：加载官方文本模型及分组专家，逐一用源文件中的数值恢复两种敏感权重。
    后果：对照采用相同高精度白名单，分片与跨卡求和仍独立实现。
    """
    cfg = Qwen3_5MoeTextConfig.from_pretrained(path, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        path, config=cfg, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        experts_implementation="grouped_mm", device_map={"": 0},
    ).eval()
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    sensitive = {}
    for key, filename in index.items():
        if key.startswith(PREFIX) and key.endswith(("linear_attn.A_log", "linear_attn.norm.weight")):
            assert Path(filename).name == filename, "权重分片越界"
            with safe_open(path / filename, framework="pt", device="cpu") as f:
                sensitive[key.removeprefix(PREFIX)] = f.get_tensor(key).float().cuda()
    assert len(sensitive) == 60 and len(model.state_dict()) == 693, "35B文本参数数量不符"
    missing, unexpected = model.model.load_state_dict(sensitive, strict=False, assign=True)
    assert not unexpected and len(missing) == 632, "敏感参数名不匹配"
    assert model.model.layers[0].mlp.experts.config._experts_implementation == "grouped_mm", "需原生分组专家"
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=(MOE, INFERENCE), default=MOE)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--countdown-dir", type=Path, default=LAB / "datasets" / Path(COUNTDOWN).name)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 2 << 30)
    folder = Path(tempfile.mkdtemp(prefix="mesh-native-", dir=LAB / "runs"))
    print(folder, flush=True)
    model_dir = args.model_dir or LAB / "models" / Path(args.model).name
    ids, _ = prompts(model_dir, args.countdown_dir)
    digest = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    tensors = {"prompt": ids}
    model = reference(model_dir)
    tokens = ids.cuda()
    with torch.no_grad():
        for step in range(4):
            result = model.model(input_ids=tokens, use_cache=False, output_hidden_states=step == 0)
            last = result.last_hidden_state[:, -1].contiguous()  # [B,H | 64,2048 | bf16 | 提示末位]
            scores = torch.mm(last, model.lm_head.weight.T, out_dtype=torch.float32)
            assert scores.shape == (64, VOCAB) and torch.isfinite(scores).all().item(), "官方全词表输出错误"
            tensors[f"scores{step}"] = scores.cpu()
            if step == 0:
                for layer, hidden in enumerate(result.hidden_states):
                    tensors[f"layer{layer}"] = hidden[:, -1].contiguous().cpu()  # [B,H | 64,2048 | bf16 | 逐层末位]
                assert len(result.hidden_states) == 41, "缺少中间层"
            tokens = torch.cat((tokens, scores.argmax(-1, keepdim=True)), 1)  # [B,T | 64,142 | int64 | 强制前缀]
            print(step, flush=True)
        cache, current = None, ids.cuda()
        for step in range(4):
            result = model.model(input_ids=current, use_cache=True, past_key_values=cache)
            cache = result.past_key_values
            last = result.last_hidden_state[:, -1].contiguous()  # [B,H | 64,2048 | bf16 | 缓存末词]
            scores = torch.mm(last, model.lm_head.weight.T, out_dtype=torch.float32)
            assert torch.isfinite(scores).all().item() and cache is not None, "官方缓存解码失败"
            tensors[f"cached{step}"] = scores.cpu()
            current = tensors[f"scores{step}"].argmax(-1, keepdim=True).cuda()
    target = folder / "reference.safetensors"
    save_file(tensors, target)
    info = dict(model=args.model, revision=REVISIONS[args.model], prompt_sha256=digest,
                sha256=hashlib.sha256(target.read_bytes()).hexdigest(), torch=torch.__version__,
                transformers=transformers.__version__, script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (folder / "summary.json").write_text(json.dumps(info, indent=2))
    print(info)
