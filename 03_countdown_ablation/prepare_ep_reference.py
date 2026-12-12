"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：EP4把256个专家分到4张卡，未分片模型的共享专家只应相加一次。
前因：只比对单个down投影无法检查路由权重、归并顺序、共享专家或残差边界。
过程：在一张B300上执行Transformers第0层完整MoE，再用独立逐专家线性层和按槽位回填复算。
后果：在本机保留BF16完整输出与共享项，按含路由和固定路由两种范围计时。
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import pynvml as nv
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F
import transformers
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock, Qwen3_5MoeTextConfig

from ablation import INFERENCE, MOE
from b300_infer import PREFIX
from compare_gemm import REPEATS, measure
from moe_routes import BATCH, EXPERTS, HIDDEN, TOP, WIDTH, prompts
from prepare_assets import LAB, REVISIONS, check_storage
from rewards import COUNTDOWN

TOKENS = BATCH * WIDTH


def read_routes(source: Path, model: Path, countdown: Path, meta: dict) -> dict:
    """背景：两版35B均在第0层接收64个141词的提示，路由张量以词为主序。
    前因：模型版本或分词变化会导致同形状的输入实际不同。
    过程：重新分词，核对样本行号、词元摘要、路由文件和全部计数，检查BF16权重可逆性。
    后果：仅接受预填充的第0层有效路由，保留词内Top8的原始顺序。
    """
    assert meta["model"] in (MOE, INFERENCE) and REVISIONS[meta["model"]] == meta["target_revision"], "模型修订不符"
    assert meta["layer"] == 0 and meta["phase"] == "prefill" and meta["native_exact"], "需要首层原生校验路由"
    assert (meta["batch"], meta["width"], meta["top_k"], meta["experts"]) == (BATCH, WIDTH, TOP, EXPERTS), "路由规格错误"
    ids, selected = prompts(model, countdown)
    assert meta["dataset"] == COUNTDOWN and meta["selected"] == selected, "提示行号不一致"
    assert meta["ids_sha256"] == hashlib.sha256(ids.numpy()).hexdigest(), "词元序列不一致"
    path = source / "routes.safetensors"
    assert meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), "路由摘要错误"
    data = load_file(path)
    x, indices, weights = data["hidden"], data["indices"], data["weights"]
    assert x.shape == (TOKENS, HIDDEN) and x.dtype == torch.bfloat16, "专家输入规格错误"
    assert indices.shape == weights.shape == (TOKENS, TOP) and indices.dtype == torch.int32, "槽位规格错误"
    assert weights.dtype == torch.float32 and torch.equal(weights.bfloat16().float(), weights), "路由权重不是原生BF16"
    flat = indices.flatten()  # [S | 72192 | int32 | 词优先再按槽位]
    assert torch.equal(flat.argsort(stable=True), data["order"].long()), "保存的专家排列顺序不符"
    counts = torch.bincount(flat, minlength=EXPERTS)
    assert counts.tolist() == meta["counts"] == data["counts"].tolist(), "专家任务计数不一致"
    return data


def load_mlp(model: Path) -> tuple:
    """背景：两版模型首层专家合计约16亿字节，包含路由与共享分支的7个权重。
    前因：直接实例化整个35B模型会额外加载注意力及其余39层。
    过程：按本机索引只取第0层MLP原生BF16权重，在元设备构造官方模块后严格匹配参数。
    后果：显式选择Transformers的grouped_mm后端，保留每个参数的形状、原始类型与摘要。
    """
    cfg = Qwen3_5MoeTextConfig.from_pretrained(model, local_files_only=True)
    assert (cfg.num_experts, cfg.num_experts_per_tok, cfg.hidden_size) == (EXPERTS, TOP, HIDDEN), "模型专家结构不符"
    assert cfg.moe_intermediate_size == cfg.shared_expert_intermediate_size == 512, "专家宽度不符"
    assert cfg.hidden_act == "silu", "独立实现要求SiLU"
    cfg._experts_implementation = "grouped_mm"
    with torch.device("meta"):
        block = Qwen3_5MoeSparseMoeBlock(cfg)
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = PREFIX + "layers.0.mlp."
    state, hashes = {}, {}
    for key, expected in block.state_dict().items():
        part = index[prefix + key]
        assert Path(part).name == part and part.endswith(".safetensors"), "需要同目录的安全张量"
        with safe_open(model / part, framework="pt", device="cpu") as f:
            value = f.get_tensor(prefix + key)
        assert value.dtype == torch.bfloat16 and value.shape == expected.shape, f"{key}原始规格错误"
        raw = value.view(torch.uint8)  # [E,N,B | 256,2048,1024 | uint8 | 沿末维逐字节读取]
        hashes[key] = dict(sha256=hashlib.sha256(raw.numpy()).hexdigest(), dtype=str(value.dtype), shape=list(value.shape))
        state[key] = value.cuda()
    block.load_state_dict(state, strict=True, assign=True)
    assert block.experts.config._experts_implementation == "grouped_mm" and len(state) == 7, "原生专家配置错误"
    return block.eval(), state, hashes


def independent(x: torch.Tensor, data: dict, state: dict) -> tuple:
    """背景：每个词有8个路由槽位，另有一个不参与Top8竞争的共享专家。
    前因：调用官方专家模块或复用分组矩阵乘无法独立核对排序、门控和加权归并。
    过程：按专家切出实际行段，用普通线性层重算gate、up、down，按扁平槽位回填并求和。
    后果：返回独立的路由结果和门控后的共享项，均保持BF16，便于构造漏加和重复相加反例。
    """
    order = data["order"].long().cuda()
    weights = data["weights"].bfloat16().cuda().flatten()  # [S | 72192 | bf16 | 先词再槽位]
    slots = x.new_empty((TOKENS * TOP, HIDDEN))
    cursor = 0
    for expert, rows in enumerate(data["counts"].tolist()):
        if rows == 0:
            continue
        ids = order[cursor:cursor + rows]
        selected = x.index_select(0, ids // TOP)
        gate, up = F.linear(selected, state["experts.gate_up_proj"][expert]).chunk(2, dim=1)
        projected = F.linear(F.silu(gate) * up, state["experts.down_proj"][expert])
        slots.index_copy_(0, ids, projected * weights[ids, None])
        cursor += rows
    assert cursor == TOKENS * TOP, "存在未回填的路由槽位"
    routed = slots.view(TOKENS, TOP, HIDDEN).sum(dim=1)  # [T,K,H | 9024,8,2048 | bf16 | 槽位顺序归并]
    gate = F.linear(x, state["shared_expert.gate_proj.weight"])
    up = F.linear(x, state["shared_expert.up_proj.weight"])
    down = F.linear(F.silu(gate) * up, state["shared_expert.down_proj.weight"])
    shared = F.linear(x, state["shared_expert_gate.weight"]).sigmoid() * down
    return routed, shared


def forward(block: Qwen3_5MoeSparseMoeBlock, x: torch.Tensor, indices: torch.Tensor, scores: torch.Tensor,
            mode: str) -> torch.Tensor:
    """背景：官方完整MLP接受三维输入，固定路由后两个分支均接收展平输入。
    前因：若将已经给定的Top8视作免费，会把单卡与多卡的计时边界混淆。
    过程：完整入口直接调用官方模块。固定入口仅跳过router，仍执行专家排序、两次分组投影与共享分支。
    后果：两条路径都返回加过一次共享专家且未加残差的二维结果。
    """
    if mode == "full":
        hidden = x.view(BATCH, WIDTH, HIDDEN)  # [B,T,H | 64,141,2048 | bf16 | 题目连续]
        return block(hidden).view(TOKENS, HIDDEN)  # [T,H | 9024,2048 | bf16 | 逐词连续]
    assert mode == "fixed", "未知计时范围"
    shared = block.shared_expert(x)
    routed = block.experts(x, indices, scores)
    return routed + block.shared_expert_gate(x).sigmoid() * shared


def check(block: Qwen3_5MoeSparseMoeBlock, data: dict, state: dict, inputs: tuple) -> tuple:
    """背景：官方路由和保存的路由必须逐项相同，真实共享分支应能区分漏加或多加。
    前因：配置名称不能说明实际调用了哪个PyTorch算子，单看输出形状也不能发现错误归并。
    过程：单独记录一次CPU侧算子分发，检查两次分组矩阵乘，再比对逐专家结果与共享项反例。
    后果：分析器完全退出后才允许正式图计时与输出归档。
    """
    x, indices, scores = inputs
    _, native_scores, native_indices = block.gate(x)
    assert torch.equal(indices, native_indices) and torch.equal(scores, native_scores), "本机权重与保存的路由不一致"
    with torch.autograd.profiler.profile(use_kineto=False) as profiler:
        output = forward(block, x, indices, scores, "full")
    ops = {e.key: e.count for e in profiler.key_averages() if "grouped_mm" in e.key or e.key == "aten::topk"}
    assert any(n == 2 for k, n in ops.items() if k in ("aten::grouped_mm", "aten::_grouped_mm")), f"原生分组调度不符{ops}"
    assert all("fallback" not in k for k in ops), "发现分组回退"
    assert output.dtype == torch.bfloat16 and torch.isfinite(output).all().item(), "官方MLP输出精度或数值异常"
    assert torch.equal(forward(block, x, indices, scores, "fixed"), output), "固定路由与官方输出不一致"
    routed, shared = independent(x, data, state)
    assert torch.equal(shared, block.shared_expert_gate(x).sigmoid() * block.shared_expert(x)), "共享专家独立复算失败"
    candidates = {"independent": routed + shared, "missing": routed, "twice": routed + shared + shared,
                  "four_times": routed + shared + shared + shared + shared}
    norm = output.float().norm()
    errors = {}
    for label, value in candidates.items():
        diff = value.float() - output.float()
        errors[label] = dict(relative_l2=(diff.norm() / norm).item(), max_abs=diff.abs().max().item(),
                             unequal=(value != output).count_nonzero().item())
    err = errors["independent"]["relative_l2"]
    assert err < 0.0025 and all(errors[k]["relative_l2"] > max(0.0025, 5 * err) for k in ("missing", "twice", "four_times")), f"对照结果异常{errors}"
    return output, shared, dict(dispatch=ops, router_exact=True, fixed_exact=True, shared_exact=True, errors=errors)


def timing(case: Path, block: Qwen3_5MoeSparseMoeBlock, inputs: tuple, output: torch.Tensor) -> dict:
    """背景：相同输入的完整MLP与固定路由入口均可捕获为CUDA图。
    前因：把张量加载、逐专家核对、分析器或编译时间混入事件会掩盖GPU计算成本。
    过程：先验证每图64次执行后的输出，再轮换计时两个入口，保留逐轮事件与NVML采样。
    后果：报告每次单卡MLP的中位数与P90，不把有效专家矩阵操作数外推为整个模型吞吐。
    """
    x, indices, scores = inputs
    graphs, outputs = {}, {}
    for mode in ("full", "fixed"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(REPEATS):
                value = forward(block, x, indices, scores, mode)
        graph.replay()
        assert torch.equal(value, output), "CUDA图重放与原生结果不一致"
        graphs[mode], outputs[mode] = graph, value
    props = torch.cuda.get_device_properties(0)
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(props.uuid))
        flops = 2 * TOKENS * (TOP + 1) * HIDDEN * 512 * 3
        result = measure(graphs, handle, case, flops, props.multi_processor_count)
        result["driver"] = str(nv.nvmlSystemGetDriverVersion())
    finally:
        nv.nvmlShutdown()
    for row in result["time"].values():
        del row["tflops"], row["flop_per_sm_cycle"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="35B首层Transformers单卡分组MoE输出与BF16计时")
    parser.add_argument("--routes", required=True, type=Path, help="moe_routes.py生成的本机目录")
    parser.add_argument("--model-dir", type=Path, help="默认根据路由元数据选择本地模型")
    parser.add_argument("--countdown-dir", type=Path, default=LAB / "datasets" / Path(COUNTDOWN).name)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请通过run_local.sh运行且开启断言")
    assert torch.cuda.get_device_capability() == (10, 3), "单卡参照需要B300"
    check_storage(LAB / "runs", 1 << 30)
    folder = Path(tempfile.mkdtemp(prefix="ep-reference-", dir=LAB / "runs"))
    print(folder, flush=True)
    stamp = datetime.now(timezone.utc).isoformat()
    meta = json.loads((args.routes / "summary.json").read_text())
    model = args.model_dir or LAB / "models" / Path(meta["model"]).name
    data = read_routes(args.routes, model, args.countdown_dir, meta)
    torch.cuda.set_stream(torch.cuda.Stream())
    with torch.inference_mode():
        block, state, hashes = load_mlp(model)
        inputs = data["hidden"].cuda(), data["indices"].long().cuda(), data["weights"].bfloat16().cuda()
        output, shared, checks = check(block, data, state, inputs)
        print(json.dumps(checks), flush=True)
        path = folder / "reference.safetensors"
        save_file({"output": output.cpu(), "shared": shared.cpu()}, path)
        times = timing(folder, block, inputs, output)
    source = Path(__file__)
    files = [source, source.with_name("moe_routes.py"), source.with_name("compare_gemm.py")]
    hf = Path(transformers.__file__).parent
    files += [hf / "models/qwen3_5_moe/modeling_qwen3_5_moe.py", hf / "integrations/moe.py"]
    info = dict(utc=stamp, model=meta["model"], target_revision=meta["target_revision"], layer=0,
                batch=BATCH, width=WIDTH, tokens=TOKENS, top_k=TOP, experts=EXPERTS, ids_sha256=meta["ids_sha256"],
                route_sha256=meta["sha256"], sha256=hashlib.sha256(path.read_bytes()).hexdigest(), weights=hashes,
                tensors={"output": list(output.shape), "shared": list(shared.shape)}, dtype=str(output.dtype),
                backend="Transformers Qwen3_5MoeSparseMoeBlock / grouped_mm / torch.nn.functional.grouped_mm",
                scope={"full": "router, routed experts, shared expert", "fixed": "routed experts, shared expert"},
                residual=False, repeats=REPEATS, warmup=12, checks=checks, timing=times,
                transformers=transformers.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
                sources={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (folder / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(times), flush=True)
