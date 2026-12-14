"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：短序列GQA的最佳可用实现依赖头维、批量和步长。
前因：单测默认SDPA会漏掉指定Flash、展开KV视图的高效后端或CuTe实现。
过程：对每个候选单独捕获、复核精度、交错重放，分析器另行采集预热后的直接发射。
后果：不支持的组合记录拒绝原因，速度只与同输入实测可用的候选比较。
"""

import argparse
from contextlib import nullcontext
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import statistics
import tempfile

from flash_attn.cute import flash_attn_func
from safetensors.torch import load_file
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import torch.nn.functional as F

from b300_attention import CASES, LIB, MODES, attend, create
from prepare_assets import LAB, check_storage
from verify_attention import precision, reference

BACKENDS = {"flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION,
            "efficient": SDPBackend.EFFICIENT_ATTENTION, "flash_expand": SDPBackend.FLASH_ATTENTION,
            "efficient_expand": SDPBackend.EFFICIENT_ATTENTION}
PACK = {"fa4": None, "fa4_pack": True, "fa4_separate": False}
CUSTOM = tuple(m for m in MODES if m != "sdpa")
NAMES = ("sdpa", *BACKENDS, *PACK, *CUSTOM)


def invoke(items: tuple, name: str, plans: dict) -> torch.Tensor:
    """背景：被测接口有头优先和词优先两种视图。
    前因：显式物化重复的KV会混入额外显存写入。
    过程：按需展开零步长视图，256维CuTe专用核每次均在计时区内保证词优先连续。
    后果：所有候选从相同BF16原件开始，输出均为头在前的逻辑形状。
    """
    q, k, v = items
    if name in CUSTOM:
        return attend(q, k, v, plans[name])
    if name in PACK:
        args = [x.transpose(1, 2) for x in items]  # [B,T,H,D | 64,173,4,256 | bf16 | 末维连续]
        if q.size(-1) == 256:
            args = [x.contiguous() for x in args]
        out = flash_attn_func(*args, causal=True, pack_gqa=PACK[name])
        y = out[0] if isinstance(out, tuple) else out
        return y.transpose(1, 2)  # [B,H,T,D | 64,4,173,256 | bf16 | 词优先]
    expand = name.endswith("_expand")
    if expand:
        assert k.size(1) == 1, "展开视图只比较单个KV头"
        k, v = k.expand_as(q), v.expand_as(q)
    with sdpa_kernel(BACKENDS[name]) if name in BACKENDS else nullcontext():
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=not expand)


def capture(items: tuple, plans: dict) -> tuple:
    """背景：后端可能拒绝256维或非等头数。
    前因：把异常后回落到默认实现的结果当成独立候选会重复统计。
    过程：先做单后端直接调用，再捕获和重放，比较各自结果并核对FP64。
    后果：默认实现和三个手写路径必须可用，捕获失败或结果不符直接报错。
    """
    gold = reference(*items)
    graphs, stats, skipped, buffers = {}, {}, {}, {}
    for name in NAMES:
        try:
            eager = invoke(items, name, plans)
        except (RuntimeError, AssertionError, NotImplementedError, ValueError) as error:
            if name in CASES or name == "sdpa":
                raise
            skipped[name] = f"{type(error).__name__} {str(error)[:180]}"
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = invoke(items, name, plans)
        graph.replay()
        assert torch.equal(eager, y), f"{name}图与直接调用不同"
        stats[name] = precision(items, name, y, gold)
        assert stats[name]["rel_l2"] < 0.01, f"{name}精度不满足要求"
        graphs[name], buffers[name] = graph, y
    assert torch.equal(buffers["shared"], buffers["tmem"]), "相同指数时概率位置改变结果"
    return graphs, buffers, stats, skipped


def measure(graphs: dict, seed: int) -> dict:
    """背景：数微秒的调用受首次访问、时钟和顺序影响。
    前因：串行跑完一种实现再换下一种，可能令温度与实现混杂。
    过程：每轮用相同随机种子序列打乱顺序，单次事件区间内连续重放8次。
    后果：丢弃12轮预热，保留48轮逐次微秒与中位数。
    """
    rng = random.Random(seed)
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    order = list(graphs)
    times = {k: [] for k in order}
    for i in range(60):
        rng.shuffle(order)
        for name in order:
            graph = graphs[name]
            a.record()
            for _ in range(8):
                graph.replay()
            b.record()
            b.synchronize()
            if i >= 12:
                times[name].append(a.elapsed_time(b) * 125)
    return {k: dict(us=values, median_us=statistics.median(values)) for k, values in times.items()}

def inputs(source: str, folder: Path | None) -> tuple:
    """背景：合成头维实验与35B实测首层的分布不同。
    前因：不同批量的分片与舍入不能直接裁剪替代。
    过程：按来源独立加载真实QKV，或用固定种子在词优先布局生成对照。
    后果：每个形状单独记录摘要与逻辑步长。
    """
    if source.startswith("model"):
        assert folder is not None, "真实输入需要四卡采样目录"
        path = folder / f"qkv-{source[5:]}.safetensors"
        data = load_file(path)
        return tuple(data[k].cuda() for k in ("q", "k", "v"))
    torch.manual_seed(55)
    d = int(source)
    tensors = [torch.randn(64, 173, h, d, device="cuda", dtype=torch.bfloat16) for h in (4, 1, 1)]
    return tuple(x.transpose(1, 2) for x in tensors)  # [B,H,T,D | 64,4,173,256 | bf16 | 词优先]


def layout_check(items: tuple) -> dict:
    """背景：本机FA4的256维专用路径按连续步长重建布局。
    前因：转置视图末维仍连续，第一次编译时的拷贝未必会在缓存命中时重复。
    过程：保持原形状交替传入视图和显式连续副本，逐次对FP64记录相对误差。
    后果：只作为版本特定的诊断，不要求其他版本复现失败。正式候选每次保证连续。
    """
    from flash_attn.cute import interface
    root = Path(interface.__file__).parent
    names = ["interface.py", "sm100_hd256_2cta_fmha_forward.py"]
    hashes = {k: hashlib.sha256((root / k).read_bytes()).hexdigest() for k in names if (root / k).is_file()}
    args = [x.transpose(1, 2) for x in items]  # [B,T,H,D | 64,141,4,256 | bf16 | 原布局为头优先]
    assert not args[0].is_contiguous() and args[0].size(-1) == 256, "需要真实转置Q"
    gold, results = reference(*items), []
    for copy in (False, False, True, False, True):
        inputs_qkv = [x.contiguous() for x in args] if copy else args
        out = flash_attn_func(*inputs_qkv, causal=True)
        y = out[0] if isinstance(out, tuple) else out
        value = y.transpose(1, 2)  # [B,H,T,D | 64,4,141,256 | bf16 | 最后一维连续]
        stats = precision(items, "fa4", value, gold)
        results.append(dict(copy=copy, stats=stats))
        assert not copy or stats["rel_l2"] < 0.01, "连续副本也未通过精度检查"
    return dict(sources=hashes, calls=results, version=version("flash-attn-4"), q_stride=args[0].stride())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--model-input", type=Path)
    cli.add_argument("--seed", type=int, default=2026)
    cli.add_argument("--layout-check", action="store_true")
    cli.add_argument("--prepared", action="store_true", help="单列所有后端都已拿到词优先连续张量的上界")
    cli.add_argument("--profile", choices=("128", "256", "model64", "model8"))
    cli.add_argument("--kernels", choices=NAMES, nargs="+", default=["sdpa", "fa4", *CASES])
    args = cli.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 1 << 30)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    plans = {name: create(name) for name in CUSTOM}
    if args.layout_check:
        print(json.dumps(layout_check(inputs("model64", args.model_input)), allow_nan=False))
    elif args.profile:
        items = inputs(args.profile, args.model_input)
        baseline = F.scaled_dot_product_attention(*items, is_causal=True, enable_gqa=True)
        for name in args.kernels:
            out = invoke(items, name, plans)
            assert (out.float() - baseline.float()).norm() < 0.01 * baseline.float().norm(), "采集前精度不合格"
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for name in args.kernels:
            invoke(items, name, plans)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    else:
        folder = Path(tempfile.mkdtemp(prefix="attention-", dir=LAB / "runs"))
        print(folder, flush=True)
        report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                      fa4=version("flash-attn-4"), library=hashlib.sha256(LIB.read_bytes()).hexdigest(),
                      seed=args.seed, prepared=args.prepared, cases={})
        for source in (["128", "256", "model64", "model8"] if args.model_input else ["128", "256"]):
            items = inputs(source, args.model_input)
            if args.prepared:
                packed = [x.transpose(1, 2).contiguous() for x in items]  # [B,T,H,D | 64,141,4,256 | bf16 | 词优先]
                items = tuple(x.transpose(1, 2) for x in packed)  # [B,H,T,D | 64,4,141,256 | bf16 | 头内连续]
            graphs, buffers, stats, skipped = capture(items, plans)
            timing = measure(graphs, args.seed)
            digests = [hashlib.sha256(x.contiguous().cpu().float().numpy().tobytes()).hexdigest() for x in items]
            report["cases"][source] = dict(shape=list(items[0].shape), strides=[x.stride() for x in items],
                                           fp32_sha256=digests, timing=timing, stats=stats, skipped=skipped)
            (folder / "events.json").write_text(json.dumps(report, indent=2, allow_nan=False))
            print(source, {k: round(r["median_us"], 2) for k, r in timing.items()}, flush=True)
            for graph in graphs.values():
                graph.reset()
