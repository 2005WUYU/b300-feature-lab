"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：35B单卡首层64个路由专家在BF16下占384MiB，压缩为NVFP4后占108.00MiB，低于B300的126.50MiB统一L2。
前因：仅测单次图重放时延无法从硬件计数器直接区分L2驻留命中与HBM3e流量下降。
过程：加载真实Qwen3.5-35B-A3B-Base首层专家，以冷L2冲刷与暖L2多波复用两种模式执行BF16与NVFP4对照。
后果：支持单卡ABBA基准评测，并作为NCU目标输出纯净NVTX区间以采集L2命中率与DRAM读写字节。
"""
import argparse
import json
from pathlib import Path
import statistics
from safetensors import safe_open
import torch
import torch.nn.functional as F

from prepare_assets import LAB
from b300_ep_nvfp4 import INNER, L2_MIB, LOCAL, TOP, WIDTH, LayerNvfp4, grouped_gemv, pack_layer

PREFIX, MODEL_NAME, FLUSH_BYTES = "model.language_model.layers.0.mlp.", "Qwen3.5-35B-A3B-Base", 256 << 20


def load_layer0(model_dir: str | None, rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """背景：首层本地分片含256列路由器与64个路由专家上下投影。前因：单卡L2审计无需加载整模型。
    过程：定位权重目录并按索引切片加载首层本片到GPU连续显存。后果：返回384MiB路由权重与门控。"""
    assert 0 <= rank < 4, "EP4分片编号必须在0到3之间"
    dirs = [Path(model_dir)] if model_dir else [LAB / "models" / MODEL_NAME]
    folder = next((d for d in dirs if (d / "model.safetensors.index.json").is_file()), None)
    assert folder is not None, f"未找到{MODEL_NAME}模型目录"
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    specs = (("gate.weight", (256, WIDTH), False), ("experts.gate_up_proj", (LOCAL, 2 * INNER, WIDTH), True),
             ("experts.down_proj", (LOCAL, WIDTH, INNER), True))
    out = []
    for key, shape, sliced in specs:
        name = PREFIX + key
        with safe_open(folder / index[name], framework="pt", device="cpu") as f:
            t = f.get_slice(name)[rank * LOCAL:(rank + 1) * LOCAL] if sliced else f.get_tensor(name)
        assert t.dtype == torch.bfloat16 and t.shape == shape, f"首层张量{key}形状或精度错误"
        out.append(t.contiguous().cuda())
    return out[0], out[1], out[2]


def make_waves(gate: torch.Tensor, rank: int, tokens: int, count: int) -> list[tuple[torch.Tensor, torch.Tensor, int, int]]:
    """背景：多波驻留测试须每波更换独立激活，仅共享64个专家权重。前因：复用同激活会混入输入缓存命中。
    过程：生成count批BF16隐状态并经真实路由器生成派发行与64段ends。后果：返回每波张量与活跃专家数。"""
    assert tokens > 0 and count >= 2, "词数须为正且至少包含1波预热和1波测量"
    bounds, waves = torch.arange(LOCAL, dtype=torch.int32, device=gate.device), []
    for _ in range(count):
        x = torch.randn((tokens, WIDTH), dtype=torch.bfloat16, device=gate.device) * 0.5
        ids = F.linear(x, gate).softmax(-1, dtype=torch.float32).topk(TOP, dim=-1).indices
        flat = ids.flatten().int() - rank * LOCAL  # [A | 2048 | i32 | 本地专家偏移]
        keys, order = flat.masked_fill((flat < 0) | (flat >= LOCAL), LOCAL).sort(stable=True)
        ends = torch.searchsorted(keys, bounds, right=True, out_int32=True)
        host = [0] + ends.tolist()
        waves.append((x.index_select(0, order // TOP).contiguous(), ends, host[-1],
                      sum(host[i + 1] > host[i] for i in range(LOCAL))))
    return waves


def run_wave(mode: str, rows: torch.Tensor, ends: torch.Tensor, up_t: torch.Tensor, down_t: torch.Tensor,
             layer: LayerNvfp4, h_buf: torch.Tensor, o_buf: torch.Tensor) -> None:
    """背景：单波计算覆盖首层64专家完整上投影、门控激活与下投影。前因：基准与NCU须执行一致核与缓冲。
    过程：按mode分发至BF16分组乘或融合SiLU的NVFP4分组核。后果：零临时权重重排，便于硬件计数对比。"""
    if mode == "bf16":
        g, u = F.grouped_mm(rows, up_t, offs=ends).chunk(2, dim=1)  # [A,H | 2048,512 | bf16 | 门控与上投影]
        F.grouped_mm(F.silu(g) * u, down_t, offs=ends)
    else:
        grouped_gemv(rows, layer.gate_up, ends, layer.lib, fused_silu=True, out=h_buf)
        grouped_gemv(h_buf, layer.down, ends, layer.lib, fused_silu=False, out=o_buf)


@torch.no_grad()
def bench_l2(waves: list[tuple[torch.Tensor, torch.Tensor, int, int]], up_t: torch.Tensor, down_t: torch.Tensor,
             layer: LayerNvfp4, flush: torch.Tensor, iters: int) -> dict[str, float]:
    """背景：冷L2衡量单波HBM流量缩减，暖L2多波衡量108MiB驻留126.50MiB统一L2收益。前因：顺序测易受频偏干扰。
    过程：用256MiB冲刷清空L2，按ABBA交错测冷单波与暖多波CUDA事件中位数。后果：返回冷暖微秒与加速比。"""
    assert iters >= 4, "评测轮数至少为4以包含预热"
    cap = waves[0][0].size(0)
    h_buf = torch.empty((cap, INNER), dtype=torch.bfloat16, device=flush.device)
    o_buf = torch.empty((cap, WIDTH), dtype=torch.bfloat16, device=flush.device)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    cold, warm = {"bf16": [], "nvfp4": []}, {"bf16": [], "nvfp4": []}
    for step in range(iters):
        for tag, mode in enumerate(("bf16", "nvfp4", "nvfp4", "bf16")):
            flush.fill_((step * 4 + tag) & 0xff)
            e0.record(); run_wave(mode, waves[0][0], waves[0][1], up_t, down_t, layer, h_buf, o_buf); e1.record(); e1.synchronize()
            if step >= 2:
                cold[mode].append(1000.0 * e0.elapsed_time(e1))
            flush.fill_((step * 4 + tag + 17) & 0xff)
            run_wave(mode, waves[0][0], waves[0][1], up_t, down_t, layer, h_buf, o_buf)
            e0.record()
            for rows, ends, _, _ in waves[1:]:
                run_wave(mode, rows, ends, up_t, down_t, layer, h_buf, o_buf)
            e1.record(); e1.synchronize()
            if step >= 2:
                warm[mode].append(1000.0 * e0.elapsed_time(e1) / (len(waves) - 1))
    cb, cn = statistics.median(cold["bf16"]), statistics.median(cold["nvfp4"])
    wb, wn = statistics.median(warm["bf16"]), statistics.median(warm["nvfp4"])
    nv_mib = sum(t.nbytes for t in (layer.gate_up.fp4, layer.gate_up.sf, layer.gate_up.gain,
                                    layer.down.fp4, layer.down.sf, layer.down.gain)) / float(1 << 20)
    return dict(bf16_mib=384.0, nvfp4_mib=nv_mib, l2_mib=L2_MIB, l2_occupancy_pct=100.0 * nv_mib / L2_MIB,
                cold_bf16_us=cb, cold_nvfp4_us=cn, cold_speedup_x=cb / cn,
                warm_bf16_us=wb, warm_nvfp4_us=wn, warm_speedup_x=wb / wn)


@torch.no_grad()
def run_ncu_target(waves: list[tuple[torch.Tensor, torch.Tensor, int, int]], up_t: torch.Tensor, down_t: torch.Tensor,
                   layer: LayerNvfp4, flush: torch.Tensor, scope: str) -> None:
    """背景：NCU配--cache-control none与--profile-from-start off可保留跨核L2状态。前因：冲刷核混入区间会污染流量。
    过程：冲刷与暖机置于profiler外，仅在独立NVTX范围启停采集冷暖波。后果：产出4段纯净范围供NCU对比。"""
    assert scope in ("cold", "warm", "all"), "采集范围须为cold、warm或all"
    cap = waves[0][0].size(0)
    h_buf = torch.empty((cap, INNER), dtype=torch.bfloat16, device=flush.device)
    o_buf = torch.empty((cap, WIDTH), dtype=torch.bfloat16, device=flush.device)
    for idx, mode in enumerate(("bf16", "nvfp4")):
        for kind, seq in (("cold", waves[:1]), ("warm", waves[1:])):
            if scope not in (kind, "all"):
                continue
            flush.fill_(idx * 10 + (1 if kind == "cold" else 2))
            if kind == "warm":
                run_wave(mode, waves[0][0], waves[0][1], up_t, down_t, layer, h_buf, o_buf)
            torch.cuda.synchronize()
            torch.cuda.profiler.start(); torch.cuda.nvtx.range_push(f"{mode}_{kind}")
            for rows, ends, _, _ in seq:
                run_wave(mode, rows, ends, up_t, down_t, layer, h_buf, o_buf)
            torch.cuda.nvtx.range_pop(); torch.cuda.synchronize(); torch.cuda.profiler.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="B300单卡首层64专家L2驻留与DRAM流量NCU审计")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--waves", type=int, default=4)
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--profile-target", action="store_true")
    p.add_argument("--scope", choices=("cold", "warm", "all"), default="all")
    args = p.parse_args()
    torch.manual_seed(2026)
    gate, gate_up, down = load_layer0(args.model_dir, args.rank)
    layer = pack_layer(gate_up, down)
    up_t = gate_up.transpose(1, 2)  # [E,K,N | 64,2048,1024 | bf16 | 转置上投影]
    down_t = down.transpose(1, 2)  # [E,K,N | 64,512,2048 | bf16 | 转置下投影]
    waves = make_waves(gate, args.rank, args.tokens, args.waves + 1)
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    if args.profile_target:
        run_ncu_target(waves, up_t, down_t, layer, flush, args.scope)
    else:
        res = bench_l2(waves, up_t, down_t, layer, flush, args.iters)
        res["tokens"], res["waves"], res["active_experts"] = args.tokens, args.waves, [w[3] for w in waves]
        print(json.dumps(res, indent=2))
