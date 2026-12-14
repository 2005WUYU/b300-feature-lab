"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：V3阶段使用硬件反量化NVFP4分组核替代35B解码中的BF16路由专家乘法。
前因：在接入四卡端到端链路前，需单卡核验精确数值精度、尾行隔离与图重放耗时。
过程：加载真实Qwen3.5-35B-A3B-Base首层分片，核对FP32反量化与BF16参考，并在多词数下做ABBA图计时。
后果：给出精确误差指标、融合一致率、量化耗时估算与ABBA加速比，供主引擎集成决策。
"""

import argparse
import json
from pathlib import Path
import statistics

from safetensors import safe_open
import torch
import torch.nn.functional as F

from prepare_assets import LAB
from b300_ep_nvfp4 import INNER, LAYERS, LOCAL, TOP, WIDTH, LayerNvfp4, QuantWeight
from b300_ep_nvfp4 import grouped_gemv, ipc_budget, pack_layer

PREFIX, MODEL_NAME = "model.language_model.layers.0.mlp.", "Qwen3.5-35B-A3B-Base"


def load_layer0(explicit: str | None, rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """背景：首层包含256列路由器以及每卡64个路由专家的上投影和下投影。
    前因：加载整模型会占用过多显存，硬编码路径在不同挂载环境下会失效。
    过程：按候选目录定位索引，切片读取首层本卡64个专家与门控权重至GPU。
    后果：返回连续且32字节对齐的gate、gate_up与down三个BF16张量。
    """
    assert 0 <= rank < 4, "仅支持EP4分片编号0到3"
    dirs = [Path(explicit)] if explicit else [LAB / "models" / MODEL_NAME]
    folder = next((d for d in dirs if (d / "model.safetensors.index.json").is_file()), None)
    assert folder is not None, f"未找到{MODEL_NAME}权重目录"
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    specs = (("gate.weight", (256, WIDTH), False), ("experts.gate_up_proj", (LOCAL, 2 * INNER, WIDTH), True),
             ("experts.down_proj", (LOCAL, WIDTH, INNER), True))
    out = []
    for key, shape, sliced in specs:
        name = PREFIX + key
        with safe_open(folder / index[name], framework="pt", device="cpu") as f:
            t = f.get_slice(name)[rank * LOCAL:(rank + 1) * LOCAL] if sliced else f.get_tensor(name)
        assert t.dtype == torch.bfloat16 and t.shape == shape, f"{key}形状或精度异常"
        out.append(t.contiguous().cuda())
    return out[0], out[1], out[2]


def route_batch(x: torch.Tensor, gate: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """背景：真实路由器对每个词选出Top8专家并按本地编号稳定分组。
    前因：人工均匀分布无法反映真实解码中的空专家和负载偏斜。
    过程：用首层门控权重计算Top8并稳定排序，生成有效派发行与64段结束偏移。
    后果：返回派发行[cap,2048]、设备端ends[64]和当前有效行数。
    """
    ids = F.linear(x, gate).softmax(-1, dtype=torch.float32).topk(TOP, dim=-1).indices
    flat = ids.flatten().int() - rank * LOCAL  # [A | 512 | i32 | 本地专家偏移]
    mask = (flat < 0) | (flat >= LOCAL)
    keys, order = flat.masked_fill(mask, LOCAL).sort(stable=True)
    ends = torch.searchsorted(keys, torch.arange(LOCAL, dtype=torch.int32, device=x.device), right=True, out_int32=True)
    return x.index_select(0, order // TOP).contiguous(), ends, int(ends[-1].item())


def dequant_fp32(qw: QuantWeight) -> torch.Tensor:
    """背景：硬件核直接按E2M1、非负E4M3刻度及每专家FP32增益反量化。
    前因：只对比BF16结果无法区分NVFP4量化误差与核实现错误。
    过程：按查表解包低高四位，乘以每16元素E4M3刻度与专家增益还原FP32权重。
    后果：输出[E,N,K]精确FP32反量化参考，用于逐项核对核函数正确性。
    """
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                       device=qw.fp4.device, dtype=torch.float32)
    pair = torch.stack((lut[(qw.fp4 & 0x0f).long()], lut[(qw.fp4 >> 4).long()]), dim=-1)
    blocks = pair.reshape(qw.fp4.size(0), qw.n, qw.k // 16, 16)  # [E,N,G,16 | 64,1024,128,16 | f32 | 解包权重块]
    sf = qw.sf.view(torch.float8_e4m3fn).float()  # [E,N,G | 64,1024,128 | f8 | 线性块刻度]
    return (blocks * sf[:, :, :, None] * qw.gain[:, None, None, None]).reshape(qw.fp4.size(0), qw.n, qw.k)  # [E,N,K | 64,1024,2048 | f32 | 还原权重]


def verify_layer(rows: torch.Tensor, ends: torch.Tensor, active: int,
                 gate_up: torch.Tensor, down: torch.Tensor, layer: LayerNvfp4) -> dict[str, float]:
    """背景：需同时验证反量化算术正确、融合门控位一致、尾行NaN隔离与BF16偏差。
    前因：任意字节序错位或空专家越界都会在图重放时静默污染结果。
    过程：构造精确FP32反量化参考核对未融合、融合与下投影，再核验尾行隔离与BF16分组乘。
    后果：全部断言通过后返回相对L2、最大绝对差与余弦相似度摘要。
    """
    up_w, down_w = dequant_fp32(layer.gate_up), dequant_fp32(layer.down)
    up_ref = torch.empty((active, 2 * INNER), dtype=torch.float32, device=rows.device)
    down_ref = torch.empty((active, WIDTH), dtype=torch.float32, device=rows.device)
    host_ends = [0] + ends.tolist()
    up_out = grouped_gemv(rows, layer.gate_up, ends, layer.lib, fused_silu=False)
    fused_out = grouped_gemv(rows, layer.gate_up, ends, layer.lib, fused_silu=True)
    down_out = grouped_gemv(fused_out, layer.down, ends, layer.lib, fused_silu=False)
    for e in range(LOCAL):
        s, t = host_ends[e], host_ends[e + 1]
        if s < t:
            up_ref[s:t], down_ref[s:t] = rows[s:t].float() @ up_w[e].T, fused_out[s:t].float() @ down_w[e].T
    up_rel = ((up_out[:active].float() - up_ref).norm() / up_ref.norm().clamp_min(1e-20)).item()
    down_rel = ((down_out[:active].float() - down_ref).norm() / down_ref.norm().clamp_min(1e-20)).item()
    assert up_rel < 5e-3 and down_rel < 5e-3, f"反量化参考误差超限up={up_rel:.4g},down={down_rel:.4g}"
    g_part, u_part = up_out[:active].chunk(2, dim=1)  # [R,H | 128,512 | bf16 | 有效行门控与值]
    assert torch.equal(fused_out[:active], F.silu(g_part) * u_part), "融合SiLU与分步BF16激活不完全一致"
    poisoned = rows.clone()
    poisoned[active:] = float("nan")
    safe_y = grouped_gemv(grouped_gemv(poisoned, layer.gate_up, ends, layer.lib, fused_silu=True),
                          layer.down, ends, layer.lib, fused_silu=False)
    assert torch.isfinite(safe_y[:active]).all().item() and torch.equal(safe_y[:active], down_out[:active]), "尾部NaN污染有效行"
    up_t = gate_up.transpose(1, 2)  # [E,K,N | 64,2048,1024 | bf16 | 原生上投影]
    down_t = down.transpose(1, 2)  # [E,K,N | 64,512,2048 | bf16 | 原生下投影]
    bf_g, bf_u = F.grouped_mm(rows, up_t, offs=ends)[:active].chunk(2, dim=1)  # [R,H | 128,512 | bf16 | 原生有效行]
    bf_h = torch.zeros((rows.size(0), INNER), dtype=torch.bfloat16, device=rows.device)
    bf_h[:active] = F.silu(bf_g) * bf_u
    bf_y, nv_y = F.grouped_mm(bf_h, down_t, offs=ends)[:active].float(), down_out[:active].float()
    bf_rel = ((nv_y - bf_y).norm() / bf_y.norm().clamp_min(1e-20)).item()
    cos = ((nv_y * bf_y).sum() / (nv_y.norm() * bf_y.norm()).clamp_min(1e-20)).item()
    return dict(active_rows=active, active_experts=sum(host_ends[i + 1] > host_ends[i] for i in range(LOCAL)),
                dequant_up_rel_l2=up_rel, dequant_down_rel_l2=down_rel, fused_bit_exact=True, nan_tail_isolated=True,
                bf16_rel_l2=bf_rel, bf16_cosine=cos, bf16_max_abs=(nv_y - bf_y).abs().max().item())


def bench_abba(rows: torch.Tensor, ends: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor,
               layer: LayerNvfp4, reps: int, flush: torch.Tensor) -> dict[str, float]:
    """背景：单层NVFP4仅108MiB会落入L2，需同时测温热L2与冷L2流式图耗时。
    前因：仅测连续重放无法反映40层串联流过HBM的真实加速比。
    过程：捕获多步与单步CUDA图，分别执行温热ABBA与清256MiB冷L2交错ABBA，并单测量化图。
    后果：返回温热/冷L2中位微秒、加速比及40层量化毫秒估算。
    """
    up_t = gate_up.transpose(1, 2)  # [E,K,N | 64,2048,1024 | bf16 | 计时上投影]
    down_t = down.transpose(1, 2)  # [E,K,N | 64,512,2048 | bf16 | 计时下投影]
    h_buf = torch.empty((rows.size(0), INNER), dtype=torch.bfloat16, device=rows.device)
    o_buf = torch.empty((rows.size(0), WIDTH), dtype=torch.bfloat16, device=rows.device)
    def run_bf16() -> torch.Tensor:
        """背景：BF16对照。前因：含上下投影与激活。过程：顺序调用原生算子。后果：输出路由行。"""
        g, u = F.grouped_mm(rows, up_t, offs=ends).chunk(2, dim=1)  # [A,H | 512,512 | bf16 | 计时门控切分]
        return F.grouped_mm(F.silu(g) * u, down_t, offs=ends)
    def run_nvfp4() -> torch.Tensor:
        """背景：NVFP4融合路径。前因：复测固定缓冲。过程：调用融合上投影与下投影。后果：输出路由行。"""
        grouped_gemv(rows, layer.gate_up, ends, layer.lib, fused_silu=True, out=h_buf)
        return grouped_gemv(h_buf, layer.down, ends, layer.lib, fused_silu=False, out=o_buf)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        run_bf16(); run_nvfp4(); pack_layer(gate_up, down, out=layer)
    stream.synchronize()
    ga, gb, g1a, g1b, gq = (torch.cuda.CUDAGraph() for _ in range(5))
    jobs = ((ga, run_bf16, reps), (gb, run_nvfp4, reps), (g1a, run_bf16, 1),
            (g1b, run_nvfp4, 1), (gq, lambda: pack_layer(gate_up, down, out=layer), 4))
    for g, fn, n in jobs:
        with torch.cuda.graph(g, stream=stream):
            for _ in range(n): fn()
    sa, sb, ca, cb, sq = [], [], [], [], []
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        for step in range(32):
            for tag, graph in (("a", ga), ("b", gb), ("b", gb), ("a", ga)):
                e0.record(stream); graph.replay(); e1.record(stream); e1.synchronize()
                if step >= 12: (sa if tag == "a" else sb).append(1000.0 * e0.elapsed_time(e1) / reps)
            for tag, graph in (("a", g1a), ("b", g1b), ("b", g1b), ("a", g1a)):
                flush.fill_(step & 255); e0.record(stream); graph.replay(); e1.record(stream); e1.synchronize()
                if step >= 12: (ca if tag == "a" else cb).append(1000.0 * e0.elapsed_time(e1))
            e0.record(stream); gq.replay(); e1.record(stream); e1.synchronize()
            if step >= 12: sq.append(1000.0 * e0.elapsed_time(e1) / 4)
    bw, nw, bc, nc, q_us = map(statistics.median, (sa, sb, ca, cb, sq))
    return dict(warm_bf16_us=bw, warm_nvfp4_us=nw, warm_speedup_x=bw / nw, cold_bf16_us=bc,
                cold_nvfp4_us=nc, cold_speedup_x=bc / nc, quant_layer_us=q_us, quant_40layers_ms=q_us * LAYERS / 1000.0)


@torch.no_grad()
def verify_tiles(layer: LayerNvfp4) -> dict:
    """背景：同一专家可能覆盖8块解码行，块边界也可能落在另一专家的首行。
    前因：仅测均匀输入无法发现二分查找的偏移错误、空段误写和重复发射。
    过程：两种静态容量各捕获一次，重放全空、满载和错位长尾，把长段拆成单片独立复算。
    后果：逐位核验有效区的融合激活和下投影，并核对NaN尾行没有被改写。
    """
    cases = [[0]*LOCAL, [64]*8+[0]*56, [0,1,7,8,9,0,15,16,17,31,32,33,63]+[0]*50+[64]]
    result = {}
    for cap, tile in ((512,8),(4096,32)):
        x = torch.empty((cap,WIDTH),device="cuda",dtype=torch.bfloat16)
        h = x.new_empty((cap,INNER))
        y = torch.empty_like(x)
        ends = torch.zeros(LOCAL,dtype=torch.int32,device=x.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            grouped_gemv(x,layer.gate_up,ends,layer.lib,True,h)
            grouped_gemv(h,layer.down,ends,layer.lib,False,y)
        for counts in cases:
            active = sum(counts)
            x.fill_(float("nan"))
            x[:active].normal_(0,0.5)
            ends.copy_(ends.new_tensor(counts).cumsum(0,dtype=torch.int32))
            h.fill_(float("nan"))
            y.fill_(float("nan"))
            graph.replay()
            assert torch.isnan(h[active:]).all() and torch.isnan(y[active:]).all(), "无效行被覆盖"
            start = 0
            for expert, length in enumerate(counts):
                for offset in range(0,length,tile):
                    n = min(tile,length-offset)
                    bound = ends.new_zeros(LOCAL)
                    bound[expert:] = n
                    part = x[start:start+n]  # [M,K | 8,2048 | bf16 | 单片行连续]
                    ref = grouped_gemv(part,layer.gate_up,bound,layer.lib,True)
                    dst = grouped_gemv(ref,layer.down,bound,layer.lib)
                    assert torch.equal(h[start:start+n],ref) and torch.equal(y[start:start+n],dst), "热门专家片段计算不同"
                    start += n
            assert start == active, "片段覆盖不完整"
        result[str(tile)] = [sum(c) for c in cases]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="单卡验证与ABBA评测35B路由专家NVFP4解码")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(2026)
    gate, gate_up, down = load_layer0(args.model_dir, args.rank)
    layer = pack_layer(gate_up, down)
    flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    x64 = torch.randn((64, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
    x512 = torch.randn((512, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5
    r64, e64, a64 = route_batch(x64, gate, args.rank)
    r512, e512, a512 = route_batch(x512, gate, args.rank)
    report = dict(ipc=ipc_budget(), verify_t64=verify_layer(r64, e64, a64, gate_up, down, layer),
                  verify_t512=verify_layer(r512, e512, a512, gate_up, down, layer), bench={})
    for tokens, reps, pre in ((64, 32, (r64, e64, a64)), (512, 16, (r512, e512, a512)), (2048, 8, None)):
        rows, ends, active = pre if pre else route_batch(torch.randn((tokens, WIDTH), dtype=torch.bfloat16, device="cuda") * 0.5, gate, args.rank)
        res = bench_abba(rows, ends, gate_up, down, layer, reps, flush)
        res["active_rows"] = active
        report["bench"][f"T{tokens}"] = res
    report["skew_active"] = verify_tiles(layer)
    print(json.dumps(report, indent=2, allow_nan=False))
