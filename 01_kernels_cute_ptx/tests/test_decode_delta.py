"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：原位DeltaNet解码核将门控、递推、状态写回与带SiLU的RMSNorm合并为单次发射。
前因：缺少与b300_infer原生FLA路径的逐项数值核对，或重复命中L2的基准都会误判收益。
过程：先在单卡校验batch为1与64的数值误差，再用30层独立状态做CUDA图ABBA交错计时。
后果：同时给出输出与状态的最大绝对误差、相对L2误差、单层微秒时延与HBM3e带宽占比。
"""

import argparse
import json
import statistics

from causal_conv1d import causal_conv1d_update
from fla.modules.fused_norm_gate import rms_norm_gated
from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
import torch
import torch.nn.functional as F

from b300_fusion import Fusion, create as fused, gates
from b300_decode_delta import MODES, create, decode_delta

EPS = 1e-6
LAYERS = 30
SOL_GBPS = 6100.0


def reference_delta(
    qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor,
    a_log: torch.Tensor, z: torch.Tensor, norm_w: torch.Tensor, state: torch.Tensor, fusion: Fusion | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """背景：b300_infer的decode路径依次拆分QKV、复制QK头、调用FLA递推、复制状态并做门控归一化。
    前因：对照实现必须严格复现原引擎的精度转换点与设备复制，才能准确衡量数值与时延。
    过程：按b300_infer逐行执行原生BF16门控、fused_recurrent递推、state原位复制与rms_norm_gated。
    后果：返回1024维BF16输出与更新后的FP32状态，供精度验收和ABBA基准作为基线。
    """
    batch = qkv.shape[0]
    q, k, v = qkv.split((512, 512, 1024), dim=-1)  # [B,T,K或V | 64,1,512或1024 | bf16 | 三段视图]
    q = q.reshape(batch, 1, 4, 128)  # [B,T,Hk,D | 64,1,4,128 | bf16 | 头维连续]
    k = k.reshape(batch, 1, 4, 128)  # [B,T,Hk,D | 64,1,4,128 | bf16 | 头维连续]
    v = v.reshape(batch, 1, 8, 128)  # [B,T,Hv,D | 64,1,8,128 | bf16 | 头维连续]
    if fusion is None:
        q, k = q.repeat_interleave(2, dim=2), k.repeat_interleave(2, dim=2)  # [B,T,N,D | 64,1,8,128 | bf16 | 相邻头成对复制]
        beta = b.sigmoid()  # [B,T,N | 64,1,8 | bf16 | 头连续]
        g = -a_log.exp() * F.softplus(a.float() + dt_bias)  # [B,T,N | 64,1,8 | fp32 | 头连续]
    else:
        q, k, g, beta = gates(qkv, a, b, dt_bias, a_log, fusion)
    raw_out, next_state = fused_recurrent_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=state,
        output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    state.copy_(next_state)
    flat_out = raw_out.reshape(-1, 128)  # [BH,D | 512,128 | bf16 | 行主序]
    flat_z = z.reshape(-1, 128)  # [BH,D | 512,128 | bf16 | 行主序]
    gated = rms_norm_gated(flat_out, flat_z, norm_w, None, activation="silu", eps=EPS)
    return gated.reshape(batch, 1, 1024), state  # [B,T,V | 64,1,1024 | bf16 | 末维连续]


def make_inputs(batch: int, seed: int) -> tuple:
    """背景：单步解码输入涵盖BF16激活、头级衰减参数、FP32归一化权重与32MiB状态。
    前因：全零或极端方差输入可能掩盖L2归一化、指数衰减或门控缩放缺陷。
    过程：固定随机种子在当前CUDA设备生成符合物理尺度的BF16与FP32连续张量。
    后果：每次测试与基准共享可复现的初始分布，且全部地址天然满足向量对齐。
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    qkv = (torch.randn(batch, 1, 2048, generator=gen, device="cuda") * 0.5).bfloat16()
    a = (torch.randn(batch, 1, 8, generator=gen, device="cuda") * 0.5).bfloat16()
    b = (torch.randn(batch, 1, 8, generator=gen, device="cuda") * 0.5).bfloat16()
    dt_bias = (torch.randn(8, generator=gen, device="cuda") * 0.5).bfloat16()
    a_log = torch.randn(8, generator=gen, device="cuda") * 0.5 - 1.0
    z = (torch.randn(batch, 1, 1024, generator=gen, device="cuda") * 0.5).bfloat16()
    norm_w = 1.0 + torch.randn(128, generator=gen, device="cuda") * 0.1
    state = torch.randn(batch, 8, 128, 128, generator=gen, device="cuda") * 0.1
    return qkv, a, b, dt_bias, a_log, z, norm_w, state


def layout(batch: int) -> dict:
    """背景：解码卷积的输入和输出都要转置。前因：仅检查合成连续张量会漏掉实际步长。
    过程：执行一次宽度为4的真实卷积更新，检查转置后的末维连续性与地址。
    后果：无需调用连续化复制即可作为融合核的输入。
    """
    x = torch.zeros((batch, 1, 2048), device="cuda", dtype=torch.bfloat16)  # [B,T,D | 64,1,2048 | bf16 | 连续]
    channels = x.transpose(1, 2)  # [B,D,T | 64,2048,1 | bf16 | 通道连续]
    history = x.new_zeros((batch, 2048, 3))  # [B,D,L | 64,2048,3 | bf16 | 三步历史连续]
    kernel = x.new_zeros((2048, 4))  # [D,L | 2048,4 | bf16 | 末维连续]
    y = causal_conv1d_update(channels, history, kernel, activation="silu")
    rows = y.transpose(1, 2)  # [B,T,D | 64,1,2048 | bf16 | 直接使用通道连续的视图]
    assert rows.is_contiguous() and rows.data_ptr() % 8 == 0, "卷积输出不满足递推读取要求"
    return dict(shape=list(rows.shape), stride=list(rows.stride()), mod32=rows.data_ptr()%32)


def check_accuracy(batch: int, mode: str, fusion: Fusion | None) -> dict:
    """背景：原位核同时修改FP32状态并输出门控归一化后的BF16向量。
    前因：仅核对输出会漏掉状态写入偏移，多步解码时误差会持续累积。
    过程：在独立状态副本上分别运行FLA参考路径与自研核，断言输出与状态误差及地址不变。
    后果：最大绝对误差低于2e-3且相对L2误差低于1e-3方可通过验收。
    """
    plan = create(mode)
    qkv, a, b, dt_bias, a_log, z, norm_w, state0 = make_inputs(batch, 2026 + batch)
    ref_out, ref_state = reference_delta(qkv, a, b, dt_bias, a_log, z, norm_w, state0.clone(), fusion)
    act_state = state0.clone()
    ptr_before = act_state.data_ptr()
    act_out = decode_delta(qkv, a, b, dt_bias, a_log, z, norm_w, act_state, plan)
    assert act_state.data_ptr() == ptr_before, "状态张量未严格原位更新"
    out_diff, state_diff = act_out.float() - ref_out.float(), act_state - ref_state
    assert torch.isfinite(out_diff).all().item() and torch.isfinite(state_diff).all().item(), "结果出现非有限值"
    metrics = dict(
        batch=batch, mode=mode,
        out_max=out_diff.abs().amax().item(),
        out_l2=(out_diff.norm() / ref_out.float().norm()).item(),
        state_max=state_diff.abs().amax().item(),
        state_l2=(state_diff.norm() / ref_state.norm()).item(),
    )
    assert metrics["out_max"] < 2e-3 and metrics["out_l2"] < 1e-3, f"输出误差超限{metrics}"
    assert metrics["state_max"] < 2e-3 and metrics["state_l2"] < 1e-3, f"状态误差超限{metrics}"
    return metrics


def bench_abba(batch: int, layers: int, rounds: int, fusion: Fusion | None) -> dict:
    """背景：单层32MiB状态可完全驻留B300的L2缓存，30层共960MiB超过L2容量。
    前因：热L2微基准会严重高估带宽，顺序计时也会受频率漂移与热节流干扰。
    过程：为30层分配独立状态与输入，捕获FLA参考与自研核CUDA图，按ABBA顺序交错计时。
    后果：输出单层中位微秒、930次调用投影毫秒、按状态读写字节计算的等效带宽与相对参考加速比。
    """
    slots = [make_inputs(batch, 4000 + i) for i in range(layers)]
    init_states = [s[7].clone() for s in slots]
    outs = [torch.empty_like(slots[0][5]) for _ in range(layers)]
    plans = {m: create(m) for m in MODES}
    names = ("ref", *MODES)
    graphs = {}
    for name in names:
        for i in range(layers):
            slots[i][7].copy_(init_states[i])
        reference_delta(*slots[0], fusion) if name == "ref" else decode_delta(*slots[0], plans[name], outs[0])
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for i in range(layers):
                reference_delta(*slots[i], fusion) if name == "ref" else decode_delta(*slots[i], plans[name], outs[i])
        graphs[name] = graph
    order = ("ref", "warp16", "warp8", "warp8", "warp16", "ref")
    records: dict[str, list[float]] = {n: [] for n in names}
    for r in range(rounds + 3):
        for name in order:
            for i in range(layers):
                slots[i][7].copy_(init_states[i])
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
            graphs[name].replay()
            t1.record()
            torch.cuda.synchronize()
            if r >= 3:
                records[name].append(t0.elapsed_time(t1) * 1000.0 / layers)
    for graph in graphs.values():
        graph.reset()
    bytes_per_layer = batch * 8 * 128 * 128 * 4 * 2
    ref_med = statistics.median(records["ref"])
    summary = {}
    for name in names:
        med = statistics.median(records[name])
        gbps = bytes_per_layer / (med * 1e3)
        summary[name] = dict(
            median_us=round(med, 3), mean_us=round(statistics.mean(records[name]), 3),
            proj_930_ms=round(med * 0.93, 3), hbm_gbps=round(gbps, 1),
            sol_pct=round(gbps / SOL_GBPS * 100.0, 1), speedup=round(ref_med / med, 2),
        )
    return dict(medians=summary, samples=records)


def main() -> None:
    """背景：本脚本在GPU空闲后于单卡独立运行，验收精度与CUDA图端到端吞吐。
    前因：命令行开关允许只跑精度或自定义层数与轮次，避免在长任务中硬编码参数。
    过程：初始化无梯度推理与独立CUDA流，先后执行数值核对与ABBA图基准并打印JSON。
    后果：任一精度或对齐异常立即中止，通过后输出完整可归档的对比指标。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--v1", action="store_true", help="以V1的融合门控为基线")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    torch.cuda.set_stream(torch.cuda.Stream())
    fusion = fused("all") if args.v1 else None
    accuracy = [check_accuracy(b, m, fusion) for m in MODES for b in (1, args.batch)]
    result: dict = dict(accuracy=accuracy, v1=args.v1, layout=layout(args.batch))
    if not args.skip_bench:
        result["bench"] = bench_abba(args.batch, args.layers, args.rounds, fusion)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
