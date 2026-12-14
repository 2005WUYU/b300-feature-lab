"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：35B单步解码FullAttention在64批、4Q头、1KV头与256容量下长期受限于未融合SDPA。
前因：仅测单次急切启动会混入主机开销并遗漏动态position在CUDA图重放中的边界行为。
过程：逐位置核对原位KV写回与输出误差，再用10层冷缓存CUDA图做对称ABBA时延对照。
后果：同时输出单CTA与分片KV的精度、图安全性和每层微秒耗时，便于B300选型。
"""

import json
from statistics import median

import torch
import torch.nn.functional as F

from b300_decode_attn import DecodeAttn, create, decode_attn

BATCH, HEADS, CAPACITY, DIM = 64, 4, 256, 256
POSITIONS = (0, 1, 7, 8, 63, 141, 159, 172, 255)
LAYERS, REPEATS, ROUNDS = 10, 3, 6


def reference_decode(q: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor,
                     projected: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                     position: torch.Tensor) -> torch.Tensor:
    """背景：对照路径需与b300_infer.py中full_attention的单步解码分支保持数学一致。
    前因：任意改动掩码广播、头维转置或门控切分顺序都会使误差对照失真。
    过程：原位执行index_copy_更新KV缓存，按位置生成因果掩码跑SDPA并乘交错输出门。
    后果：返回[B,1,H*256]连续BF16结果作为单CTA与分片KV的真值基线。
    """
    batch, num_heads, _, dim = q.shape
    capacity = k_cache.size(2)
    k_cache.index_copy_(2, position, k_new)
    v_cache.index_copy_(2, position, v_new)
    mask = torch.arange(capacity, device=q.device) <= position
    mask_4d = mask.view(1, 1, 1, capacity)  # [B,H,Q,T | 1,1,1,256 | bool | 广播掩码]
    attn = F.scaled_dot_product_attention(q, k_cache, v_cache, attn_mask=mask_4d, is_causal=False, enable_gqa=True)
    output = attn.transpose(1, 2)  # [B,T,N,D | 64,1,4,256 | bf16 | 头内连续]
    per_head = projected.view(batch, 1, num_heads, dim * 2)  # [B,T,N,2D | 64,1,4,512 | bf16 | 末维连续]
    _, gate = per_head.chunk(2, dim=-1)
    weighted = output * gate.sigmoid()
    return weighted.reshape(batch, 1, num_heads * dim)  # [B,T,ND | 64,1,1024 | bf16 | 行主序]


def check_accuracy(plans: dict[str, DecodeAttn]) -> dict[str, dict[str, dict[str, float]]]:
    """背景：解码步长横跨单Tile残片与整Tile满容量，需覆盖全部边界条件。
    前因：仅验证单一序列长度会掩盖空分片跳过、尾Tile掩码或原位写回竞态。
    过程：在9个典型position上逐一比对KV缓存逐比特一致性和输出最大绝对与相对L2误差。
    后果：若任一模式误差越界或缓存不一致立即断言失败，返回各位置误差字典。
    """
    report: dict[str, dict[str, dict[str, float]]] = {name: {} for name in plans}
    for pos_val in POSITIONS:
        q = torch.randn((BATCH, HEADS, 1, DIM), dtype=torch.bfloat16, device="cuda")
        k_new = torch.randn((BATCH, 1, 1, DIM), dtype=torch.bfloat16, device="cuda")
        v_new = torch.randn((BATCH, 1, 1, DIM), dtype=torch.bfloat16, device="cuda")
        proj = torch.randn((BATCH, 1, HEADS * DIM * 2), dtype=torch.bfloat16, device="cuda")
        kc_base = torch.randn((BATCH, 1, CAPACITY, DIM), dtype=torch.bfloat16, device="cuda")
        vc_base = torch.randn((BATCH, 1, CAPACITY, DIM), dtype=torch.bfloat16, device="cuda")
        pos = torch.tensor([pos_val], dtype=torch.int64, device="cuda")
        kc_ref, vc_ref = kc_base.clone(), vc_base.clone()
        ref = reference_decode(q, k_new, v_new, proj, kc_ref, vc_ref, pos)
        for name, plan in plans.items():
            kc, vc = kc_base.clone(), vc_base.clone()
            got = decode_attn(q, k_new, v_new, proj, kc, vc, pos, plan)
            assert torch.equal(kc, kc_ref) and torch.equal(vc, vc_ref), f"{name}在pos={pos_val}处KV缓存更新不一致"
            diff = got.float() - ref.float()
            max_abs = diff.abs().max().item()
            rel_l2 = (diff.norm() / ref.float().norm().clamp_min(1e-8)).item()
            assert max_abs < 1e-2 and rel_l2 < 2e-3, f"{name}在pos={pos_val}精度超标"
            report[name][str(pos_val)] = {"max_abs": max_abs, "rel_l2": rel_l2}
    return report


def verify_graph_position(plans: dict[str, DecodeAttn]) -> None:
    """背景：CUDA图只捕获固定设备指针，解码期间仅原地修改position张量值。
    前因：若内核或封装在捕获时读取主机标量，重放修改position后会继续读旧长度。
    过程：在pos=63时捕获各模式计算图，原地改写pos=172并重放，与真值比对。
    后果：验证全部模式均为设备端动态读取position且图重放结果精确。
    """
    stream = torch.cuda.current_stream()
    q = torch.randn((BATCH, HEADS, 1, DIM), dtype=torch.bfloat16, device="cuda")
    k_new = torch.randn((BATCH, 1, 1, DIM), dtype=torch.bfloat16, device="cuda")
    v_new = torch.randn((BATCH, 1, 1, DIM), dtype=torch.bfloat16, device="cuda")
    proj = torch.randn((BATCH, 1, HEADS * DIM * 2), dtype=torch.bfloat16, device="cuda")
    kc_base = torch.randn((BATCH, 1, CAPACITY, DIM), dtype=torch.bfloat16, device="cuda")
    vc_base = torch.randn((BATCH, 1, CAPACITY, DIM), dtype=torch.bfloat16, device="cuda")
    for name, plan in plans.items():
        kc, vc = kc_base.clone(), vc_base.clone()
        pos = torch.tensor([63], dtype=torch.int64, device="cuda")
        out = torch.empty((BATCH, 1, HEADS * DIM), dtype=torch.bfloat16, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            decode_attn(q, k_new, v_new, proj, kc, vc, pos, plan, out)
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            decode_attn(q, k_new, v_new, proj, kc, vc, pos, plan, out)
        kc.copy_(kc_base)
        vc.copy_(vc_base)
        pos.fill_(172)
        graph.replay()
        torch.cuda.synchronize()
        kc_ref, vc_ref = kc_base.clone(), vc_base.clone()
        ref = reference_decode(q, k_new, v_new, proj, kc_ref, vc_ref, pos)
        assert torch.equal(kc, kc_ref) and torch.equal(vc, vc_ref), "图重放写入位置错误"
        diff = out.float() - ref.float()
        rel_l2 = (diff.norm() / ref.float().norm().clamp_min(1e-8)).item()
        assert diff.abs().max().item() < 1e-2 and rel_l2 < 2e-3, f"{name}图重放动态position误差超标"


def benchmark_abba(plans: dict[str, DecodeAttn]) -> dict[str, dict[str, float]]:
    """背景：B300频率与缓存热态会随时间漂移，单层重放也会使KV常驻L2掩盖HBM带宽。
    前因：单向对比或单层计时会将温升降频与L2命中误判为内核加速收益。
    过程：捕获10层独立KV缓存的CUDA图，按对称ABBA序列交替重放基线、单CTA与分片KV。
    后果：输出各position下每层微秒中位数与相对基线的加速比。
    """
    stream = torch.cuda.current_stream()
    q = torch.randn((BATCH, HEADS, 1, DIM), dtype=torch.bfloat16, device="cuda")
    k_new = torch.randn((BATCH, 1, 1, DIM), dtype=torch.bfloat16, device="cuda")
    v_new = torch.randn((BATCH, 1, 1, DIM), dtype=torch.bfloat16, device="cuda")
    proj = torch.randn((BATCH, 1, HEADS * DIM * 2), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((BATCH, 1, HEADS * DIM), dtype=torch.bfloat16, device="cuda")
    caches = [(torch.randn((BATCH, 1, CAPACITY, DIM), dtype=torch.bfloat16, device="cuda"),
               torch.randn((BATCH, 1, CAPACITY, DIM), dtype=torch.bfloat16, device="cuda")) for _ in range(LAYERS)]
    position = torch.tensor([POSITIONS[0]], dtype=torch.int64, device="cuda")
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    for name in ("ref", *plans):
        plan = None if name == "ref" else plans[name]
        graph = torch.cuda.CUDAGraph()
        for capture in (False, True):
            ctx = torch.cuda.graph(graph, stream=stream) if capture else torch.cuda.stream(stream)
            with ctx:
                for _ in range(REPEATS):
                    for kc, vc in caches:
                        if plan is None:
                            reference_decode(q, k_new, v_new, proj, kc, vc, position)
                        else:
                            decode_attn(q, k_new, v_new, proj, kc, vc, position, plan, out)
            if not capture:
                stream.synchronize()
        graphs[name] = graph
    order = (*graphs, *reversed(graphs))
    results: dict[str, dict[str, float]] = {}
    for pos_val in POSITIONS:
        position.fill_(pos_val)
        times: dict[str, list[float]] = {k: [] for k in graphs}
        for _ in range(ROUNDS):
            for name in order:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(stream):
                    start.record(stream)
                    graphs[name].replay()
                    end.record(stream)
                end.synchronize()
                times[name].append(start.elapsed_time(end) * 1000.0 / (LAYERS * REPEATS))
        med = {k: round(median(v), 3) for k, v in times.items()}
        med["speedup_single"] = round(med["ref"] / med["single"], 2)
        med["speedup_split4"] = round(med["ref"] / med["split4"], 2)
        results[str(pos_val)] = dict(medians=med, samples=times)
    return results


def main() -> None:
    """背景：完整验证需同时覆盖数值正确性、CUDA图重放安全性与冷缓存ABBA微秒时延。
    前因：仅跑基准不验精度会放过静默错误，仅验精度无法判断单CTA与分片KV优劣。
    过程：关闭梯度后创建单CTA与分片KV计划，依次执行精度、图安全与ABBA基准并打印JSON。
    后果：单条命令即可产出可复现的结构化报告供V2-A选型使用。
    """
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(2026)
    with torch.no_grad():
        valid = {}
        for name in ("single", "split2", "split4", "split8"):
            plan = create(name, BATCH, HEADS)
            assert plan is not None, "解码计划未加载"
            valid[name] = plan
        acc = check_accuracy(valid)
        verify_graph_position(valid)
        bench = benchmark_abba(valid)
    print(json.dumps({"batch": BATCH, "heads": HEADS, "capacity": CAPACITY, "accuracy": acc, "us_per_layer": bench}, indent=2))


if __name__ == "__main__":
    main()
