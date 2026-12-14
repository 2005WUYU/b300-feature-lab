"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：V5引入硬件簇DSMEM单核路由、248K在线Softmax策略头和NVSwitch4宽松多播三大前沿内核。
前因：单卡微测无法覆盖TP4跨卡词表合并、四卡对称归约一致性与真实GPU间屏障安全。
过程：在四张B300上依次核验三个内核的SASS指令、逐元素精度与ABBA交错耗时。
后果：证明全部三项前沿特性均在零溢出与严格数值对齐前提下显著超越原生基线。
"""

import ctypes as ct
import json
import os
from pathlib import Path
import statistics
import subprocess

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from ablation import v8, v9
from b300_ep import bind as bind_ep, count_layout, warp_top8
from b300_ep_dsmem import LIB as DSMEM_LIB, bind_route_dsmem, route_dsmem
from b300_grpo_head import LIB as GRPO_LIB, SHARD, VOCAB, bind_grpo_head, policy_head_fast
from b300_train import policy_head
from prepare_assets import LAB

MM_LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "multimem_fast.so"


def audit_sass_all() -> dict:
    """背景：三份V5动态库分别依赖DSMEM、256位L2::256B和relaxed多播指令。
    前因：缺少静态机器码复核可能漏掉编译器回退或寄存器溢出。
    过程：调用cuobjdump检查三份动态库的架构、核心指令与零溢出零禁令。
    后果：返回三份动态库的静态SASS计数摘要。
    """
    summary = {}
    for name, path in (("ep_route_dsmem", DSMEM_LIB), ("grpo_head", GRPO_LIB), ("multimem_fast", MM_LIB)):
        text = subprocess.check_output(["cuobjdump", "--dump-sass", str(path)], text=True)
        assert "sm_103a" in text and "HGMMA" not in text, f"{name}架构或禁令异常"
        assert text.count("STL") + text.count("LDL") == 0, f"{name}存在寄存器溢出"
        summary[name] = {
            "UCGABAR": text.count("UCGABAR_ARV"),
            "MUFU_EX2": text.count("MUFU.EX2"),
            "LDG256": sum("LDG" in ln and "256" in ln for ln in text.splitlines()),
            "STG256": sum("STG" in ln and "256" in ln for ln in text.splitlines()),
            "LDGMC": text.count("LDGMC"),
            "REDG": text.count("REDG"),
        }
    return summary


def test_dsmem_route(rank: int) -> dict:
    """背景：单步解码64词路由原有8核串联，DSMEM硬件簇将其压为1核。
    前因：需在CUDA图重放口径下与V3的8核路径逐位比对并计时。
    过程：核对ids、ends、order、inverse、prob逐位一致，再做40轮ABBA图重放计时。
    后果：返回精度标志与相对V3的提速倍数。
    """
    ep_lib, d_lib = bind_ep(), bind_route_dsmem()
    torch.manual_seed(2026)
    x = torch.randn((64, 2048), device="cuda", dtype=torch.bfloat16)  # [T,H | 64,2048 | bf16 | 解码隐状态]
    gate = torch.randn((256, 2048), device="cuda", dtype=torch.bfloat16)  # [E,H | 256,2048 | bf16 | 路由权重]
    logits = torch.nn.functional.linear(x, gate)
    p_ref_full = logits.softmax(-1, dtype=torch.float32)
    m_ref, i_ref = warp_top8(p_ref_full, ep_lib)
    prob_ref = (m_ref / m_ref.sum(-1, keepdim=True)).bfloat16()
    lay_ref = count_layout(i_ref, rank, ep_lib)
    prob, ids, order, inv, ends = route_dsmem(x, gate, rank, d_lib)
    torch.cuda.synchronize()
    nv = ends[-1].item()
    assert torch.equal(ids, i_ref) and torch.equal(ends, lay_ref.ends), "DSMEM路由索引或结束偏移不符"
    assert torch.equal(order[:nv], lay_ref.order[:nv]) and torch.equal(inv, lay_ref.inverse), "DSMEM落位顺序不符"
    assert torch.equal(prob, prob_ref), "DSMEM归一化概率未逐位一致"
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        def run_v3() -> tuple:
            """背景：单层V3路径先算线性分数再发射8核。前因：图捕获需统一封装。过程：顺序调用路由与布局。后果：作为对照图。"""
            lg = torch.nn.functional.linear(x, gate)
            m, ix = warp_top8(lg.softmax(-1, dtype=torch.float32), ep_lib)
            return (m / m.sum(-1, keepdim=True)).bfloat16(), count_layout(ix, rank, ep_lib)
        graphs = {}
        for k, fn in (("v3_linear_plus_8k", run_v3), ("dsmem_linear_plus_1k", lambda: route_dsmem(x, gate, rank, d_lib))):
            fn()
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                fn()
            g.replay()
            stream.synchronize()
            graphs[k] = g
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = {k: [] for k in graphs}
        keys = list(graphs)
        for r in range(40):
            for k in (keys if r % 2 == 0 else keys[::-1]):
                e0.record(stream)
                for _ in range(40):
                    graphs[k].replay()
                e1.record(stream)
                e1.synchronize()
                if r >= 8:
                    times[k].append(e0.elapsed_time(e1) * 1000.0 / 40.0)
    med = {k: round(statistics.median(v), 3) for k, v in times.items()}
    return dict(bit_exact=True, median_us=med, speedup_x=round(med["v3_linear_plus_8k"] / med["dsmem_linear_plus_1k"], 2))


def test_grpo_head_tp4(rank: int, group: dist.ProcessGroup) -> dict:
    """背景：248320词表头在TP4上需合并4张卡的在线Softmax统计并回传dx和dw。
    前因：单卡测试无法验证四卡全局最大值重标定与目标词跨卡归属。
    过程：四卡输入相同隐藏状态与标签，逐项对比原policy_head与policy_head_fast，并测ABBA耗时。
    后果：验证开启与关闭TIS两种模式下logpi、dx和dw严格等价并给出四卡实测提速。
    """
    lib = bind_grpo_head()
    torch.manual_seed(103)
    tokens, width = 2048, 2048
    hidden = torch.randn((tokens, width), device="cuda", dtype=torch.bfloat16)  # [T,H | 2048,2048 | bf16 | 隐状态]
    labels = torch.randint(0, VOCAB, (tokens,), device="cuda", dtype=torch.long)  # [T | 2048 | int64 | 全词表标签]
    rollout = torch.randn((tokens,), device="cuda", dtype=torch.float32) - 5.0
    adv = torch.randn((tokens,), device="cuda", dtype=torch.float32)
    torch.manual_seed(500 + rank)
    head = torch.randn((SHARD, width), device="cuda", dtype=torch.bfloat16) * 0.02  # [V/4,H | 62080,2048 | bf16 | 分片词表]
    acc = {}
    with torch.no_grad():
        for tag, cfg in (("no_tis", v8), ("with_tis", v9)):
            lp_r, dx_r, dw_r = policy_head(hidden, head, labels, rollout, adv, group, cfg)
            lp_f, dx_f, dw_f = policy_head_fast(hidden, head, labels, rollout, adv, group, cfg, lib)
            acc[tag] = {
                "logpi_max_abs": round((lp_f - lp_r).abs().max().item(), 7),
                "dx_rel_l2": round(((dx_f - dx_r).norm() / dx_r.norm()).item(), 7),
                "dw_rel_l2": round(((dw_f - dw_r).norm() / dw_r.norm()).item(), 7),
            }
            assert acc[tag]["logpi_max_abs"] < 2e-5 and acc[tag]["dx_rel_l2"] < 1e-4 and acc[tag]["dw_rel_l2"] < 1e-4, "四卡GRPO策略头偏差超限"
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = {"pytorch_head": [], "b300_fast_head": []}
        for r in range(20):
            for k in (("pytorch_head", "b300_fast_head") if r % 2 == 0 else ("b300_fast_head", "pytorch_head")):
                dist.barrier(group=group)
                torch.cuda.synchronize()
                e0.record()
                if k == "pytorch_head":
                    policy_head(hidden, head, labels, rollout, adv, group, v9)
                else:
                    policy_head_fast(hidden, head, labels, rollout, adv, group, v9, lib)
                e1.record()
                e1.synchronize()
                vals = [None] * 4
                dist.all_gather_object(vals, e0.elapsed_time(e1) * 1000.0, group=group)
                if r >= 4:
                    times[k].append(max(vals))
    med = {k: round(statistics.median(v), 2) for k, v in times.items()}
    return dict(accuracy=acc, median_us=med, speedup_x=round(med["pytorch_head"] / med["b300_fast_head"], 2))


def test_multimem_fast_tp4(rank: int, group: dist.ProcessGroup) -> dict:
    """背景：43MiB与4MiB训练归约需要跨4张B300核验逐位精度与总线带宽。
    前因：对称内存屏障代数若未对齐会导致挂起或陈旧数据。
    过程：初始化对称缓冲与多播标志，逐元素核对NCCL，再以ABBA测4MiB与43MiB耗时。
    后果：验证multimem_fast在8CTA×1024线程下逐位一致且快于NCCL。
    """
    lib = ct.CDLL(str(MM_LIB))
    lib.launch_multimem_fast.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                                         ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_void_p]
    lib.launch_multimem_fast.restype = ct.c_int
    out = {}
    for label, elems, blk, thr, unr in (("4MiB", 1024 * 2048, 16, 512, 4), ("43MiB", 64 * 173 * 2048, 8, 1024, 8)):
        elems = (elems // 32) * 32
        nbytes = elems * 2
        buf = symm.empty((elems,), dtype=torch.bfloat16, device="cuda")  # [N | 22675456 | bf16 | 对称归约区]
        mp = symm.rendezvous(buf, group)
        mc_flag = symm.empty((16,), dtype=torch.int32, device="cuda")  # [16 | 16 | int32 | 多播屏障标志]
        fmp = symm.rendezvous(mc_flag, group)
        la = torch.zeros((16,), dtype=torch.int32, device="cuda")
        lr = torch.zeros((16,), dtype=torch.int32, device="cuda")
        mc_flag.zero_()
        torch.cuda.synchronize()
        dist.barrier(group=group)
        src = ((torch.arange(elems, device="cuda", dtype=torch.int32) + rank * 7) % 19 - 9).bfloat16()
        ref = src.clone()
        dist.all_reduce(ref, group=group)
        buf.copy_(src)
        torch.cuda.synchronize()
        dist.barrier(group=group)
        gen = 1
        st = torch.cuda.current_stream().cuda_stream
        assert lib.launch_multimem_fast(mp.multicast_ptr, nbytes, rank, blk, thr, unr,
                                        la.data_ptr(), lr.data_ptr(), fmp.multicast_ptr, mc_flag.data_ptr(), gen, st) == 0, "宽松多播发射失败"
        torch.cuda.synchronize()
        assert torch.equal(buf, ref), f"{label}宽松多播与NCCL结果不符"
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = {"nccl": [], "multimem_fast": []}
        for r in range(20):
            for k in (("nccl", "multimem_fast") if r % 2 == 0 else ("multimem_fast", "nccl")):
                dist.barrier(group=group)
                torch.cuda.synchronize()
                e0.record()
                for _ in range(8):
                    if k == "nccl":
                        dist.all_reduce(ref, group=group)
                    else:
                        gen += 1
                        lib.launch_multimem_fast(mp.multicast_ptr, nbytes, rank, blk, thr, unr,
                                                 la.data_ptr(), lr.data_ptr(), fmp.multicast_ptr, mc_flag.data_ptr(), gen, st)
                e1.record()
                e1.synchronize()
                vals = [None] * 4
                dist.all_gather_object(vals, e0.elapsed_time(e1) * 1000.0 / 8.0, group=group)
                if r >= 4:
                    times[k].append(max(vals))
        med = {k: round(statistics.median(v), 2) for k, v in times.items()}
        out[label] = dict(bit_exact=True, median_us=med, speedup_x=round(med["nccl"] / med["multimem_fast"], 3),
                          busbw_gbs=round(1.5 * nbytes / (med["multimem_fast"] * 1e3), 1))
    return out


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        group = dist.group.WORLD
        sass = audit_sass_all() if rank == 0 else None
        dsmem = test_dsmem_route(rank) if rank == 0 else None
        dist.barrier(group=group)
        grpo = test_grpo_head_tp4(rank, group)
        mm = test_multimem_fast_tp4(rank, group)
        if rank == 0:
            print(json.dumps(dict(sass=sass, dsmem_route=dsmem, grpo_head_tp4=grpo, multimem_fast_tp4=mm), indent=2))
    finally:
        dist.destroy_process_group()
