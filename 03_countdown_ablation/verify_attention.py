"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：相同输出形状无法证明概率位置、指数指令和因果边界正确。
前因：只看BF16输出会混入第二级矩阵乘的舍入，掩盖指数误差。
过程：核对机器码和全部分块边界，用FP64重算分数、逐项概率及最终输出。
后果：诊断实例的最终输出须与计时实例逐位相同，额外检查未来词隔离和非法输入。
"""

import hashlib
import json
import math
import os
import re
import subprocess

import torch
import torch.nn.functional as F

from b300_attention import CASES, LIB, attend, create
from prepare_assets import LAB

LENGTHS = (2, 127, 128, 129, 141, 173, 192, 193, 255, 256)


def instructions() -> list:
    """背景：不同模板均含两次张量核乘法，函数总数无法区分A操作数。
    前因：只在整个库中搜索一次指令会把诊断实例误当成正式路径。
    过程：逐个解析模板维度和布尔值，检查发射次数、TMEM源、指数及访存。
    后果：24个正式实例及18个诊断实例须各自符合物理开关。
    """
    output = subprocess.check_output(["cuobjdump", "--dump-sass", str(LIB)], text=True)
    data, seen = [], set()
    pattern = r"_Z9attentionILi(\d+)ELi(\d+)ELb(\d)ELi(\d)ELb(\d)EE"
    for block in output.split("Function : ")[1:]:
        entry = re.match(pattern, block)
        if not entry:
            continue
        d, n, resident, exp_mode, probe = map(int, entry.groups())
        name = "ex2_bf16x2" if exp_mode == 2 else "ex2" if exp_mode == 1 else "tmem" if resident else "shared"
        assert d in (128, 256) and n in (128, 192, 256) and (resident or not (exp_mode or probe)), "实例错误"
        seen.add((d, n, name, probe))
        ops = {x: block.count(x) for x in ("UTCHMMA ", "UTCHMMA tmem[", "UTMALDG.4D", "LDTM.x16",
                                           "STTM.x8", "MUFU.EX2 ", "MUFU.EX2.BF16x2", "FFMA", "STG.E.ENL2.256", "STG.")}
        assert ops["UTCHMMA "] == (d + n) // 16 and ops["UTCHMMA tmem["] == resident * n // 16, "矩阵乘来源或次数错误"
        assert ops["UTMALDG.4D"] == 3 * d // 64 and ops["LDTM.x16"], "TMA或TMEM读取缺失"
        assert bool(ops["STTM.x8"]) == resident, "驻留实现错误"
        assert bool(ops["MUFU.EX2 "]) == (exp_mode == 1) and bool(ops["MUFU.EX2.BF16x2"]) == (exp_mode == 2), "指数指令错误"
        assert exp_mode > 0 or ops["FFMA"] > 0, "缺少指数多项式"
        assert probe or ops["STG."] == ops["STG.E.ENL2.256"] > 0, "计时路径有额外全局写"
        data.append(dict(dim=d, cols=n, mode=name, probe=probe, ops=ops))
    assert len(data) == len(seen) == 42, "注意力模板不完整"
    return data


def reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """背景：输入本身已是BF16，参考应从完全相同的离散值开始。
    前因：SDPA后端的累加与舍入不能作为指数误差的高精度真值。
    过程：按组展开KV，使用FP64矩阵乘、三角掩码与完整行Softmax。
    后果：分别返回未量化的概率与双精度输出。
    """
    groups = q.size(1) // k.size(1)
    keys = k.double().repeat_interleave(groups, dim=1)
    values = v.double().repeat_interleave(groups, dim=1)
    scores = q.double() @ keys.transpose(-2, -1)  # [B,H,T,T | 64,4,173,173 | fp64 | 最后一维为键]
    mask = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).triu(1)
    p = torch.softmax(scores.masked_fill_(mask, -torch.inf) / math.sqrt(q.size(-1)), -1)
    return p, p @ values


def precision(items: tuple, name: str, out: torch.Tensor, ref: tuple) -> dict:
    """背景：分子在送给第二级乘法前转BF16，而行和保留FP32。
    前因：指数、分子舍入和输出舍入会产生不同层次的误差。
    过程：按同一归约的倒数恢复概率，核对因果零、行和及诊断实例的最终输出。
    后果：分别报告概率最大误差、平均绝对误差、分子舍入后和最终结果的偏差。
    """
    p, y = ref
    diff = out.double() - y
    assert torch.isfinite(diff).all(), "注意力输出非有限"
    result = dict(max_abs=diff.abs().max().item(), rel_l2=(diff.norm() / y.norm()).item())
    if name in ("tmem", "ex2", "ex2_bf16x2"):
        b, h, t, _ = out.shape
        raw = torch.full((b, h, (t + 127) // 128 * 128, 257), torch.nan, device=out.device, dtype=torch.float32)
        checked = attend(*items, create(name), raw)
        assert torch.equal(checked, out), "读回概率改变了最终输出"
        numer, inv = raw[:, :, :t, :t], raw[:, :, :t, 256:]
        actual = numer.double() * inv.double()
        assert torch.count_nonzero(actual.triu(1)).item() == 0 and actual.min() >= 0, "非因果或概率小于零"
        error = (actual - p).abs()
        packed = numer.bfloat16().double() * inv.double()
        result.update(p_max=error.max().item(), p_mean=error.mean().item(), p_bf16_max=(packed - p).abs().max().item(),
                      row_sum_max=(actual.sum(-1) - 1).abs().max().item())
        assert result["row_sum_max"] < 1e-6, "概率归约异常"
    return result

def boundary(dim: int, length: int, compact: bool) -> dict:
    """背景：第129和193个词跨分块，实际Q可能是融合头布局或隔行切片。
    前因：满块检查抓不到偏移错误、无效行、KV头错配或未来词泄漏。
    过程：两种布局分别使用一个与两个KV头，替换后半段键值并检查前缀。
    后果：保留逐例FP64误差，首行只应取对应头的第一个值。
    """
    sizes = (4, 1, 1) if compact else (4, 2, 2)
    batch = []
    for heads in sizes:
        x = torch.randn(2, heads, length, dim, device="cuda", dtype=torch.bfloat16)
        if not compact:
            padded = torch.empty(2, length, heads, 2 * dim, device="cuda", dtype=torch.bfloat16)
            x = padded[..., :dim].transpose(1, 2).copy_(x)  # [B,H,T,D | 2,4,173,256 | bf16 | 相邻头间隔512]
        batch.append(x)
    q, k, v = batch
    gold = reference(q, k, v)
    native = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    results = {"sdpa": precision(tuple(batch), "sdpa", native, gold)}
    mid = length // 2
    alt_k, alt_v = k.clone(), v.clone()
    alt_k[:, :, mid:] += 32
    alt_v[:, :, mid:] -= 16
    for name in (*CASES, "ex2_bf16x2"):
        plan = create(name)
        out = attend(q, k, v, plan)
        changed = attend(q, alt_k, alt_v, plan)
        assert torch.equal(out[:, :, :mid], changed[:, :, :mid]), "未来输入影响了过去"
        assert torch.equal(out[:, :, 0], v[:, :, 0].repeat_interleave(4 // sizes[1], 1)), "首行或分组异常"
        if name == "shared":
            baseline = out
        if name == "tmem":
            assert torch.equal(out, baseline), "概率搬移改变结果"
        stats = precision(tuple(batch), name, out, gold)
        assert stats["rel_l2"] < 0.005, "输出误差过大"
        if "p_max" in stats:
            limit = 1e-5 if name == "ex2" else 0.004 if name == "ex2_bf16x2" else 0.0003
            assert stats["p_max"] < limit, "概率误差过大"
        results[name] = stats
    return dict(dim=dim, length=length, compact=compact, stats=results)


def invalid() -> int:
    """背景：未对齐地址、过长或单词序列都不在专用核的定义域内。
    前因：推理入口被误用于训练会丢失梯度。
    过程：分别构造非法布局、分组、诊断缓冲和梯度上下文。
    后果：每次必须在启动前被拒绝。
    """
    q = torch.zeros(1, 4, 257, 256, device="cuda", dtype=torch.bfloat16)
    k = q[:, :1]
    plan = create("ex2")
    x, y = q[:, :, :5], k[:, :, :5]
    bad = [(q, k, k), (x[:, :, :1], y[:, :, :1], y[:, :, :1]), (x.float(), y, y), (x, y, y[:, :, :4]),
           (x[:, :3], x[:, :2], x[:, :2]), (x[..., 1:129], y[..., :128], y[..., :128]), (x, y, y, y)]
    for index, case in enumerate([*bad, (x, y, y)]):
        try:
            with torch.set_grad_enabled(index == len(bad)):
                attend(*case[:3], plan, case[3] if len(case) > 3 else None)
        except AssertionError:
            continue
        raise AssertionError("非法调用被接受")
    return len(bad) + 1


if __name__ == "__main__":
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(2026)
    torch.set_grad_enabled(False)
    report = dict(library=hashlib.sha256(LIB.read_bytes()).hexdigest(), sass=instructions(), rejected=invalid())
    report["checks"] = [boundary(d, t, compact) for d in (128, 256) for t in LENGTHS for compact in (True, False)]
    print(json.dumps(report, allow_nan=False))
