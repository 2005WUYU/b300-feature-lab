"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/3步】
背景：每卡只接收本地专家的词，固定容量可能远大于有效行数。
前因：如果反向把未使用的尾行计入权重梯度，乘法可能引入非数。
过程：以相同设备偏移对比紧凑行与尾部含非数的容量行，空段遍布首中尾。
后果：检查两种投影的有效输出、输入梯度、全权重梯度与空专家。
"""
import json
import torch
import torch.nn.functional as F

LOCAL, TOP = 64, 8


def probe(tokens: int, used: int, k: int, n: int) -> dict:
    """背景：以11008词、22016本地行对照88064行容量。
    前因：仅污染前向输入不能检出反向误读上游梯度。
    过程：同时污染两者并对比紧凑计算，专家0与63始终为空。
    后果：有效结果逐元素核验，未选专家须严格全零。
    """
    cap = tokens * TOP
    ids = 1 + 2 * torch.randint(31, (used,), device="cuda")
    count = torch.bincount(ids, minlength=LOCAL)
    ends = count.cumsum(0, dtype=torch.int32)  # [E | 64 | int32 | 专家结束行]
    w = torch.randn(LOCAL, n, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    raw = torch.randn(cap, k, device="cuda", dtype=torch.bfloat16)  # [C,K | 88064,2048 | bf16 | 行主序]
    grad = torch.randn(cap, n, device="cuda", dtype=torch.bfloat16)  # [C,N | 88064,1024 | bf16 | 行主序]
    raw[used:] = grad[used:] = float("nan")
    ref = None
    for rows in (used, cap):
        x = raw[:rows].detach().requires_grad_()  # [R,K | 22016,2048 | bf16 | 有效区或容量区]
        wt = w.transpose(1, 2)  # [E,K,N | 64,2048,1024 | bf16 | K连续]
        y = F.grouped_mm(x, wt, offs=ends)
        dx, dw = torch.autograd.grad(y, (x, w), grad[:rows])
        if ref is None:
            ref = (y.detach(), dx, dw)
    error = [(a.float() - b.float()).abs().amax().item() for a, b in zip((y[:used], dx[:used], dw), ref)]
    empty = dw[count == 0].count_nonzero().item()
    result = dict(tokens=tokens, capacity=cap, used=used, k=k, n=n, max_abs=error, empty_nonzero=empty)
    print(json.dumps(result), flush=True)
    assert error == [0, 0, 0] and empty == 0, "尾部污染或空专家梯度异常"
    return result


if __name__ == "__main__":
    torch.manual_seed(2026)
    for t, valid in ((23, 37), (257, 519), (11008, 22016)):
        for inner, out in ((2048, 1024), (512, 2048)):
            probe(t, valid, inner, out)
