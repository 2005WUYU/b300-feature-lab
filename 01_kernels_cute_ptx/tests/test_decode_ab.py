"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：64个词的原生双投影需要两次矩阵乘。
前因：单层反复读取相同权重会忽略层间切换，错误的常驻权重也可能通过测试。
过程：使用30层独立输入捕获图，改变第一层权重再交替计时。
后果：记录每个策略的原始微秒值、相对误差与逐位差异。
"""
import json
from statistics import median
import torch
import torch.nn.functional as F
from b300_decode_ab import bind_ab, project_ab

LAYERS, BATCH, WIDTH = 30, 64, 2048


def run(name: str) -> list:
    """背景：两次线性投影的真值与合并输出都要保留。
    前因：拼接成16列后直接切片不会产生要求的连续输出。
    过程：另设预拼权重的合并矩阵乘，并计入两次连续化。
    后果：三组输出均能送入同一个下游门控。
    """
    results = []
    for x, w in inputs:
        if name == "native":
            a, b = F.linear(x, w[:8]), F.linear(x, w[8:])
        elif name == "joined":
            y = F.linear(x, w)  # [B,T,2H | 64,1,16 | bf16 | 两个门左右排列]
            a, b = y[:, :, :8].contiguous(), y[:, :, 8:].contiguous()
        else:
            a, b = project_ab(x, w[:8], w[8:], lib)
        results.extend((a, b))
    return results


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    torch.manual_seed(2026)
    lib = bind_ab()
    inputs = [(torch.randn(BATCH, 1, WIDTH, device="cuda").bfloat16(),
               (torch.randn(16, WIDTH, device="cuda") * 0.02).bfloat16()) for _ in range(LAYERS)]
    plans, buffers, report = {}, {}, {}
    for key in ("native", "joined", "custom"):
        run(key)
        plans[key] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(plans[key], stream=torch.cuda.current_stream()):
            buffers[key] = run(key)
    inputs[0][1].neg_()
    for graph in plans.values():
        graph.replay()
    ref = torch.stack(run("native")).float()  # [L,B,T,H | 60,64,1,8 | fp32 | 每层两个门]
    for key, values in buffers.items():
        diff = torch.stack(values).float() - ref
        relative = (diff.norm()/ref.norm()).item()
        assert relative < 0.001, "小投影误差超限"
        report[key] = dict(max_abs=diff.abs().max().item(), rel_l2=relative,
                           different=diff.count_nonzero().item(), samples=[])
    for r in range(23):
        for key in (*plans, *reversed(plans)):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            plans[key].replay()
            b.record()
            b.synchronize()
            if r >= 3:
                report[key]["samples"].append(a.elapsed_time(b)*1000/LAYERS)
    for row in report.values():
        row["median_us"] = median(row["samples"])
    print(json.dumps(report, allow_nan=False))
