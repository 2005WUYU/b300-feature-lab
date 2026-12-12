"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：开发机不一定备有两套35B权重，仍需保护EP4路径的硬件与数值约束。
前因：只编译共享库无法发现多播尾部遗漏或切换路由后复用上轮专家行的问题。
过程：生成33行可复现探针，复制门控和输入，在四卡重放时将所有词临时指向同一组专家。
后果：触发三片空载和一片满载，共享专家此时恰好在空载片。结果只用于回归。
"""

from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from ablation import TP
from b300_ep import INNER, LOCAL, TOP, WIDTH, Shard, allocate, bind, local, reduce
from check_ep import check_reduce, check_top8, error, poison
from prepare_assets import LAB, check_storage
from profile_ep import audit


def synthetic(rank: int) -> tuple[torch.Tensor, Shard]:
    """背景：合成分片沿用真实专家的形状与精度。
    前因：路由矩阵必须相同，专家参数应区分卡号，满足两种独立性要求。
    过程：先生成共同输入和门控，再切换每卡的种子，模拟第3层的共享专家位置。
    后果：只在第3卡增加共享贡献，分片权重按行直接生成到本卡。
    """
    rng = torch.Generator(device="cuda").manual_seed(2026)
    x = torch.randn((33, WIDTH), dtype=torch.bfloat16, device="cuda", generator=rng)
    w = {"gate.weight": torch.randn((LOCAL * TP, WIDTH), dtype=x.dtype, device=x.device, generator=rng) / 64}
    rng.manual_seed(1024 + rank)
    shapes = {"experts.gate_up_proj": (LOCAL, INNER * 2, WIDTH), "experts.down_proj": (LOCAL, WIDTH, INNER)}
    if rank == 3:
        shapes.update({"shared_expert_gate.weight": (1, WIDTH), "shared_expert.gate_proj.weight": (INNER, WIDTH),
                       "shared_expert.up_proj.weight": (INNER, WIDTH), "shared_expert.down_proj.weight": (WIDTH, INNER)})
    for key, shape in shapes.items():
        w[key] = torch.randn(shape, dtype=x.dtype, device=x.device, generator=rng) / 64
    return x, Shard(rank, 3, w, {}, bind())


def replay(rank: int) -> dict:
    """背景：设备端门控切换时，整张图上的地址和维度保持不变。
    前因：全相等分数让256列中的前8列进入选择集合，此时3张卡没有命中行。
    过程：普通门控、翻转输入并清零门控、恢复三次重放，逐卡核对串行和侧流的局部和。
    后果：返回门控与跨卡归约的独立对照，恢复后应逐元素复现。
    """
    x, shard = synthetic(rank)
    info = dict(boundaries=poison(shard), top8=check_top8(x, shard))
    buf = allocate(x, shard, dist.group.WORLD)
    local(x, shard, "warp", buf.row)
    info["reduction"] = check_reduce(buf.row.clone(), buf)
    side, parallel = torch.cuda.Stream(), torch.empty_like(x)
    local(x, shard, "warp", parallel, side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        layout = local(x, shard, "warp", buf.row)
        serial = buf.row.clone()
        local(x, shard, "warp", parallel, side)
        reduce(buf, "mc4")
    gate = shard.weights["gate.weight"]
    saved = gate.clone()
    ref = torch.empty_like(x)
    bound = x.size(0) * TOP
    for i in range(3):
        if i:
            x.neg_()
        if i == 1:
            gate.zero_()
        else:
            gate.copy_(saved)
        native = local(x, shard, "torch", ref)
        total = ref.float()
        dist.all_reduce(total)
        graph.replay()
        assert torch.equal(serial, parallel), "侧流切换批次后结果不同"
        assert torch.equal(layout.ends, native.ends) and torch.equal(layout.inverse, native.inverse), "动态图行数或逆表不符"
        delta = error(buf.row, total.bfloat16())
        assert delta["relative_l2"] < 0.005, "换批后归约超出BF16误差限"
        if i == 0:
            first = buf.row.clone()
        elif i == 1:
            assert int(layout.ends[-1]) == (bound if rank == 0 else 0), "切换后未触发满片或空片"
        else:
            assert torch.equal(first, buf.row), "恢复门控后结果改变"
        info[i] = dict(rows=int(layout.ends[-1]), errors=delta)
    graph.reset()
    return info


if __name__ == "__main__":
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请通过run_local.sh启动且保留断言")
    folder = Path(os.environ["B300_KERNEL_DIR"])
    check_storage(folder, 1 << 20)
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
    try:
        assert dist.get_world_size() == TP and rank == dist.get_rank(), "需要单机4卡"
        if rank == 0:
            audit(folder)
        reports = [None] * TP
        dist.all_gather_object(reports, replay(rank))
        if rank == 0:
            print(json.dumps(reports, allow_nan=False))
    finally:
        dist.destroy_process_group()
