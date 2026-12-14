"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：35B单片包含40组专家和独立输出头，原始参数共17372518816字节。
前因：两套优化器同时常驻会改变峰值与缓存，再用随机分片可能漏掉对齐边界。
过程：从真实分片重置，按ABBA各自预热再计时，使用相同的合成梯度。
后果：全量比较两次独立初始化的主权重和导出结果，四卡另行检查复制参数。
"""
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

from ablation import MOE
from b300_mesh import SHARD_BYTES, check_replicas, load_mesh, load_parts
from b300_optim import HEAD, apply_wire, wire_adam
from b300_tp import REPLICATED, Weights
from b300_train import apply_master, optimizer_tp
from prepare_assets import LAB

RATE, PEAK = 2e-7, 7672.32


def single(folder: Path) -> tuple:
    """背景：单进程只需第0片。前因：无需初始化4卡通信。
    过程：按生产路径的模32余数和名字排序后拷入字节区。
    后果：本地形状和地址对齐同正式训练。
    """
    _, parts = load_parts(folder, 0)
    wire = torch.empty(SHARD_BYTES, dtype=torch.uint8, device="cuda")
    w, offset = {}, 0
    for name in sorted(parts, key=lambda k: (parts[k].nbytes % 32, k)):
        src = parts[name]
        span = wire[offset:offset+src.nbytes].view(src.dtype)  # [M | 134217728 | bf16或fp32 | 原址]
        w[name] = span.reshape(src.shape)  # [E,N,K | 64,1024,2048 | bf16 | 行主序]
        w[name].copy_(src.contiguous())
        offset += src.nbytes
    assert offset == SHARD_BYTES, "实际分片大小不符"
    return w, wire


def measure(w: Weights, grads: dict, group: dist.ProcessGroup, pair: dist.ProcessGroup,
            fast: bool, reference: list | None) -> tuple:
    """背景：每次预热两步再测6步，每个梯度可重复挂接。
    前因：旧优化器第一步惰性分配动量，不能混入稳态比较。
    过程：同步各卡后用事件包围完整更新，再以慢卡时间估算算法流量。
    后果：不含构造梯度与精度核对，包含范数检查和通信。
    """
    torch.cuda.reset_peak_memory_stats()
    if fast:
        masters = [v.detach().float().clone() if v.dtype == torch.float32 else v.detach().float() for v in w.values()]
        opt = wire_adam(w, masters, RATE, group.size())
    else:
        opt = optimizer_tp(w, RATE)
        masters = opt.param_groups[0]["params"]
    times, norms = [], []
    for _ in range(8):
        for name, p in w.items():
            if name != HEAD:
                # 旧路径对FP32原址求和，每步重新挂接独立副本防止反复乘4。
                p.grad = grads[name].clone() if p.dtype == torch.float32 else grads[name]
        dist.barrier()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        if fast:
            norm, _ = apply_wire(opt, group, pair, grads[HEAD])
        else:
            norm = apply_master(w, group, opt, grads[HEAD], pair)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        norms.append(norm)
    peak = torch.cuda.max_memory_allocated()
    duration = torch.tensor(times, device="cuda")
    dist.all_reduce(duration, op=dist.ReduceOp.MAX)
    ms = median(duration.tolist()[2:])
    # 背景：旧版每个BF16元素升精度6字节、范数4字节、更新28字节、写回6字节。
    # 前因：融合版仍需先读梯度做有限检查。
    # 过程：计入两次梯度读取和一份导出写，保守忽略小桶与通信附加流量。
    # 后果：有效带宽只代表载荷下界，非DRAM计数器。
    traffic = sum((30 if fast else 44)*p.numel() for k, p in w.items() if k != HEAD and p.dtype == torch.bfloat16)
    traffic += 34 * grads[HEAD].numel()
    speed = traffic / ms / 1e6
    assert speed <= PEAK, "有效带宽超理论上界"
    result = dict(fast=fast, times_ms=times, slowest_ms=duration.tolist(), median_ms=ms, grad_norm=norms,
                  bytes=traffic, gb_s=speed, sol_pct=100*speed/PEAK, peak_allocated=peak)
    if reference is not None:
        deltas, differences, wire_error = [], [], []
        for m, expected, p in zip(masters, reference, w.values(), strict=True):
            deltas.append((m - expected).abs().amax())
            differences.append(torch.count_nonzero(p != expected.to(p.dtype)))
            wire_error.append((p.float() - expected.to(p.dtype).float()).abs().amax())
        result.update(master_max=torch.stack(deltas).amax().item(), wire_diff=torch.stack(differences).sum().item(),
                      wire_max=torch.stack(wire_error).amax().item())
        assert result["master_max"] < 1e-6, "FP32主权重偏差超限"
    return result, masters if reference is None else None


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    group = pair = dist.group.WORLD
    try:
        model = LAB / "models" / Path(MOE).name
        if group.size() == 1:
            weights, wire = single(model)
        else:
            pairs = [dist.new_group([0, 1]), dist.new_group([2, 3])]
            pair = pairs[rank // 2]
            _, weights, wire, mesh = load_mesh(model, group)
            mesh.training, mesh.pair = True, pair
        initial = wire.clone()
        torch.manual_seed(2026 + rank)
        grads = {k: torch.randn_like(v, dtype=torch.float32 if k == HEAD else v.dtype).mul_(1e-5)
                 for k, v in weights.items()}
        for k, g in grads.items():
            if k == "norm.weight" or k.endswith(REPLICATED):
                dist.broadcast(g, 0)
        reference = None
        data = []
        for fast in (False, True, True, False):
            wire.copy_(initial)
            item, reference = measure(weights, grads, group, pair, fast, reference)
            if group.size() > 1:
                item["replicas"] = check_replicas(weights, mesh)
            data.append(item)
            if rank == 0:
                print(json.dumps(item), flush=True)
        if group.size() > 1:
            assert pair.size() == 2, "双KV组错误"
        output = Path(os.environ["V"]) / f"optim-{group.size()}-{rank}.json"
        output.write_text(json.dumps(data, indent=2, allow_nan=False))
    finally:
        dist.destroy_process_group()
