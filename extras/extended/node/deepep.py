"""Intra-node DeepEP BF16 token movement. Uniform or skewed rank distribution. No expert GEMM."""

import torch, torch.distributed as dist, os, sys, time, csv
from datetime import timedelta
from deep_ep import Buffer

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("gloo", timeout=timedelta(seconds=60))
N = dist.get_world_size()
torch.set_num_threads(1)
torch.manual_seed(719 + rank)
buf = Buffer(dist.group.WORLD, num_nvl_bytes=1024**3, num_rdma_bytes=0, explicitly_destroy=True)
w = csv.writer(sys.stdout)
if not rank:
    w.writerow(
        "ranks,tokens_per_rank,hidden,topk,pattern,operation,trial,reps,max_event_us,max_wall_us,total_copies,remote_B,errors".split(
            ","
        )
    )


def trial(kind, fn):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for j in range(3):
        out = fn()
    torch.cuda.synchronize()
    for i in range(11):
        dist.barrier()
        begin = time.perf_counter()
        start.record()
        for j in range(reps):
            out = fn()
        end.record()
        end.synchronize()
        wall = (time.perf_counter() - begin) * 1e6 / reps
        res = torch.tensor([1000.0 * start.elapsed_time(end) / reps, wall], dtype=torch.float64)
        dist.all_reduce(res, op=dist.ReduceOp.MAX)
        if not rank:
            w.writerow([N, m, h, k, pattern, kind, i, reps, *res.tolist(), *meta.tolist(), errors])
            sys.stdout.flush()
    return out


try:
    with torch.inference_mode():
        for m in [16, 128, 1024, 4096]:
            h = 4096
            k = 8
            ne = 256
            reps = 10 if m < 1024 else 4
            # Values in [-8,8]. Multiplied by at most eight copies, all sums are exact in BF16.
            x = torch.randint(-8, 9, (m, h), device="cuda", dtype=torch.int32).to(torch.bfloat16)
            for pattern in ["uniform", "rank0_bias"]:
                scores = torch.rand((m, ne), device="cuda")
                if pattern == "rank0_bias":
                    scores[:, : ne // N] += 0.09375
                idx = scores.topk(k, dim=1).indices.contiguous()
                wts = torch.full((m, k), 1.0 / k, device="cuda")
                nr, nd, exp, mask, _ = buf.get_dispatch_layout(idx, ne)
                dest = idx // (ne // N)
                expected = torch.zeros((m, N), dtype=torch.bool, device="cuda").scatter_(
                    1, dest, True
                )
                assert torch.equal(mask, expected)
                meta = torch.tensor(
                    [int(mask.sum()), int(mask.sum() - mask[:, rank].sum()) * 2 * h],
                    dtype=torch.int64,
                )
                dist.all_reduce(meta)

                def dispatch():
                    return buf.dispatch(
                        x,
                        num_tokens_per_rank=nr,
                        num_tokens_per_rdma_rank=nd,
                        num_tokens_per_expert=exp,
                        is_token_in_rank=mask,
                        topk_idx=idx,
                        topk_weights=wts,
                    )

                rx, _, _, cnt, handle, _ = dispatch()

                def combine():
                    return buf.combine(rx, handle)[0]

                def cached():
                    return buf.dispatch(x, handle=handle)[0]

                def both():
                    y = cached()
                    return buf.combine(y, handle)[0]

                truth = x * mask.sum(1, keepdim=True).to(x.dtype)
                err = (both() != truth).sum().item() + (combine() != truth).sum().item()
                err = torch.tensor(err)
                dist.all_reduce(err)
                errors = int(err)
                assert not errors, errors
                trial("layout", lambda: buf.get_dispatch_layout(idx, ne))
                trial("dispatch", dispatch)
                trial("dispatch_cached", cached)
                trial("combine", combine)
                check = trial("cached_pair", both)
                assert torch.equal(check, truth)
finally:
    buf.destroy()
    dist.destroy_process_group()
