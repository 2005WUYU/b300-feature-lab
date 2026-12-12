"""Single-layer, synthetic BF16 SwiGLU MLP and pointwise dispatch controls.
Run with CUDA_VISIBLE_DEVICES=6 python3 extras/torch_dispatch.py > torch_dispatch.csv
"""

import csv, sys, time
import torch
import torch.nn.functional as F

torch.manual_seed(342)
dev = torch.cuda.current_device()
stream = torch.cuda.Stream()
torch.cuda.set_stream(stream)
print(torch.__version__, torch.cuda.get_device_name(), file=sys.stderr)
writer = csv.writer(sys.stdout)
writer.writerow(
    [
        "op",
        "m",
        "n",
        "k",
        "mode",
        "trial",
        "reps",
        "cpu_submit_us",
        "device_event_us",
        "wall_us",
        "max_abs_diff_vs_eager",
        "finite",
    ]
)


def measure(op, fn, m, n, k, reps):
    for _ in range(8):
        ref = fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = fn()
    graph.replay()
    stream.synchronize()
    diff = (out.float() - ref.float()).abs().max().item()
    finite = torch.isfinite(out).all().item()
    if not finite or diff != 0:
        raise ValueError((op, diff, finite))
    for mode, call in [("eager", fn), ("graph", graph.replay)]:
        b = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        for r in range(-2, 15):
            b.record()
            t0 = time.perf_counter_ns()
            for _ in range(reps):
                call()
            t1 = time.perf_counter_ns()
            e.record()
            e.synchronize()
            t2 = time.perf_counter_ns()
            if r >= 0:
                writer.writerow(
                    [
                        op,
                        m,
                        n,
                        k,
                        mode,
                        r,
                        reps,
                        (t1 - t0) / 1e3 / reps,
                        b.elapsed_time(e) * 1e3 / reps,
                        (t2 - t0) / 1e3 / reps,
                        diff,
                        finite,
                    ]
                )
    sys.stdout.flush()


with torch.inference_mode():
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(256, **opts)
    y = torch.randn_like(x)
    measure("add_out", lambda: torch.add(x, x, out=y), 1, 256, 1, 512)
    k = 4096
    for n in [3072, 8192]:
        w1 = torch.randn(2 * n, k, **opts) * 0.01
        w2 = torch.randn(k, n, **opts) * 0.01
        for m in (1, 16, 128, 512, 2048):
            a = torch.randn(m, k, **opts)

            def layer():
                gate, up = F.linear(a, w1).chunk(2, dim=-1)
                return F.linear(F.silu(gate) * up, w2)

            measure("swiglu_mlp_bf16", layer, m, n, k, 50 if m <= 128 else 16)
