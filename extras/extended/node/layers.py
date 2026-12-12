"""Measured isolated component costs vs held-out execution of intact decoder layers.
Reference implementations from the installed Transformers. No serving engine or external downloads.
"""

import sys, time, csv, torch, json, gc, os
from pathlib import Path
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Config,
    Qwen3DecoderLayer,
    Qwen3RotaryEmbedding,
)
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Config,
    DeepseekV3DecoderLayer,
    DeepseekV3RotaryEmbedding,
)
from transformers import __version__ as tfver

D = Path(sys.argv[1])
gpu = os.environ["CUDA_VISIBLE_DEVICES"]
torch.cuda.set_device(0)
torch.manual_seed(526)
torch.set_num_threads(1)
dt = torch.bfloat16
print(
    "GPU",
    gpu,
    "torch",
    torch.__version__,
    "transformers",
    tfver,
    torch.cuda.get_device_properties(0),
    file=sys.stderr,
)
dst = csv.writer(sys.stdout)
dst.writerow(
    "gpu,layer,seq,op,trial,reps,event_us,wall_us,host_submit_us,check_abs_diff,finite".split(",")
)
stream = torch.cuda.Stream()


def sync():
    stream.synchronize()


def bench(name, n, key, fn, reps, diff=0.0, runs=11):
    for _ in range(3):
        result = fn()
    sync()
    assert result.isfinite().all().item()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for trial in range(-1, runs):
        start.record()
        t = time.perf_counter_ns()
        for _ in range(reps):
            result = fn()
        sub = time.perf_counter_ns()
        end.record()
        end.synchronize()
        e = time.perf_counter_ns()
        if trial >= 0:
            dst.writerow(
                [
                    gpu,
                    name,
                    n,
                    key,
                    trial,
                    reps,
                    start.elapsed_time(end) * 1000 / reps,
                    (e - t) / 1e3 / reps,
                    (sub - t) / 1e3 / reps,
                    diff,
                    1,
                ]
            )
    sys.stdout.flush()


def graphbench(name, n, key, fn, reps, ref):
    g = torch.cuda.CUDAGraph()
    for _ in range(4):
        fn()
    sync()
    with torch.cuda.graph(g, stream=stream):
        y = fn()

    def run():
        g.replay()
        return y

    out = run()
    diff = (out.float() - ref.float()).abs().max().item()
    torch.testing.assert_close(out, ref, rtol=0.02, atol=0.02)
    bench(name, n, key, run, reps, diff)


def hf(name):
    deep = name != "qwen3"
    if deep:
        c = DeepseekV3Config()
        c._experts_implementation = "eager"
        typ, rot, index = DeepseekV3DecoderLayer, DeepseekV3RotaryEmbedding, 3
    else:
        c = Qwen3Config(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            intermediate_size=12288,
        )
        typ, rot, index = Qwen3DecoderLayer, Qwen3RotaryEmbedding, 0
    c._attn_implementation = "sdpa"
    (D / f"{name}_{gpu}_config.json").write_text(json.dumps(c.to_dict(), default=str, indent=2))
    with torch.device("meta"):
        layer = typ(c, index)
    layer = layer.to(dtype=dt).to_empty(device="cuda").eval()
    for key, v in layer.named_parameters():
        if v.ndim == 1:
            v.fill_(1.0)
        else:
            v.normal_(0, 0.01)
    for k, b in layer.named_buffers():
        if "bias" in k:
            b.zero_()
        else:
            raise ValueError(k)
    pos = rot(c, device="cuda")
    print(name, sum(v.numel() for v in layer.parameters()), file=sys.stderr, flush=True)
    for n in ([1, 16, 64, 256, 1024] if deep else [1, 16, 64, 256, 1024, 4096]):
        x = torch.randn((1, n, c.hidden_size), device="cuda", dtype=dt)
        ids = torch.arange(n, device="cuda")[None, :]
        pe = pos(x, ids)

        def attn():
            return (
                x
                + layer.self_attn(
                    hidden_states=layer.input_layernorm(x),
                    position_embeddings=pe,
                    attention_mask=None,
                    position_ids=ids,
                )[0]
            )

        y = attn()

        def mlp():
            return y + layer.mlp(layer.post_attention_layernorm(y))

        def full():
            return layer(x, position_ids=ids, position_embeddings=pe, attention_mask=None)

        ref = full()
        got = mlp()
        diff = (ref.float() - got.float()).abs().max().item()
        torch.testing.assert_close(got, ref, atol=0.03, rtol=0.02)
        reps = 1 if deep else (8 if n < 1024 else 3)
        bench(name, n, "attention_residual", attn, reps)
        bench(name, n, "ffn_residual", mlp, reps)
        bench(name, n, "decoder", full, reps, diff)
        if not deep:
            graphbench(name, n, "decoder_graph", full, reps, ref)
        print(name, n, "passed", diff, file=sys.stderr, flush=True)


def real_sgl():
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.layernorm import RMSNorm
    from safetensors import safe_open

    root = next(Path("/models").glob("deepseek-v4.1-flash*"))
    wm = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def read(k):
        k = "layers.0." + k
        with safe_open(str(root / wm[k]), framework="pt", device="cpu") as f:
            return f.get_tensor(k).cuda()

    norm = RMSNorm(5120, eps=1.0e-6).to(device="cuda", dtype=dt).eval()
    norm.weight.data.copy_(read("ffn_norm.weight"))
    silu = SiluAndMul().cuda()
    gate = read("ffn.gate.weight")

    def unpack(key):
        w = read(key + ".weight").float()
        s = read(key + ".scale").float()
        assert w.shape == (s.shape[0] * 32, s.shape[1] * 32)
        z = (w.view(s.shape[0], 32, s.shape[1], 32) * s[:, None, :, None]).reshape(w.shape).to(dt)
        assert z.isfinite().all().item()
        return z

    def exp(i):
        return unpack("ffn.shared_experts.w" + str(i))

    w13 = torch.cat([exp(1), exp(3)], 0)
    w2 = exp(2)
    print("sglang", type(norm), type(silu), file=sys.stderr)
    for n in (1, 16, 64, 256, 1024, 4096):
        x = torch.randn(n, 5120, device="cuda", dtype=dt)
        v = norm(x)
        z = F.linear(v, w13)

        def baseline():
            p = F.rms_norm(x, [5120], norm.weight, 1.0e-6)
            a, b = F.linear(p, w13).chunk(2, -1)
            return F.linear(F.silu(a) * b, w2)

        def sgl():
            return F.linear(silu(F.linear(norm(x), w13)), w2)

        def router():
            return F.linear(v, gate)

        a = baseline().float()
        b = sgl().float()
        err = (a - b).norm() / a.norm()
        diff = (a - b).abs().max().item()
        print("V41", n, "relative L2", err.item(), file=sys.stderr, flush=True)
        assert err.item() < 0.03
        for key, fn in [
            ("sgl_norm", lambda: norm(x)),
            ("sgl_silu", lambda: silu(z)),
            ("gate_scores", router),
            ("torch_shared", baseline),
            ("sgl_shared", sgl),
        ]:
            bench("v41_weight_bf16", n, key, fn, 12, diff if key == "sgl_shared" else 0.0)
        graphbench("v41_weight_bf16", n, "sgl_shared_graph", sgl, 16, sgl())


with torch.inference_mode(), torch.cuda.stream(stream):
    for name in sys.argv[2:]:
        if name == "sgl":
            real_sgl()
        else:
            hf(name)
        sync()
        gc.collect()
        torch.cuda.empty_cache()
