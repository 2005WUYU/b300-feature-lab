"""One real routed expert with synthetic hidden states. Never save checkpoint tensors."""

import os, sys, json, math, time, csv, hashlib
from pathlib import Path
from importlib.metadata import version

dest = Path(sys.argv[1]).resolve()
dest.mkdir()
os.environ["FLASHINFER_WORKSPACE_BASE"] = str(dest)
os.environ["CUTE_DSL_ARCH"] = "sm_103a"
os.environ["CUTE_DSL_KEEP"] = "ptx,cubin"
os.environ["CUTE_DSL_DUMP_DIR"] = str(dest / "jit")
(dest / "jit").mkdir()
import torch
import torch.nn.functional as F
import flashinfer as fi
from safetensors import safe_open
from sweep import timed

torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.set_float32_matmul_precision("highest")
root = Path("/models/deepseek-v4.1-flash-1017-nvfp4")
prefix = "layers.0.ffn.experts.0."
backend = sys.argv[2]
dynamic = len(sys.argv) > 3 and sys.argv[3] == "dynamic"
lookup = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    device="cuda",
)


def decode(raw, scales, global_):
    raw = raw.view(torch.uint8)
    codes = torch.stack([raw & 15, raw >> 4], dim=-1).view(raw.shape[0], -1, 16)
    values = lookup[codes.long()] * scales.float().unsqueeze(-1)
    return (values.flatten(1) * global_).to(torch.bfloat16)


def unblock(sf, n):
    return (
        sf.view(torch.uint8)
        .reshape(-1, sf.shape[-1] // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(-1, sf.shape[-1])
        .view(torch.float8_e4m3fn)[:n]
    )


def stats(out, ref):
    diff = out.float() - ref.float()
    return dict(
        max_abs=diff.abs().max().item(),
        rmse=diff.square().mean().sqrt().item(),
        relative_l2=(diff.norm() / ref.float().norm()).item(),
        cosine=F.cosine_similarity(out.flatten().float(), ref.flatten().float(), dim=0).item(),
    )


class Weight:
    def __init__(self, index, i):
        key = prefix + f"w{i}."
        with safe_open(root / index[key + "weight"], framework="pt", device="cpu") as f:
            w, sf, g, a = (
                f.get_tensor(key + suffix).cuda().contiguous()
                for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale")
            )
        n, k = sf.shape
        assert w.shape == (n, k * 8) and sf.dtype == torch.float8_e4m3fn and g > 0 and a > 0
        self.meta = {
            "key": key + "weight",
            "n": n,
            "k": k * 16,
            "block_size": 16,
            "tensor_sha256": hashlib.sha256(w.cpu().numpy().tobytes()).hexdigest(),
        }
        self.w = w
        self.g = g.reshape(1)
        self.a = a.reshape(1)
        self.alpha = self.g * self.a
        self.mult = 1.0 / self.a
        self.sf = (
            sf.view(torch.uint8)
            .reshape(n // 128, 4, 32, k // 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(n, k)
            .view(sf.dtype)
        )
        self.ref = decode(w, sf, self.g)
        assert torch.equal(unblock(self.sf, n).view(torch.uint8), sf.view(torch.uint8))

    def quant(self, x):
        a = x.float().abs().amax().view(1).clamp_min(1.0e-8) / (448 * 6) if dynamic else self.a
        mult = a.reciprocal() if dynamic else self.mult
        return (*fi.nvfp4_quantize(x, mult, sfLayout=fi.SfLayout.layout_128x4, do_shuffle=False), a)

    def mm(self, pack):
        act, s, a = pack
        return fi.mm_fp4(
            act,
            self.w.T,
            s,
            self.sf.T,
            (a * self.g if dynamic else self.alpha),
            out_dtype=torch.bfloat16,
            backend=backend,
        )

    def emulate(self, x):
        a, s, g = self.quant(x)
        return decode(a, unblock(s, x.shape[0]), g) @ self.ref.T

    def check(self, x):
        pack = self.quant(x)
        out = self.mm(pack)
        xq = decode(pack[0], unblock(pack[1], x.shape[0]), pack[2])
        ref = xq @ self.ref.T
        delta = stats(out, ref)
        print(self.meta["key"], x.shape, pack[1].shape, delta, flush=True)
        assert delta["relative_l2"] < 0.015
        delta["fraction_above_codebook"] = (
            (x.float().abs() > pack[2] * 448 * 6).float().mean().item()
        )
        return delta


def act(g, u):
    return (F.silu(g.float().clamp(max=10)) * u.float().clamp(-10, 10)).bfloat16()


@torch.no_grad()
def run():
    p = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and "B300" in p.name
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    w1, w2, w3 = (Weight(index, i) for i in (1, 2, 3))
    shared = torch.equal(w1.a, w3.a)
    info = dict(
        dynamic_global=dynamic,
        checkpoint=root.name,
        backend=backend,
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        device=str(p),
        torch=torch.__version__,
        flashinfer=version("flashinfer-python"),
        weights=[w.meta for w in [w1, w2, w3]],
        shared_input_quant=shared,
    )
    (dest / "source.json").write_text(json.dumps(info, indent=2))
    with (dest / "checks.jsonl").open("x") as checks, (dest / "samples.csv").open("x") as fh:
        writer = csv.writer(fh)
        writer.writerow("tokens,path,trial,reps,device_us,unix_ns".split(","))
        for m in (128, 1, 8, 16, 32, 64, 256, 512, 1024, 2048, 4096):
            torch.manual_seed(31061 + m)
            x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)

            def ff():
                q = w1.quant(x)
                u = act(w1.mm(q), w3.mm(q if shared else w3.quant(x)))
                return w2.mm(w2.quant(u))

            def bf():
                return act(x @ w1.ref.T, x @ w3.ref.T) @ w2.ref.T

            t = time.perf_counter()
            y = ff()
            torch.cuda.synchronize()
            first = time.perf_counter() - t
            reference = bf()
            checks_by_layer = [w1.check(x), w3.check(x), w2.check(act(x @ w1.ref.T, x @ w3.ref.T))]
            score = stats(y, reference)
            emulated = w2.emulate(act(w1.emulate(x), w3.emulate(x)))
            emu_score = stats(y, emulated)
            print("chain", m, score, flush=True)
            assert all(math.isfinite(z) for z in score.values())
            checks.write(
                json.dumps(
                    dict(
                        tokens=m,
                        seed=31061 + m,
                        vs_w4a16=score,
                        vs_w4a4_emulated_chain=emu_score,
                        vs_dequantized_w4a4_w1_w3_w2=checks_by_layer,
                        first_wall_s=first,
                    )
                )
                + "\n"
            )
            checks.flush()
            for name, op in [("w4a4", ff), ("w4a16_predecoded", bf)]:
                reps = 16 if m <= 256 else 4
                for _ in range(4):
                    op()
                bench = timed(op, reps, op)
                for r in range(-3, 31):
                    us = bench()
                    if r >= 0:
                        writer.writerow([m, name, r, reps, us, time.time_ns()])
            fh.flush()
    (dest / "COMPLETE").write_text(str(time.time()))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
