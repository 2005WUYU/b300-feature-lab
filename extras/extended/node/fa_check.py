"""FP8 diagnosis. Log all cases, including rejected cases. Never pool cases into the main FA4 timings."""

import sys, os, math, pathlib, csv, torch

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "stream"))
import fa
from flash_attn.cute.interface import _flash_attn_fwd
from flash_attn.cute import flash_attn_func

out = fa.out
torch.set_float32_matmul_precision("highest")
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()), (out / "errors.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        "d,heads,causal,seq,seed,variant,dtype,rel_L2,max_abs,cosine,row_p50,row_p99,row_worst,passes_9pct,identical_second".split(
            ","
        )
    )
    for d, causal in [(128, False), (128, True), (64, False), (64, True)]:
        for seq in [512, 128, 2048]:
            for seed in [903 + seq, 3201 + seq]:
                torch.manual_seed(seed)
                x = [
                    torch.randn((1, seq, 16, d), device="cuda").to(torch.float8_e4m3fn)
                    for _ in range(3)
                ]
                ref = fa.reference(*x, causal)
                for name, z, sc in [
                    ("public", x, None),
                    ("internal", x, None),
                    ("explicit_1", x, 1.0),
                    ("explicit_64", [(a.float() * 64).to(a.dtype) for a in x], 1 / 64),
                    ("bf16", [a.bfloat16() for a in x], None),
                ]:
                    ds = torch.full((1, 16), sc, device="cuda", dtype=torch.float32) if sc else None
                    if sc:
                        assert all((a.float() * sc == b.float()).all() for a, b in zip(z, x))

                    def op():
                        if name == "public":
                            return flash_attn_func(*z, causal=causal)[0]
                        return _flash_attn_fwd(
                            *z, causal=causal, q_descale=ds, k_descale=ds, v_descale=ds
                        )[0]

                    val = op()
                    y = val.float()
                    same = torch.equal(y, op().float())
                    err = y - ref
                    rel = (err.norm() / ref.norm()).item()
                    q = (err.norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).flatten()
                    cosine = torch.nn.functional.cosine_similarity(
                        y.flatten(), ref.flatten(), dim=0
                    ).item()
                    w.writerow(
                        [
                            d,
                            16,
                            int(causal),
                            seq,
                            seed,
                            name,
                            str(val.dtype),
                            rel,
                            err.abs().max().item(),
                            cosine,
                            q.median().item(),
                            q.quantile(0.99).item(),
                            q.max().item(),
                            int(rel < (0.009 if name == "bf16" else 0.09)),
                            int(same),
                        ]
                    )
                    f.flush()
                print(d, causal, seq, seed, flush=True)
                fa.audit()
