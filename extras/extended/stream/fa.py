"""FA4 end-to-end forward. Reference computes every query against all keys in FP32."""

import os, sys, pathlib, json, csv, time, subprocess, hashlib, math, re
import importlib.metadata as versions
from collections import Counter

out = pathlib.Path(sys.argv[1]).resolve()
out.mkdir()
dump = out / "jit"
dump.mkdir()
os.environ.update(
    CUTE_DSL_KEEP="cubin,ptx",
    CUTE_DSL_DUMP_DIR=str(dump),
    CUTE_DSL_ARCH="sm_103a",
    FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED="0",
)
import torch
from flash_attn.cute import flash_attn_func


@torch.no_grad()
def reference(q, k, v, causal):
    h = q.shape[2]
    q, k, v = [x.float().transpose(1, 2) for x in (q, k, v)]
    k, v = [x.repeat_interleave(h // x.shape[1], dim=1) for x in (k, v)]
    y = torch.empty_like(q)
    positions = torch.arange(k.shape[2], device="cuda")
    for offset in range(0, q.shape[2], 256):
        x = q[:, :, offset : offset + 256]
        a = (x @ k.transpose(2, 3)) / math.sqrt(q.shape[-1])
        if causal:
            a = a.masked_fill(
                positions[None, :] > positions[offset : offset + 256, None], -math.inf
            )
        y[:, :, offset : offset + 256] = a.softmax(-1) @ v
    return y.transpose(1, 2)


def audit():
    keys = []
    for path in dump.glob("*.cubin"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        keys.append(digest)
        folder = out / digest
        if folder.exists():
            continue
        folder.mkdir()
        (folder / "kernel.cubin").write_bytes(path.read_bytes())
        ptx = path.with_suffix(".ptx").read_text()
        (folder / "kernel.ptx").write_text(ptx)
        text = subprocess.check_output(["cuobjdump", "--dump-sass", path], text=True)
        (folder / "kernel.sass").write_text(text)
        counts = Counter(
            re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z]\w*(?:\.[\w]+)*)", text)
        )
        mma = [l.strip() for l in text.splitlines() if "UTCHMMA" in l or "UTCQMMA" in l]
        ts = [l for l in mma if re.search(r"UTC\w*MMA\S*\s+tmem", l)]
        alloc = [l.strip() for l in ptx.splitlines() if "tcgen05.alloc." in l]
        (folder / "audit.json").write_text(
            json.dumps(dict(ops=counts, tmem_source_mma_count=len(ts), tmem_alloc=alloc), indent=2)
        )
    return keys


def run():
    prop = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and "B300" in prop.name
    (out / "environment.json").write_text(
        json.dumps(
            dict(
                packages={
                    k: versions.version(k) for k in ("torch", "flash-attn-4", "nvidia-cutlass-dsl")
                },
                gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                device=str(prop),
            ),
            indent=2,
        )
    )
    torch.set_float32_matmul_precision("highest")
    dtype = torch.bfloat16 if sys.argv[2] == "bf16" else torch.float8_e4m3fn
    configs = [
        (128, 16, 16, False),
        (128, 16, 16, True),
        (128, 32, 8, True),
        (64, 16, 16, False),
        (64, 16, 16, True),
    ]
    scratch = torch.rand(prop.L2_cache_size, dtype=torch.float32, device="cuda")
    stream = torch.cuda.current_stream()
    with (out / "samples.csv").open("x") as fh, (out / "checks.jsonl").open("x") as chk:
        writer = csv.writer(fh)
        writer.writerow(
            "dtype,batch,seq,heads,kvheads,d,causal,prep,trial,reps,us,useful_tflops,unix_ns".split(
                ","
            )
        )
        for d, h, hkv, causal in configs:
            for seq in (512, 2048, 4096, 8192, 16384, 128):
                seed = 903 + seq
                torch.manual_seed(seed)
                q, k, v = (
                    torch.randn((1, seq, heads, d), device="cuda").to(dtype)
                    for heads in (h, hkv, hkv)
                )

                def op():
                    return flash_attn_func(q, k, v, causal=causal)[0]

                stream.synchronize()
                t0 = time.perf_counter()
                y = op()
                stream.synchronize()
                first = time.perf_counter() - t0
                hashes = audit()
                ref = reference(q, k, v, causal)
                error = y.float() - ref
                maximum = error.abs().max().item()
                rrmse = (error.norm() / ref.norm()).item()
                print(
                    d,
                    h,
                    hkv,
                    causal,
                    seq,
                    "first",
                    first,
                    "max",
                    maximum,
                    "rel_L2",
                    rrmse,
                    "cubins",
                    len(hashes),
                    flush=True,
                )
                chk.write(
                    json.dumps(
                        dict(
                            seed=seed,
                            d=d,
                            h=h,
                            hkv=hkv,
                            causal=causal,
                            seq=seq,
                            wall_s_first_including_possible_jit=first,
                            max_abs=maximum,
                            relative_l2=rrmse,
                            numel=y.numel(),
                            visible_jit_hashes=hashes,
                        )
                    )
                    + "\n"
                )
                chk.flush()
                assert (
                    y.shape == q.shape
                    and math.isfinite(maximum)
                    and rrmse < (0.009 if dtype == torch.bfloat16 else 0.09)
                )
                del y, ref, error
                for prep in ("repeat", "evicted"):
                    reps = 1 if prep == "evicted" or seq >= 8192 else 8
                    graph = torch.cuda.CUDAGraph()
                    a, b = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
                    stream.synchronize()
                    graph.capture_begin()
                    if prep == "repeat":
                        op()
                    else:
                        scratch.add_(0.001)
                    a.record()
                    for _ in range(reps):
                        z = op()
                    b.record()
                    graph.capture_end()
                    pairs = seq * (seq + 1) // 2 if causal else seq * seq
                    for trial in range(-3, 15):
                        graph.replay()
                        stream.synchronize()
                        if trial < 0:
                            continue
                        us = a.elapsed_time(b) * 1e3 / reps
                        writer.writerow(
                            [
                                sys.argv[2],
                                1,
                                seq,
                                h,
                                hkv,
                                d,
                                int(causal),
                                prep,
                                trial,
                                reps,
                                us,
                                4 * h * d * pairs / (us * 1e6),
                                time.time_ns(),
                            ]
                        )
                    del graph, z
                fh.flush()
    (out / "COMPLETE").write_text(str(time.time()))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
