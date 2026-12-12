"""One device/process. Only the launch templates and baseline input generator are reused."""

from pathlib import Path
import sys, os, time, hashlib, csv, json, random, subprocess, math, re
from importlib.metadata import version

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "extended" / "stream"))
import gemm as old
import torch
import numpy as np
from safetensors import safe_open
import pynvml as nv

gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
assert gpu in (4, 5) and torch.cuda.device_count() == 1
props = torch.cuda.get_device_properties(0)
nv.nvmlInit()
handle = nv.nvmlDeviceGetHandleByIndex(gpu)
assert str(props.uuid) in nv.nvmlDeviceGetUUID(handle)
out = Path(sys.argv[1]).resolve()
out.mkdir()
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
model = Path("/models/deepseek-v4.1-flash-1017-nvfp4")
digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(log := out / "environment.json").write_text(
    json.dumps(
        dict(
            device=str(props),
            gpu=gpu,
            torch=torch.__version__,
            packages={x: version(x) for x in ("nvidia-cutlass-dsl", "flashinfer-python")},
            sha256={
                Path(p).name: digest(p)
                for p in [__file__, old.__file__, old.base.__file__, old.ultra.__file__]
            },
        ),
        indent=2,
    )
)
LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def block(sf):
    # CUTLASS 128x4 scale tiles, built from an independent physical offset formula.
    x, p = sf.shape
    i = torch.arange(x, device="cuda", dtype=torch.int32)[:, None]
    j = torch.arange(p, device="cuda", dtype=torch.int32)[None, :]
    addr = (i // 128 * (p // 4) + j // 4) * 512 + i % 32 * 16 + i // 32 % 4 * 4 + j % 4
    z = torch.empty_like(sf).flatten()
    z.scatter_(0, addr.flatten().long(), sf.flatten())
    assert torch.equal(z[addr.long()], sf)
    return z


def sample(x, k, v, source, meta):
    if source == "control":
        pair, blk, ref = old.gen(x, k, v)
        sf = blk.reshape(x // 128, k // v // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(x, k // v)
        assert torch.equal(block(sf), blk)
        return pair, blk, ref.float(), sf
    raw = torch.zeros((x, k), device="cuda", dtype=torch.uint8)
    if source in ("w1", "w2", "w3"):
        key = "layers.0.ffn.experts.0." + source + "."
        file = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"][
            key + "weight"
        ]
        with safe_open(model / file, framework="pt", device="cpu") as f:
            w = f.get_tensor(key + "weight").view(torch.uint8)
            sf = f.get_tensor(key + "weight_scale").view(torch.uint8).cuda()
        assert w.shape == (x, k // 2) and sf.shape == (x, k // v)
        meta.update(
            checkpoint=model.name,
            key=key + "weight",
            tensor_sha256=hashlib.sha256(w.numpy().tobytes()).hexdigest(),
        )
        raw.flatten()[: x * k // 2].copy_(w.flatten())
        w = raw.flatten()[: x * k // 2].reshape(x, k // 2)
        nib = torch.stack((w & 15, w >> 4), dim=-1).view(x, -1, v)
        scale = sf.view(torch.float8_e4m3fn).float()
    else:
        # Heteroscedastic rounded normal, per-group log-normal gains and 0.5% outliers.
        a = torch.randn((x, k // v, v), device="cuda")
        a *= torch.exp(0.75 * torch.randn((x, k // v, 1), device="cuda")).clamp_(0.0625, 16)
        a.flatten()[::199] *= 6
        target = a.abs().amax(2).div_(6)
        if v == 16:
            sc = target.clamp_(1 / 512, 448).to(torch.float8_e4m3fn)
            sf = sc.view(torch.uint8)
            scale = sc.float()
        else:
            ex = torch.ceil(target.log2()).clamp_(-126, 127)
            sf = (127 + ex).to(torch.uint8)
            scale = torch.exp2(ex)
        q = a / scale.unsqueeze(-1)
        absolute = q.abs()
        code = torch.zeros_like(q, dtype=torch.uint8)
        for j, mid in enumerate([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]):
            code += (absolute >= mid if j % 2 else absolute > mid).byte()
        nib = code | ((q < 0).byte() << 3)
        raw.flatten()[: x * k // 2].copy_((nib[:, :, ::2] | (nib[:, :, 1::2] << 4)).flatten())
    y = torch.tensor(LUT, device="cuda")[nib.long()] * scale.unsqueeze(-1)
    return raw, block(sf), y.view(x, k), sf


def generate(m, n, k, v, source, seed):
    torch.manual_seed(seed)
    info = {}
    a, sa, da, ua = sample(m, k, v, "normal" if source.startswith("w") else source, info)
    b, sb, db, ub = sample(n, k, v, source, info)
    for label, x, r, s in [("A", m, a, ua), ("B", n, b, ub)]:
        z = r.flatten()[: x * k // 2].cpu().numpy()
        codes = np.bincount(z & 15, minlength=16) + np.bincount(z >> 4, minlength=16)
        sf = s.cpu().numpy()
        info[label] = dict(
            packed_sha256=hashlib.sha256(z).hexdigest(),
            scale_sha256=hashlib.sha256(sf).hexdigest(),
            nibble_histogram=codes.tolist(),
            scale_histogram=np.bincount(sf.flatten(), minlength=256).tolist(),
        )
    c = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    data = (a, b, sa, sb, da, db, c)

    # Cross-check independent logical input generation with host-side scalar unpack.
    def unpack(r, sc, indices):
        x = r.shape[0]
        z = r.flatten()[: x * k // 2].reshape(x, k // 2)[indices].cpu().numpy()
        nib = np.stack([z & 15, z >> 4], axis=2).reshape(len(indices), -1, v)
        ss = (
            sc.reshape(x // 128, k // v // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(x, k // v)[indices]
            .cpu()
            .numpy()
            .astype(np.int32)
        )
        if v == 16:
            scales = np.ldexp((ss % 8) / 8.0 + (ss >= 8), np.maximum(ss // 8, 1) - 7)
        else:
            scales = np.exp2(ss - 127.0)
        return (np.take(np.asarray(LUT), nib) * scales[:, :, None]).reshape(len(indices), k)

    indices = lambda x: sorted(
        set([0, 1, 2, 31, 32, 63, 64, 95, 96, 127, 128, x // 2 - 1, x // 2, x - 1]) & set(range(x))
    )
    r, s = indices(m), indices(n)
    ua, ub = unpack(a, sa, r), unpack(b, sb, s)
    assert np.array_equal(ua, da[r].cpu().numpy()) and np.array_equal(ub, db[s].cpu().numpy())
    ref = da @ db.T
    sr = torch.tensor(r, device="cuda")[:, None]
    ss = torch.tensor(s, device="cuda")[None, :]
    truth = ua @ ub.T
    info["fp32_vs_fp64_sample_rel_l2"] = np.linalg.norm(
        truth - ref[sr, ss].cpu().numpy()
    ) / np.linalg.norm(truth)
    info["fp64_sample_count"] = truth.size
    return data, ref, (sr, ss, truth), info


def metrics(out, ref, sub):
    sr, ss, truth = sub
    delta = out.float() - ref
    d64 = out[sr, ss].float().cpu().numpy() - truth
    return dict(
        n=out.numel(),
        bad=int((~out.isfinite()).sum()),
        max_abs=float(delta.abs().max()),
        rel_l2=float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(ref)),
        mismatch_vs_rounded_fp32=int((out != ref.bfloat16()).sum()),
        rel_l2_vs_sample_fp64=np.linalg.norm(d64) / np.linalg.norm(truth),
    )


def compile_pair(base, stream, v, data, g, n, cl):
    result = {}
    for k in (64, 96):
        args = old.params(k, v, data)
        path = base / f"k{k}"
        f = old.compile_kernel(path, k, v, g, n, cl, args, stream)
        (cube,) = path.glob("*.cubin")
        (ptx,) = path.glob("*.ptx")
        asm = subprocess.check_output(["cuobjdump", "--dump-sass", cube], text=True)
        (path / "kernel.sass").write_text(asm)
        desc = hex(
            (g << 27) | ((n >> 3) << 17) | (int(v == 32) << 23) | (int(k == 96) << 31) | 0x480
        )
        lines = [x for x in asm.splitlines() if "UTCOMMA" in x]
        assert len(lines) == (8 if k == 96 else 4) and all(
            (".BLOCK16" in x) == (v == 16) and (".2CTA" in x) == (g == 2) for x in lines
        )
        assert all(x in asm for x in [desc, "UTMALDG", "UTMAST", "UTCCP", "LDTM"])
        assert ptx.read_text().count("tcgen05.mma.") == len(lines) and ptx.read_text().count(
            f".block_scale.block{v} "
        ) == len(lines)
        report = dict(
            cubin_sha256=digest(cube),
            ptx_sha256=digest(ptx),
            descriptor=desc,
            vec=v,
            g=g,
            tn=n,
            cluster_n=cl,
            inst=k,
            descriptor_lines=[x.strip() for x in asm.splitlines() if desc in x],
            mma=[x.strip() for x in lines],
        )
        (path / "proof.json").write_text(json.dumps(report, indent=2))
        result[k] = f
    return result


def make_graph(kernel, prepare, reps):
    graph = torch.cuda.CUDAGraph()
    begin, end = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
    stream = torch.cuda.current_stream()
    stream.synchronize()
    graph.capture_begin()
    prepare()
    begin.record()
    for _ in range(reps):
        kernel()
    end.record()
    graph.capture_end()
    graph.replay()
    stream.synchronize()

    def measure():
        graph.replay()
        stream.synchronize()
        return begin.elapsed_time(end) * 1000 / reps

    return measure


def sensors():
    return (
        nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
        nv.nvmlDeviceGetPowerUsage(handle),
        nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU),
    )


def bench_pair(spec, pair, stream, v, data, ref, sub, scratch, checks, samples, extra):
    jobs = {}
    runs = ["evict", "prior", "batch"]
    first = None
    for k, f in pair.items():
        args = old.params(k, v, data)
        op = lambda f=f, args=args: f(*args, stream)
        c = data[-1]
        c.fill_(float("nan"))
        op()
        stats = metrics(c, ref, sub)
        if first is None:
            first = c.clone()
        else:
            stats.update(
                pair_mismatch=int((first != c).sum()),
                pair_rel_l2=float(
                    torch.linalg.vector_norm(first.float() - c.float())
                    / torch.linalg.vector_norm(first.float())
                ),
            )
        checks.write(json.dumps(dict(spec, inst=k, **stats)) + "\n")
        checks.flush()
        assert (
            stats["bad"] == 0 and stats["rel_l2"] < 0.01 and stats["rel_l2_vs_sample_fp64"] < 0.02
        ), stats
        for prep in runs:
            reps = (16 if ref.numel() > 1e7 else 32) if prep == "batch" else 1
            jobs[k, prep] = (
                reps,
                make_graph(op, (lambda: scratch.add_(0.125)) if prep == "evict" else op, reps),
            )
    # Alternate the interleaved order, with equal 1st + last positions per quartet.
    # The second device reverses its initial ABBA ordering.
    key = spec["round"] * 7701 + spec["m"] + spec["k"] + spec["n"]
    rng = random.Random(key)
    rounds = 16 if extra else 8
    for trial in range(-2, rounds):
        rng.shuffle(runs)
        for p in runs:
            order = (64, 96, 96, 64) if (trial + gpu + spec["round"]) % 2 == 0 else (96, 64, 64, 96)
            before = sensors()
            for pos, k in enumerate(order):
                reps, measure = jobs[k, p]
                t0 = time.time_ns()
                us = measure()
                t1 = time.time_ns()
                if trial >= 0:
                    assert us > 0
                    samples.writerow(
                        [
                            *spec.values(),
                            trial,
                            p,
                            order[0],
                            pos,
                            k,
                            reps,
                            us,
                            t0,
                            t1,
                            *before,
                            *sensors(),
                        ]
                    )
        if trial >= 0 and trial % 4 == 3:
            sys.stdout.flush()
    # Last captured call must still match the independently computed product.
    assert (
        float(torch.linalg.vector_norm(data[-1].float() - ref) / torch.linalg.vector_norm(ref))
        < 0.01
    )


def run():
    stream = old.cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    scratch = torch.rand(props.L2_cache_size, dtype=torch.float32, device="cuda")
    main = (8192, 16384, 12288)
    primary = (2, 256, 1)
    variants = [primary, (1, 128, 1), (2, 128, 1), (2, 256, 2)]
    kernels = {}
    with (out / "checks.jsonl").open("x") as checks, (out / "samples.csv").open("x") as fh, (
        out / "inputs.jsonl"
    ).open("x") as inputs:
        samples = csv.writer(fh)
        samples.writerow(
            "gpu,round,source,seed,m,n,k,vec,group,tile_n,cluster_n,trial,prep,first,position,inst,reps,device_us,begin_ns,end_ns,quartet_sm_mhz,quartet_power_mW,quartet_temp,after_sm_mhz,after_power_mW,after_temp".split(
                ","
            )
        )
        plan = []
        for v in (16, 32):
            for src in ("normal", "control"):
                plan.append((main, v, src, [primary]))
        if gpu == 5:
            plan.reverse()
        # Include a near-tail control on each side of the original headline case.
        for r in range(3):
            tasks = list(plan)
            if r == 1:
                tasks = [
                    (s, v, t, variants if t == "normal" else configs) for s, v, t, configs in tasks
                ]
            for v in (16, 32):
                shapes = [
                    (4096, 8192, 6144),
                    (8192, 8192, 12288),
                    (8192, 16384, 12032),
                    (8192, 16384, 12544),
                    (16384, 8192, 12288),
                    (16384, 16384, 12288),
                    (8192, 16384, 6144),
                    (4096, 16384, 12288),
                    (8192, 2304, 5120),
                    (512, 2304, 5120),
                    (128, 5120, 2304),
                    (8192, 128, 6144),
                ]
                for shape in shapes[r::3]:
                    tasks.append((shape, v, "normal", [primary]))
            for label, n, k in [("w1", 2304, 5120), ("w2", 5120, 2304), ("w3", 2304, 5120)]:
                for m in [128, 512, 4096]:
                    tasks.append(
                        ((m, n, k), 16, label, [primary, (1, 128, 1)] if r == 1 else [primary])
                    )
            if r != 0:
                random.Random(991 + gpu + r).shuffle(tasks)
            for (m, n, k), v, src, configs in tasks:
                seed = 73198 + m + n + k if src == "control" else 9823 + 171 * r + m + n + k
                spec = dict(gpu=gpu, round=r, source=src, seed=seed, m=m, n=n, k=k, vec=v)
                print("input", time.time(), spec, flush=True)
                data, ref, sub, info = generate(m, n, k, v, src, seed)
                inputs.write(json.dumps(dict(spec, **info)) + "\n")
                inputs.flush()
                for g, tn, cl in configs:
                    name = f"v{v}_g{g}_n{tn}_cl{cl}"
                    if name not in kernels:
                        kernels[name] = compile_pair(out / name, stream, v, data, g, tn, cl)
                    config = dict(spec, group=g, tile_n=tn, cluster_n=cl)
                    bench_pair(
                        config,
                        kernels[name],
                        stream,
                        v,
                        data,
                        ref,
                        sub,
                        scratch,
                        checks,
                        samples,
                        (m, n, k) == main,
                    )
                    fh.flush()
                del data, ref, sub
    (out / "COMPLETE").write_text(str(time.time()))


with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    run()
