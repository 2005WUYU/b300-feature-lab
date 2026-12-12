from gemm import *
from itertools import product
from collections import Counter
import subprocess, re


def timed(op, batch, prep=None):
    graph = torch.cuda.CUDAGraph()
    start, end = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
    stream = torch.cuda.current_stream()
    stream.synchronize()
    graph.capture_begin()
    if prep is not None:
        prep()
    start.record()
    for _ in range(batch):
        op()
    end.record()
    graph.capture_end()

    def run():
        graph.replay()
        stream.synchronize()
        return start.elapsed_time(end) * 1000 / batch

    run()
    return run


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sass(path, inst, group, vec):
    (cube,) = path.glob("*.cubin")
    (ptx,) = path.glob("*.ptx")
    text = subprocess.check_output(["cuobjdump", "--dump-sass", cube], text=True)
    (path / "kernel.sass").write_text(text)
    counts = Counter(re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z]\w*(?:\.[\w]+)*)", text))
    mma = "UTCHMMA" if inst == 16 else "UTCOMMA"
    required = ["UTMALDG", "LDTM", "UTMAST", mma] + (["UTCCP"] if inst != 16 else [])
    for op in required:
        assert any(k.startswith(op) for k in counts), (op, path, counts)
    actual = [k for k in counts if k.startswith(mma)]
    assert all((".2CTA" in k) == (group == 2) for k in actual), actual
    ptxmma = [l.strip() for l in ptx.read_text().splitlines() if "tcgen05.mma." in l]
    if inst != 16:
        assert len(ptxmma) == (8 if inst == 96 else 4), ptxmma
        assert all(f"block{vec}" in l for l in ptxmma), ptxmma
    report = dict(
        cubin_sha256=digest(cube),
        ptx_sha256=digest(ptx),
        ptx_mma=ptxmma,
        opcode_counts=counts,
        required=required,
    )
    (path / "audit.json").write_text(json.dumps(report, indent=2))


def run(out, vec, mode):
    out.mkdir()
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    prop = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and "B300" in prop.name
    versions = {
        k: packages.version(k) for k in ("torch", "nvidia-cutlass-dsl", "flashinfer-python")
    }
    versions["examples"] = {
        str(p.name): digest(p)
        for p in [
            root / x
            for x in (
                "sm103_dense_blockscaled_gemm_persistent.py",
                "dense_blockscaled_gemm_persistent.py",
                "dense_gemm_persistent.py",
            )
        ]
    }
    versions.update(
        device=str(prop),
        uuid=str(prop.uuid),
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        utc=time.time(),
    )
    (out / "environment.json").write_text(json.dumps(versions, indent=2))
    # Four times reported L2, touched in the graph before (and outside) event interval.
    scratch = torch.rand(prop.L2_cache_size, dtype=torch.float32, device="cuda")

    def evict():
        scratch.add_(0.001)

    shapes = list(
        product((512, 2048, 4096, 8192), (512, 2048, 4096, 8192), (768, 1536, 3072, 6144, 12288))
    )
    shapes.extend([(16384, 16384, 12288), (16384, 8192, 12288), (8192, 16384, 12288)])
    shapes.extend([(8192, n, 6144) for n in (32, 64, 128, 256, 1024)])
    # Compare CTA group and multicast, then restrict the A/B ring only.
    plan = [
        (2, 256, 1, 0),
        (1, 256, 1, 0),
        (2, 128, 1, 0),
        (1, 128, 1, 0),
        (2, 256, 2, 0),
        (2, 256, 4, 0),
        (2, 256, 1, 3),
        (2, 256, 1, 2),
    ]
    if mode == "pilot":
        plan = plan[:1]
        shapes = [(1024, 1024, 1536), (8192, 32, 6144), (2048, 4096, 6144)]
    if mode == "edge":
        plan = plan[:4]
        # Put logical N on the leading dimension to meet the 32-byte
        # contiguous C alignment even when N is 8 or 16. D = B @ A.T.
        shapes = list(
            product(
                (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096),
                (8192,),
                (384, 768, 1536, 4096, 6144, 8192),
            )
        )
    if mode == "depth":
        plan = plan[6:]
    if mode == "main":
        plan = plan[:6]
    if mode == "narrow":
        plan = plan[:4]
        shapes = [(8192, n, 6144) for n in (32, 64, 128, 256, 512, 1024, 2048, 4096)]
    if mode == "wide":
        plan = plan[:6]
        shapes = [s for s in shapes if s[1] >= 128]
    data, ref = inputs(1024, 1024, 1536, vec)
    compiled = {}
    for group, tn, cl, cap in plan:
        for inst in ((64, 96, 16) if vec == 16 else (64, 96)):
            if inst == 16 and cap:
                continue
            args = params(inst, vec, data)
            name = f"k{inst}_g{group}_n{tn}_mult{cl}_cap{cap}"
            t0 = time.perf_counter()
            f = compile_kernel(out / name, inst, vec, group, tn, cl, args, stream, cap)
            jit = time.perf_counter() - t0
            data[-1].fill_(float("nan"))
            t0 = time.perf_counter()
            f(*args, stream)
            torch.cuda.synchronize()
            first = time.perf_counter() - t0
            torch.testing.assert_close(data[-1], ref, atol=0, rtol=0)
            sass(out / name, inst, group, vec)
            meta = json.loads((out / name / "meta.json").read_text())
            (out / name / "startup.json").write_text(
                json.dumps({"jit_s": jit, "first_call_sync_s": first}, indent=2)
            )
            compiled[name] = f, inst, int(meta["num_ab_stage"])
    with (out / "samples.csv").open("x") as fh, (out / "checks.csv").open("x") as ch:
        samples = csv.writer(fh)
        checks = csv.writer(ch)
        samples.writerow(
            "kernel,m,n,k,vec,ab_stages,prep,trial,reps,us,tflops,logical_input_bytes,output_bytes,unix_ns".split(
                ","
            )
        )
        checks.writerow("kernel,m,n,k,seed,numel,max_abs_diff,bad".split(","))
        random.seed(493)
        for m, n, k in shapes:
            data, ref = inputs(max(128, m), max(n, 128), k, vec)
            if m < 128:
                a, b, sa, sb, da, db, c = data
                data = (
                    a[:m],
                    b,
                    sa,
                    sb,
                    da[:m],
                    db,
                    torch.empty((m, n), device="cuda", dtype=c.dtype),
                )
                ref = ref[:m]
            if n < 128:
                a, b, sa, sb, da, db, c = data
                data = (
                    a,
                    b[:n],
                    sa,
                    sb,
                    da,
                    db[:n],
                    torch.empty((m, n), device="cuda", dtype=c.dtype),
                )
                ref = ref[:, :n]
            batch = 16 if m * n * k < 1e11 else (3 if m * n * k < 1e12 else 1)
            jobs = []
            for name, (f, inst, stages) in compiled.items():
                args = params(inst, vec, data)
                call = lambda f=f, args=args: f(*args, stream)
                data[-1].fill_(float("nan"))
                call()
                diff = (data[-1].float() - ref.float()).abs()
                bad = (diff != 0).sum().item()
                checks.writerow(
                    [
                        name,
                        m,
                        n,
                        k,
                        73198 + max(m, 128) + max(n, 128) + k,
                        m * n,
                        diff.max().item(),
                        bad,
                    ]
                )
                ch.flush()
                if bad:
                    raise ValueError((name, m, n, k, bad))
                # Pre-read with one untimed identical GEMM inside the graph.
                for prep, action, reps in [("repeat", call, batch), ("evicted", evict, 1)]:
                    run_it = timed(call, reps, action)
                    jobs.append((name, inst, stages, prep, reps, run_it))
            for trial in range(-2, 15):
                random.shuffle(jobs)
                for name, inst, stages, prep, reps, run_it in jobs:
                    us = run_it()
                    if trial < 0:
                        continue
                    assert us > 0
                    b = (m + n) * k
                    payload = 2 * b if inst == 16 else b // 2 + b // vec
                    samples.writerow(
                        [
                            name,
                            m,
                            n,
                            k,
                            vec,
                            stages,
                            prep,
                            trial,
                            reps,
                            us,
                            2 * m * n * k / (us * 1.0e6),
                            payload,
                            2 * m * n,
                            time.time_ns(),
                        ]
                    )
            fh.flush()
            print("done", m, n, k, flush=True)
    (out / "COMPLETE").write_text(str(time.time()))


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.cuda.stream(torch.cuda.Stream()):
        run(pathlib.Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3])
