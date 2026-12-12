"""Identical dense BF16 inputs for static and cluster-launch-control scheduling."""

import gemm
from sweep import *


def aligned_kernel(out):
    # The bundled 4.5 example's four-int CLC response has 8B inferred alignment.
    # CuTe DSL 4.6.2 validates the 128-bit shared load. Align the allocation itself.
    src = (root / "dense_gemm_persistent_dynamic.py").read_text()
    field = "clc_response: cute.struct.MemRange[cutlass.Int32, 4]"
    assert src.count(field) == 1
    path = out / "dynamic_aligned.py"
    path.write_text(
        src.replace(
            field, "clc_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]"
        )
    )
    sys.path.insert(0, str(out))
    import dynamic_aligned

    return dynamic_aligned


def run(out):
    out.mkdir()
    dyn = aligned_kernel(out)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cfgs = []
    data, ref = inputs(1024, 1024, 1536, 16)
    for sched, module in (("static", dense), ("clc", dyn)):
        gemm.dense = module
        for group in (1, 2):
            name = f"{sched}_g{group}"
            f = compile_kernel(out / name, 16, 16, group, 256, 1, params(16, 16, data), stream)
            sass(out / name, 16, group, 16)
            ptx = next((out / name).glob("*.ptx")).read_text()
            assert ("clusterlaunchcontrol.try_cancel" in ptx) == (sched == "clc")
            cfgs.append((name, f))
    with (out / "samples.csv").open("x") as fh:
        w = csv.writer(fh)
        w.writerow("name,m,n,k,bad,trial,reps,us,tflops".split(","))
        for m, n, k in product(
            (512, 2048, 4096, 8192, 16384), (1024, 4096, 8192), (768, 3072, 6144)
        ):
            data, ref = inputs(m, n, k, 16)
            args = params(16, 16, data)
            jobs = []
            reps = 8 if m * n * k < 1e11 else 2
            for name, f in cfgs:
                data[-1].fill_(float("nan"))
                f(*args, stream)
                torch.testing.assert_close(data[-1], ref, rtol=0, atol=0)

                def op(f=f):
                    f(*args, stream)

                jobs.append((name, timed(op, reps, op)))
            for i in range(-2, 15):
                for name, fn in jobs[:: (-1 if i % 2 else 1)]:
                    us = fn()
                    if i >= 0:
                        w.writerow([name, m, n, k, 0, i, reps, us, 2 * m * n * k / (us * 1e6)])
            fh.flush()
    (out / "COMPLETE").write_text(str(time.time()))


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.cuda.stream(torch.cuda.Stream()):
        run(pathlib.Path(sys.argv[1]).resolve())
