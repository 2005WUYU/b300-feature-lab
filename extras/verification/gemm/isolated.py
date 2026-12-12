"""Sustained, balanced 4096-call epochs of the original large GEMM, same cubins enforced offline."""

from pathlib import Path
import os, sys, csv, time, hashlib, json, subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "extended" / "stream"))
from gemm import inputs, params, compile_kernel, torch, cuda
import pynvml as nv

gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
assert gpu in (4, 5) and torch.cuda.device_count() == 1
props = torch.cuda.get_device_properties(0)
nv.nvmlInit()
handle = nv.nvmlDeviceGetHandleByIndex(gpu)
assert str(props.uuid) in nv.nvmlDeviceGetUUID(handle)
out = Path(sys.argv[1]).resolve()
out.mkdir()
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.set_float32_matmul_precision("highest")


def read_sensors():
    return [
        nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
        nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_MEM),
        nv.nvmlDeviceGetPowerUsage(handle),
        nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU),
        nv.nvmlDeviceGetCurrentClocksThrottleReasons(handle),
        nv.nvmlDeviceGetTotalEnergyConsumption(handle),
    ]


def setup(v, k, data, ref, stream):
    args = params(k, v, data)
    d = out / f"v{v}_k{k}"
    fn = compile_kernel(d, k, v, 2, 256, 1, args, stream)
    (cubin,) = d.glob("*.cubin")
    sass = subprocess.check_output(["cuobjdump", "--dump-sass", cubin], text=True)
    (d / "kernel.sass").write_text(sass)
    data[-1].fill_(float("nan"))
    fn(*args, stream)
    assert torch.equal(data[-1], ref)
    graph = torch.cuda.CUDAGraph()
    start, end = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
    torch.cuda.synchronize()
    graph.capture_begin()
    start.record()
    for _ in range(64):
        fn(*args, stream)
    end.record()
    graph.capture_end()
    graph.replay()
    torch.cuda.synchronize()

    def step(_keepalive=(fn, args, stream, data)):
        graph.replay()
        torch.cuda.current_stream().synchronize()
        return start.elapsed_time(end) * 1000 / 64

    return step


with torch.cuda.stream(torch.cuda.Stream()), (out / "stress.csv").open("x") as fh:
    wr = csv.writer(fh)
    wr.writerow(
        "gpu,vec,epoch,inst,block,reps,us,start_ns,end_ns,sm_mhz,mem_mhz,power_mw,temp,throttle,energy_mj".split(
            ","
        )
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for v in [int(sys.argv[2])]:
        data, ref = inputs(8192, 16384, 12288, v)
        jobs = {k: setup(v, k, data, ref, stream) for k in (64, 96)}
        order = [64, 96, 96, 64, 96, 64, 64, 96]
        if gpu == 5:
            order = [160 - k for k in order]
        for epoch, k in enumerate(order):
            for b in range(64):
                t = time.time_ns()
                us = jobs[k]()
                t2 = time.time_ns()
                wr.writerow([gpu, v, epoch, k, b, 64, us, t, t2, *read_sensors()])
            fh.flush()
            print(time.time(), gpu, v, epoch, k, flush=True)
        assert torch.equal(data[-1], ref)
        del jobs, data, ref
(out / "COMPLETE").write_text(str(time.time()))
