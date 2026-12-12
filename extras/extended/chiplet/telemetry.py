"""Optional standalone replay sampler. Only polls NVML devices 2 and 3."""

import csv, signal, sys, time
import pynvml as p

running = True


def stop(*args):
    global running
    running = False


signal.signal(signal.SIGTERM, stop)
p.nvmlInit()
pairs = [(i, p.nvmlDeviceGetHandleByIndex(i)) for i in (2, 3)]
with open(sys.argv[1], "x", buffering=1) as f:
    w = csv.writer(f)
    w.writerow(
        "unix_ns,index,sm_mhz,mem_mhz,temp_c,power_mw,energy_mj,gpu_pct,mem_pct,throttle_mask".split(
            ","
        )
    )
    until = time.monotonic()
    while running:
        for i, h in pairs:
            t = time.time_ns()
            u = p.nvmlDeviceGetUtilizationRates(h)
            w.writerow(
                [
                    t,
                    i,
                    p.nvmlDeviceGetClockInfo(h, p.NVML_CLOCK_SM),
                    p.nvmlDeviceGetClockInfo(h, p.NVML_CLOCK_MEM),
                    p.nvmlDeviceGetTemperature(h, p.NVML_TEMPERATURE_GPU),
                    p.nvmlDeviceGetPowerUsage(h),
                    p.nvmlDeviceGetTotalEnergyConsumption(h),
                    u.gpu,
                    u.memory,
                    p.nvmlDeviceGetCurrentClocksThrottleReasons(h),
                ]
            )
        until = max(until + 0.05, time.monotonic())
        time.sleep(max(until - time.monotonic(), 0))
p.nvmlShutdown()
