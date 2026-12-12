"""Sample every device visible to NVML until OUTPUT with suffix .stop exists."""

import argparse
import csv
import math
import time
from pathlib import Path

COLUMNS = (
    "unix_ns",
    "index",
    "sm_mhz",
    "mem_mhz",
    "temp_c",
    "power_mw",
    "energy_mj",
    "gpu_pct",
    "mem_pct",
    "free_bytes",
    "pcie_gen",
    "pcie_width",
    "throttle_mask",
)


def interval_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("interval must be finite and positive")
    return seconds


def sample(nvml, index, handle):
    """Keep a blank cell if a particular counter is unavailable."""

    def query(name, *args):
        fn = getattr(nvml, name, None)
        if fn is None:
            return None
        try:
            return fn(handle, *args)
        except nvml.NVMLError:
            return None

    timestamp = time.time_ns()
    usage = query("nvmlDeviceGetUtilizationRates")
    memory = query("nvmlDeviceGetMemoryInfo")
    throttle = query("nvmlDeviceGetCurrentClocksEventReasons")
    if throttle is None:
        throttle = query("nvmlDeviceGetCurrentClocksThrottleReasons")
    return (
        timestamp,
        index,
        query("nvmlDeviceGetClockInfo", nvml.NVML_CLOCK_SM),
        query("nvmlDeviceGetClockInfo", nvml.NVML_CLOCK_MEM),
        query("nvmlDeviceGetTemperature", nvml.NVML_TEMPERATURE_GPU),
        query("nvmlDeviceGetPowerUsage"),
        query("nvmlDeviceGetTotalEnergyConsumption"),
        getattr(usage, "gpu", None),
        getattr(usage, "memory", None),
        getattr(memory, "free", None),
        query("nvmlDeviceGetCurrPcieLinkGeneration"),
        query("nvmlDeviceGetCurrPcieLinkWidth"),
        throttle,
    )


def monitor(nvml, output, interval):
    stop = output.with_suffix(".stop")
    if stop == output or stop.exists():
        raise ValueError(f"Conflicting stop file {stop}")
    nvml.nvmlInit()
    try:
        devices = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(nvml.nvmlDeviceGetCount())]
        if not devices:
            raise RuntimeError("NVML returned no devices")
        with output.open("x", newline="", encoding="utf-8") as stream:
            rows = csv.writer(stream)
            rows.writerow(COLUMNS)
            deadline = time.monotonic()
            while not stop.exists():
                for index, handle in enumerate(devices):
                    rows.writerow(sample(nvml, index, handle))
                stream.flush()
                deadline = max(deadline + interval, time.monotonic())
                # Check the sentinel even when using long sample periods.
                while not stop.exists():
                    delay = deadline - time.monotonic()
                    if delay <= 0:
                        break
                    time.sleep(min(delay, 0.25))
    finally:
        nvml.nvmlShutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new CSV file in an existing directory")
    parser.add_argument(
        "interval",
        type=interval_seconds,
        nargs="?",
        default=0.05,
        help="seconds between sampling rounds (default 0.05)",
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"refusing to replace {args.output}")

    import pynvml

    monitor(pynvml, args.output, args.interval)


if __name__ == "__main__":
    main()
