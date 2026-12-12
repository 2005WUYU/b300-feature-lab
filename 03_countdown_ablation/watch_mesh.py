"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：八张B300上四个训练进程还通过CUDA直接分配IPC区。
前因：只看框架分配峰值会漏掉通信和运行时显存，瞬时功率也不能表示整轮能耗。
过程：父进程每50毫秒轮询八卡NVML，保留单调时钟和设备能耗计数，子进程完成即停止采集。
后果：可用第0卡逐批时间与各卡原始读数复核，采集不改变设备设置。
"""

from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import pynvml as nv

from prepare_assets import LAB, check_storage

PERIOD = 50_000_000


def sample(item: tuple) -> list:
    """背景：每卡五项设备信息由不同接口提供。
    前因：串行查询八卡实测无法稳定维持20Hz。
    过程：线程并行读各自设备，能耗查询前打点，主线程统一按编号写出。
    后果：不把理想周期代替实际采样时间。
    """
    i, gpu = item
    return [time.monotonic_ns(), i, nv.nvmlDeviceGetTotalEnergyConsumption(gpu),
            nv.nvmlDeviceGetPowerUsage(gpu), nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU),
            nv.nvmlDeviceGetMemoryInfo(gpu).used, nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM)]


def record(proc: subprocess.Popen, handles: list, folder: Path, serial: bool) -> None:
    """背景：串行读取八卡有开销，累计睡眠会造成采样周期漂移。
    前因：只标注理想频率会掩盖调度延迟和丢失的采样点。
    过程：每卡记录实际读取时间，每周期对齐下一个未来的时钟刻度。
    后果：保存各卡的能量、功率、温度、显存和时钟，不记录设备序列号。
    """
    with (folder / "devices.csv").open("x") as f, ThreadPoolExecutor(max_workers=8) as pool:
        out = csv.writer(f)
        out.writerow(["ns", "gpu", "mj", "mw", "c", "memory_bytes", "sm_mhz"])
        target = time.monotonic_ns()
        while proc.poll() is None:
            samples = map(sample, enumerate(handles)) if serial else pool.map(sample, enumerate(handles))
            out.writerows(samples)
            now = time.monotonic_ns()
            target += max(1, 1 + (now - target) // PERIOD) * PERIOD
            time.sleep(max(0, target - now) / 1e9)


if __name__ == "__main__":
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需从run_local.sh启动且保留断言")
    check_storage(LAB / "runs", 4 << 30)
    folder = Path(tempfile.mkdtemp(prefix="devices-", dir=LAB / "runs"))
    print(folder, file=sys.stderr, flush=True)
    nv.nvmlInit()
    try:
        assert nv.nvmlDeviceGetCount() == 8, "需要八卡节点"
        handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(8)]
        script = Path(__file__).with_name("countdown_loop.py")
        serial = "--serial-nvml" in sys.argv
        if serial:
            sys.argv.remove("--serial-nvml")
        cmd = ["torchrun", "--standalone", "--nproc-per-node=8", str(script), *sys.argv[1:]]
        with subprocess.Popen(cmd) as proc:
            record(proc, handles, folder, serial)
            sys.exit(proc.wait())
    finally:
        nv.nvmlShutdown()
