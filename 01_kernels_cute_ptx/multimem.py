"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：4卡部分和应只计算一次，吞吐须另行计时。
前因：得到多播地址不证明机器码包含归约，也不证明各卡收到同样的数值。
过程：先限定本库目标与SASS指令，再核对64行BF16和FP8的逐元素结果。
后果：同一TP4入口可选择NCCL或多播，量化的刻度与幅度在进入内核前检查。
"""

import ctypes
import json
import math
import os
from pathlib import Path
import re
import subprocess

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from ablation import AblationConfig, TP, v11, v12
from b300_micro_rl import HIDDEN, TIMEOUT, WORLD, local_group
from prepare_assets import LAB

LIBRARY = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "multimem.so"
ROWS = 64
VECTOR_BYTES = 16
FP8 = torch.float8_e4m3fn
MAX_FP8 = torch.finfo(FP8).max
BARRIER_MS = 30000


def audit_sass(library: Path) -> dict[str, int]:
    """背景：同一个源文件会生成BF16与FP8两个专用内核。
    前因：只查ELF架构会遗漏其中任一路径的指令退化。
    过程：逐函数核对LDGMC向量类型和128位系统域写回，禁止HGMMA、整型及双精度矩阵乘。
    后果：返回静态指令条数，实际数值由随后八卡运行检验。
    """
    text = subprocess.check_output(["cuobjdump", "--dump-sass", str(library)], text=True)
    assert set(re.findall(r"arch = (\w+)", text)) == {"sm_103a"}, "必须只编译sm_103a原生ELF"
    counts = {}
    for section in re.split(r"\s*Function\s*:\s*", text)[1:]:
        if "reduce_tp4" not in section:
            continue
        kind = "E4M3x16" if "ILb1E" in section else "BF16x8"
        hits = section.count(f"LDGMC.E.HPADD.{kind}.RN.STRONG.SYS")
        assert hits and "STG.E.128.STRONG.SYS" in section, f"{kind}未命中系统域向量归约和写回"
        assert not re.search(r"HGMMA|IMMA|DMMA", section), "通信函数出现无关矩阵乘指令"
        counts[kind] = hits
    assert set(counts) == {"BF16x8", "E4M3x16"}, "两个格式的SASS必须分别核验"
    return counts


def validate_fp8(scales: list[float], max_abs: float) -> None:
    """背景：4卡在同一个FP8刻度下各贡献112，合计448。
    前因：不同刻度无法直接相加，单卡超过112时最坏情况会溢出。
    过程：要求4份刻度均相同、有限且为正，再核对所有卡的已量化绝对值上界。
    后果：错误在启动前报告，正常计算无需从GPU逐元素同步。
    """
    assert len(scales) == TP and len(set(scales)) == 1, "FP8多播前必须统一4卡刻度"
    assert math.isfinite(scales[0]) and scales[0] > 0, "全局缩放必须为有限正数"
    assert 0 <= max_abs <= MAX_FP8 / TP, "单卡量化幅值超过112，四卡同号和可能超过448"


def tp4_sum(row: torch.Tensor, group: dist.ProcessGroup, cfg: AblationConfig,
            mapping: symm._SymmetricMemory, library: ctypes.CDLL,
            scales: list[float], max_abs: float) -> None:
    """背景：64行各2048个元素共131072个位置。
    前因：多播地址由4卡共同绑定，误用普通张量地址或非零偏移会写入错误位置。
    过程：检查映射与数据指针，在同一CUDA流按先写入、再归约、最后读取的顺序放置屏障。
    后果：4卡读取同一结果，只有use_nvswitch4_multimem_reduce决定归约方式。
    """
    assert group.size() == TP and row.is_cuda and row.is_contiguous(), "要求TP4且输入在GPU上连续"
    assert row.get_device() == torch.cuda.current_device(), "通信流与多播地址必须属于同一张卡"
    assert row.dtype in (torch.bfloat16, FP8), "归约只接收BF16和E4M3，不允许INT8或FP64张量"
    if not cfg.use_nvswitch4_multimem_reduce:
        assert row.dtype == torch.bfloat16, "NCCL基线只使用BF16残差"
        dist.all_reduce(row, group=group)
        return
    assert mapping.world_size == TP and mapping.rank == group.rank(), "对称内存与当前TP4组不符"
    assert mapping.multicast_ptr and not mapping.offset, "必须使用已绑定且无偏移的多播地址"
    assert row.data_ptr() == mapping.buffer_ptrs[group.rank()], "多播缓冲区和本地张量基址不符"
    assert row.nbytes <= mapping.buffer_size and row.nbytes % (TP * VECTOR_BYTES) == 0, "每卡需分得完整16字节向量"
    if row.dtype == FP8:
        validate_fp8(scales, max_abs)
    mapping.barrier(timeout_ms=BARRIER_MS)
    stream = torch.cuda.current_stream(row.device)
    code = library.launch_tp4(mapping.multicast_ptr, row.nbytes, group.rank(), int(row.dtype == FP8), stream.cuda_stream)
    if code:
        raise RuntimeError(f"多播内核发射失败，CUDA错误码{code}")
    mapping.barrier(timeout_ms=BARRIER_MS)


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == WORLD and int(os.environ["RANK"]) == rank, "仅支持单机8进程"
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    assert torch.cuda.get_device_capability() == (10, 3), "编译目标sm_103a与当前设备不一致"
    if rank == 0:
        counts = audit_sass(LIBRARY)
        # 背景：4卡共享刻度1且每卡不超过112时可安全相加。
        # 前因：若错误输入实际送入内核，结果可能饱和。
        # 过程：在CPU检查单卡120及其中1卡刻度翻倍两个反例。
        # 后果：仅在两种错误均被拒绝后才允许启动GPU归约。
        for invalid_scales, invalid_bound in (([1.0] * TP, 120.0), ([1.0, 1.0, 1.0, 2.0], 112.0)):
            try:
                validate_fp8(invalid_scales, invalid_bound)
            except AssertionError:
                continue
            raise RuntimeError("FP8刻度或幅值检查失效")
    lib = ctypes.CDLL(str(LIBRARY))
    lib.launch_tp4.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.launch_tp4.restype = ctypes.c_int
    dist.init_process_group("nccl", device_id=device, timeout=TIMEOUT)
    try:
        group = local_group(rank)
        shape = (ROWS, HIDDEN)
        base = torch.arange(ROWS * HIDDEN, device=device, dtype=torch.int32)  # [T*H | 131072 | int32 | 连续]
        positions = base.reshape(shape)  # [T,H | 64,2048 | int32 | 行主序]
        # 背景：4卡同时复用同一块多播地址且每轮改变输入。
        # 前因：仅用常数无法发现向量内字节顺序和陈旧读数。
        # 过程：BF16逐位置对照NCCL，FP8使用可精确表示的值并覆盖112上界。
        # 后果：验证整组每一个位置及缓冲区复用，避免对低精度误差放宽容差。
        for precision in (torch.bfloat16, FP8):
            row = symm.empty(shape, dtype=precision, device=device)  # [T,H | 64,2048 | bf16或E4M3 | 对称内存]
            mapping = symm.rendezvous(row, group)
            for step in range(3):
                if precision == torch.bfloat16:
                    row.copy_((positions + step + rank) % 31 - 15)
                    reference = row.clone()  # [T,H | 64,2048 | bf16 | 行主序]
                    tp4_sum(reference, group, v11, mapping, lib, [], 0)
                    scales, bound = [], 0
                else:
                    values = (positions + step) % 7 - 3 + rank % TP  # [T,H | 64,2048 | int32 | 行主序]
                    if step == 2:
                        values.fill_(int(MAX_FP8 / TP))
                    row.copy_(values.float())
                    reference = values.float()  # [T,H | 64,2048 | fp32 | 行主序]
                    dist.all_reduce(reference, group=group)
                    scales, bound = [1.0] * TP, float(values.abs().max().item())
                tp4_sum(row, group, v12, mapping, lib, scales, bound)
                assert torch.equal(row.float(), reference.float()), f"第{rank}卡{precision}第{step}轮归约错误"
            dist.barrier(group=group)
        dist.barrier()
        if rank == 0:
            print(json.dumps({"status": "correctness_only", "groups": WORLD // TP,
                              "rows": ROWS, "hidden": HIDDEN, "rounds_per_dtype": 3,
                              "static_sass": counts, "fp8_boundary": MAX_FP8}), flush=True)
    finally:
        dist.destroy_process_group()
