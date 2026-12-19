"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：4卡部分和应只计算一次，吞吐须另行计时。
前因：得到多播地址不证明机器码包含归约，也不证明各卡收到同样的数值。
过程：先限定本库目标与SASS指令，再核对64行BF16和FP8的逐元素结果。
后果：同一TP4入口可选择NCCL或多播，量化的刻度与幅度在进入内核前检查。
"""

import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "03_countdown_ablation", _ROOT / "02_whitebox_engine"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from b300_ops import comm
from b300_ops.comm import BARRIER_MS, FP8, MAX_FP8
from ablation import AblationConfig, TP, v11, v12
from b300_micro_rl import HIDDEN, TIMEOUT, WORLD, local_group
from prepare_assets import LAB

LIBRARY = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "multimem.so"
ROWS = 64
VECTOR_BYTES = 16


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
    try:
        comm.validate_fp8_scales(scales, max_abs)
    except ValueError as error:
        raise AssertionError(str(error)) from error


def tp4_sum(row: torch.Tensor, group: dist.ProcessGroup, cfg: AblationConfig,
            mapping: symm._SymmetricMemory, library: ctypes.CDLL,
            scales: list[float], max_abs: float) -> None:
    """背景：旧接口的两条路径都要求当前设备上的四卡组。
    前因：通用通信允许其他组规模，且用ValueError报告错误输入。
    过程：保留旧设备和组约束，由通用接口检查映射并按开关执行原位求和。
    后果：旧调用方仍收到AssertionError，内核启动错误继续向上传播。
    """
    assert group.size() == TP and row.is_cuda, "要求TP4且输入在GPU上"
    assert row.get_device() == torch.cuda.current_device(), "通信流与多播地址必须属于同一张卡"
    try:
        comm.tp4_multimem_sum(row, group, cfg.use_nvswitch4_multimem_reduce, mapping, library, scales, max_abs)
    except ValueError as error:
        raise AssertionError(str(error)) from error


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
    lib = comm.bind_multimem(explicit=LIBRARY)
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
