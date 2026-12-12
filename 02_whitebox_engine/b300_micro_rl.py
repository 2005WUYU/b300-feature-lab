"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：训练卡0..3与采样卡4..7各组成一个TP4组。
前因：把8卡合成一个归约组，或在采样未完成时复用训练缓冲区，会破坏策略一致性。
过程：先校验两组归约及对称地址，再从4个独立训练进程导出CUDA句柄，各原位更新两次。
后果：直接执行时验证4+4数据通路，连续训练复用相同的持久映射。
"""

import ctypes
from dataclasses import dataclass
from datetime import timedelta
from importlib.metadata import version
import json
import os
import subprocess
import time

from cuda.bindings import runtime as rt
import pynvml as nvml
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from ablation import ROOT, TP

WORLD = TP * 2
HANDLE_BYTES = 64
HIDDEN = 2048
IPC_BYTES = HIDDEN * 2
TIMEOUT = timedelta(minutes=10)


def cuda_result(result: tuple) -> tuple:
    """背景：CUDA绑定将错误码放在返回元组的第0项。
    前因：使用无效句柄继续复制会使错误出现在后续同步处。
    过程：逐次核对返回码，失败时立即抛出CUDA原始错误。
    后果：调用者只接收成功创建的指针或句柄。
    """
    if result[0] != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA调用失败，返回{result[0]}")
    return result[1:]


def local_group(rank: int) -> dist.ProcessGroup:
    """背景：0..3训练与4..7采样都使用组内编号0..3。
    前因：NCCL要求所有进程按相同顺序创建子组。
    过程：8个进程都先建训练组，再建采样组。
    后果：每个进程只在自己的四卡组上归约。
    """
    train = dist.new_group(list(range(TP)), timeout=TIMEOUT)
    sample = dist.new_group(list(range(TP, WORLD)), timeout=TIMEOUT)
    return train if rank < TP else sample


def check_tp(group: dist.ProcessGroup, rank: int, device: torch.device) -> bool:
    """背景：每卡1行2048个BF16元素占4096字节。
    前因：仅取得对称地址无法说明其对应的远端卡号正确。
    过程：组内求和应分别为10和26，再从下一张卡映射读取其原始编号。
    后果：能区分NCCL求和错误、对称地址错位与未分配多播地址。
    """
    row = symm.empty(HIDDEN, dtype=torch.bfloat16, device=device)  # [H | 2048 | bf16 | 连续]
    row.fill_(rank + 1)
    total = row.clone()  # [H | 2048 | bf16 | 连续]
    dist.all_reduce(total, group=group)
    expected = sum(range(1, TP + 1)) + (rank // TP) * TP * TP
    assert (total == expected).all().item(), f"组内NCCL归约应为{expected}，请核对训练与采样组"
    mapping = symm.rendezvous(row, group)
    peer = (rank + 1) % TP
    mapping.barrier(timeout_ms=30000)
    remote = mapping.get_buffer(peer, row.shape, row.dtype)  # [H | 2048 | bf16 | 对端映射]
    valid = (remote == rank // TP * TP + peer + 1).all().item()
    mapping.barrier(timeout_ms=30000)
    torch.cuda.synchronize()
    assert valid, "读取的对端行与TP组内下一张卡的编号不一致"
    return bool(mapping.multicast_ptr)


def open_pair(rank: int, device: torch.device, size: int) -> int:
    """背景：训练卡2导出的64字节句柄应由采样卡6打开。
    前因：PyTorch缓存分配器返回的子区间不一定是cudaMalloc的基址。
    过程：训练卡单独分配精确长度的导出区，每对卡只交换一次句柄。
    后果：采样卡反复使用同一跨卡地址，直到全部更新完成。
    """
    owner = rank % TP
    training = rank < TP
    wire = torch.empty(HANDLE_BYTES, dtype=torch.uint8, device=device)  # [B | 64 | uint8 | 句柄字节]

    if training:
        source, = cuda_result(rt.cudaMalloc(size))
        handle, = cuda_result(rt.cudaIpcGetMemHandle(source))
        raw = ctypes.string_at(handle.getPtr(), HANDLE_BYTES)
        wire.copy_(torch.tensor(list(raw), dtype=torch.uint8))
        transfer = dist.P2POp(dist.isend, wire, owner + TP)
    else:
        transfer = dist.P2POp(dist.irecv, wire, owner)
    for work in dist.batch_isend_irecv([transfer]):
        work.wait()
    if not training:
        handle = rt.cudaIpcMemHandle_t()
        ctypes.memmove(handle.getPtr(), bytes(wire.tolist()), HANDLE_BYTES)
        source, = cuda_result(rt.cudaIpcOpenMemHandle(handle, rt.cudaIpcMemLazyEnablePeerAccess))
    return source


def close_pair(rank: int, source: int) -> None:
    """背景：采样卡仍可能有未结束的跨卡读取。
    前因：导出卡不能先释放映射。
    过程：关闭导入端，8卡会合后再释放导出端。
    后果：下一次运行重新建立映射，不复用过期地址。
    """
    torch.cuda.synchronize()
    if rank >= TP:
        cuda_result(rt.cudaIpcCloseMemHandle(source))
    dist.barrier()
    if rank < TP:
        cuda_result(rt.cudaFree(source))


@dataclass
class ExportView:
    """CUDA数组接口只负责别名，独立导出区的释放仍由close_pair负责。"""
    __cuda_array_interface__: dict


def exported(source: int, size: int, device: torch.device) -> torch.Tensor:
    """背景：35B每轮每卡有约17.37GB连续分片。
    前因：先把训练分片复制到入口固定的导出区会重复读写一整份权重。
    过程：在训练卡上将独立分配的导出区作为一维字节数组交给Torch，核实地址一致。
    后果：AdamW回写的正是采样端映射的分片，生命周期与持久句柄相同。
    """
    assert source and size > 0 and device.index == torch.cuda.current_device(), "导出区设备或长度错误"
    view = ExportView(dict(shape=(size,), typestr="|u1", version=3, data=(source, False)))
    wire = torch.as_tensor(view, device=device)  # [B | 17372518816 | uint8 | 同一导出区]
    assert wire.data_ptr() == source and wire.nbytes == size and wire.dtype == torch.uint8, "禁用隐式复制"
    return wire


@torch.no_grad()
def refresh(rank: int, source: int, wire: torch.Tensor, verify: bool, direct: bool = False) -> float:
    """背景：4B每卡2103142528字节，每轮4对卡并行传输BF16与FP32分片。
    前因：训练端写入导出区和采样端跨卡拉取不能重叠，采样图绑定了固定目标地址。
    过程：直接写导出区或先做一次本卡暂存，再由对端原位读取。另用NCCL独立核对全部字节。
    后果：报告毫秒数包含可选暂存和同步，不含核对，不把整段时延归因到单条NVLink。
    """
    assert wire.dtype == torch.uint8 and wire.is_contiguous() and wire.is_cuda, "权重必须是设备上的连续字节"
    kind = rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    if direct:
        assert rank >= TP or source == wire.data_ptr(), "直接发布需以导出区作为训练权重"
    else:
        if rank < TP:
            cuda_result(rt.cudaMemcpy(source, wire.data_ptr(), wire.nbytes, kind))
            torch.cuda.synchronize()
        dist.barrier()
    if rank >= TP:
        cuda_result(rt.cudaMemcpy(wire.data_ptr(), source, wire.nbytes, kind))
        torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    if verify:
        if rank < TP:
            op = dist.P2POp(dist.isend, wire, rank + TP)
        else:
            expected = torch.empty_like(wire)  # [B | 2103142528 | uint8 | 同卡独立校验区]
            op = dist.P2POp(dist.irecv, expected, rank - TP)
        for work in dist.batch_isend_irecv([op]):
            work.wait()
        if rank >= TP:
            assert torch.equal(wire, expected), f"第{rank}卡的IPC副本与独立传输不同"
        dist.barrier()
    return elapsed


def compare_ipc(rank: int, source: int, wire: torch.Tensor) -> list[dict]:
    """背景：不同训练批有不同计算负载和流同步代价。
    前因：独立运行整段训练后直接相减不能把差异归因于本卡暂存。
    过程：对同一份初始权重交替使用原导出区和第二个暂存区，各预热两次，逐轮独立校验。
    后果：每个计时值包含四对卡并行刷新和同步，校验时间另计。
    """
    staging = open_pair(rank, wire.device, wire.nbytes)
    samples = []
    for i in range(22):
        result = {}
        for direct in ((False, True) if i % 2 == 0 else (True, False)):
            ptr = source if direct else staging
            elapsed = refresh(rank, ptr, wire, True, direct)
            result["direct_ms" if direct else "staged_ms"] = elapsed
        if i >= 2:
            samples.append(result)
    close_pair(rank, staging)
    return samples


def check_ipc(rank: int, device: torch.device) -> None:
    """背景：每个对应卡对连续执行2次4096字节传输。
    前因：只测一次不能排除读取上轮旧值。
    过程：训练卡改变字节，采样卡每次复用同一导入映射。
    后果：两个模式逐个核对后才关闭映射。
    """
    owner = rank % TP
    training = rank < TP
    received = torch.empty(IPC_BYTES, dtype=torch.uint8, device=device)  # [2H | 4096 | uint8 | 原始字节]
    source = open_pair(rank, device, IPC_BYTES)
    valid = True
    for step in range(2):
        value = owner + 1 + step * TP
        if training:
            cuda_result(rt.cudaMemset(source, value, IPC_BYTES))
            cuda_result(rt.cudaDeviceSynchronize())
        dist.barrier()
        if not training:
            copy_kind = rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
            cuda_result(rt.cudaMemcpy(received.data_ptr(), source, IPC_BYTES, copy_kind))
            cuda_result(rt.cudaDeviceSynchronize())
            valid &= (received == value).all().item()
        dist.barrier()
    close_pair(rank, source)
    assert valid, f"采样卡{rank}连续两轮未读到训练卡{owner}的新值"


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == WORLD and int(os.environ["RANK"]) == rank, "必须单机8进程运行"
    assert torch.cuda.device_count() == WORLD, "4+4同驻必须可见8张GPU"
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    prop = torch.cuda.get_device_properties(device)
    assert "B300" in prop.name and (prop.major, prop.minor) == (10, 3), "本检查要求8张sm_103的B300"
    assert torch.cuda.can_device_access_peer(rank, (rank + TP) % WORLD), "对应训推卡对不支持P2P访问"
    if rank == 0:
        import cutlass
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    dist.init_process_group("nccl", device_id=device, timeout=TIMEOUT)
    try:
        group = local_group(rank)
        check_ipc(rank, device)
        multicast = check_tp(group, rank, device)
        nvml.nvmlInit()
        try:
            gpu = nvml.nvmlDeviceGetHandleByUUID(f"GPU-{prop.uuid}")
            watts = nvml.nvmlDeviceGetEnforcedPowerLimit(gpu) // 1000
        finally:
            nvml.nvmlShutdown()
        local = torch.tensor([watts, int(multicast)], dtype=torch.int32, device=device)  # [N | 2 | int32 | 连续]
        rows = torch.empty((WORLD, 2), dtype=torch.int32, device=device)  # [G,N | 8,2 | int32 | 行主序]
        dist.all_gather_single(rows, local)
        assert all(x[1] for x in rows.tolist()), "至少一张卡没有取得多播地址，不能启用multimem"
        if rank == 0:
            packages = ("torch", "nvidia-cutlass-dsl", "flash-linear-attention", "slime")
            print(json.dumps({
                "status": "connectivity_only",
                "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
                "packages": {name: version(name) for name in packages},
                "cutlass": cutlass.__file__, "fla": chunk_gated_delta_rule.__module__,
                "enforced_power_w": [x[0] for x in rows.tolist()], "gpu": prop.name,
                "nccl_tp4_groups": 2, "ipc_pairs": TP, "ipc_updates": 2, "multicast_mappings": WORLD,
            }), flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()
