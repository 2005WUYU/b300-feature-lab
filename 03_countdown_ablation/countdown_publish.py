"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：训练卡可以分段直推，采样卡始终只读上一次核验成功的版本。
前因：零优势批没有P4，批号、真实更新数和实际发布数可能不同。
过程：训练前八卡确认读者退出，训练后核对各卡版本并等待末段直推。
后果：未变版本可继续复用，独立核验只在成功发布时消耗一个序号。
"""

from dataclasses import dataclass
import time

import torch
import torch.distributed as dist

from ablation import TP
from b300_ipc_nvfp4 import AdamPush
import b300_nvfp4_sync as nvfp4
from b300_optim import WireAdam, bind_ranges


@dataclass
class Publications:
    """背景：初始整片已按序号零核验。前因：采样进程没有优化器。
    过程：在八卡分别保留已核验版本和发布计数。后果：跳步不会复用已用的快验序号。
    """
    overlap: bool
    skip: bool
    version: int = 0
    count: int = 0
    push: AdamPush | None = None

    def attach(self, rank: int, opt: WireAdam, transfer: nvfp4.Transfer, weights: dict[str, torch.Tensor]) -> None:
        """背景：只有训练卡发射分段更新。前因：采样卡导出的地址不能当成本地优化器权重。
        过程：启动时绑定优化器和两条发布流，核对参数身份。后果：每段完成后立即排入对应的读操作。
        """
        assert self.overlap and isinstance(opt, WireAdam), "分段发布必须使用融合优化器"
        assert transfer.mode == "pipelined" and transfer.chunk == 8, "需要采样卡导出和八层分块"
        assert all(weights[name] is p for name, p in opt.params), "量化源与训练权重不一致"
        self.push = AdamPush(rank, transfer.compact, weights, transfer.compute, transfer.copy)
        bind_ranges(opt, transfer.compact.weights, self.push.enqueue)

    def agree(self, wire: torch.Tensor, stats: dict | None) -> bool:
        """背景：四张训练卡各自持有步号，四张采样卡持有上版。前因：只有同意跳步才能省去发布。
        过程：每卡提交上版、发布数、更新位和新步号，采样卡用负一标明角色。
        后果：八卡看见同一张小表，任意步号或标记分歧都会在核验前被拒绝。
        """
        changed, step = (-1, self.version) if stats is None else (int(stats["updated"]), stats["optimizer_step"])
        # 按第零维拼接八个单行张量，Gloo与NCCL使用相同的分片形状。
        row = wire.new_tensor([[self.version, self.count, changed, step]], dtype=torch.int64)
        rows = row.new_empty((2 * TP, 4))  # [R,F | 8,4 | int64 | 每卡一行版本信息]
        dist.all_gather_single(rows, row)
        reports = rows.tolist()
        old, count, change, new = reports[0]
        assert change in (0, 1) and new == old + change, "优化器版本推进异常"
        assert reports[:TP] == [reports[0]] * TP, "训练卡更新标记或版本不一致"
        assert reports[TP:] == [[old, count, -1, old]] * TP, "采样卡版本或发布计数不一致"
        return bool(change)

    def finish(self, rank: int, source: int, wire: torch.Tensor, weights: dict[str, torch.Tensor],
               transfer: nvfp4.Transfer | None, direct: bool, stats: dict | None, trained: float,
               trace: bool) -> tuple[bool, float, float]:
        """背景：训练返回时最后一段量化和复制可能仍在进行。前因：提前全卡同步会隐藏刷新尾部。
        过程：等待末次复制，八卡核对版本并会合，再执行一次独立核验；无更新按开关跳过或串行重发。
        后果：返回实际发布标记、暴露的刷新毫秒及核验终点，保留默认串行计时。
        """
        if not self.overlap:
            dist.barrier()
        if trace:
            if not self.overlap:
                torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("ipc")
        if self.overlap and rank < TP:
            assert self.push is not None and stats is not None, "训练卡缺少分段计划或统计"
            if stats["updated"]:
                self.push.join()
            else:
                assert self.push.next_chunk == 0, "未更新批不能有在途直推"
        changed = self.agree(wire, stats) if self.overlap or self.skip else True
        if self.skip and not changed:
            if transfer is not None:
                transfer.compact.verify_ms = transfer.digest_ms = 0.0
            end = time.perf_counter()
            return False, (end - trained) * 1000, end
        publication = self.count + 1
        if self.overlap and changed:
            assert transfer is not None and transfer.compact.wire is wire and transfer.compact.source == source, "分段发布地址改变"
            # 四个发送端均已等待末段DMA，八卡会合后才允许核验或下一轮图重放。
            dist.barrier()
            torch.cuda.synchronize()
            copied = (time.perf_counter() - trained) * 1000
            nvfp4.verify(rank, transfer, publication)
        else:
            # 未开启跳过时，同分批也按原路径重发并核验一次。
            start = trained if self.skip or self.overlap else None
            copied = nvfp4.update(rank, source, wire, weights, transfer, direct, publication, start)
        self.count = publication
        if self.overlap or self.skip:
            self.version += int(changed)
        return True, copied, time.perf_counter()
