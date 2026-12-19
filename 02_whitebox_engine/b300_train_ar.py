"""【建议Review阅读顺序第1/1步】在行数接口和按元素认证的保序归约池之间转换。"""

import ctypes as ct

import torch
import torch.distributed as dist

from _legacy_root import CACHE
from b300_ops import Layout
from b300_ops.comm import train_ar
from b300_ops.comm.train_ar import DirectOutProj, MODES, TrainSum
from models.qwen35_35b_a3b.ep import WIDTH
from models.qwen35_35b_a3b.ep_grad import Combine, DirectCombine, combine as _combine

LIB = CACHE / "train_allreduce.so"
MAX_ROWS = 32768


class TrainAllReducePool:
    """旧接口按2048列的行数查询工作区，底层按元素数保存认证结果。"""

    def __init__(self, group: dist.ProcessGroup, mode: str, max_rows: int = MAX_ROWS) -> None:
        """背景：训练图需要固定容量。前因：调用方按词数请求对称页。
        过程：把词数转换为元素数并构建一次通用池。后果：32K词预算可直接使用。"""
        assert group.size() == 4 and mode in ("borrow", "direct"), "训练保序归约仅支持四卡borrow或direct"
        self.group, self.mode, self.max_rows = group, mode, max_rows
        self.pool = train_ar.TrainAllReducePool(group, mode, max_rows * WIDTH, lib_dir=CACHE)
        self.buf = self.pool.buf
        if self.buf is not None:
            self.stream, self.lib = self.pool.stream, self.pool.lib
            self.mp, self.fm = self.pool.mp, self.pool.fm
            self.flags, self.gen = self.pool.flags, self.pool.gen

    @property
    def frozen_ar_mode(self) -> str:
        """背景：冻结可选择标准归约。前因：两个接口需要同一设置。
        过程：读取底层模式。后果：报告与实际执行一致。"""
        return self.pool.frozen_ar_mode

    @frozen_ar_mode.setter
    def frozen_ar_mode(self, mode: str) -> None:
        """背景：旧命令在建池后选择冻结方式。前因：重复建池会改变捕获地址。
        过程：原位设置冻结选项。后果：训练仍复用原有认证。"""
        assert mode in ("pool", "nccl"), "未知冻结归约模式"
        self.pool.frozen_ar_mode = mode

    @property
    def certified(self) -> set[int]:
        """背景：训练日志按行统计。前因：底层使用元素数。
        过程：对已认证尺寸除以隐藏宽度。后果：报告保留旧单位。"""
        return {n // WIDTH for n in self.pool.certified}

    @property
    def rejected(self) -> set[int]:
        """背景：不支持的尺寸会回退。前因：日志按词数定位。
        过程：按行宽转换拒绝记录。后果：无需额外认证。"""
        return {n // WIDTH for n in self.pool.rejected}

    @property
    def views(self) -> dict[int, torch.Tensor]:
        """背景：旧调用方读取二维借用页。前因：通用池使用一维前缀。
        过程：按已认证容量还原行宽。后果：底层地址不变。"""
        return {n // WIDTH: t.view(-1, WIDTH) for n, t in self.pool.views.items()}  # [T,H | 128,2048 | bf16 | 同址前缀]

    def _launch(self, rows: int) -> None:
        """背景：原生归约使用固定行宽。前因：核验脚本直接发射。
        过程：传入原行数。后果：流归属由底层检查。"""
        self.pool._launch(rows)

    def ensure(self, rows: int) -> bool:
        """背景：每个尺寸需要两轮认证。前因：行宽决定实际元素数。
        过程：按元素请求认证。后果：归约复用同一结果。"""
        return self.pool.ensure(rows * WIDTH)

    def direct_buffer(self, rows: int, width: int = WIDTH) -> torch.Tensor | None:
        """背景：投影可直接写入归约区。前因：借用前须核验布局。
        过程：按行列请求可写视图。后果：不可用时返回空值。"""
        return self.pool.direct_buffer(rows, width)

    def reduce_tensor(self, x: torch.Tensor, backward: bool) -> torch.Tensor:
        """背景：前反向共用缓冲。前因：反向不可覆盖上游梯度。
        过程：透传方向与输入。后果：底层决定复制或回退。"""
        return self.pool.reduce_tensor(x, backward)

    def project(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """背景：注意力末投影可写对称页。前因：权重梯度仍需输入。
        过程：使用通用可导投影。后果：不持有下一轮借用页。"""
        return self.pool.project(x, w)

    def combine(self, out: torch.Tensor, prob: torch.Tensor, extra: torch.Tensor | None,
                layout: Layout, grad: ct.CDLL) -> torch.Tensor:
        """背景：专家合并紧邻归约。前因：通用通信层不解析路由布局。
        过程：让模型选择直接或普通合并。后果：已认证页面可原位写入。"""
        return _combine(out, prob, extra, layout, grad, self.pool)

    def exchange(self, x: torch.Tensor, reverse: bool) -> torch.Tensor:
        """背景：复制和求和的反向语义相反。前因：冻结另有归约策略。
        过程：按方向交给同一通信池。后果：训练与冻结保持各自策略。"""
        return self.pool.exchange(x, reverse)


def create_train_ar(group: dist.ProcessGroup, mode: str, max_rows: int = MAX_ROWS) -> TrainAllReducePool | None:
    """背景：命令行默认关闭训练保序归约以保留原生对照基线。
    前因：仅在显式指定borrow或direct时才应分配对称内存与加载动态库，且池容量须覆盖训练行预算。
    过程：校验选项并在开启时按指定最大行数创建对称池。
    后果：关闭时返回None且零额外显存占用，32K预算不再静默回退NCCL。
    """
    assert mode in MODES, "未知训练归约模式"
    return None if mode == "off" else TrainAllReducePool(group, mode, max_rows=max_rows)
