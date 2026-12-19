"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：35B四卡训练每批执行160次2048列BF16归约，且每批提示长度与总词数随批次变化。
前因：原生NCCL环形归约吞吐受限于484GB/s，硬件多播归约又会改变三次BF16舍入顺序。
过程：按最大行数预建对称内存池，对每个首次出现的行数执行NCCL逐位门禁，支持借用与直写两档。
后果：与NCCL逐位零差异且带宽达607GB/s，未通过门禁或超宽形状自动回退原生NCCL。
"""

import ctypes as ct
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import torch.nn.functional as F

from b300_ep import Layout
from b300_ep_grad import Combine
from b300_tp import exchange as nccl_exchange
from prepare_assets import LAB

LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "train_allreduce.so"
MODES = ("off", "borrow", "direct")
WIDTH = 2048
MAX_ROWS = 32768


class DirectOutProj(torch.autograd.Function):
    """行并行注意力输出直接写入对称缓冲，反向只保存原输入与权重。"""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, w: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
        """背景：注意力输出投影结果紧接着进入四卡前向全归约。
        前因：先写临时张量再复制到对称缓冲会白耗一次44MiB显存读写。
        过程：将输入摊平后直接以torch.mm写入对称缓冲并保留原输入与权重。
        后果：零拷贝衔接保序全归约，反向梯度路径与原生线性层完全相同。
        """
        ctx.save_for_backward(x, w)
        flat = x.reshape(-1, x.shape[-1])  # [T,K | 11264,1024 | bf16 | 词优先]
        torch.mm(flat, w.T, out=buf)
        return buf.view(*x.shape[:-1], w.shape[0]).detach()  # [B,S,H | 64,176,2048 | bf16 | 对称视图]

    @staticmethod
    def backward(ctx: object, dy: torch.Tensor) -> tuple:
        """背景：反向输入梯度来自上一层的残差节点。
        前因：对称输出视图仅在前向归约前有效，不可在反向复用。
        过程：用保存的原输入与权重分别计算输入梯度与权重梯度。
        后果：返回与F.linear逐位一致的两路梯度，第三个缓冲参数无梯度。
        """
        x, w = ctx.saved_tensors
        d = dy.reshape(-1, w.shape[0])  # [T,H | 11264,2048 | bf16 | 词优先]
        a = x.reshape(-1, w.shape[1])  # [T,K | 11264,1024 | bf16 | 词优先]
        dx = (d @ w).view_as(x)
        return dx, d.T @ a, None


class DirectCombine(torch.autograd.Function):
    """专家按行合并直接写入对称缓冲，反向完全复用原Combine反传。"""

    @staticmethod
    def forward(ctx: object, out: torch.Tensor, prob: torch.Tensor, extra: torch.Tensor | None,
                layout: Layout, grad: ct.CDLL, buf: torch.Tensor) -> torch.Tensor:
        """背景：路由专家与共享分支合并后立即进入四卡前向全归约。
        前因：合并核写临时张量再拷入对称页多一次大块读写。
        过程：直接将对称页指针传给merge_by_row，保存与Combine相同的反向张量。
        后果：输出已在对称页就位，后续全归约零拷贝直接启动。
        """
        ctx.save_for_backward(out, prob, layout.inverse)
        ctx.has_extra, ctx.grad = extra is not None, grad
        rc = grad.merge_by_row(
            out.data_ptr(), layout.inverse.data_ptr(), prob.data_ptr(),
            extra.data_ptr() if extra is not None else None, buf.data_ptr(),
            len(prob), torch.cuda.current_stream().cuda_stream,
        )
        assert rc == 0, f"直写对称页的专家合并发射失败{rc}"
        return buf.detach()

    @staticmethod
    def backward(ctx: object, dy: torch.Tensor) -> tuple:
        """背景：专家合并反向输入梯度与是否直写前向缓冲无关。
        前因：重复编写反传会增加维护分叉风险。
        过程：直接委托b300_ep_grad.Combine.backward计算三路梯度并补齐缓冲空梯度。
        后果：保持与V1快速专家反传完全一致的数值与显存占用。
        """
        grads = Combine.backward(ctx, dy)
        return (*grads, None)


class TrainSum(torch.autograd.Function):
    """前向与反向均通过同一对称池执行32通道保序NVLink5全归约。"""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, pool: object, reverse: bool) -> torch.Tensor:
        """背景：复制边界在前向恒等而在反向归约，行并行边界则相反。
        前因：两类边界必须共用同一可导抽象以保持autograd图简洁。
        过程：非反向边界立即执行保序归约，反向边界原样透传待反向归约。
        后果：借出对称视图在下一个归约前即被下游残差节点消费完毕。
        """
        ctx.pool, ctx.reverse = pool, reverse
        return x if reverse else pool.reduce_tensor(x, False)

    @staticmethod
    def backward(ctx: object, grad: torch.Tensor) -> tuple:
        """背景：反向穿过复制边界时需要把四卡局部梯度精确按环形序相加。
        前因：反向梯度张量由上游计算产生，需先拷入对称页再归约。
        过程：反向边界调用保序归约并返回借出视图，非反向边界原样透传。
        后果：每步80次前向与80次反向全归约均与NCCL逐位一致。
        """
        return (ctx.pool.reduce_tensor(grad, True) if ctx.reverse else grad), None, None


class TrainAllReducePool:
    """四卡训练保序全归约对称池，按行宽懒校验并缓存NCCL逐位门禁结果。"""

    def __init__(self, group: dist.ProcessGroup, mode: str, max_rows: int = MAX_ROWS) -> None:
        """背景：单批训练总词数随Countdown提示长度在约10000至14000间波动。
        前因：写死固定行表会在新提示宽度下崩溃或回退，重复分配对称区又耗时。
        过程：按最大行宽一次分配对称BF16页、16个控制字与160个设备代号并绑定动态库。
        后果：所有合法行宽共享同一物理缓冲，初始化全程零图捕获依赖。
        """
        assert group.size() == 4 and mode in ("borrow", "direct"), "训练保序归约仅支持四卡borrow或direct"
        assert not torch.cuda.is_current_stream_capturing(), "对称池必须在图外建立"
        self.group = group
        self.mode = mode
        self.max_rows = max_rows
        self.stream = torch.cuda.current_stream()
        self.buf = symm.empty((max_rows * WIDTH,), dtype=torch.bfloat16, device=self.stream.device)
        self.buf.zero_()
        self.mp = symm.rendezvous(self.buf, group)
        self.flags = symm.empty((16,), dtype=torch.int32, device=self.stream.device)
        self.flags.zero_()
        self.fm = symm.rendezvous(self.flags, group)
        self.gen = torch.zeros(160, dtype=torch.int32, device=self.stream.device)
        assert self.mp.world_size == 4 and self.mp.rank == group.rank(), "数据对称区编号错误"
        assert self.fm.world_size == 4 and self.fm.multicast_ptr and self.mp.multicast_ptr, "缺少多播地址"
        self.mp.barrier(timeout_ms=30000)
        self.fm.barrier(timeout_ms=30000)
        self.stream.synchronize()
        self.lib = ct.CDLL(str(LIB))
        ptr, num = ct.c_void_p, ct.c_int
        self.lib.train_launch.argtypes = [ptr] * 8 + [num] + [ptr] * 4 + [num] * 4 + [ptr]
        self.lib.train_launch.restype = num
        self._launch_fn = self.lib.train_launch
        self._prefix = (*self.mp.buffer_ptrs, *self.fm.buffer_ptrs, self.mp.rank,
                        self.fm.multicast_ptr, self.flags.data_ptr(), self.gen.data_ptr(), self.mp.multicast_ptr)
        self._stream_ptr = self.stream.cuda_stream
        self.views: dict[int, torch.Tensor] = {}
        self.certified: set[int] = set()
        self.rejected: set[int] = set()

    def _launch(self, rows: int) -> None:
        """背景：生产路径固定使用模式5即全单播64块128线程双展开32通道保序核。
        前因：每次归约重复查询对称映射指针属性会放大160次Python发射延迟。
        过程：核验同流后直接复用初始化阶段缓存的指针元组发射协作核。
        后果：单次协作发射完成全单播入口同步、保序累加与出口交接。
        """
        assert torch.cuda.current_stream() == self.stream, "训练全归约不可跨流调用"
        rc = self._launch_fn(*self._prefix, rows, 5, 64, 128, self._stream_ptr)
        if rc:
            raise RuntimeError(f"训练保序全归约发射失败{rc}")

    def ensure(self, rows: int) -> bool:
        """背景：每遇新提示长度产生的新行宽须证明与本机NCCL环形逐位一致。
        前因：若NCCL在特定形状切换算法或通道划分，未经核验的假定会引入位差。
        过程：对首次出现的合法行宽构造独立随机正态输入并连续两轮比对全部16位模式。
        后果：全四卡零位差则加入已认证集合，否则记录拒绝并安全回退NCCL。
        """
        if rows in self.certified:
            return True
        if rows in self.rejected or rows > self.max_rows or rows % 4 or rows // 4 <= 31 * ((rows + 127) // 128):
            self.rejected.add(rows)
            return False
        view = self.buf[:rows * WIDTH].view(rows, WIDTH)  # [T,H | 11264,2048 | bf16 | 同址前缀]
        self.views[rows] = view
        gen = torch.Generator(device=self.buf.device).manual_seed(2730 + self.group.rank())
        ok = torch.ones((), device=self.buf.device, dtype=torch.int32)
        with torch.no_grad():
            for _ in range(2):
                view.normal_(generator=gen)
                ref = view.clone()
                dist.all_reduce(ref, group=self.group)
                self._launch(rows)
                a = view.view(torch.int16)  # [T,H | 11264,2048 | i16 | 自研位模式]
                b = ref.view(torch.int16)  # [T,H | 11264,2048 | i16 | 原生位模式]
                ok.bitwise_and_((a == b).all().int())
            dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.group)
        if int(ok):
            self.certified.add(rows)
            return True
        self.rejected.add(rows)
        return False

    def reduce_tensor(self, x: torch.Tensor, backward: bool) -> torch.Tensor:
        """背景：前向直写模式下输入已位于对称页，反向梯度或借用模式则先拷入。
        前因：未通过门禁或非常规布局张量不能强行进入保序核。
        过程：按行宽核验门禁，直写前向校验同址，其余复制进对称页后发射保序核。
        后果：直接借出对称视图供紧邻残差或归一化核立即消费，省去额外克隆。
        """
        rows = x.numel() // WIDTH
        if x.dtype != torch.bfloat16 or not x.is_contiguous() or x.shape[-1] != WIDTH or not self.ensure(rows):
            out = x.clone()
            dist.all_reduce(out, group=self.group)
            return out
        buf = self.views[rows].view_as(x).detach()
        if self.mode == "direct" and not backward:
            assert x.data_ptr() == buf.data_ptr(), "直写前向输出未落入对称缓冲"
        else:
            buf.copy_(x)
        self._launch(rows)
        return buf

    def project(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """背景：注意力输出投影位于前向全归约正前方。
        前因：仅在direct模式且当前行宽已通过门禁时适合直接写入对称缓冲。
        过程：核验模式与行宽门禁后走DirectOutProj，否则回退标准F.linear。
        后果：消除40层注意力输出投影与全归约之间的中间显存复制。
        """
        rows = x.numel() // x.shape[-1]
        if self.mode == "direct" and w.shape[0] == WIDTH and self.ensure(rows):
            return DirectOutProj.apply(x, w, self.views[rows].detach())
        return F.linear(x, w)

    def combine(self, out: torch.Tensor, prob: torch.Tensor, extra: torch.Tensor | None,
                layout: Layout, grad: ct.CDLL) -> torch.Tensor:
        """背景：专家按行合并结果紧接着进入MoE前向全归约。
        前因：仅在direct模式且词数已通过门禁时可直接写入对称页。
        过程：核验模式与词数门禁后走DirectCombine，否则走原始Combine。
        后果：消除40层MoE输出合并与全归约之间的中间显存复制。
        """
        rows = len(prob)
        if self.mode == "direct" and self.ensure(rows):
            return DirectCombine.apply(out, prob, extra, layout, grad, self.views[rows].detach())
        return Combine.apply(out, prob, extra, layout, grad)

    def exchange(self, x: torch.Tensor, reverse: bool) -> torch.Tensor:
        """背景：训练主干通过统一入口切分前向与反向全归约边界。
        前因：冻结旧策略的无梯度前向走原生NCCL会浪费13%全卡算时，而直写输出已在对称页就位。
        过程：无梯度模式前向直接走保序核且反向边界恒等返回，需导张量委托TrainSum。
        后果：冻结前向与训练前反向的全部归约统一走607GB/s保序NVLink5实现。
        """
        if not x.requires_grad or not torch.is_grad_enabled():
            return x if reverse else self.reduce_tensor(x, False)
        return TrainSum.apply(x, self, reverse)


def create_train_ar(group: dist.ProcessGroup, mode: str, max_rows: int = MAX_ROWS) -> TrainAllReducePool | None:
    """背景：命令行默认关闭训练保序归约以保留原生对照基线。
    前因：仅在显式指定borrow或direct时才应分配对称内存与加载动态库，且池容量须覆盖训练行预算。
    过程：校验选项并在开启时按指定最大行数创建对称池。
    后果：关闭时返回None且零额外显存占用，32K预算不再静默回退NCCL。
    """
    assert mode in MODES, "未知训练归约模式"
    return None if mode == "off" else TrainAllReducePool(group, mode, max_rows=max_rows)
