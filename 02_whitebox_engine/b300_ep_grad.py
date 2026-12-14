"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：一层有11008个词，本卡平均22016个专家行，最多88064行。
前因：回读本卡行数阻塞主机，保存40层全容量派发行又多占13.4375GiB。
过程：只保存原词和逆表，反向按同一排列重新派发，专家乘法和激活各算一次。
后果：无容量截断，未命中本卡的槽无梯度，门控仍在全部256列上求导。
"""
import ctypes as ct
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from b300_ep import LIB, TOP, WIDTH, Layout, Shard, count_layout, move, select, shared


def bind_grad() -> ct.CDLL:
    """背景：按行合并与反传使用4个内核。前因：默认整数转换会丢失64位地址高位。
    过程：初始化时绑定指针、行数与当前流参数。
    后果：每个训练进程复用一个库句柄。
    """
    lib = ct.CDLL(str(LIB.with_name("ep_grad.so")))
    ptr = ct.c_void_p
    lib.merge_by_row.argtypes = [ptr] * 5 + [ct.c_int, ptr]
    lib.unmerge.argtypes = [ptr] * 6 + [ct.c_int, ptr]
    lib.unactivate.argtypes = [ptr] * 5
    lib.undispatch.argtypes = [ptr] * 3 + [ct.c_int, ptr]
    return lib


class Selected(torch.autograd.Function):
    """已选列的离散编号固定，只对原始FP32概率求导。"""

    @staticmethod
    def forward(ctx: object, p: torch.Tensor, ids: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
        """背景：每行有256个概率。前因：裸指针Top8不创建梯度边。
        过程：保存唯一列号并将已选值接回原始概率。
        后果：归一化与BF16转换照常由框架求导。
        """
        ctx.save_for_backward(ids)
        ctx.shape = p.shape
        return mass

    @staticmethod
    def backward(ctx: object, dmass: torch.Tensor) -> tuple:
        """背景：Top8列互异。前因：每行其余248列没有直接贡献。
        过程：零初始化后按列写入8份FP32梯度。
        后果：完整Softmax再向所有路由器权重传播。
        """
        ids, = ctx.saved_tensors
        dp = dmass.new_zeros(ctx.shape)  # [T,E | 11008,256 | fp32 | 列连续]
        return dp.scatter_(1, ids, dmass), None, None


class GroupUp(torch.autograd.Function):
    """只重建行排列，不重复计算门控或专家投影。"""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, w: torch.Tensor, layout: Layout,
                route: ct.CDLL, grad: ct.CDLL) -> torch.Tensor:
        """背景：本卡64个专家各有1024行投影。前因：物化输入存在重复词。
        过程：仅保留原始词与分组偏移，固定分配8倍行容量。
        后果：实际乘法只覆盖设备端标记的有效行。
        """
        ctx.layout, ctx.route, ctx.grad = layout, route, grad
        ctx.save_for_backward(x, w)
        rows = move(x, layout, route, True)  # [C,H | 88064,2048 | bf16 | 专家行序]
        return F.grouped_mm(rows, w.mT, offs=layout.ends)  # [C,2I | 88064,1024 | bf16 | 门和值左右排列]

    @staticmethod
    @once_differentiable
    def backward(ctx: object, dboth: torch.Tensor) -> tuple:
        """背景：上投影分组轴在输入梯度中是行，在权重梯度中是内积。
        前因：按普通矩阵乘会跨专家混合，按词散加需要原子操作。
        过程：复用同一结束偏移做两次分组乘法，逆表按词汇集输入梯度。
        后果：空段权重梯度为零，反向不读取容量尾部。
        """
        x, w = ctx.saved_tensors
        layout = ctx.layout
        dr = F.grouped_mm(dboth, w, offs=layout.ends)  # [C,H | 88064,2048 | bf16 | 专家行序]
        dx = torch.empty_like(x)  # [T,H | 11008,2048 | bf16 | 原词序]
        status = ctx.grad.undispatch(dr.data_ptr(), layout.inverse.data_ptr(), dx.data_ptr(), len(x),
                                     torch.cuda.current_stream().cuda_stream)
        assert status == 0, "按词汇集输入梯度失败"
        del dr
        rows = move(x, layout, ctx.route, True)  # [C,H | 88064,2048 | bf16 | 重建连续行]
        dw = F.grouped_mm(dboth.T, rows, offs=layout.ends)  # [E,2I,H | 64,1024,2048 | bf16 | H连续]
        return dx, dw, None, None, None


class Activate(torch.autograd.Function):
    """SiLU与值相乘，保留两个BF16舍入点。"""

    @staticmethod
    def forward(ctx: object, both: torch.Tensor, layout: Layout, route: ct.CDLL, grad: ct.CDLL) -> torch.Tensor:
        """背景：每行左右各512列。前因：不能变换未写入的尾部。
        过程：按有效范围直接输出BF16的门控结果。
        后果：保存原投影供两路求导。
        """
        ctx.grad = grad
        ctx.save_for_backward(both, layout.ends)
        return move(both, layout, route, False)  # [C,I | 88064,512 | bf16 | 有效行前缀]

    @staticmethod
    @once_differentiable
    def backward(ctx: object, dh: torch.Tensor) -> tuple:
        """背景：门和值依赖同一上游梯度。前因：分别计算会增加中间分配。
        过程：一束写完连续的两段512列。
        后果：返回可直接用于上投影反向的连续梯度。
        """
        both, ends = ctx.saved_tensors
        db = torch.empty_like(both)  # [C,2I | 88064,1024 | bf16 | 左门右值]
        assert dh.is_contiguous() and dh.data_ptr() % 32 == 0, "门控上游梯度布局错误"
        status = ctx.grad.unactivate(both.data_ptr(), dh.data_ptr(), ends.data_ptr(), db.data_ptr(),
                                     torch.cuda.current_stream().cuda_stream)
        assert status == 0, "门控反向失败"
        return db, None, None, None


class Combine(torch.autograd.Function):
    """按逆表合并八个候选及可选的共享专家。"""

    @staticmethod
    def forward(ctx: object, out: torch.Tensor, prob: torch.Tensor, extra: torch.Tensor | None,
                layout: Layout, grad: ct.CDLL) -> torch.Tensor:
        """背景：路由专家行与原词次序不同。前因：共享项须在最终舍入前加入。
        过程：按逆表取行并加权，保留原始行与概率。
        后果：不保存额外的全容量FP32乘积。
        """
        ctx.save_for_backward(out, prob, layout.inverse)
        ctx.has_extra, ctx.grad = extra is not None, grad
        y = out.new_empty((len(prob), WIDTH))  # [T,H | 11008,2048 | bf16 | 原词序]
        assert out.shape == (len(prob)*TOP, WIDTH) and prob.shape == (len(prob), TOP), "固定容量与槽数不符"
        operands = (out, y) if extra is None else (out, y, extra)
        assert all(t.is_contiguous() and t.dtype == torch.bfloat16 and t.data_ptr() % 32 == 0
                   for t in operands), "专家合并需要连续的32字节对齐BF16"
        assert extra is None or extra.shape == y.shape, "共享专家列数不符"
        status = grad.merge_by_row(out.data_ptr(), layout.inverse.data_ptr(), prob.data_ptr(),
                                   extra.data_ptr() if extra is not None else None, y.data_ptr(), len(prob),
                                   torch.cuda.current_stream().cuda_stream)
        assert status == 0, "按行号合并专家失败"
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx: object, dy: torch.Tensor) -> tuple:
        """背景：每个有效槽对应一条唯一输出。前因：还要向门控回传内积。
        过程：只写有效输出行，每槽写一个概率偏导，原样返回共享分支梯度。
        后果：后续分组乘法按结束偏移屏蔽未写入的尾行。
        """
        out, prob, inverse = ctx.saved_tensors
        dy = dy.contiguous()
        assert dy.data_ptr() % 32 == 0 and dy.shape == (len(prob), WIDTH), "合并反向要求32字节对齐"
        dout = torch.empty_like(out)  # [C,H | 88064,2048 | bf16 | 专家行序]
        dp = torch.empty_like(prob)  # [T,S | 11008,8 | bf16 | 词内槽序]
        status = ctx.grad.unmerge(dy.data_ptr(), out.data_ptr(), inverse.data_ptr(), prob.data_ptr(), dout.data_ptr(),
                                  dp.data_ptr(), len(prob), torch.cuda.current_stream().cuda_stream)
        assert status == 0, "合并反向发射失败"
        return dout, dp, dy if ctx.has_extra else None, None, None


def fast_routed(x: torch.Tensor, shard: Shard, grad: ct.CDLL, side: torch.cuda.Stream | None,
                out_ar: object | None = None) -> torch.Tensor:
    """背景：轮转共享分支只在归属卡计算。前因：主流先算完路由再算共享会拖延组内归约。
    过程：共享前向在侧流建图，主流负责路由，汇合前等待侧流并登记输出使用流。
    后果：框架在原前向流上反传，共享分支的梯度自动汇回输入。
    """
    w = shard.weights
    main = torch.cuda.current_stream()
    overlap = side is not None and shard.rank == shard.layer % 4
    if overlap:
        side.wait_stream(main)
        with torch.cuda.stream(side):
            extra = shared(x, shard)
    ids, prob = select(x, w["gate.weight"], shard.lib)  # [T,S | 11008,8 | int64和bf16 | 原槽序]
    layout = count_layout(ids, shard.rank, shard.lib)
    assert layout.inverse.numel() == len(x) * TOP, "逆表必须覆盖全部槽"
    both = GroupUp.apply(x, w["experts.gate_up_proj"], layout, shard.lib, grad)
    inner = Activate.apply(both, layout, shard.lib, grad)  # [C,I | 88064,512 | bf16 | 行主序]
    out = F.grouped_mm(inner, w["experts.down_proj"].mT, offs=layout.ends)
    if overlap:
        main.wait_stream(side)
        extra.record_stream(main)
    else:
        extra = shared(x, shard)
    if out_ar is not None:
        return out_ar.combine(out, prob, extra, layout, grad)
    return Combine.apply(out, prob, extra, layout, grad)
