"""【建议Review阅读顺序第17/17步】
背景：采样的64条轨迹与8行共享提示在40层里重复相同的逐元素运算。
前因：直接传入非连续视图或在图中首次装入动态库会读错通道或捕获失败。
过程：绑定一次CUDA入口，按分片形状、精度与对齐逐项校验，在当前流发射。
后果：采样使用融合前向，训练归一化保留残差和逐行倒数用于反传。
"""

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import torch

from torch.autograd.function import once_differentiable

from . import bind_native, native_path

MODES = ("off", "warp", "tile", "stripe", "narrow", "ptx", "phase", "gates", "auto", "both", "all", "tile_all")
NORM = ("warp", "tile", "relaxed", "narrow", "stripe", "ptx")


@dataclass
class Fusion:
    """开关只在捕获前解释，解码期间图中的参数和地址保持不变。"""
    lib: ct.CDLL
    norm: str
    phase: bool
    gates: bool


def _fusion(lib: ct.CDLL) -> None:
    """背景：训练与采样复用同一组有序归一化算术。前因：回写与反传参数各异。
    过程：一次声明五个入口的指针与行数。后果：两个计划共享已配置的句柄。
    """
    ptr, size = ct.c_void_p, ct.c_int
    lib.rms_skip.argtypes = [ptr] * 5 + [size, size, ptr]
    lib.phase.argtypes = [ptr] * 8 + [size, size, ptr]
    lib.gates.argtypes = [ptr] * 9 + [size, ptr]
    lib.rms_learn.argtypes = [ptr] * 6 + [size, ptr]
    lib.rms_back.argtypes = [ptr] * 7 + [size, ptr]
    lib.rms_skip.restype = lib.phase.restype = lib.gates.restype = size
    lib.rms_learn.restype = lib.rms_back.restype = size


def bind_train_norm(qwen_lib_dir: Path | None = None) -> ct.CDLL:
    """背景：反传需要保存逐行倒数。前因：训练可独立启用融合归一化。
    过程：加载含前向和反向入口的合并库。后果：调用者持有同一组已配置的入口。
    """
    return bind_native(native_path("fusion", qwen_lib_dir), _fusion)


def bind_fusion(mode: str = "all", qwen_lib_dir: Path | None = None) -> Fusion | None:
    """背景：采样有多种融合粒度。前因：未启用时无需加载硬件库。
    过程：按模式分解归一化、相位与门控开关。后果：图捕获只使用已选入口。
    """
    assert mode in MODES, "未知融合模式"
    if mode == "off":
        return None
    lib = bind_train_norm(qwen_lib_dir)
    norm = mode if mode in NORM else "auto" if mode in ("auto", "both", "all") else "off"
    if mode == "tile_all":
        norm = "tile"
    return Fusion(lib, norm, mode in ("phase", "both", "all", "tile_all"), mode in ("gates", "all", "tile_all"))


def addresses(args: tuple, alignment: int) -> list[int]:
    """背景：图重放时Python侧的断言只执行一次。
    前因：张量切片可能首地址未对齐，另一个设备的地址也可能合法但不可用。
    过程：检查每份输入与输出都是当前设备的连续BF16并满足指令对齐。
    后果：只提取设备指针，不读回任何元素。
    """
    assert not torch.is_grad_enabled(), "只允许无梯度推理"
    device = torch.cuda.current_device()
    assert all(x.get_device() == device and x.dtype == torch.bfloat16 for x in args), "需要当前设备的BF16"
    assert all(x.is_contiguous() and x.data_ptr() % alignment == 0 for x in args), "张量步幅或地址不符"
    return [x.data_ptr() for x in args]


def skip_norm(x: torch.Tensor, y: torch.Tensor | None, weight: torch.Tensor, plan: Fusion) -> tuple:
    """背景：每次注意力或专家归约后都需要做一次残差加和普通归一化。
    前因：将BF16加法推迟到归一化之后会改变后续的全部激活。
    过程：先舍入残差并单独写出，再对同一行做零中心RMSNorm。
    后果：首层允许没有加数，后续层的残差与投影输入分别返回。
    """
    mode = ("stripe" if x.numel() == 64 * 2048 else "tile") if plan.norm == "auto" else plan.norm
    assert x.size(-1) == 2048 and weight.shape == (2048,) and mode in NORM, "需要35B残差和普通归一化"
    assert y is None or x.shape == y.shape, "加数形状不符"
    residual = x if y is None else torch.empty_like(x)
    out = torch.empty_like(x)
    operands = (x, x if y is None else y, weight, residual, out)
    a, b, w, c, d = addresses(operands, 32)
    stream = torch.cuda.current_stream().cuda_stream
    status = plan.lib.rms_skip(a, b if y is not None else 0, w, c, d, x.numel() // 2048, NORM.index(mode), stream)
    if status:
        raise RuntimeError(f"残差归一化失败{status}")
    return residual, out


def phase(q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor,
          cos: torch.Tensor, sin: torch.Tensor, plan: Fusion) -> tuple:
    """背景：TP4本卡有4个完整查询头、4个交错门和1个完整键头。
    前因：查询投影隔256列就是门向量，直接当作紧凑查询会混入错误通道。
    过程：逐头归一化，按32维半区交换，分别舍入两个乘积后写到注意力布局。
    后果：缓存和SDPA继续使用原生形状，保留门向量给注意力输出。
    """
    b, t, dim = q.shape
    assert dim == 2048 and k.shape == (b, t, 1, 256), "需要交错查询门和单键头"
    assert qw.shape == kw.shape == (256,) and cos.shape == sin.shape == (t, 64), "归一化权重或相位错误"
    qo = q.new_empty((b, 4, t, 256))
    ko = k.new_empty((b, 1, t, 256))
    args = addresses((q, k, qw, kw, cos, sin, qo, ko), 8)
    status = plan.lib.phase(*args, b * t, t, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"相位融合失败{status}")
    return qo, ko


def gates(qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt: torch.Tensor,
          decay: torch.Tensor, plan: Fusion) -> tuple:
    """背景：每卡四个Q头和四个K头需复制到相邻的八个值头。
    前因：逐步拼接、变换精度、软加及门控会生成多份临时量。
    过程：同一核执行256位复制、FP32衰减和BF16更新门，直接使用卷积连续行。
    后果：V保持原视图，递推和预填充算子读取相同格式的四份输入。
    """
    batch, t, width = qkv.shape
    assert width == 2048 and a.shape == b.shape == (batch, t, 8), "线性头分片不符"
    assert dt.shape == decay.shape == (8,) and decay.dtype == torch.float32, "衰减或偏置不符"
    assert decay.device == qkv.device and decay.is_contiguous(), "衰减须为连续同卡向量"
    q = a.new_empty((batch, t, 8, 128))
    k = torch.empty_like(q)
    g = torch.empty_like(a, dtype=torch.float32)
    beta = torch.empty_like(b)
    fields = addresses((qkv, a, b, dt, q, k, beta), 2)
    status = plan.lib.gates(*fields[:4], decay.data_ptr(), *fields[4:6], g.data_ptr(), fields[6],
                            batch * t, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"线性门控失败{status}")
    return q, k, g, beta


class TrainNorm(torch.autograd.Function):
    """仅提供连续BF16残差与零中心增益的一阶导数。"""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, y: torch.Tensor | None, w: torch.Tensor, lib: ct.CDLL) -> tuple:
        """背景：首层只有嵌入，末层只消费归一化输出。
        前因：将缺失的梯度物化为零会多分配一个整批张量。
        过程：保存BF16残差和权重，每行只保存一个FP32倒数，允许缺失的梯度。
        后果：输出两个张量，首层残差与输入共享存储。
        """
        assert x.ndim in (2, 3) and x.shape[-1] == 2048 and w.shape == (2048,), "归一化形状不符"
        assert y is None or x.shape == y.shape, "残差形状错误"
        residual = x if y is None else torch.empty_like(x)
        out = torch.empty_like(x)
        inv = x.new_empty(x.numel() // 2048, dtype=torch.float32)
        a, b, gain, skip, norm = addresses((x, x if y is None else y, w, residual, out), 32)
        stream = torch.cuda.current_stream().cuda_stream
        status = lib.rms_learn(a, 0 if y is None else b, gain, skip, norm, inv.data_ptr(), inv.numel(), stream)
        if status:
            raise RuntimeError(f"训练归一化前向失败{status}")
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(residual, w, inv)
        ctx.has_second = y is not None
        ctx.lib = lib
        return residual, out

    @staticmethod
    @once_differentiable
    def backward(ctx: object, ds: torch.Tensor | None, dy: torch.Tensor | None) -> tuple:
        """背景：最后一层没有残差上游，独立测试也可只用残差分支。
        前因：反向张量可能是广播视图，直接用宽向量访问会越界。
        过程：先连续化，再按前向列序算输入梯度及每行的权重梯度贡献。
        后果：同一份合并梯度传回加法两端，增益只在列归约完成时舍入一次。
        """
        if dy is None:
            return ds, ds if ctx.has_second else None, None, None
        x, w, inv = ctx.saved_tensors
        dy = dy.contiguous()
        ds = ds.contiguous() if ds is not None else None
        dx = torch.empty_like(x)
        terms = torch.empty_like(x, dtype=torch.float32)
        a, b, c, d, e = addresses((x, w, dy, dy if ds is None else ds, dx), 32)
        stream = torch.cuda.current_stream().cuda_stream
        status = ctx.lib.rms_back(a, b, c, d if ds is not None else 0, inv.data_ptr(), e, terms.data_ptr(),
                                  inv.numel(), stream)
        if status:
            raise RuntimeError(f"训练归一化反向失败{status}")
        dw = terms.sum(tuple(range(terms.ndim - 1))).bfloat16()
        return dx, dx if ctx.has_second else None, dw, None


create = bind_fusion
