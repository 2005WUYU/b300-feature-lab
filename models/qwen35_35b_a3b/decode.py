"""【建议Review阅读顺序第14/17步】
背景：35B的10个完整注意力与30个线性注意力共用同一解码图。
前因：在捕获后加载库或更换地址不能修改已经捕获的CUDA节点。
过程：独立解析三项配置，在采样卡预先绑定各自的设备入口和临时区。
后果：训练卡与预填充均不依赖这些库，未选中的步骤仍走原路径。
"""
import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from . import bind_native, native_path
from .decode_state import ATTENTION, DELTA, DecodeAttn, DecodeDelta, create_attn, create_delta

BATCH, WIDTH, INNER = 64, 2048, 512
LOCAL, TOP = 64, 8
TRAIN_AR_MODES = ("off", "borrow", "direct")


@dataclass
class DecodePlan:
    """保存独立解码算子与可选融合句柄，分片工作区由对应注意力计划持有。"""
    attn: DecodeAttn | None
    delta: DecodeDelta | None
    ab: ct.CDLL | None
    dsmem: ct.CDLL | None = None
    route_gemm: bool = False
    shared: ct.CDLL | None = None
    ep_v9: ct.CDLL | None = None


def build(attn: str = "off", delta: str = "off", ab_fuse: bool = False,
          route_dsmem: bool = False, route_gemm: bool = False, shared_fuse: bool = False,
          max_batch: int = 512, qwen_lib_dir: Path | None = None) -> DecodePlan | None:
    """背景：单步解码计划在图捕获前按最大批量准备。前因：多种图可共享工作区。
    过程：按算子独立选择所需库和工作区，投影融合同时启用簇路由。
    后果：全部关闭时直接返回空计划并保留原生路径。
    """
    assert attn in ATTENTION and delta in ("off", *DELTA), "未知解码模式"
    clustered = route_dsmem or route_gemm
    if attn == delta == "off" and not (ab_fuse or clustered or shared_fuse):
        return None
    return DecodePlan(
        create_attn(attn, max_batch, 4, qwen_lib_dir=qwen_lib_dir),
        create_delta(delta, qwen_lib_dir=qwen_lib_dir) if delta != "off" else None,
        bind_ab(qwen_lib_dir) if ab_fuse else None,
        bind_route_dsmem(route_gemm, qwen_lib_dir) if clustered else None,
        route_gemm, bind_shared_moe(qwen_lib_dir) if shared_fuse else None,
    )


def _projection(lib: ct.CDLL) -> None:
    """背景：双投影与共享专家合并编译。前因：解码图重放依赖稳定的原生签名。
    过程：一次绑定全部入口。后果：两个计算分支可以使用同一句柄。
    """
    ptr = ct.c_void_p
    lib.decode_ab.argtypes = [ptr] * 5 + [ct.c_int, ptr]
    lib.decode_ab.restype = ct.c_int
    lib.init_shared_moe.argtypes = []
    lib.init_shared_moe.restype = ct.c_int
    lib.launch_shared_moe.argtypes = [ptr] * 9
    lib.launch_shared_moe.restype = ct.c_int


def bind_ab(qwen_lib_dir: Path | None = None) -> ct.CDLL:
    """背景：两路投影保留独立的原始地址。前因：更新后拼接副本会过期。
    过程：预先绑定投影入口。后果：图内始终读取当前权重。
    """
    return bind_native(native_path("decode_proj", qwen_lib_dir), _projection)


def project_ab(x: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor, lib: ct.CDLL) -> tuple:
    """背景：每个词有2048列。前因：非连续输入会破坏整行读取。
    过程：核对原始指针、布局与设备，在当前流发射一次小投影。
    后果：返回两份原始排列的BF16输出。
    """
    assert not torch.is_grad_enabled() and x.shape == (len(x), 1, 2048), "仅限35B采样单步"
    assert wa.shape == wb.shape == (8, 2048), "a与b均应为8行"
    device = torch.cuda.current_device()
    for value in (x, wa, wb):
        assert value.get_device() == device and value.dtype == torch.bfloat16, "需要同卡BF16"
        assert value.is_contiguous() and value.data_ptr() % 32 == 0, "连续输入须对齐32字节"
    a = x.new_empty((len(x), 1, 8))  # [B,T,H | 64,1,8 | bf16 | 按头连续]
    b = torch.empty_like(a)  # [B,T,H | 64,1,8 | bf16 | 按头连续]
    status = lib.decode_ab(x.data_ptr(), wa.data_ptr(), wb.data_ptr(), a.data_ptr(), b.data_ptr(),
                           len(x), torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError("小投影发射失败")
    return a, b


def bind_shared_moe(qwen_lib_dir: Path | None = None) -> ct.CDLL:
    """背景：共享专家上投影需要扩展共享内存。前因：资源上限须在当前设备设置。
    过程：获取投影句柄并在捕获前设置上限。后果：后续发射使用相同的资源配置。
    """
    lib = bind_ab(qwen_lib_dir)
    rc = lib.init_shared_moe()
    if rc:
        raise RuntimeError(f"共享专家动态共享内存初始化失败{rc}")
    return lib


def shared_decode_fused(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    scalar_w: torch.Tensor,
    lib: ct.CDLL,
) -> torch.Tensor:
    """背景：单步解码输入固定为64行2048列，每张采样卡仅负责10个轮转层的共享专家。
    前因：256位对齐加载与有序HMMA要求输入与权重按32字节对齐且连续驻留当前卡。
    过程：核验全部张量形状、精度与对齐后发射两段式融合核并返回2048列共享贡献。
    后果：零SplitK与零逐元素拆核，输出与PyTorch原生共享专家完全逐位一致。
    """
    assert not torch.is_grad_enabled(), "融合共享专家仅支持无梯度单步解码"
    assert x.shape == (BATCH, WIDTH) and gate_w.shape == (INNER, WIDTH), "输入或门权重形状不符"
    assert up_w.shape == (INNER, WIDTH) and down_w.shape == (WIDTH, INNER), "上或下投影权重形状不符"
    assert scalar_w.shape == (1, WIDTH), "标量门权重形状不符"
    dev = x.get_device()
    tensors = (x, gate_w, up_w, down_w, scalar_w)
    assert all(t.get_device() == dev and t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 32 == 0
               for t in tensors), "共享专家张量须为同卡32字节对齐连续BF16"
    mid = x.new_empty((BATCH, INNER))
    gate_h = x.new_empty((BATCH,))
    out = x.new_empty((BATCH, WIDTH))
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc = lib.launch_shared_moe(
        x.data_ptr(), gate_w.data_ptr(), up_w.data_ptr(), down_w.data_ptr(),
        scalar_w.data_ptr(), mid.data_ptr(), gate_h.data_ptr(), out.data_ptr(), stream,
    )
    if rc:
        raise RuntimeError(f"解码共享专家融合核发射失败{rc}")
    return out


def _routing(lib: ct.CDLL) -> None:
    """背景：硬件簇路由支持外部或内部投影。前因：两种模式的指针参数位置不同。
    过程：显式声明路由和带片表的兼容入口。后果：调用时无需再查询符号。
    """
    ptr, num = ct.c_void_p, ct.c_int
    lib.launch_route_dsmem.argtypes = [ptr, num, num, ptr, ptr, ptr, ptr, ptr, ptr]
    lib.launch_route_dsmem.restype = num
    lib.init_route_gemm.argtypes = []
    lib.init_route_gemm.restype = num
    lib.launch_route_gemm_dsmem.argtypes = [ptr, ptr, ptr, num, ptr, ptr, ptr, ptr, ptr, ptr]
    lib.launch_route_gemm_dsmem.restype = num
    lib.launch_route_v9.argtypes = [ptr] * 3 + [num] + [ptr] * 7
    lib.launch_route_v9.restype = num


def bind_route_dsmem(gemm: bool = False, qwen_lib_dir: Path | None = None) -> ct.CDLL:
    """背景：簇路由投影依赖动态共享内存。前因：未配置上限会导致发射失败。
    过程：绑定路由库并按需开启大容量共享内存。后果：纯路由无需额外设备配置。
    """
    lib = bind_native(native_path("ep_route_dsmem", qwen_lib_dir), _routing)
    if gemm:
        rc = lib.init_route_gemm()
        if rc:
            raise RuntimeError(f"有序路由投影共享内存初始化失败{rc}")
    return lib


def route_dsmem(x: torch.Tensor, gate: torch.Tensor, rank: int, lib: ct.CDLL, fused_gemm: bool = False,
                v9: ct.CDLL | None = None, work: torch.Tensor | None = None) -> tuple:
    """背景：单步解码输入为64词隐藏状态，路由器权重为256×2048的BF16矩阵。
    前因：超过64词会超出4CTA×16Warp的单簇映射容量。
    过程：按开关选择cuBLAS或128块有序PDL投影，再以4CTA硬件簇核产出全部路由布局。
    后果：返回Top8归一化BF16概率与正向、逆向和结束偏移三张设备表。
    """
    assert x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16, "需要连续CUDA BF16隐藏状态"
    assert x.ndim == 2 and x.size(1) == WIDTH and 1 <= x.size(0) <= 64, "DSMEM路由仅支持1至64词单步解码"
    assert 0 <= rank < 4 and gate.shape == (256, WIDTH) and gate.dtype == torch.bfloat16, "路由器或分片号不符"
    tokens = x.size(0)
    prob = x.new_empty((tokens, TOP))  # [T,K | 64,8 | bf16 | 归一化Top8权重]
    ids = x.new_empty((tokens, TOP), dtype=torch.long)  # [T,K | 64,8 | int64 | 全局专家号]
    items = tokens * TOP
    order = x.new_empty(items, dtype=torch.int32)  # [A | 512 | int32 | 正向有效行表]
    inverse = x.new_empty(items, dtype=torch.int32)  # [A | 512 | int32 | 逆向槽位映射]
    ends = x.new_empty(LOCAL, dtype=torch.int32)  # [E | 64 | int32 | 局部专家结束偏移]
    stream = torch.cuda.current_stream(x.device).cuda_stream
    if v9 is not None:
        assert tokens == 64 and work is not None and work.shape == (120,), "V9片表固定64词和120片"
        assert work.device == x.device and work.dtype == torch.int32 and work.is_contiguous(), "片表须为本卡连续整数"
        assert gate.is_contiguous() and gate.device == x.device, "路由权重须连续且位于本卡"
        logits = x.new_empty((tokens, 256)) if fused_gemm else F.linear(x, gate)  # [T,E | 64,256 | bf16 | 全局分数]
        code = v9.launch_route_v9(x.data_ptr() if fused_gemm else None, gate.data_ptr() if fused_gemm else None,
                                  logits.data_ptr(), rank, prob.data_ptr(), ids.data_ptr(), order.data_ptr(),
                                  inverse.data_ptr(), ends.data_ptr(), work.data_ptr(), stream)
    elif fused_gemm and tokens == 64:
        assert gate.is_contiguous() and x.data_ptr() % 16 == 0 and gate.data_ptr() % 16 == 0, "PDL路由投影须16字节对齐"
        logits = x.new_empty((tokens, 256))  # [T,E | 64,256 | bf16 | 路由原始分数]
        code = lib.launch_route_gemm_dsmem(
            x.data_ptr(), gate.data_ptr(), logits.data_ptr(), rank,
            prob.data_ptr(), ids.data_ptr(), order.data_ptr(), inverse.data_ptr(), ends.data_ptr(), stream,
        )
    else:
        logits = F.linear(x, gate)  # [T,E | 64,256 | bf16 | 路由原始分数]
        code = lib.launch_route_dsmem(
            logits.data_ptr(), rank, tokens, prob.data_ptr(), ids.data_ptr(),
            order.data_ptr(), inverse.data_ptr(), ends.data_ptr(), stream,
        )
    if code:
        raise RuntimeError(f"DSMEM硬件簇路由发射失败{code}")
    return prob, ids, order, inverse, ends
