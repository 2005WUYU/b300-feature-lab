"""【建议Review阅读顺序第15/17步】
背景：35B单步解码的FullAttention每卡为4个Q头和1个KV头，需要原位写缓存并乘输出门。
前因：直接传入非连续视图或图内临时分配分片缓冲会读错通道或破坏CUDA图捕获。
过程：一次性绑定CUDA入口并按需预分配分片工作区，校验形状、精度与32字节对齐后在当前流发射。
后果：仅用于无梯度单步解码前向，返回融合门控后的连续输出以直连o_proj。
"""

from collections.abc import Callable
import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import torch

from . import bind_native, native_path

HEAD_DIM = 256
SPLITS_MAP = {"off": 0, "single": 1, "split2": 2, "split4": 4, "split8": 8}
ATTENTION = tuple(SPLITS_MAP)


@dataclass
class DecodeAttn:
    """解码注意力执行计划，保存动态库句柄、分片数与可复用的FP32分片工作区。"""
    lib: ct.CDLL
    splits: int
    partial_o: torch.Tensor | None = None
    partial_m: torch.Tensor | None = None
    partial_l: torch.Tensor | None = None
    varpos: Callable[..., int] | None = None


def _attention(lib: ct.CDLL) -> None:
    """背景：逐行和共享位置使用两套入口。前因：默认整数地址无法表示显存指针。
    过程：绑定参数一致的两个签名。后果：位置张量形状即可决定发射入口。
    """
    ptr, num = ct.c_void_p, ct.c_int
    for launch in (lib.decode_attn_launch, lib.decode_attn_launch_varpos):
        launch.argtypes = [ptr] * 11 + [num] * 4 + [ptr]
        launch.restype = num


def allocate_workspace(batch: int, splits: int, num_heads: int, device: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """背景：分片KV路径在两阶段之间需要FP32临时累加区。
    前因：若在CUDA图捕获期间按步分配工作区，重放时地址失效或捕获报错。
    过程：按最大批大小、分片数与头数一次性在当前GPU分配partial_o、partial_m和partial_l。
    后果：所有图重放复用固定设备指针，且尺寸小于数MB以驻留L2缓存。
    """
    dev = torch.device("cuda", device)
    partial_o = torch.empty((batch, splits, num_heads, HEAD_DIM), dtype=torch.float32, device=dev)
    partial_m = torch.empty((batch, splits, num_heads), dtype=torch.float32, device=dev)
    partial_l = torch.empty((batch, splits, num_heads), dtype=torch.float32, device=dev)
    return partial_o, partial_m, partial_l


def create_attn(mode: str = "off", max_batch: int = 256, num_heads: int = 4,
                lib_path: str | Path | None = None, qwen_lib_dir: Path | None = None) -> DecodeAttn | None:
    """背景：CUDA入口同时接收11个设备指针、4个整型尺寸与1个CUDA流句柄。
    前因：ctypes默认参数宽度会截断64位设备指针并引发非法访存。
    过程：显式声明入口签名，按模式解析分片数并在分片模式下预分配工作区。
    后果：关闭模式不加载动态库，其余模式可直接进入CUDA图捕获与重放。
    """
    assert mode in SPLITS_MAP, "未知解码注意力模式"
    splits = SPLITS_MAP[mode]
    if splits == 0:
        return None
    assert 1 <= max_batch <= 4096 and 1 <= num_heads <= 64, "工作区批大小或头数超界"
    path = native_path("decode_attn", qwen_lib_dir) if lib_path is None else Path(lib_path).expanduser().resolve()
    lib = bind_native(path, _attention)
    varpos = lib.decode_attn_launch_varpos
    if splits == 1:
        return DecodeAttn(lib, splits, varpos=varpos)
    po, pm, pl = allocate_workspace(max_batch, splits, num_heads, torch.cuda.current_device())
    return DecodeAttn(lib, splits, po, pm, pl, varpos)


def check_bf16(tensors: tuple[torch.Tensor, ...], device: int) -> list[int]:
    """背景：单步解码内核以256位指令读取KV并以128位指令读写Q、门控与输出。
    前因：非连续切片、跨卡张量或未按32字节对齐的首地址会触发硬件对齐异常。
    过程：逐项校验无梯度模式、同卡BF16类型、连续内存与32字节对齐并提取裸指针。
    后果：仅在主机侧返回整数地址列表，不触发任何设备同步或元素回读。
    """
    assert not torch.is_grad_enabled(), "融合解码注意力仅支持无梯度推理"
    assert all(x.is_cuda and x.get_device() == device and x.dtype == torch.bfloat16 for x in tensors), "需要当前设备的BF16张量"
    assert all(x.is_contiguous() and x.data_ptr() % 32 == 0 for x in tensors), "张量须连续且按32字节对齐"
    return [x.data_ptr() for x in tensors]


def decode_attn(q: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor,
                projected: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                position: torch.Tensor, plan: DecodeAttn,
                out: torch.Tensor | None = None) -> torch.Tensor:
    """背景：单步解码需将新KV写入缓存的position槽位，对0至position做GQA并乘输出门。
    前因：拆分为缓存拷贝、带掩码SDPA与门控乘法会引入数十次内核启动与FP32显存往返。
    过程：验证输入维度与缓存布局，按单CTA或分片KV计划发射融合核并原地更新缓存。
    后果：直接返回[B,1,H*256]连续BF16结果，可在不重排的前提下输入o_proj。
    """
    batch, num_heads, tokens, dim = q.shape
    capacity = k_cache.size(2)
    assert tokens == 1 and dim == HEAD_DIM and 1 <= num_heads <= 64, "查询张量须为单步256维头布局"
    assert k_new.shape == v_new.shape == (batch, 1, 1, HEAD_DIM), "新增KV形状须为单步单KV头"
    assert projected.shape == (batch, 1, num_heads * HEAD_DIM * 2), "投影张量须按每头512维交错排列"
    assert k_cache.shape == v_cache.shape == (batch, 1, capacity, HEAD_DIM), "KV缓存形状与容量不符"
    device = torch.cuda.current_device()
    assert position.shape in ((1,), (batch,)), "位置须为全批共享的1个元素或每行1个元素"
    assert position.is_cuda and position.get_device() == device and position.dtype == torch.int64, "位置须为同卡INT64张量"
    assert position.is_contiguous() and position.data_ptr() % 8 == 0, "位置须连续且按8字节对齐"
    launch = plan.lib.decode_attn_launch if position.numel() == 1 else plan.varpos
    if launch is None:
        raise RuntimeError("逐行解码需要decode_attn_launch_varpos，请重新编译decode_attn.so")
    if out is None:
        out = q.new_empty((batch, 1, num_heads * HEAD_DIM))
    else:
        assert out.shape == (batch, 1, num_heads * HEAD_DIM), "预分配输出张量形状不符"
    ptrs = check_bf16((q, k_new, v_new, projected, k_cache, v_cache, out), device)
    po_ptr = pm_ptr = pl_ptr = 0
    if plan.splits > 1:
        need = (plan.partial_o is None or plan.partial_o.size(0) < batch
                or plan.partial_o.size(2) < num_heads or plan.partial_o.get_device() != device)
        if need:
            assert not torch.cuda.is_current_stream_capturing(), "图捕获期间禁止动态扩容分片工作区"
            plan.partial_o, plan.partial_m, plan.partial_l = allocate_workspace(batch, plan.splits, num_heads, device)
        assert plan.partial_o is not None and plan.partial_m is not None and plan.partial_l is not None, "分片工作区未初始化"
        po_ptr, pm_ptr, pl_ptr = plan.partial_o.data_ptr(), plan.partial_m.data_ptr(), plan.partial_l.data_ptr()
    stream = torch.cuda.current_stream().cuda_stream
    status = launch(
        ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5], position.data_ptr(), ptrs[6],
        po_ptr, pm_ptr, pl_ptr, batch, num_heads, capacity, plan.splits, stream,
    )
    if status:
        raise RuntimeError(f"融合解码注意力启动失败{status}")
    return out


MODES = ("warp16", "warp8", "warp8_l2")
DELTA = (*MODES, "conv_l2")


@dataclass
class DecodeDelta:
    """动态库句柄与线程配置在图捕获前固定，解码重放期间不再变更。"""
    lib: ct.CDLL
    mode: int
    conv: bool = False


def _conv(lib: ct.CDLL) -> None:
    """背景：卷积融合递推需要额外历史和卷积权重。前因：与普通递推参数数目不同。
    过程：绑定十一指针入口。后果：融合路径保留独立签名。
    """
    lib.decode_conv_delta.argtypes = [ct.c_void_p] * 11 + [ct.c_int, ct.c_void_p]
    lib.decode_conv_delta.restype = ct.c_int


def _delta(lib: ct.CDLL) -> None:
    """背景：单独递推接受模式编号。前因：批大小和模式均为32位整数。
    过程：声明九指针、两整数和流签名。后果：三种线程配置可共享句柄。
    """
    lib.decode_delta.argtypes = [ct.c_void_p] * 9 + [ct.c_int, ct.c_int, ct.c_void_p]
    lib.decode_delta.restype = ct.c_int


def create_delta(mode: str = "warp16", lib_path: Path | None = None,
                 qwen_lib_dir: Path | None = None) -> DecodeDelta:
    """背景：卷积和递推可分开发射。前因：图捕获期间无法变更库与模式。
    过程：解析覆盖路径并按所选模式配置入口。后果：执行计划在整张图内复用。
    """
    assert mode in DELTA, "未知DeltaNet解码核配置"
    conv = mode == "conv_l2"
    name = "decode_conv_delta" if conv else "decode_delta"
    path = native_path(name, qwen_lib_dir) if lib_path is None else Path(lib_path).expanduser().resolve()
    lib = bind_native(path, _conv if conv else _delta)
    return DecodeDelta(lib, DELTA.index(mode), conv)


def check_tensors(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
) -> int:
    """背景：CUDA图重放阶段Python侧校验只执行一次，错误步幅会在设备端静默越界。
    前因：256位状态访存要求32字节对齐，128位权重与64位BF16访存也有明确边界。
    过程：核对无梯度模式、当前设备、精确形状、BF16或FP32精度、连续性与指针模对齐。
    后果：所有张量均满足sm_103a向量访存契约，返回合法批大小供发射使用。
    """
    assert not torch.is_grad_enabled(), "仅支持无梯度推理"
    assert qkv.ndim == 3 and qkv.shape[1:] == (1, 2048), "qkv须为B乘1乘2048单步解码张量"
    batch = qkv.shape[0]
    assert 1 <= batch <= 65536, "批大小超出核函数支持范围"
    assert a.shape == (batch, 1, 8) and b.shape == (batch, 1, 8), "门控输入a或b形状不符"
    assert dt_bias.shape == (8,) and a_log.shape == (8,), "头级衰减参数dt_bias或A_log形状不符"
    assert z.shape == (batch, 1, 1024) and out.shape == (batch, 1, 1024), "输出门z或输出out形状不符"
    assert norm_w.shape == (128,) and state.shape == (batch, 8, 128, 128), "归一化权重或状态形状不符"
    dev = torch.cuda.current_device()
    bf16_tensors = (qkv, a, b, dt_bias, z, out)
    fp32_tensors = (a_log, norm_w, state)
    assert all(t.get_device() == dev and t.dtype == torch.bfloat16 and t.is_contiguous() for t in bf16_tensors), (
        "BF16张量须位于当前设备且内存连续"
    )
    assert all(t.get_device() == dev and t.dtype == torch.float32 and t.is_contiguous() for t in fp32_tensors), (
        "FP32张量须位于当前设备且内存连续"
    )
    assert qkv.data_ptr() % 8 == 0 and z.data_ptr() % 8 == 0 and out.data_ptr() % 8 == 0, "BF16向量地址未按8字节对齐"
    assert norm_w.data_ptr() % 16 == 0 and state.data_ptr() % 32 == 0, "权重或状态地址未满足向量对齐"
    return batch


def decode_delta(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    plan: DecodeDelta,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """背景：每层DeltaNet单步解码输出1024维BF16，并原位更新8头128乘128状态矩阵。
    前因：外部传入复用的out缓冲可避免图外分配，未传入时则需自动创建匹配输出。
    过程：校验全部张量契约后，将九个设备指针与当前CUDA流交给decode_delta入口发射。
    后果：state严格原位更新且返回门控RMSNorm后的BF16结果，异常错误码立即抛错。
    """
    dst = z.new_empty(z.shape) if out is None else out
    batch = check_tensors(qkv, a, b, dt_bias, a_log, z, norm_w, state, dst)
    stream = torch.cuda.current_stream().cuda_stream
    status = plan.lib.decode_delta(
        qkv.data_ptr(),
        a.data_ptr(),
        b.data_ptr(),
        dt_bias.data_ptr(),
        a_log.data_ptr(),
        z.data_ptr(),
        norm_w.data_ptr(),
        state.data_ptr(),
        dst.data_ptr(),
        batch,
        plan.mode,
        stream,
    )
    if status != 0:
        raise RuntimeError(f"DeltaNet原位解码核发射失败{status}")
    return dst


def decode_conv_delta(
    qkv: torch.Tensor,
    past: torch.Tensor,
    conv_w: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    a_log: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    plan: DecodeDelta,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """背景：35B解码每层线性注意力先做4抽头因果卷积与SiLU再更新128乘128状态。
    前因：独立发射causal_conv1d_update额外读写一次2048列中间结果并增加930次核发射。
    过程：核验历史缓存与卷积权重布局后，单次发射2CTA硬件簇融合核原位更新历史与状态。
    后果：与分离路径逐位一致且直接消除全部930次独立卷积核。
    """
    assert plan.conv, "当前DeltaNet计划未启用conv_l2融合核"
    dst = z.new_empty(z.shape) if out is None else out
    batch = check_tensors(qkv, a, b, dt_bias, a_log, z, norm_w, state, dst)
    dev = qkv.get_device()
    assert past.shape == (batch, 2048, 3) and conv_w.shape == (2048, 4), "卷积历史或权重形状不符"
    assert past.get_device() == dev and conv_w.get_device() == dev, "卷积张量须与输入同卡"
    assert past.dtype == torch.bfloat16 and conv_w.dtype == torch.bfloat16, "卷积张量须为BF16"
    assert past.is_contiguous() and conv_w.is_contiguous(), "卷积历史与权重须内存连续"
    assert past.data_ptr() % 4 == 0 and conv_w.data_ptr() % 8 == 0, "卷积地址未满足对齐要求"
    stream = torch.cuda.current_stream().cuda_stream
    status = plan.lib.decode_conv_delta(
        qkv.data_ptr(), past.data_ptr(), conv_w.data_ptr(),
        a.data_ptr(), b.data_ptr(), dt_bias.data_ptr(), a_log.data_ptr(),
        z.data_ptr(), norm_w.data_ptr(), state.data_ptr(), dst.data_ptr(),
        batch, stream,
    )
    if status != 0:
        raise RuntimeError(f"2CTA簇融合卷积递推核发射失败{status}")
    return dst
