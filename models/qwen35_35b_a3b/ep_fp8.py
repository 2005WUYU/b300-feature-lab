"""【建议Review阅读顺序第13/17步】
背景：40层EP4路由专家的BF16主权重占15GiB，采样图另持有7.5GiB字节权重和30MiB刻度。
前因：训练更新后须保持两个投影的影子地址不变，解码时路由行数又随输入变化。
过程：显式绑定量化、投影和合并入口，按最大容量分配片表和两个中间结果。
后果：导入不加载动态库，图中不读回设备计数，主权重不作为量化输出。
"""
import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import torch

from . import bind_native, native_path

LOCAL, WIDTH, INNER, TOP, LAYERS, MAX_TOKENS = 64, 2048, 512, 8, 40, 512
GATE_UP, DOWN = (2 * INNER, WIDTH), (WIDTH, INNER)


@dataclass(frozen=True)
class QuantWeight:
    """字节区形状仍为[E,N,K]，行内每128列按HMMA线程重排，刻度为[E,N]。"""
    w_fp8: torch.Tensor
    scale: torch.Tensor


@dataclass(frozen=True)
class LayerFp8:
    """两套分离的影子张量与拥有三个C入口的库句柄。"""
    gate_up: QuantWeight
    down: QuantWeight
    lib: ct.CDLL


@dataclass(frozen=True)
class Workspace:
    """同一词数可在两种片宽间复用。仅前ends末项行的激活和下投影有效。"""
    work: torch.Tensor
    hidden: torch.Tensor
    rows: torch.Tensor

    def prefix(self, tokens: int) -> "Workspace":
        """背景：图宽可以变化。前因：投影与合并需要精确行数，重新分配会改变捕获地址。
        过程：只截取连续行前缀，片表沿用最大容量。后果：所有层和图串行复用同一工作区。"""
        end = tokens * TOP
        return Workspace(self.work, self.hidden[:end], self.rows[:end])


@dataclass(frozen=True)
class DecodeFp8:
    """各层有独立的权重和刻度，临时片表与投影行只在当前层占用。"""
    layer: LayerFp8
    workspace: Workspace


def _configure(lib: ct.CDLL) -> None:
    """背景：解码影子按输出行量化。前因：工作区地址和流均为64位。
    过程：绑定量化、双投影和合并签名。后果：各层复用同一组设备入口。
    """
    p, i = ct.c_void_p, ct.c_int
    lib.quant_bf16_to_fp8_channel.argtypes = [p] * 3 + [i] * 3 + [p]
    lib.project_ep_v10.argtypes = [p] * 10 + [i, i, p]
    lib.combine_ep_v10.argtypes = [p] * 5 + [i, p]
    lib.quant_bf16_to_fp8_channel.restype = lib.project_ep_v10.restype = lib.combine_ep_v10.restype = i


def bind_fp8(path: Path | None = None, *, qwen_lib_dir: Path | None = None) -> ct.CDLL:
    """背景：逐层刷新与图重放共用动态库。前因：独立试验可能指定单个库文件。
    过程：优先使用显式文件，否则按模型目录解析。后果：绑定完成后保留稳定句柄。
    """
    target = native_path("ep_fp8_v10", qwen_lib_dir) if path is None else Path(path).expanduser().resolve()
    return bind_native(target, _configure)


def tile_capacity(tokens: int, bm: int) -> int:
    """背景：512词至多4096个有效行。前因：64个专家分别补齐至8或16的倍数。
    过程：先加每专家至多bm减1行的余量再整除。后果：最大容量分别为568或316个整数。
    """
    if not 1 <= tokens <= MAX_TOKENS or bm not in (8, 16):
        raise ValueError("解码需要1至512词并选用BM8或自适应BM16")
    return (tokens * TOP + LOCAL * (bm - 1)) // bm


def expected_descriptors(ends: list[int], tokens: int, bm: int) -> list[int]:
    """背景：设备片表以零为无效项。前因：最后一个有效行编号可为4095。
    过程：在CPU按专家顺序排片，低6位专家、中12位起点、高5位计数。
    后果：仅用于测试，空段不写描述字，旧片占用的位置也须清零。
    """
    capacity = tile_capacity(tokens, bm)
    if len(ends) != LOCAL:
        raise ValueError("需要64个本地专家的结束偏移")
    jobs, first = [], 0
    for expert, end in enumerate(ends):
        if not first <= end <= tokens * TOP:
            raise ValueError("结束偏移必须单调且不超过词槽总数")
        for row in range(first, end, bm):
            jobs.append(expert | (row << 6) | (min(bm, end - row) << 18))
        first = end
    return jobs + [0] * (capacity - len(jobs))


def storage_bytes(experts: int = LOCAL) -> dict[str, int]:
    """背景：每专家有1024个上投影行和2048个下投影行。前因：刻度不随K增长。
    过程：分开计算40层BF16、FP8和FP32刻度字节。后果：量化带宽可同时计入读和写。
    """
    if experts not in (LOCAL, LOCAL // 2):
        raise ValueError("存储核算仅对应EP4或EP8")
    payload = LAYERS * experts * 3 * WIDTH * INNER
    scales = LAYERS * experts * (2 * INNER + WIDTH) * 4
    return dict(bf16=2 * payload, w_fp8=payload, scale=scales, shadow=payload + scales)


def _check(x: torch.Tensor, device: torch.device, shape: tuple[int, ...], dtype: torch.dtype) -> None:
    """背景：C入口无法读取张量元数据。前因：形状或设备不符会产生越界访问。
    过程：检查本卡连续存储、形状与类型。后果：布局错误在发射前暴露。
    """
    if not x.is_cuda or x.device != device or x.get_device() != torch.cuda.current_device():
        raise ValueError("所有张量必须在当前CUDA设备")
    if x.shape != shape or x.dtype != dtype or not x.is_contiguous():
        raise ValueError(f"需要连续{dtype}张量{shape}，实际为{x.dtype}{tuple(x.shape)}")


def _separate(inputs: tuple[torch.Tensor, ...], outputs: tuple[torch.Tensor, ...]) -> None:
    """背景：切片可能共用同一底层存储。前因：起始地址不同也可能覆盖主权重。
    过程：按连续字节区间逐一比较所有写区和输入。后果：同时拦截跨投影和部分重叠。
    """
    for i, out in enumerate(outputs):
        start = out.data_ptr()
        for other in inputs + outputs[:i]:
            if start < other.data_ptr() + other.nbytes and other.data_ptr() < start + out.nbytes:
                raise ValueError("输出地址范围不得与输入或其它输出重叠")


def _check_shadow(q: QuantWeight, shape: tuple[int, ...], device: torch.device) -> None:
    """背景：每行连续32字节构成一个线程的权重向量。前因：刷新可传入外部存储。
    过程：检查字节权重与逐行刻度的视图。后果：拒绝错误对齐与投影次序。
    """
    if q.w_fp8.shape != shape or q.w_fp8.dtype != torch.uint8:
        raise ValueError(f"需要形状为{shape}的E4M3字节权重")
    if q.scale.shape != shape[:2] or q.scale.dtype != torch.float32:
        raise ValueError(f"每行需要一个FP32刻度，预期形状为{shape[:2]}")
    if any(a.device != device or not a.is_contiguous() for a in (q.w_fp8, q.scale)):
        raise ValueError("影子权重与刻度必须连续且与输入在同一卡")
    if q.w_fp8.data_ptr() % 32 or q.scale.data_ptr() % 4:
        raise ValueError("字节权重须32字节对齐且刻度须4字节对齐")


def quant_bf16_to_fp8_channel(weight: torch.Tensor, lib: ct.CDLL,
                              out: QuantWeight | None = None) -> QuantWeight:
    """背景：一行2048或512个BF16共用一个FP32刻度。前因：逐专家发射会增加刷新开销。
    过程：仅在首次创建影子区，再次调用直接写入已分配的两个目标地址。
    后果：一次发射量化一个投影的全部本地专家，原张量保持只读。
    """
    e, n, k = weight.shape
    if not 1 <= e <= LOCAL or (n, k) not in (GATE_UP, DOWN) or weight.data_ptr() % 32:
        raise ValueError("需要32字节对齐的专家上投影或下投影")
    _check(weight, weight.device, (e, n, k), torch.bfloat16)
    if out is None:
        packed = weight.new_empty((e, n, k), dtype=torch.uint8)  # [E,N,K | 64,1024,2048 | u8 | K128重排]
        scale = weight.new_empty((e, n), dtype=torch.float32)  # [E,N | 64,1024 | f32 | 输出行序]
        out = QuantWeight(packed, scale)
    _check_shadow(out, weight.shape, weight.device)
    _separate((weight,), (out.w_fp8, out.scale))
    code = lib.quant_bf16_to_fp8_channel(weight.data_ptr(), out.w_fp8.data_ptr(), out.scale.data_ptr(),
                                          e, n, k, torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"逐行E4M3量化发射失败{code}")
    return out


def pack_layer(gate_up: torch.Tensor, down: torch.Tensor, lib: ct.CDLL | None = None,
               out: LayerFp8 | None = None) -> LayerFp8:
    """背景：整层刷新同时涉及两份主权重和四个写区。前因：更新第一份前就须排除别名。
    过程：先核对两组形状和地址，再在当前流顺序量化。后果：重放图继续使用原来的影子地址。
    """
    e, device = gate_up.size(0), gate_up.device
    _check(gate_up, device, (e, *GATE_UP), torch.bfloat16)
    _check(down, device, (e, *DOWN), torch.bfloat16)
    if (gate_up.data_ptr() | down.data_ptr()) % 32:
        raise ValueError("两个BF16源矩阵都须32字节对齐")
    if out is not None:
        _check_shadow(out.gate_up, gate_up.shape, device)
        _check_shadow(out.down, down.shape, device)
        _separate((gate_up, down), (out.gate_up.w_fp8, out.gate_up.scale, out.down.w_fp8, out.down.scale))
        quant_bf16_to_fp8_channel(gate_up, out.lib, out.gate_up)
        quant_bf16_to_fp8_channel(down, out.lib, out.down)
        return out
    handle = bind_fp8() if lib is None else lib
    return LayerFp8(quant_bf16_to_fp8_channel(gate_up, handle), quant_bf16_to_fp8_channel(down, handle), handle)


def unpack_fp8(packed: torch.Tensor) -> torch.Tensor:
    """背景：每线程读8步K16，每步取相隔8列的两对字节。前因：线性解释会打乱内积。
    过程：将4线程轴移到高低半片之后再合并K。后果：返回原列顺序E4M3FN，供独立参考计算。
    """
    e, n, k = packed.shape
    tiles = packed.view(e, n, k // 128, 4, 8, 2, 2)  # [E,N,G,L,S,H,P | 64,1024,16,4,8,2,2 | u8 | 线程优先]
    logical = tiles.permute(0, 1, 2, 4, 5, 3, 6)  # [E,N,G,S,H,L,P | 64,1024,16,8,2,4,2 | u8 | K顺序视图]
    rows = logical.reshape(e, n, k)  # [E,N,K | 64,1024,2048 | u8 | 行主序]
    return rows.view(torch.float8_e4m3fn)  # [E,N,K | 64,1024,2048 | e4m3fn | 原列顺序]


def allocate_workspace(x: torch.Tensor) -> Workspace:
    """背景：8槽都可能位于本卡。前因：捕获时无法得知本轮有效行数。
    过程：按BM8上界分配片表，两个投影各预留全部槽。后果：同一工作区也容纳BM16。
    """
    t = x.size(0)
    jobs = tile_capacity(t, 8)
    _check(x, x.device, (t, WIDTH), torch.bfloat16)
    work = x.new_empty((jobs,), dtype=torch.int32)  # [J | 568 | i32 | 片表上界]
    hidden = x.new_empty((t * TOP, INNER))  # [A,I | 4096,512 | bf16 | 专家顺序]
    rows = x.new_empty((t * TOP, WIDTH))  # [A,H | 4096,2048 | bf16 | 专家顺序]
    return Workspace(work, hidden, rows)


def project_v10(x: torch.Tensor, order: torch.Tensor, ends: torch.Tensor, layer: LayerFp8,
                workspace: Workspace, bm: int = 16) -> torch.Tensor:
    """背景：EP4布局给出64个单调结束偏移及有效前缀内的原词槽号。
    前因：解码若先派发会额外读写全部有效行。过程：直接传原始x和order，按片取order整除8。
    后果：bm为8时强制单片，为16时按片计数自适应，返回有效前缀由ends限定的专家行。
    """
    t, device = x.size(0), x.device
    jobs = tile_capacity(t, bm)
    work, hidden, rows = workspace.work, workspace.hidden, workspace.rows
    _check(x, device, (t, WIDTH), torch.bfloat16)
    _check(order, device, (t * TOP,), torch.int32)
    _check(ends, device, (LOCAL,), torch.int32)
    _check(work, device, (work.numel(),), torch.int32)
    if work.numel() < jobs:
        raise ValueError(f"本轮片表至少需要{jobs}个整数")
    _check(hidden, device, (t * TOP, INNER), torch.bfloat16)
    _check(rows, device, (t * TOP, WIDTH), torch.bfloat16)
    up, down = layer.gate_up, layer.down
    _check_shadow(up, (LOCAL, *GATE_UP), device)
    _check_shadow(down, (LOCAL, *DOWN), device)
    _separate((x, order, ends, up.w_fp8, up.scale, down.w_fp8, down.scale), (work, hidden, rows))
    code = layer.lib.project_ep_v10(x.data_ptr(), order.data_ptr(), ends.data_ptr(), work.data_ptr(),
                                    up.w_fp8.data_ptr(), up.scale.data_ptr(), down.w_fp8.data_ptr(),
                                    down.scale.data_ptr(), hidden.data_ptr(), rows.data_ptr(),
                                    t, bm, torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"V10建表或投影发射失败{code}")
    return rows


def merge_v10(rows: torch.Tensor, inverse: torch.Tensor, prob: torch.Tensor, extra: torch.Tensor | None,
              dest: torch.Tensor, lib: ct.CDLL) -> None:
    """背景：每词8槽的逆表含负哨兵。前因：非本卡贡献不得参与加权。
    过程：紧接投影合并，若另有共享分支则调用方先让当前流等待它。
    后果：保留原槽位累加次序，输出可供跨卡归约。
    """
    t, device = dest.size(0), rows.device
    _check(rows, device, (t * TOP, WIDTH), torch.bfloat16)
    _check(inverse, device, (t * TOP,), torch.int32)
    _check(prob, device, (t, TOP), torch.bfloat16)
    _check(dest, device, (t, WIDTH), torch.bfloat16)
    if extra is not None:
        _check(extra, device, (t, WIDTH), torch.bfloat16)
    _separate((rows, inverse, prob) + (() if extra is None else (extra,)), (dest,))
    code = lib.combine_ep_v10(rows.data_ptr(), inverse.data_ptr(), prob.data_ptr(),
                              None if extra is None else extra.data_ptr(), dest.data_ptr(), t,
                              torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"V10合并发射失败{code}")


# 同址入口显式标明FP8，独立核验仍可使用短名。
project_fp8_v10 = project_v10
combine_fp8_v10 = merge_v10
