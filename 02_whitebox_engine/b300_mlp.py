"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/4步】
背景：4B的TP4分片中，gate和up是2304×2560，down是2560×2304。
前因：K=2560的最后一次96深度乘加跨界，而K=2304正好是3个768周期。
过程：共用一次输入量化，分别编译两种形状和两种CTA分块，用原位权重更新维持采样图地址。
后果：只比较采样侧32层MLP的真实K=64与K=96路径，训练侧始终保留BF16。
"""

import ctypes as ct
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile

import cuda.bindings.driver as cuda
import torch
import torch.nn.functional as F

from ablation import v3
from nvfp4 import BLOCK, K64, K96, LIBRARY, quantize, swizzle_128x4
from prepare_assets import LAB

Packed = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass
class Plan:
    """每卡持有96个权重分片与按M、N、K和CTA数复用的已审计内核。"""
    step: int
    fused: bool
    directory: Path
    lib: ct.CDLL
    tensors: dict[str, Packed]
    functions: dict[tuple, object]


def create(step: int, fused: bool = False) -> Plan:
    """背景：两条路径使用同一份1D16确定性量化库。
    前因：在CUDA图捕获内加载动态库或发起编译会破坏重放。
    过程：先绑定转换函数，创建本卡独立反汇编目录。
    后果：编译期产物只留在数据盘。
    """
    assert step in (K64, K96), "只支持两种原生步长"
    lib = ct.CDLL(str(LIBRARY))
    lib.launch_pack.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    lib.launch_pack.restype = ct.c_int
    lib.launch_forward_1d16.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_int, ct.c_void_p]
    lib.launch_forward_1d16.restype = ct.c_int
    directory = Path(tempfile.mkdtemp(dir=LAB / "runs", prefix=f"mlp-k{step}-"))
    return Plan(step, fused, directory, lib, {}, {})


def pack_1d16(x: torch.Tensor, lib: ct.CDLL) -> Packed:
    """背景：128行2560列输入共有20480个16元素块，各有1个缩放字节。
    前因：按块独立处理前要知道张量峰值，解码图内不能把它读回CPU。
    过程：先在设备上求全局增益，再用256位读取完成每块的转换和交错写入。
    后果：输出形状与分步路径逐字节对齐，只有物理打包过程变化。
    """
    m, k = x.shape
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.is_cuda, "融合打包要求连续BF16矩阵"
    assert x.get_device() == torch.cuda.current_device() and m % 128 == 0 and k in (2304, 2560), "仅支持4B本卡分片"
    gain = (x.abs().amax().float() / (6.0 * 448.0)).clamp_min(torch.finfo(torch.float32).tiny)
    raw = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)  # [M,K/2 | 128,1280 | uint8 | 低位偶数列]
    table = raw.new_empty(m * (k // BLOCK))  # [S | 20480 | uint8 | 128×4交错]
    status = lib.launch_forward_1d16(x.data_ptr(), gain.data_ptr(), raw.data_ptr(), table.data_ptr(),
                                      m, k, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"1D16打包失败，CUDA错误码{status}")
    return raw, table, gain


def pack(x: torch.Tensor, role: str, plan: Plan) -> Packed:
    """背景：2560列对应160个缩放字节，2304列对应144个。
    前因：直接按行主序读取缩放会将相隔32行的缩放错配。
    过程：沿用同一份打包和128×4交错转换，保留单个FP32增益。
    后果：两条步长使用完全相同的物理量化布局。
    """
    assert role in ("weight", "activation"), "采样仅允许前向1D16量化"
    if plan.fused:
        return pack_1d16(x, plan.lib)
    data, scales, gain = quantize(x, role, v3, plan.lib)
    raw = data.view(torch.uint8)  # [M,K/2 | 128,1280 | uint8 | 低位偶数列]
    table = swizzle_128x4(scales, x.size(1) // BLOCK).flatten()  # [S | 20480 | UE4M3 | 128×4交错]
    return raw, table.view(torch.uint8), gain  # [S | 20480 | uint8 | 原位字节]


@torch.no_grad()
def repack(plan: Plan, weights: dict[str, torch.Tensor]) -> None:
    """背景：每次训练后32层MLP权重都可能变化。
    前因：替换字典内的张量对象不会改变已捕获CUDA图使用的地址。
    过程：首轮分配，以后依次原位替换数据、缩放表和全局增益。
    后果：后续重放读取同一版本的3个组成部分。
    """
    for name, weight in weights.items():
        if ".mlp." in name:
            fresh = pack(weight, "weight", plan)
            if name not in plan.tensors:
                plan.tensors[name] = fresh
            else:
                for dest, src in zip(plan.tensors[name], fresh, strict=True):
                    dest.copy_(src)
    assert len(plan.tensors) == 96, "每层3个权重都需重新打包"


def product(a: Packed, b: Packed, plan: Plan, pair: int) -> torch.Tensor:
    """背景：64条Decode轨迹补到128行用单CTA，Prefill用256行的双CTA。
    前因：这两种情况下期望的实际指令计数不同，不能跨形状套用机器码。
    过程：按输出行、列、内积和CTA数编译一次并核对SASS，后续仅替换指针参数。
    后果：所有调用都在同一CUDA流上执行，不在图内读回张量值。
    """
    from cutlass.cute.runtime import from_dlpack

    m, n, k = a[0].size(0), b[0].size(0), a[0].size(1) * 2
    assert (n, k) in ((2304, 2560), (2560, 2304)), "仅支持4B的两种TP4投影形状"
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)  # [M,N | 128,2304 | bf16 | 行主序]
    gain = (a[2] * b[2]).reshape(1)  # [G | 1 | fp32 | 融合缩放乘积]
    args = [from_dlpack(x, assumed_align=32) for x in (a[0], b[0], a[1], b[1], out, gain)]
    args.append(cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    key = (m, n, k, pair)
    if key not in plan.functions:
        from native_gemm import build_white

        assert not torch.cuda.is_current_stream_capturing(), "图内禁止临时编译"
        path = plan.directory / f"m{m}-n{n}-k{k}-cta{pair}"
        fn, counts = build_white(path, args, m, k, plan.step, pair, 0)
        (path / "counts.json").write_text(json.dumps(counts))
        plan.functions[key] = fn
    plan.functions[key](*args)
    return out


def mlp(x: torch.Tensor, prefix: str, plan: Plan) -> torch.Tensor:
    """背景：64×141个提示词补到9216行，64个Decode词补到128行。
    前因：仅gate与up共享同一个输入，SiLU乘积的量化范围需要重新计算。
    过程：先补零和打包，依次执行3个硬件块缩放矩阵乘，回写后裁剪无效行。
    后果：交给TP4归约的残差仍是原始形状的BF16值。
    """
    assert not torch.is_grad_enabled(), "当前FP4只用于采样侧"
    batch, tokens, width = x.shape
    pair = 1 if tokens == 1 else 2
    rows = batch * tokens
    flat = x.reshape(rows, width)  # [M,K | 9024,2560 | bf16 | 合并批量与时间]
    padded = F.pad(flat, (0, 0, 0, -rows % (128 * pair)))
    a = pack(padded, "activation", plan)
    gate = product(a, plan.tensors[prefix + "mlp.gate_proj.weight"], plan, pair)
    up = product(a, plan.tensors[prefix + "mlp.up_proj.weight"], plan, pair)
    hidden = pack(F.silu(gate) * up, "activation", plan)
    result = product(hidden, plan.tensors[prefix + "mlp.down_proj.weight"], plan, pair)
    return result[:rows].reshape(batch, tokens, width)  # [B,T,H | 64,141,2560 | bf16 | 裁去补行]
