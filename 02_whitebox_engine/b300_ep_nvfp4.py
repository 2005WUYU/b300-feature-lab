"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：35B单卡64个路由专家占16.106GB，占整片权重的92.7%。
前因：BF16单层384MiB远超B300统一L2，且同步整片需通过NVLink5传输17.37GB。
过程：绑定NVFP4单核量化与硬件反量化分组投影，复用路由布局并提供压缩IPC字节核算。
后果：单层专家权重压至108MiB落入L2，整片IPC降至5.80GB，且全程兼容CUDA图重放。
"""

import ctypes as ct
from dataclasses import dataclass
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from prepare_assets import LAB

LOCAL, WIDTH, INNER, TOP, LAYERS = 64, 2048, 512, 8, 40
SHARD_BF16_BYTES, L2_MIB = 17372518816, 126.5
LIB = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "ep_nvfp4.so"


@dataclass
class QuantWeight:
    """线性布局的NVFP4路由专家权重，沿K每16个元素共享1字节非负E4M3刻度。"""
    fp4: torch.Tensor
    sf: torch.Tensor
    gain: torch.Tensor
    n: int
    k: int


@dataclass
class LayerNvfp4:
    """单层64个本地路由专家的压缩上投影、下投影与动态库句柄。"""
    gate_up: QuantWeight
    down: QuantWeight
    lib: ct.CDLL


def bind_nvfp4(path: Path = LIB) -> ct.CDLL:
    """背景：CUDA入口需要64位设备指针与整型维度参数。
    前因：未声明ctypes参数类型会截断64位设备地址导致非法访存。
    过程：加载编译好的动态库并绑定量化与分组投影两个C接口。
    后果：调用方在图捕获和重放期间可直接传播CUDA发射错误码。
    """
    assert path.is_file(), f"缺少NVFP4动态库{path}"
    lib = ct.CDLL(str(path))
    ptr, size = ct.c_void_p, ct.c_int
    lib.quant_ep_nvfp4.argtypes = [ptr, ptr, ptr, ptr, size, size, size, ptr]
    lib.quant_ep_nvfp4.restype = ct.c_int
    lib.ep_nvfp4_gemv_grouped.argtypes = [ptr, ptr, ptr, ptr, ptr, ptr, size, size, size, size, size, ptr]
    lib.ep_nvfp4_gemv_grouped.restype = ct.c_int
    return lib


def quantize_experts(weight: torch.Tensor, lib: ct.CDLL, out: QuantWeight | None = None) -> QuantWeight:
    """背景：路由专家权重按[E,N,K]连续排布且K为16的倍数。
    前因：逐专家单独求峰值再量化会产生上百次核发射与临时显存读写。
    过程：校验三维BF16布局与32字节对齐，复用或分配目标缓冲并单次发射量化核。
    后果：产出线性E2M1、线性E4M3刻度与每专家FP32增益，支持原地刷新。
    """
    assert weight.ndim == 3 and weight.dtype == torch.bfloat16 and weight.is_cuda, "需要CUDA三维BF16权重"
    assert weight.is_contiguous() and weight.data_ptr() % 32 == 0, "权重须连续且32字节对齐"
    experts, n, k = weight.shape
    assert 1 <= experts <= 256 and n >= 1 and k >= 16 and k % 16 == 0, "专家维度不满足NVFP4分块"
    if out is None:
        fp4 = torch.empty((experts, n, k // 2), dtype=torch.uint8, device=weight.device)
        sf = torch.empty((experts, n, k // 16), dtype=torch.uint8, device=weight.device)
        gain = torch.empty((experts,), dtype=torch.float32, device=weight.device)
        out = QuantWeight(fp4, sf, gain, n, k)
    assert out.fp4.shape == (experts, n, k // 2) and out.fp4.dtype == torch.uint8, "压缩权重目标形状错误"
    assert out.sf.shape == (experts, n, k // 16) and out.sf.dtype == torch.uint8, "块刻度目标形状错误"
    assert out.gain.shape == (experts,) and out.gain.dtype == torch.float32, "专家增益目标形状错误"
    assert out.fp4.is_contiguous() and out.sf.is_contiguous() and out.gain.is_contiguous(), "输出须连续"
    stream = torch.cuda.current_stream(weight.device).cuda_stream
    code = lib.quant_ep_nvfp4(weight.data_ptr(), out.fp4.data_ptr(), out.sf.data_ptr(),
                              out.gain.data_ptr(), experts, n, k, stream)
    if code:
        raise RuntimeError(f"NVFP4专家量化发射失败{code}")
    return out


def pack_layer(gate_up: torch.Tensor, down: torch.Tensor, lib: ct.CDLL | None = None,
               out: LayerNvfp4 | None = None) -> LayerNvfp4:
    """背景：每层路由专家包含合并上投影和下投影两个三维张量。
    前因：解码图捕获期间两份权重地址需保持固定，热更新只能原地覆盖内容。
    过程：按需加载库句柄，分别量化上投影与下投影并封装为单层结构。
    后果：单层64个专家从384MiB压至108MiB，可直接供分组解码使用。
    """
    handle = out.lib if out is not None else (bind_nvfp4() if lib is None else lib)
    up_q = quantize_experts(gate_up, handle, None if out is None else out.gate_up)
    down_q = quantize_experts(down, handle, None if out is None else out.down)
    return LayerNvfp4(up_q, down_q, handle)


def grouped_gemv(x_rows: torch.Tensor, weight: QuantWeight, ends: torch.Tensor, lib: ct.CDLL,
                 fused_silu: bool = False, out: torch.Tensor | None = None) -> torch.Tensor:
    """背景：路由派发后的有效行由设备端ends数组界定，最大容量尾部可能含无效值。
    前因：将有效行数传回主机或按128行补齐都会破坏图重放或放大解码访存。
    过程：核验输入、权重与结束偏移对齐，调用硬件反量化分组核计算所有活跃专家。
    后果：只读取并写出有效行区间，融合模式直接输出512列门控激活结果。
    """
    assert x_rows.ndim == 2 and x_rows.dtype == torch.bfloat16 and x_rows.is_cuda, "需要CUDA二维BF16激活"
    assert x_rows.is_contiguous() and x_rows.size(1) == weight.k, "激活列数与权重K不匹配"
    assert ends.ndim == 1 and ends.dtype == torch.int32 and ends.is_contiguous(), "需要连续int32结束偏移"
    experts = weight.gain.numel()
    assert ends.numel() == experts and ends.device == x_rows.device, "专家数量或设备不一致"
    out_n = weight.n // 2 if fused_silu else weight.n
    if out is None:
        out = torch.empty((x_rows.size(0), out_n), dtype=torch.bfloat16, device=x_rows.device)
    assert out.shape == (x_rows.size(0), out_n) and out.dtype == torch.bfloat16 and out.is_contiguous(), "输出布局不符"
    stream = torch.cuda.current_stream(x_rows.device).cuda_stream
    code = lib.ep_nvfp4_gemv_grouped(x_rows.data_ptr(), weight.fp4.data_ptr(), weight.sf.data_ptr(),
                                     weight.gain.data_ptr(), ends.data_ptr(), out.data_ptr(),
                                     experts, weight.n, weight.k, int(fused_silu), x_rows.size(0), stream)
    if code:
        raise RuntimeError(f"NVFP4分组投影发射失败{code}")
    return out


def project_nvfp4(x: torch.Tensor, layout: object, layer: LayerNvfp4,
                  route_lib: ct.CDLL | None = None, fused: bool = True) -> torch.Tensor:
    """背景：与b300_ep.project接口保持一致，输入为原始词向量与设备路由布局。
    前因：解码阶段两次BF16分组乘及独立激活核共需读写近384MiB权重与中间张量。
    过程：先按布局派发行，再用NVFP4分组核完成上投影与下投影，默认融合SiLU门控。
    后果：输出[cap,2048]BF16路由行，可直接接入原有合并与多播归约路径。
    """
    tokens = layout.inverse.numel() // TOP
    assert x.shape == (tokens, WIDTH) and x.dtype == torch.bfloat16 and x.is_contiguous(), "输入隐藏值不符"
    stream = torch.cuda.current_stream(x.device).cuda_stream
    if route_lib is not None:
        rows = x.new_empty((tokens * TOP, WIDTH))
        code = route_lib.move_ep(x.data_ptr(), layout.order.data_ptr(), layout.ends.data_ptr(),
                                 rows.data_ptr(), tokens, stream)
        if code:
            raise RuntimeError(f"路由派发发射失败{code}")
    else:
        active = torch.arange(layout.order.numel(), device=x.device) < layout.ends[-1]
        rows = x.index_select(0, (layout.order // TOP).masked_fill(~active, 0))
    if fused:
        hidden = grouped_gemv(rows, layer.gate_up, layout.ends, layer.lib, fused_silu=True)
    else:
        both = grouped_gemv(rows, layer.gate_up, layout.ends, layer.lib, fused_silu=False)
        if route_lib is not None:
            hidden = x.new_empty((tokens * TOP, INNER))
            code = route_lib.move_ep(both.data_ptr(), None, layout.ends.data_ptr(), hidden.data_ptr(), tokens, stream)
            if code:
                raise RuntimeError(f"门控激活发射失败{code}")
        else:
            active = torch.arange(rows.size(0), device=x.device) < layout.ends[-1]
            valid = both.masked_fill(~active[:, None], 0)
            gate, up = valid.chunk(2, dim=1)  # [A,H | 512,512 | bf16 | 门控与上投影]
            hidden = F.silu(gate) * up
    return grouped_gemv(hidden, layer.down, layout.ends, layer.lib, fused_silu=False)


def ipc_budget(layers: int = LAYERS, local_experts: int = LOCAL,
               shard_bf16_bytes: int = SHARD_BF16_BYTES) -> dict[str, float]:
    """背景：35B四卡训练与采样间通过4对NVLink5直连IPC热同步整片权重。
    前因：仅凭估算难以核对单层L2驻留比例和整片压缩后的真实传输字节。
    过程：按每层64个专家的E2M1、E4M3与FP32增益精确汇总，并保留非专家BF16/FP32张量。
    后果：返回单层MiB、L2占比、单卡与四卡总GB以及压缩倍率，供同步规划核验。
    """
    assert layers >= 1 and local_experts >= 1 and shard_bf16_bytes > 0, "核算参数须为正"
    elems = local_experts * (2 * INNER * WIDTH + WIDTH * INNER)
    layer_bf16 = elems * 2
    layer_nvfp4 = elems // 2 + elems // 16 + local_experts * 2 * 4
    routed_bf16 = layers * layer_bf16
    routed_nvfp4 = layers * layer_nvfp4
    other_bytes = shard_bf16_bytes - routed_bf16
    assert other_bytes >= 0, "分片总字节小于路由专家字节"
    padding = (-other_bytes) % 256
    shard_nvfp4 = other_bytes + padding + routed_nvfp4
    mib, gb = float(1 << 20), 1e9
    return dict(layer_bf16_mib=layer_bf16 / mib, layer_nvfp4_mib=layer_nvfp4 / mib,
                layer_l2_pct=100.0 * (layer_nvfp4 / mib) / L2_MIB, routed_bf16_gb=routed_bf16 / gb,
                routed_nvfp4_gb=routed_nvfp4 / gb, other_gb=other_bytes / gb, padding_bytes=padding,
                shard_bf16_gb=shard_bf16_bytes / gb, shard_nvfp4_gb=shard_nvfp4 / gb,
                total4_bf16_gb=4.0 * shard_bf16_bytes / gb, total4_nvfp4_gb=4.0 * shard_nvfp4 / gb,
                ipc_compression_x=shard_bf16_bytes / shard_nvfp4)
