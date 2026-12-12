"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/4步】
背景：4B的TP4分片中，gate和up是2304×2560，down是2560×2304。
前因：K=2560的最后一次96深度乘加跨界，而K=2304正好是3个768周期。
过程：共用一次输入量化，分别编译两种形状和两种CTA分块，用原位权重更新维持采样图地址。
后果：保留原采样MLP路径，允许训练与注意力投影复用独立的CuTe乘法入口。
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
    decode: str
    join: bool
    inline: bool
    joint: dict[str, Packed]
    directory: Path
    lib: ct.CDLL
    tensors: dict[str, Packed]
    functions: dict[tuple, object]
    batch: bool
    jobs: tuple | None = None


def create(step: int, fused: bool = False, decode: str = "plain", join: bool = False, inline: bool = False,
           batch: bool = False) -> Plan:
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
    assert decode in ("plain", "split", "grid"), "未知的解码打包模式"
    if decode != "plain":
        lib.launch_decode64.argtypes = [ct.c_void_p] * 7 + [ct.c_int, ct.c_void_p]
        lib.launch_decode64.restype = ct.c_int
    assert not batch or fused, "批量权重刷新要求启用融合打包"
    directory = Path(tempfile.mkdtemp(dir=LAB / "runs", prefix=f"mlp-k{step}-"))
    return Plan(step, fused, decode, join, inline, {}, directory, lib, {}, {}, batch)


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


def pack_decode(x: torch.Tensor, up: torch.Tensor | None, plan: Plan) -> Packed:
    """背景：64条轨迹先消费2560列输入，再消费2304列的门控乘积。
    前因：全张量共享一个增益，不能让各CTA独立选择。物理输出仍需128行。
    过程：128个CTA各计算半行，合并峰值后写入真实行与补零行，交错缩放表同时更新。
    后果：分步版以同流内核边界同步，协作版以网格屏障同步。两者共用舍入指令。
    """
    assert plan.decode in ("split", "grid") and not torch.is_grad_enabled(), "仅用于解码前向"
    k = 2560 if up is None else 2304
    assert x.shape == (64, k) and x.is_cuda and x.device.index == torch.cuda.current_device(), "仅处理本卡64行"
    assert x.dtype == torch.bfloat16 and x.is_contiguous(), "输入须为连续BF16"
    if up is not None:
        assert up.shape == x.shape and up.device == x.device and up.dtype == x.dtype and up.is_contiguous(), "门控两路不匹配"
    grid = plan.decode == "grid"
    temp = torch.empty_like(x) if up is not None and not grid else None
    peaks = x.new_empty(128, dtype=torch.int32)  # [P | 128 | uint32位模式 | 每半行1个局部峰值]
    raw = x.new_empty((128, k // 2), dtype=torch.uint8)  # [M,K/2 | 128,1280 | uint8 | 低位偶数列]
    table = raw.new_empty(128 * (k // BLOCK))  # [S | 20480 | uint8 | 128×4交错]
    gain = x.new_empty((), dtype=torch.float32)
    status = plan.lib.launch_decode64(x.data_ptr(), up.data_ptr() if up is not None else None,
                                     temp.data_ptr() if temp is not None else None, peaks.data_ptr(),
                                     raw.data_ptr(), table.data_ptr(), gain.data_ptr(), grid,
                                     torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"{plan.decode}解码打包失败，CUDA错误码{status}")
    return raw, table, gain


def join_weights(plan: Plan, prefix: str) -> None:
    """背景：gate与up各有2304行权重，恰好分别覆盖18个128列的输出块。
    前因：一次投影不能改变两份独立权重的量化增益，刷新后也不能沿用旧地址。
    过程：仅首次合并已经量化的字节、交错表和增益，原来的2份投影改用连续切片。
    后果：预填充仍做两次投影，解码只做一次，两条路径都读到同一轮原位更新。
    """
    left, right = prefix + "mlp.gate_proj.weight", prefix + "mlp.up_proj.weight"
    a, b = plan.tensors[left], plan.tensors[right]
    assert a[0].shape == b[0].shape == (2304, 1280), "只允许4B的TP4列分片"
    data = torch.cat((a[0], b[0]), dim=0)  # [N,K/2 | 4608,1280 | uint8 | 先gate后up]
    table = torch.cat((a[1], b[1]))  # [S | 737280 | uint8 | 128行原子连续]
    gains = torch.stack((a[2], b[2]))  # [G | 2 | fp32 | 权重独立缩放]
    plan.joint[prefix] = data, table, gains
    for i, name in enumerate((left, right)):
        part = data.narrow(0, 2304 * i, 2304)
        scales = table.narrow(0, a[1].numel() * i, a[1].numel())
        plan.tensors[name] = part, scales, gains[i]


def refresh_weights(plan: Plan, weights: dict[str, torch.Tensor], wide: bool = True) -> None:
    """背景：IPC和采样图复用同一组输入和输出地址。
    前因：按词典自然顺序传地址会混淆两种形状，换张量时旧指针也可能失效。
    过程：显式排列64个门控和上投影、32个下投影，地址有变化时校验并重建表。
    后果：缓存保留张量引用，正常轮次只更新同址内容，无主机峰值同步。
    """
    names = [f"layers.{i}.mlp.{role}_proj.weight" for role in ("gate", "up", "down") for i in range(32)]
    tensors = [(weights[k], *plan.tensors[k]) for k in names]
    ptrs = [(x.data_ptr(), raw.data_ptr(), sf.data_ptr(), gain.data_ptr()) for x, raw, sf, gain in tensors]
    if plan.jobs is None or plan.jobs[0] != ptrs:
        assert plan.fused, "批量权重刷新要求启用融合打包"
        plan.lib.launch_refresh.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
        plan.lib.launch_refresh.restype = ct.c_int
        device = torch.cuda.current_device()
        for j, (x, raw, sf, gain) in enumerate(tensors):
            m, k = (2304, 2560) if j < 64 else (2560, 2304)
            assert all(t.is_contiguous() and t.get_device() == device for t in tensors[j]), "需要本卡连续分片"
            assert x.shape == (m, k) and x.dtype == torch.bfloat16 and x.data_ptr() % 32 == 0, "BF16输入不符"
            assert raw.shape == (m, k // 2) and raw.dtype == torch.uint8 and raw.data_ptr() % 8 == 0, "E2M1地址不符"
            assert sf.numel() == m * k // 16 and sf.dtype == torch.uint8, "缩放表大小不符"
            assert gain.numel() == 1 and gain.dtype == torch.float32 and gain.data_ptr() % 4 == 0, "增益不符"
        table = torch.tensor(ptrs, dtype=torch.int64, device="cuda")  # [J,P | 96,4 | int64 | 每行4个指针]
        peaks = table.new_empty((96, 360), dtype=torch.int32)  # [J,C | 96,360 | int32 | 每块1个峰值]
        plan.jobs = ptrs, table, peaks, tensors
    _, table, peaks, _ = plan.jobs
    status = plan.lib.launch_refresh(table.data_ptr(), peaks.data_ptr(), wide, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"批量刷新失败，CUDA错误码{status}")


@torch.no_grad()
def repack(plan: Plan, weights: dict[str, torch.Tensor]) -> None:
    """背景：每次训练后32层MLP权重都可能变化。
    前因：替换字典内的张量对象不会改变已捕获CUDA图使用的地址。
    过程：首轮分配，以后依次原位替换数据、缩放表和全局增益。
    后果：后续重放读取同一版本的3个组成部分。
    """
    if plan.batch and plan.tensors:
        refresh_weights(plan, weights)
        return
    for name, weight in weights.items():
        if ".mlp." in name:
            fresh = pack(weight, "weight", plan)
            if name not in plan.tensors:
                plan.tensors[name] = fresh
            else:
                for dest, src in zip(plan.tensors[name], fresh, strict=True):
                    dest.copy_(src)
    assert len(plan.tensors) == 96, "每层3个权重都需重新打包"
    if plan.join and not plan.joint:
        for layer in range(32):
            join_weights(plan, f"layers.{layer}.")
    if plan.batch:
        refresh_weights(plan, weights)


def product(a: Packed, b: Packed, plan: Plan, pair: int) -> torch.Tensor:
    """背景：64条Decode轨迹补到128行用单CTA，Prefill用256行的双CTA。
    前因：这两种情况下期望的实际指令计数不同，不能跨形状套用机器码。
    过程：按输出行、列、内积和CTA数编译一次并核对SASS，后续仅替换指针参数。
    后果：所有调用都在同一CUDA流上执行，不在图内读回张量值。
    """
    from cutlass.cute.runtime import from_dlpack

    m, n, k = a[0].size(0), b[0].size(0), a[0].size(1) * 2
    dims = (256, 1024, 2048, 2304, 2560)
    assert (n in dims and k in dims) or (m in dims and n in dims and k % 256 == 0) or (n, k) == (4608, 2560), "4B投影形状错误"
    assert a[0].size(1) == b[0].size(1) and pair in (1, 2) and m % (128 * pair) == 0, "收缩维或输出行错误"
    assert b[2].numel() == (2 if n == 4608 else 1), "联合投影必须保留两个独立增益"
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)  # [M,N | 128,2304 | bf16 | 行主序]
    args = [from_dlpack(x, assumed_align=32) for x in (a[0], b[0], a[1], b[1], out)]
    inline = plan.inline and pair == 1
    if inline:
        gw = b[2].reshape(-1)  # [G | 1或2 | fp32 | 单路或联合投影]
        gx = a[2].reshape(1)  # [G | 1 | fp32 | 激活增益]
        args.append((from_dlpack(gw, assumed_align=4), from_dlpack(gx, assumed_align=4)))
    else:
        gain = (a[2] * b[2]).reshape(-1)  # [G | 1或2 | fp32 | 预先计算的增益乘积]
        args.append(from_dlpack(gain, assumed_align=32))
    args.append(cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    key = (m, n, k, pair, inline)
    if key not in plan.functions:
        from native_gemm import build_white

        assert not torch.cuda.is_current_stream_capturing(), "图内禁止临时编译"
        path = plan.directory / f"m{m}-n{n}-k{k}-cta{pair}"
        if inline:
            path = path.with_name(path.name + "-gain")
        fn, counts = build_white(path, args, m, k, plan.step, pair, 0)
        (path / "counts.json").write_text(json.dumps(counts))
        plan.functions[key] = fn
    plan.functions[key](*args)
    if n == 4608:
        return out.view(256, 2304)  # [2M,N | 256,2304 | bf16 | 联合网格沿行写两路]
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
    compact = tokens == 1 and plan.decode != "plain"
    if compact:
        a = pack_decode(flat, None, plan)
    else:
        padded = F.pad(flat, (0, 0, 0, -rows % (128 * pair)))
        a = pack(padded, "activation", plan)
    if plan.join and tokens == 1:
        both = product(a, plan.joint[prefix], plan, pair)  # [2M,N | 256,2304 | bf16 | 两投影按行相邻]
        gate, up = both.chunk(2, dim=0)  # [M,N | 128,2304 | bf16 | 两个连续视图]
    else:
        gate = product(a, plan.tensors[prefix + "mlp.gate_proj.weight"], plan, pair)
        up = product(a, plan.tensors[prefix + "mlp.up_proj.weight"], plan, pair)
    if compact:
        hidden = pack_decode(gate[:rows], up[:rows], plan)
    else:
        hidden = pack(F.silu(gate) * up, "activation", plan)
    result = product(hidden, plan.tensors[prefix + "mlp.down_proj.weight"], plan, pair)
    return result[:rows].reshape(batch, tokens, width)  # [B,T,H | 64,141,2560 | bf16 | 裁去补行]
