"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：每16个FP4元素含8字节数据和1字节UE4M3块缩放。
前因：同一字节错序或漏补一组缩放列，矩阵乘仍可能完成而数值错误。
过程：用原生转换打包，分别核对缩放地址、权重转置一致性和随机舍入分布。
后果：形成后续CuTeDSL内核的输入与数值参照，此处不据此推断K=96已经执行。
"""

import ctypes
import json
import os
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F

from ablation import AblationConfig, v5, v6, v7
from prepare_assets import LAB

BLOCK = 16
ATOM_ROWS = 128
QUAD = 4
LANES = 32
E2M1_MAX = 6.0
SF_TYPE = torch.float8_e4m3fn
PACK_TYPE = torch.float4_e2m1fn_x2
LIBRARY = Path(os.environ.get("B300_KERNEL_DIR", LAB / "cache")) / "round_fp4.so"
SHAPES = (9216, 2560, 2048, 1024, 512)
K64 = 64
K96 = 96
MACRO_K = 768


def scale_columns(k: int, step: int, early_exit: bool) -> int:
    """背景：K=512时6条96深度乘加覆盖576个元素，需36列缩放因子。
    前因：固定768宏块需48列，只按逻辑512分配32列会越界。
    过程：先对齐实际乘加覆盖宽度，再按4列原子向上取整。
    后果：结果只描述内核所需的缩放存储，不代表执行了对应的乘加。
    """
    assert k > 0 and k % BLOCK == 0 and step in (K64, K96), "NVFP4必须按完整16元素块和合法K步长分配"
    width = MACRO_K if step == K96 and not early_exit else step
    covered = (k + width - 1) // width * width
    return (covered // BLOCK + QUAD - 1) // QUAD * QUAD


def swizzle_128x4(scales: torch.Tensor, columns: int) -> torch.Tensor:
    """背景：37行、K=2048的普通缩放表为37×128个字节。
    前因：未截断的3个768宏块要读取144列，且硬件按4个32行分区交错读取。
    过程：先补到128×144，再使每16个连续字节依次对应第0、32、64、96行的4列。
    后果：所有额外行列填0，输出可直接与硬件布局逐字节比对。
    """
    assert scales.ndim == 2 and scales.dtype == SF_TYPE, "缩放表必须是二维E4M3"
    rows, used = scales.shape
    assert rows > 0 and 0 < used <= columns and columns % QUAD == 0, "缩放列需覆盖全部有效列并按4列对齐"
    groups = (rows + ATOM_ROWS - 1) // ATOM_ROWS
    raw = scales.view(torch.uint8)  # [M,K/16 | 37,128 | uint8存UE4M3 | 行主序]
    padded = F.pad(raw, (0, columns - used, 0, groups * ATOM_ROWS - rows))  # [Mp,C | 128,144 | uint8 | 行主序]
    tiles = padded.view(groups, QUAD, LANES, columns // QUAD, QUAD)  # [G,W,L,Q,B | 1,4,32,36,4 | uint8 | 行主序视图]
    packed = tiles.permute(0, 3, 2, 1, 4).contiguous()  # [G,Q,L,W,B | 1,36,32,4,4 | uint8 | SWIZZLED_128x4]
    return packed.view(SF_TYPE)  # [G,Q,L,W,B | 1,36,32,4,4 | UE4M3 | SWIZZLED_128x4]


def pack_scaled(x: torch.Tensor, role: str, cfg: AblationConfig, lib: ctypes.CDLL) -> torch.Tensor:
    """背景：每行2048个标量打包成1024个字节，4个值需要32位随机熵。
    前因：前向两次量化必须一致，随机舍入只适用于反向梯度。
    过程：对梯度单独检查cvt.rs开关，其余输入传空随机指针，按当前流执行。
    后果：输出的每个字节低4位对应偶数列，高4位对应奇数列。
    """
    assert role in ("activation", "weight", "gradient"), "必须标明张量方向以隔离随机舍入"
    assert x.is_cuda and x.get_device() == torch.cuda.current_device(), "输入与当前CUDA流必须在同一卡"
    assert x.ndim == 2 and x.is_contiguous() and x.dtype == torch.float32, "转换指令只接受连续二维FP32"
    assert x.shape[1] % BLOCK == 0 and 0 < x.numel() // QUAD < 2**31, "禁止残缺块或超过32位索引"
    count = x.numel() // QUAD
    raw = torch.empty((x.size(0), x.size(1) // 2), dtype=torch.uint8, device=x.device)  # [N,K/2 | 1024,1024 | uint8 | 每字节2个FP4]
    entropy = None
    if role == "gradient" and cfg.use_bwd_stochastic_rounding_cvtrs:
        entropy = torch.randint(-(2**31), 2**31, (count,), dtype=torch.int32, device=x.device)  # [NK/4 | 524288 | int32 | 连续]
    bits = None if entropy is None else entropy.data_ptr()
    status = lib.launch_pack(x.data_ptr(), bits, raw.data_ptr(), count, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"FP4转换内核发射失败，CUDA错误码{status}")
    return raw.view(PACK_TYPE)  # [N,K/2 | 1024,1024 | E2M1x2 | K连续]


def quantize(x: torch.Tensor, role: str, cfg: AblationConfig, lib: ctypes.CDLL) -> tuple[torch.Tensor, ...]:
    """背景：1024×2048的专家权重共有64×128个16×16块。
    前因：沿行和沿列独立取最大值会导致前向矩阵的转置与反向量化值不同。
    过程：权重按开关取16行共用最大值，激活和梯度仍为1行，再用实际存储的缩放值量化。
    后果：唯一的全局FP32因子与二维逻辑缩放表可供不同K布局复用，全零块映射为0。
    """
    assert x.ndim == 2 and x.dtype in (torch.bfloat16, torch.float32), "只接受二维BF16或FP32，禁止INT8及FP64"
    height = 1
    if role == "weight" and cfg.use_weight_2d_16x16_scale:
        height = BLOCK
    rows, k = x.shape
    assert rows > 0 and k > 0 and rows % height == k % BLOCK == 0, "量化维度必须覆盖完整缩放块"
    values = x.float().contiguous()  # [N,K | 1024,2048 | fp32 | 行主序]
    tiles = values.view(rows // height, height, k // BLOCK, BLOCK)  # [R,H,C,B | 64,16,128,16 | fp32 | K连续]
    peaks = tiles.abs().amax(dim=(1, 3))  # [R,C | 64,128 | fp32 | 块行主序]
    global_scale = (peaks.amax() / (E2M1_MAX * torch.finfo(SF_TYPE).max)).clamp_min(torch.finfo(torch.float32).tiny)
    local = (peaks / (E2M1_MAX * global_scale)).clamp_max(torch.finfo(SF_TYPE).max).to(SF_TYPE)
    raw = local.view(torch.uint8)  # [R,C | 64,128 | uint8 | 块行主序]
    copies = raw.repeat_interleave(height, dim=0)  # [N,C | 1024,128 | uint8 | 每块复制16行]
    scales = copies.view(SF_TYPE)  # [N,C | 1024,128 | UE4M3 | 行主序]
    decoded = scales.float() * global_scale  # [N,C | 1024,128 | fp32 | 行主序]
    inverse = torch.where(decoded > 0, decoded.reciprocal(), 0.0)  # [N,C | 1024,128 | fp32 | 行主序]
    groups = values.view(rows, k // BLOCK, BLOCK)  # [N,C,B | 1024,128,16 | fp32 | 行主序视图]
    scaled = groups * inverse.unsqueeze(-1)  # [N,C,B | 1024,128,16 | fp32 | K连续]
    matrix = scaled.view(rows, k)  # [N,K | 1024,2048 | fp32 | 行主序]
    return pack_scaled(matrix, role, cfg, lib), scales, global_scale


def unpack(data: torch.Tensor) -> torch.Tensor:
    """背景：0x21表示低位编码1和高位编码2，即0.5和1。
    前因：若按高位在先解包，会把相邻两列交换。
    过程：低4位和高4位分别索引16项码表，恢复逻辑K宽度。
    后果：用独立数值解码核对打包、转置与缩放，不进入生产路径。
    """
    positive = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    table = torch.tensor(positive + [-v for v in positive], device=data.device, dtype=torch.float32)
    raw = data.view(torch.uint8)  # [N,K/2 | 1024,1024 | uint8 | K连续]
    pairs = torch.stack((raw & 15, raw >> 4), dim=-1)  # [N,K/2,P | 1024,1024,2 | uint8 | 低位在前]
    codes = pairs.flatten(1)  # [N,K | 1024,2048 | uint8 | 行主序]
    return table[codes.long()]  # [N,K | 1024,2048 | fp32 | 行主序]


def compare_scaled_mm(k: int, lib: ctypes.CDLL) -> float:
    """背景：256行跨越2个128行原子，K=512时每行有32个缩放字节。
    前因：自写打包与自写解包可能共享同一种排布错误。
    过程：将两级缩放交给PyTorch原生NVFP4矩阵乘，另用逐元素独立解码做FP32矩阵乘。
    后果：两条路径比较相同量化输入的乘积，只报告布局与累加误差。
    """
    activation = torch.randn((256, k), device="cuda", dtype=torch.float32)  # [M,K | 256,512 | fp32 | 行主序]
    weight = torch.randn_like(activation)  # [N,K | 256,512 | fp32 | 行主序]
    x, sx, gx = quantize(activation, "activation", v7, lib)
    w, sw, gw = quantize(weight, "weight", v7, lib)
    ax = swizzle_128x4(sx, k // BLOCK).flatten()  # [M*K/16 | 8192 | UE4M3 | 交错]
    aw = swizzle_128x4(sw, k // BLOCK).flatten()  # [N*K/16 | 8192 | UE4M3 | 交错]
    tensor_x = gx.reshape(1)  # [G | 1 | fp32 | 张量共享]
    tensor_w = gw.reshape(1)  # [G | 1 | fp32 | 张量共享]
    recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    layout = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    result = F.scaled_mm(x, w.T, [ax, tensor_x], recipe, [aw, tensor_w], recipe,
                         layout, layout, output_dtype=torch.float32)  # [M,N | 256,256 | fp32 | 行主序]
    decoded_x = unpack(x) * sx.float().repeat_interleave(BLOCK, 1) * gx  # [M,K | 256,512 | fp32 | 行主序]
    decoded_w = unpack(w) * sw.float().repeat_interleave(BLOCK, 1) * gw  # [N,K | 256,512 | fp32 | 行主序]
    reference = decoded_x @ decoded_w.T  # [M,N | 256,256 | fp32 | 行主序]
    error = ((result - reference).norm() / reference.norm()).item()
    assert error < 1e-5, f"K={k}原生NVFP4乘积偏离显式解码结果，相对误差{error}"
    return error


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (10, 3), "本测试要求sm_103a"
    lib = ctypes.CDLL(str(LIBRARY))
    lib.launch_pack.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
    lib.launch_pack.restype = ctypes.c_int
    sass = subprocess.check_output(["cuobjdump", "--dump-sass", str(LIBRARY)], text=True)
    assert "arch = sm_103a" in sass and "F2FP.SATFINITE.E2M1" in sass, "缺少原生FP4转换机器码"
    fused = [s for s in sass.split("Function :") if "forward_1d16" in s]
    assert len(fused) == 2, "融合打包必须覆盖144列与160列"
    for section in fused:
        assert any("LDG.E" in s and ".256 " in s for s in section.splitlines()), "融合打包未使用256位加载"
        assert "F2FP.SATFINITE.E2M1" in section and "F2FP.SATFINITE.E4M3" in section, "融合打包缺少原生舍入"
    forward_sass, backward_sass = sass.partition("Function : _Z9pack_e2m1ILb1E")[::2]
    assert "PACK_AB_MERGE_C.RS" in backward_sass and ".RS " not in forward_sass, "仅梯度内核可命中随机舍入指令"
    torch.manual_seed(2026)
    micro = torch.full((1000, 128), 0.15, dtype=torch.float32, device="cuda")  # [S,N | 1000,128 | fp32 | 行主序]
    nearest = unpack(pack_scaled(micro, "activation", v7, lib))  # [S,N | 1000,128 | fp32 | 行主序]
    random = unpack(pack_scaled(micro, "gradient", v7, lib))  # [S,N | 1000,128 | fp32 | 行主序]
    mean = random.mean().item()
    assert nearest.count_nonzero().item() == 0 and abs(mean - 0.15) < 0.005, "0.15的前向确定性与反向期望不符"
    w = torch.randn((1024, 2048), device="cuda")  # [N,K | 1024,2048 | fp32 | 行主序]
    forward, sf, global_sf = quantize(w, "weight", v6, lib)
    backward, sf_t, global_sf_t = quantize(w.T, "weight", v6, lib)
    assert torch.equal(unpack(forward).T, unpack(backward)), "16×16转置编码必须一致"
    assert torch.equal(global_sf, global_sf_t), "前向与反向必须共享全局刻度"
    assert torch.equal(sf.float().repeat_interleave(BLOCK, 1).T, sf_t.float().repeat_interleave(BLOCK, 1)), "块缩放转置不一致"
    plan = {}
    for k in SHAPES:
        columns = scale_columns(k, K96, True)
        plan[k] = {"mma64": (k + K64 - 1) // K64, "mma96": (k + K96 - 1) // K96, "sf_cols": columns}
        x = torch.randn((37, k), device="cuda")  # [M,K | 37,2048 | fp32 | 行主序]
        _, logical, _ = quantize(x, "activation", v5, lib)
        for width in {scale_columns(k, K64, False), columns, scale_columns(k, K96, False)}:
            physical = swizzle_128x4(logical, width)  # [G,Q,L,W,B | 1,36,32,4,4 | UE4M3 | 交错]
            row = torch.arange(ATOM_ROWS, device="cuda")[:, None]  # [Mp,1 | 128,1 | int64 | 列向量]
            col = torch.arange(width, device="cuda")[None, :]  # [1,C | 1,144 | int64 | 行向量]
            offset = col // QUAD * ATOM_ROWS * QUAD + row % LANES * BLOCK + row // LANES * QUAD + col % QUAD
            flat = physical.float().flatten()  # [Mp*C | 18432 | fp32 | 物理顺序]
            expected = F.pad(logical.float(), (0, width - k // BLOCK, 0, ATOM_ROWS - x.size(0)))
            assert torch.equal(flat[offset], expected), "缩放字节地址或补零不符合128行4列布局"
    errors = {k: compare_scaled_mm(k, lib) for k in SHAPES}
    print(json.dumps({"status": "correctness_only", "stochastic_mean": mean,
                      "native_mm_relative_error": errors, "planned": plan}))
