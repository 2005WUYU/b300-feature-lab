"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/4步】
背景：一个训练投影需要前向、输入梯度与权重梯度三个不同的收缩维度。
前因：转置后沿用原1D16刻度会改变每个数所在的缩放块。
过程：用逐方向参考与双向CUDA内核分别生成原矩阵和转置矩阵的NVFP4表示。
后果：三组输入能直接交给白盒K96与原生FP4乘法，训练主线不改变。
"""

import ctypes as ct
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F

from ablation import AblationConfig
from nvfp4 import PACK_TYPE, SF_TYPE, quantize, swizzle_128x4, unpack
from prepare_assets import ROOT, check_storage

Packed = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
Pair = tuple[Packed, Packed]
ROLES = {"x": "activation", "w": "weight", "dy": "gradient"}


def build_pair(folder: Path, xor: bool = False, wide: bool = False, fold: bool = False) -> tuple[ct.CDLL, dict]:
    """背景：随机舍入的PTX要求架构特化目标。
    前因：仅指定-arch=sm_103a还可能让汇编器处理通用sm_103目标。
    过程：单独生成sm_103a机器码，保存编译日志，核对八种特化的随机指令和向量加载。
    后果：只有随机梯度分支每线程执行16条双元素随机转换。
    """
    check_storage(folder, 1 << 24)
    source = ROOT / "01_kernels_cute_ptx" / "train_fp4.cu"
    binary = folder / "train_fp4.so"
    cmd = ["nvcc", "-gencode", "arch=compute_103a,code=sm_103a", "-std=c++17", "--shared", "-Xcompiler=-fPIC",
           "-Xptxas=-v", "-O3", str(source), "-o", str(binary)]
    if xor:
        cmd.append("-DTRAIN_XOR")
    if wide:
        cmd.append("-DTRAIN_F32X2")
    if fold:
        cmd.append("-DTRAIN_FOLD")
    with (folder / "ptxas.log").open("x") as log:
        subprocess.run(cmd, stderr=log, check=True)
    asm = subprocess.check_output(["cuobjdump", "--dump-sass", str(binary)], text=True)
    (folder / "train_fp4.sass").write_text(asm)
    assert "code for sm_103a" in asm, "打包内核必须使用特化目标"
    stats = {}
    for code in asm.split("Function : ")[1:]:
        name = code.partition("\n")[0]
        rs = code.count("PACK_AB_MERGE_C.RS")
        assert rs == (16 if "train_pairILb0ELb1E" in name else 0), "随机舍入指令未隔离"
        assert "LDG.E.ENL2.256" in code, "未发射256位输入加载"
        shuffle = code.count("SHFL.BFLY")
        assert shuffle == (64 if "ELi1EE" in name else 0), "洗牌应只出现在16列四级Warp交换特化"
        add2 = code.count("FADD2 ")
        assert add2 == (24 if wide and "ELi2EE" in name else 0), "双路加减应覆盖后三层蝶形变换"
        stats[name] = dict(rs=rs, ldg256=code.count("LDG.E.ENL2.256"), shuffle=shuffle, add2=add2)
    assert len(stats) == 9, "需包含归约和八种打包内核"
    lib = ct.CDLL(str(binary))
    lib.launch_train.argtypes = [ct.c_void_p] * 8 + [ct.c_int] * 6 + [ct.c_uint, ct.c_void_p, ct.c_void_p]
    lib.launch_train.restype = ct.c_int
    return lib, stats


def reference(x: torch.Tensor, role: str, cfg: AblationConfig, lib: ct.CDLL) -> Pair:
    """背景：原始量化入口先算未交错的刻度。
    前因：原始与转置布局的K甚至可能不相同。
    过程：两次独立按逻辑矩阵打包，分别交错两种刻度。
    后果：逐字节校验能同时发现块峰值、舍入和转置地址错误。
    """
    halves = []
    for matrix in (x, x.T):
        data, sf, gain = quantize(matrix, role, cfg, lib)
        raw = data.view(torch.uint8)  # [M,K/2 | 11008,1152 | uint8 | 每字节2个编码]
        swizzled = swizzle_128x4(sf, matrix.size(1) // 16).flatten()  # [S | 1585152 | UE4M3 | 每128行交错]
        table = swizzled.view(torch.uint8)  # [S | 1585152 | uint8 | 逐字节]
        halves.append((raw, table, gain))
    return halves[0], halves[1]


def paired(x: torch.Tensor, role: str, cfg: AblationConfig, lib: ct.CDLL, philox: bool = False,
           pow2: bool = False, key: int | None = None, shuffle: bool = False) -> Pair:
    """背景：训练需要两种不同的K连续视图和同一个张量增益。
    前因：梯度两方向复用相同随机字会引入不必要的相关性。
    过程：按角色独立选取2D权重或随机梯度，选择原始随机字表或单密钥Philox子序列。
    后果：一次归约与一次双向打包生成两套可直接执行的矩阵乘输入。
    """
    assert role in ROLES.values() and cfg.use_trainer_nvfp4, "仅适用于显式开启的训练量化"
    assert x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_contiguous(), "需要连续二维BF16"
    assert x.is_cuda and x.get_device() == torch.cuda.current_device(), "输入与流须同卡"
    m, k = x.shape
    assert 0 < m * k < 2**31 and m % 128 == k % 128 == 0, "两维都必须为完整128行原子"
    assert not pow2 or role == "activation", "只改变激活全局增益，不改权重或梯度"
    square = role == "weight" and cfg.use_weight_2d_16x16_scale
    gain = x.new_empty((), dtype=torch.float32)
    a = x.new_empty((m, k // 2), dtype=torch.uint8)
    b = x.new_empty((k, m // 2), dtype=torch.uint8)
    sa = x.new_empty(m * k // 16, dtype=torch.uint8)
    sb = torch.empty_like(sa)
    bits = bits_t = None
    stochastic = role == "gradient" and cfg.use_bwd_stochastic_rounding_cvtrs
    counter = stochastic and philox
    if counter:
        bits = torch.randint(-(2**31), 2**31, (2,), dtype=torch.int32, device=x.device)
    elif stochastic:
        bits = torch.randint(-(2**31), 2**31, (m*k//4,), dtype=torch.int32, device=x.device)
        bits_t = torch.randint_like(bits, -(2**31), 2**31)
    # 采样不产生权重梯度，故同一配置在采样时不传密钥。反传必须与训练前向使用同一密钥。
    assert key is None or cfg.use_wgrad_hadamard_16x16 and role != "weight", "正交变换只能作用于dW的两个输入"
    if role == "gradient" and cfg.use_wgrad_hadamard_16x16:
        assert key is not None and counter, "变换后的梯度必须使用前向密钥与独立Philox舍入"
    assert not shuffle or key is not None, "只有打开正交变换才可选洗牌实现"
    rotate = 0 if key is None else 1 if shuffle else 2
    assert key is None or 0 <= key < 2**32, "符号密钥必须为32位无符号整数"
    gt = torch.empty_like(gain) if rotate else gain
    status = lib.launch_train(x.data_ptr(), gain.data_ptr(), None if bits is None else bits.data_ptr(),
                              None if bits_t is None else bits_t.data_ptr(), a.data_ptr(), sa.data_ptr(),
                              b.data_ptr(), sb.data_ptr(), m, k, square, counter, pow2, rotate, key or 0,
                              gt.data_ptr() if rotate else None, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"训练双向打包发射失败，CUDA错误码{status}")
    return (a, sa, gain), (b, sb, gt)


def products(pack: dict[str, Pair]) -> dict[str, tuple[Packed, Packed]]:
    """背景：Y=XW转置，dX=dY W，dW=dY转置乘X。
    前因：白盒与原生接口都计算A乘B转置。
    过程：显式为每次乘法选择打包方向。
    后果：dW的K为本批11008个位置，不能沿用前向的2304列。
    """
    x, xt = pack["x"]
    w, wt = pack["w"]
    dy, dyt = pack["dy"]
    return {"y": (x, w), "dx": (dy, wt), "dw": (dyt, xt)}


def buffers(a: Packed, b: Packed) -> list[torch.Tensor]:
    """背景：白盒和原生调优接口都收一个全局乘积增益。
    前因：物理FP4缓冲每列对应两个逻辑元素。
    过程：按两矩阵行数分配输出，保留同一组指针供编译和重放。
    后果：计时可分开报告纯乘法与包含量化的路径。
    """
    assert a[0].size(1) == b[0].size(1), "收缩维度不匹配"
    out = a[0].new_empty((a[0].size(0), b[0].size(0)), dtype=torch.bfloat16)
    gain = (a[2] * b[2]).reshape(1)  # [G | 1 | fp32 | 两个张量共享乘积]
    return [a[0], b[0], a[1], b[1], out, gain]


def native(a: Packed, b: Packed, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """背景：原生接口可独立解释FP4数据、两级刻度与128行交错布局。
    前因：仅用自写解码来验证白盒乘法会漏掉共同的排布错误。
    过程：按原生标量类型重新解释两个数据缓冲区与两张刻度表。
    后果：数值参考使用FP32，完整耗时对照按白盒规格返回BF16。
    """
    recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    layout = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    x = a[0].view(PACK_TYPE)  # [M,K/2 | 11008,1152 | E2M1x2 | K连续]
    w = b[0].view(PACK_TYPE)  # [N,K/2 | 2560,1152 | E2M1x2 | K连续]
    sx = a[1].view(SF_TYPE)  # [S | 1585152 | UE4M3 | 每128行交错]
    sw = b[1].view(SF_TYPE)  # [S | 368640 | UE4M3 | 每128行交错]
    gx = a[2].reshape(1)  # [G | 1 | fp32 | 全局增益]
    gw = b[2].reshape(1)  # [G | 1 | fp32 | 全局增益]
    return F.scaled_mm(x, w.T, [sx, gx], recipe, [sw, gw], recipe, layout, layout, output_dtype=dtype)


def decode(packed: Packed) -> torch.Tensor:
    """背景：转置一致性需要逐元素而非仅逐块比较。
    前因：硬件刻度表不是简单的二维行主序。
    过程：逆转128行交错，按16列广播刻度，与解码后的FP4值逐项相乘。
    后果：得到不依赖TensorCore的FP32乘法参考。
    """
    data, sf, gain = packed
    m, half = data.shape
    table = sf.view(SF_TYPE)  # [S | 368640 | UE4M3 | 每128行交错]
    tiles = table.view(m//128, half//32, 32, 4, 4)  # [G,Q,L,W,B | 20,36,32,4,4 | UE4M3 | 硬件布局]
    raw = tiles.permute(0, 3, 2, 1, 4)  # [G,W,L,Q,B | 20,4,32,36,4 | UE4M3 | 逻辑布局]
    scales = raw.reshape(m, half//8).float()  # [M,K/16 | 2560,144 | fp32 | 行连续]
    return unpack(data) * (scales * gain).repeat_interleave(16, 1)
