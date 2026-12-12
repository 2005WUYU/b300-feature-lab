"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/3步】
背景：每个专家有独立权重、激活及增益，实际行数由上游Top8决定。
前因：逐专家原生投影可做精度参考，多次小发射不能代表原生分组算子的速度。
过程：分别捕获免补行的BF16分组投影和同字节、同补行的NVFP4分组投影。
后果：数值对账、实际工作量和同精度分组计时可以独立核查。
"""

import torch
import torch.nn.functional as F

from b300_mlp import create, pack
from compare_gemm import REPEATS
from nvfp4 import PACK_TYPE, SF_TYPE

EXPERTS = 64
WIDTH = 2048
K = 512


def matrices(xs: list, weight: torch.Tensor, pair: int) -> tuple:
    """背景：每个专家单独确定激活增益与权重增益。空专家仍占2048行权重。
    前因：跨专家拼接后重新量化会改变数值，遮蔽调度错误。
    过程：按128或256行补齐，分别打包，原生scaled_mm逐专家按同字节计算FP32参考。
    后果：分组内核复用连续A、B及交错表，输出中每个有效行和补零行都参与比对。
    """
    plan = create(96)
    recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    layout = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    parts, rows, refs = [], [], []
    for i, x in enumerate(xs):
        w, sw, gw = pack(weight[i], "weight", plan)
        if x.size(0) == 0:
            parts.append((w[:0], w, sw[:0], sw, gw))
            continue
        padded = F.pad(x, (0, 0, 0, -x.size(0) % (128 * pair)))
        rows.extend([i] * (padded.size(0) // (128 * pair)))
        a, sx, gx = pack(padded, "activation", plan)
        av = a.view(PACK_TYPE)  # [M,B | 256,256 | E2M1x2 | 行主序]
        bv = w.view(PACK_TYPE)  # [N,B | 2048,256 | E2M1x2 | K连续]
        ax = sx.view(SF_TYPE)  # [S | 8192 | UE4M3 | 128×4交错]
        bw = sw.view(SF_TYPE)  # [S | 65536 | UE4M3 | 128×4交错]
        refs.append(F.scaled_mm(av, bv.T, [ax, gx[None]], recipe, [bw, gw[None]], recipe, layout, layout, output_dtype=torch.float32))
        parts.append((a, w, sx, sw, gx * gw))
    columns = list(zip(*parts, strict=True))
    packed = [torch.cat(items) for items in columns[:4]]  # [M,B | 22144,256 | uint8 | 各专家独立打包后按行叠放]
    ref = torch.cat(refs)  # [M,N | 22144,2048 | fp32 | 含所有补行]
    table = torch.tensor(rows, device="cuda", dtype=torch.int32)  # [R | 173 | int32 | 每行块对应1个专家]
    output = torch.empty_like(ref, dtype=torch.bfloat16)
    owners = table.new_empty(len(rows) * (16 // pair) * 2)  # [W | 5536 | int32 | 前半计数后半执行者]
    return [*packed, output, torch.stack(columns[4]), table, owners], ref


def native_graph(xs: list, w: torch.Tensor) -> tuple:
    """背景：BF16分组投影可直接使用不等长的专家行段。
    前因：把原生也补到256行会掩盖分块成本，另需核对空专家与末行边界。
    过程：从真实行数构造前缀和，用逐专家线性层校验输出，再捕获同样次数的原生图。
    后果：报告同样逻辑工作的BF16参照，精度不同，与同字节FP4数值参考分开。
    """
    x = torch.cat(xs)  # [M,K | 19752,512 | bf16 | 原始路由顺序]
    b = w.transpose(1, 2)  # [E,K,N | 64,512,2048 | bf16 | K连续]
    offsets = torch.tensor([v.size(0) for v in xs], device="cuda").cumsum(0, dtype=torch.int32)
    ref = torch.cat([F.linear(v, wi) for v, wi in zip(xs, w, strict=True)])  # [M,N | 19752,2048 | bf16 | 逐专家]
    F.grouped_mm(x, b, offs=offsets)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(REPEATS):
            result = F.grouped_mm(x, b, offs=offsets)
    graph.replay()
    err = ((result.float() - ref).norm() / ref.float().norm()).item()
    assert err < 0.0025, "原生分组与逐专家BF16投影差异过大"
    return graph, (x, b, offsets, result), err


def native_args(data: list, pair: int) -> tuple:
    """背景：2维行段输入与3维专家权重的原生NVFP4接口都要求2维块缩放表。
    前因：直接沿用单投影的1维刻度向量会在形状检查时报错。
    过程：只重解释既有连续字节，保持128×4物理交错。每专家的预乘增益放在激活端。
    后果：两套内核共享输入、权重和FP32增益，组边界取自同一行块表。
    """
    a, b, sx, sw, _, gains, table, _ = data
    x = a.view(PACK_TYPE)  # [M,B | 22144,256 | E2M1x2 | K连续]
    w = b.view(PACK_TYPE)  # [EN,B | 131072,256 | E2M1x2 | K连续]
    groups = w.reshape(EXPERTS, WIDTH, K // 2)  # [E,N,B | 64,2048,256 | E2M1x2 | 专家连续]
    weight = groups.transpose(1, 2)  # [E,B,N | 64,256,2048 | E2M1x2 | K连续]
    left = sx.view(SF_TYPE)  # [S | 708608 | UE4M3 | 128行交错]
    right = sw.view(SF_TYPE)  # [S | 4194304 | UE4M3 | 128行交错]
    ax = left.reshape(-1, K // 16)  # [M,K/16 | 22144,32 | UE4M3 | 128行交错]
    bw = right.reshape(EXPERTS, -1)  # [E,S | 64,65536 | UE4M3 | 按专家分组]
    offsets = table.bincount(minlength=EXPERTS).cumsum(0, dtype=torch.int32) * (128 * pair)
    assert offsets[-1].item() == x.size(0), "专家行段没有覆盖全部输入"
    return x, weight, ax, bw, gains, torch.ones_like(gains), offsets


def native_fp4(params: tuple) -> torch.Tensor:
    """背景：64个专家共用1次原生分组调用，每16项共享块缩放。
    前因：不能用循环调用64次scaled_mm作为正式时延对照。
    过程：传入同一组边界、两个层次的缩放与原生交错描述。
    后果：得到与白盒相同行数的BF16输出，可同时用于图计时和计数器采集。
    """
    x, weight, ax, bw, gains, ones, offsets = params
    recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    layout = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    return F.scaled_grouped_mm(x, weight, [ax, gains], recipe, [bw, ones], recipe, layout, layout,
                               offs=offsets, output_dtype=torch.bfloat16)


def native_timing(data: list, truth: torch.Tensor, pair: int) -> tuple:
    """背景：每个行块大小对应不同的合法原生分组形状。
    前因：更改行段后，旧图里的数据地址和偏移量都不再可靠。
    过程：为每种补齐方式重建参数和图，重放后核对逐专家FP32输出。
    后果：保留参数及结果到计时结束，原生内部CTA组织不从输入行数推断。
    """
    params = native_args(data, pair)
    native_fp4(params)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(REPEATS):
            value = native_fp4(params)
    graph.replay()
    error = ((value.float() - truth).norm() / truth.norm()).item()
    assert error < 0.0025, f"原生分组与独立NVFP4投影不符{error}"
    check = dict(padded=value.size(0), relative_l2=error, tasks="-", launches="-", extra="-")
    return graph, (params, value), check
