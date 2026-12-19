"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第3/3步】
背景：单卡模拟35B的4个查询头和1个KV头，512行可分别停在31至7415等不同位置。
前因：整批使用第0行长度、漏写无效行或跨行覆盖缓存，均可能只在图重放时出现。
过程：以独立行列索引生成缓存真值，用引擎的SDPA分支作数值对照，再逐步改变位置、输入和存活标记。
后果：每种批量与分片均检查全部缓存和门控输出，失败时报告对应配置与步号。
"""

from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("01_kernels_cute_ptx", "02_whitebox_engine")]

import b300_rollout as rollout
from b300_decode_attn import DecodeAttn, HEAD_DIM, create, decode_attn
from b300_infer import Cache, Weights, full_attention, rms, rotate, rotary_phase

BATCHES = (64, 256, 512)
SPLITS = (1, 2, 4, 8)
CAPACITY, HEADS = 8192, 4
WIDTH = HEADS * HEAD_DIM
INPUT = WIDTH * 2 + HEAD_DIM * 2
POSITIONS = (31, 512, 2047, 4095, 7415, -1, CAPACITY, CAPACITY - 1, 0, 7, 8)
REFERENCE_ROWS = 64
REPLAYS = 4
KV = tuple[torch.Tensor, torch.Tensor]


def projections(device: torch.device) -> Weights:
    """背景：单层输入直接存放2048列查询和门、256列K及256列V。
    前因：随机矩阵分批投影时的舍入差异会干扰缓存逐值核验。
    过程：单位矩阵按行切出三个投影，归一化权重设零，输出投影保留1024列。
    后果：引擎走完整SDPA路径，融合核输入则可独立从原始列取出。
    """
    select = torch.eye(INPUT, device=device, dtype=torch.bfloat16)  # [I,I | 2560,2560 | bf16 | 行主序]
    norm = torch.zeros(HEAD_DIM, device=device, dtype=torch.bfloat16)  # [D | 256 | bf16 | 连续]
    return {
        "q_proj.weight": select[:2 * WIDTH],  # [2ND,I | 2048,2560 | bf16 | 前段行]
        "k_proj.weight": select[2 * WIDTH:-HEAD_DIM],  # [D,I | 256,2560 | bf16 | 中段行]
        "v_proj.weight": select[-HEAD_DIM:],  # [D,I | 256,2560 | bf16 | 末段行]
        "q_norm.weight": norm, "k_norm.weight": norm,
        "o_proj.weight": torch.eye(WIDTH, device=device, dtype=torch.bfloat16),  # [ND,ND | 1024,1024 | bf16 | 行主序]
    }


def inputs(x: torch.Tensor, position: torch.Tensor, w: Weights) -> tuple[torch.Tensor, ...]:
    """背景：每头512列中门紧接查询。前因：整个投影直接对半切会混入其他头的门。
    过程：先取交错投影，再按头取前256列并对QK执行归一化和逐行旋转。
    后果：返回连续的Q、K、V与交错投影，图内每次都重新读取当前位置。
    """
    projected = x[:, :, :2 * WIDTH].contiguous()  # [B,1,2ND | 64,1,2048 | bf16 | 逐头交错]
    heads = projected.view(len(x), HEADS, 1, 2 * HEAD_DIM)  # [B,N,1,2D | 64,4,1,512 | bf16 | 末维连续]
    q = rms(heads[..., :HEAD_DIM], w["q_norm.weight"])  # [B,N,1,D | 64,4,1,256 | bf16 | 头内连续]
    k = rms(x[:, None, :, 2 * WIDTH:-HEAD_DIM], w["k_norm.weight"])  # [B,1,1,D | 64,1,1,256 | bf16 | 头内连续]
    v = x[:, None, :, -HEAD_DIM:].contiguous()  # [B,1,1,D | 64,1,1,256 | bf16 | 头内连续]
    cos, sin = rotary_phase(x, position, CAPACITY)
    return rotate(q, cos, sin), rotate(k, cos, sin), v, projected


def reference(x: torch.Tensor, position: torch.Tensor, w: Weights, expected: KV) -> torch.Tensor:
    """背景：512行的8192词缓存按4个头展开后会占用大量FP32临时空间。
    前因：若仅比较两个实现的输出，写坏尚未读取的未来位置也可能通过。
    过程：独立筛出有效行写入真值缓存，每64行对旧缓存副本执行真实回退分支并核对全量写入。
    后果：返回完整批量的门控结果，真值缓存保留给下一步，任何越界行都不得改写缓存。
    """
    outputs = []
    with sdpa_kernel(SDPBackend.MATH):
        for start in range(0, len(x), REFERENCE_ROWS):
            span = slice(start, start + REFERENCE_ROWS)
            chunk, pos = x[span], position[span]  # [M,1,I及M | 64,1,2560及64 | bf16及int64 | 批行切片]
            keys, values = expected[0][span], expected[1][span]  # [M,1,T,D | 64,1,8192,256 | bf16 | 缓存视图]
            cache: Cache = {"": (keys.clone(), values.clone())}
            cos, sin = rotary_phase(chunk, pos, CAPACITY)
            outputs.append(full_attention(chunk, w, "", cos, sin, cache, pos, capacity=CAPACITY))
            _, k, v, _ = inputs(chunk, pos, w)
            rows = torch.where((pos >= 0) & (pos < CAPACITY))[0]  # [A | 至多64 | int64 | 仅有效行]
            keys[rows, 0, pos[rows]] = k[rows, 0, 0]  # [A,D | 52,256 | bf16 | 行列成对写入]
            values[rows, 0, pos[rows]] = v[rows, 0, 0]  # [A,D | 52,256 | bf16 | 行列成对写入]
            assert torch.equal(cache[""][0], keys) and torch.equal(cache[""][1], values), "SDPA回退跨行或错位写入"
    return torch.cat(outputs, dim=0)  # [B,1,ND | 512,1,1024 | bf16 | 按原行顺序]


def check_result(out: torch.Tensor, ref: torch.Tensor, pos: torch.Tensor, plan: DecodeAttn,
                 actual: KV, expected: KV, label: str) -> None:
    """背景：短行可能只占8个分片中的1个，无效行则完全没有分子。
    前因：只比较全批平均误差会漏掉单行越界和未覆盖的旧分母。
    过程：检查有限性、无效行严格为零、每行相对误差和全缓存逐值一致性。
    后果：任一行漏写或使用其他行的历史都会使对应配置失败。
    """
    inactive = (pos < 0) | (pos >= CAPACITY)  # [B | 512 | bool | 连续]
    assert torch.isfinite(out).all() and torch.isfinite(ref).all(), f"{label}出现NaN或Inf"
    assert not out[inactive].count_nonzero() and not ref[inactive].count_nonzero(), f"{label}无效行未清零"
    if plan.splits > 1:
        assert plan.partial_l is not None and not plan.partial_l[inactive].count_nonzero(), f"{label}无效分母未清零"
    diff = out.float() - ref.float()  # [B,1,ND | 512,1,1024 | fp32 | 逐列误差]
    relative = diff.norm(dim=-1) / ref.float().norm(dim=-1).clamp_min(1e-8)
    peak, worst = diff.abs().max().item(), relative.max().item()
    assert peak < 1e-2 and worst < 2e-3, f"{label}最大绝对误差{peak}，最大逐行相对误差{worst}"
    for name, got, want in zip(("K", "V"), actual, expected, strict=True):
        assert torch.equal(got, want), f"{label}的{name}缓存跨行、错位或遗漏写入"


def graph_step(d: rollout.Decoder, x: torch.Tensor, w: Weights, plan: DecodeAttn, out: torch.Tensor) -> None:
    """背景：单卡没有TP4通信组。前因：分布式抽样会要求额外3张卡。
    过程：实际执行融合注意力，将结果作为前向输出，只替代整网前向和词表抽样。
    后果：捕获真实advance的位置推进，重放可检验存活标记是否从固定地址重读。
    """
    q, k, v, projected = inputs(x, d.pos, w)
    keys, values = d.cache[""]
    decode_attn(q, k, v, projected, keys, values, d.pos, plan, out)
    token = torch.zeros_like(d.pos)  # [B | 512 | int64 | 固定替代词号]
    prob = out[:, 0, 0].float()  # [B | 512 | fp32 | 每行首列]
    with patch.object(rollout, "forward", return_value=out), patch.object(rollout, "draw", return_value=(token, prob)):
        rollout.advance(d, {"lm_head.weight": w["o_proj.weight"]}, {}, None, True)


def check_case(batch: int, splits: int, device: torch.device) -> None:
    """背景：同一张图在多步之间只能修改设备缓冲内容。
    前因：固定输入或全行同时推进无法识别捕获时错误固化的位置和存活标记。
    过程：先同步预热，再交替冻结部分槽、推进其余槽，最后整批停用并用NaN覆盖旧输出。
    后果：每次重放与图外SDPA、独立位置计算及缓存真值逐项比较。
    """
    mode = "single" if splits == 1 else f"split{splits}"
    plan = create(mode, batch, HEADS)
    assert plan is not None and plan.varpos is not None, "请先重新编译带逐行入口的decode_attn.so"
    w = projections(device)
    x = torch.randn((batch, 1, INPUT), device=device, dtype=torch.bfloat16)  # [B,1,I | 512,1,2560 | bf16 | 行主序]
    out = x.new_empty((batch, 1, WIDTH))  # [B,1,ND | 512,1,1024 | bf16 | 行主序]
    shape = (batch, 1, CAPACITY, HEAD_DIM)
    actual = (x.new_empty(shape).normal_(), x.new_empty(shape).normal_())  # [B,1,T,D | 512,1,8192,256 | bf16 | 独立行]
    rows = torch.arange(batch, device=device)
    pos = torch.tensor(POSITIONS, device=device, dtype=torch.long)[rows % len(POSITIONS)]  # [B | 512 | int64 | 逐行位置]
    alive = (pos >= 0) & (pos < CAPACITY)  # [B | 512 | bool | 逐行更新]
    graph = torch.cuda.CUDAGraph()
    d = rollout.Decoder({"": actual}, pos[:, None].clone(), pos.clone(), pos.float(), graph, None, True, None,
                        capacity=CAPACITY, alive=alive)
    expected = actual[0].clone(), actual[1].clone()
    ref = reference(x, pos, w, expected)
    out.fill_(float("nan"))
    if plan.partial_l is not None:
        plan.partial_l.fill_(float("nan"))
    graph_step(d, x, w, plan, out)
    check_result(out, ref, pos, plan, actual, expected, f"B={batch},splits={splits},eager")
    d.pos.copy_(pos)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        graph_step(d, x, w, plan, out)
    d.pos.copy_(pos)
    for step in range(REPLAYS):
        label = f"B={batch},splits={splits},step={step}"
        if step == REPLAYS - 1:
            pos.fill_(-1)
            d.pos.copy_(pos)
        alive.copy_((pos >= 0) & (pos < CAPACITY) & ((rows + step) % 3 != 0))
        x.normal_()
        ref = reference(x, pos, w, expected)
        out.fill_(float("nan"))
        if plan.partial_l is not None:
            plan.partial_l.fill_(float("nan"))
        graph.replay()
        check_result(out, ref, pos, plan, actual, expected, label)
        pos = torch.where(alive, pos + 1, pos).clamp_max(CAPACITY - 1)
        assert torch.equal(d.pos, pos), f"{label}存活标记或末位置限制错误"
    print(f"PASS B={batch} cap={CAPACITY} splits={splits} replays={REPLAYS}", flush=True)


if __name__ == "__main__":
    assert torch.cuda.is_available(), "逐行解码验证需要1张B300"
    torch.manual_seed(2026)
    torch.cuda.set_stream(torch.cuda.Stream())
    with torch.no_grad():
        for size in BATCHES:
            for count in SPLITS:
                check_case(size, count, torch.device("cuda", torch.cuda.current_device()))
