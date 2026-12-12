"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/2步】
背景：35B的专家分片在128行布局里有奇数个块的专家。
前因：把所有专家都补齐至256行会让一部分双CTA簇完成整整128行的零输入计算。
过程：在同一份打包数据上划分主体与尾块，独立审计实际任务归属，并复用原版连续行内核做对照。
后果：所有路径共用权重、块刻度和专家增益。混合路径不需要移动输出行。
"""

import json
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import torch

from compare_gemm import REPEATS, audit
from moe_clc import project
from moe_reference import EXPERTS, K, WIDTH
from profile_moe import compile_group, validate


def partition(counts: list[int], table: list[int]) -> tuple:
    """背景：原任务表将每128行映射到一个局部专家号，空专家没有行块。
    前因：直接按整片两两配对会跨越专家边界，奇数起点也会使B的两半交换。
    过程：按每位专家的实际行数配对，另记128行布局映射到256行补齐布局的目标块。
    后果：压缩索引的低6位始终为专家号，高位为全片中的128行块号。
    """
    assert len(counts) == EXPERTS and all(n >= 0 for n in counts), "需要64个非负专家计数"
    main, tail, padded, positions = [], [], [], []
    for expert, rows in enumerate(counts):
        blocks = (rows + 127) // 128
        start = len(positions)
        positions.extend(range(len(padded) * 2, len(padded) * 2 + blocks))
        padded.extend([expert] * ((blocks + 1) // 2))
        for offset in range(0, blocks, 2):
            target = main if offset + 1 < blocks else tail
            target.append((start + offset) * EXPERTS + expert)
    assert len(table) == len(positions) and len(table) * EXPERTS < 2**31, "压缩索引超出范围"
    verify(table, main, tail)
    assert [padded[i // 2] for i in positions] == table, "256行对照的专家编号错误"
    return main, tail, padded, positions


def verify(table: list[int], main: list[int], tail: list[int]) -> None:
    """背景：输入和输出共同采用128行原顺序，两个网格的任务编号各自从0开始。
    前因：单独检查网格计数无法排除两份表同时写入同一行。
    过程：解码每个索引，逐个覆盖其完整行块并检查专家边界。
    后果：任何跨专家、重复、缺块或越界表都会在提交给GPU前被拒绝。
    """
    seen = set()
    for pair, entries in ((2, main), (1, tail)):
        for entry in entries:
            start, expert = divmod(entry, EXPERTS)
            for row in range(start, start + pair):
                assert 0 <= row < len(table), "越界行块"
                assert row not in seen, "重复行块"
                assert table[row] == expert, "跨专家配对"
                seen.add(row)
    assert len(seen) == len(table), "缺少行块"


def expand(x: torch.Tensor, dst: torch.Tensor, blocks: int) -> torch.Tensor:
    """背景：激活、交错缩放表和FP32参考均以128行块为独立存储单位。
    前因：重新打包权重与激活会让两个分块的量化字节难以直接核对。
    过程：把连续的128行块写入对应位置，空出的整块用全零字节表示。
    后果：仅为原双CTA与补齐到256行的原生对照付出一次计时外的扩展开销。
    """
    tile = x.view(dst.numel(), -1)  # [R,B | 173,32768 | uint8或fp32 | 一个完整行块]
    padded = tile.new_zeros((blocks, tile.size(1)))
    padded.index_copy_(0, dst, tile)
    return padded.view(-1, *x.shape[1:])  # [M,B | 25856,256 | uint8或fp32 | 沿首维扩展]


def layouts(data: list, truth: torch.Tensor, counts: list[int]) -> tuple:
    """背景：双CTA原版读256行，混合版两个网格读同一个128行对齐布局。
    前因：重新量化或拷贝权重会改变数值或缓存状态。
    过程：仅扩展原双CTA的激活、缩放和参考，索引版只另建任务表与审计存储。
    后果：四种入口共用原权重与原增益，索引分支只为实际存在的块生成网格。
    """
    a, b, sx, sw, _, gains, table, owners = data
    main, tail, padded, positions = partition(counts, table.tolist())
    dst = table.new_tensor(positions, dtype=torch.long)
    blocks = len(padded) * 2
    ref = expand(truth, dst, blocks)
    wide = [expand(a, dst, blocks), b, expand(sx, dst, blocks), sw, torch.empty_like(ref, dtype=torch.bfloat16),
            gains, table.new_tensor(padded), owners.new_empty(len(padded) * 16)]
    inputs = {"cta1": data, "cta2": wide}
    for key, indices, cols in (("main", main, 8), ("tail", tail, 16)):
        if indices:
            inputs[key] = [*data[:6], table.new_tensor(indices), owners.new_empty(len(indices) * cols * 2)]
    mapping = dict(main=main, tail=tail, experts=table.tolist(), padded=padded, positions=positions)
    return inputs, ref, dst, mapping


def variants(inputs: dict) -> dict:
    """背景：静态跨步的下一编号可提前求出，专家增益也可在等累加完成前加载。
    前因：把单CTA的启动数翻倍与改变簇宽、开启硬件取消混在一起会失去归因。
    过程：保留原版与双倍网格，按增益前移和索引预取两项开关组合测量固定跨步。
    后果：每个条目只包含真实发射的核，纯主体或纯尾块时没有零长发射。
    """
    result = {}
    for mode in ("stride", "clc"):
        for key in ("cta1", "cta2"):
            result[f"{key}-{mode}"] = [(key, mode, 1)]
        result[f"mix-{mode}"] = [(key, mode, 1) for key in ("main", "tail") if key in inputs]
    result["cta1-stride-2x"] = [("cta1", "stride", 2)]
    result["mix-stride-2x"] = [(key, "stride", 2 if key == "tail" else 1) for key in ("main", "tail") if key in inputs]
    plans = {label: [(*s, False, False) for s in specs] for label, specs in result.items()}
    for key in ("cta1", "cta2", "mix"):
        for tag, early, ahead in (("gain", True, False), ("index", False, True), ("both", True, True)):
            plans[f"{key}-{tag}"] = [(*s, early, ahead) for s in result[f"{key}-stride"]]
    return plans


def compile_part(folder: Path, data: list, spec: tuple, sms: int, trace: bool) -> tuple:
    """背景：主体256×256，尾块128×128，两种核的内积都采用6条K96指令。
    前因：改为索引表后，编译器必须保留双CTA广播和正确的TMA维数。
    过程：原入口仍用原编译函数。新路径增加编译期标记，按原规则检查PTX和SASS。
    后果：每个实测核的编译产物和指令计数均可单独归档。
    """
    key, mode, multiplier, early, ahead = spec
    pair = 2 if key in ("cta2", "main") else 1
    indexed = key in ("main", "tail")
    if not indexed and not early and not ahead:
        return compile_group(folder, data, 96, pair, mode, sms * multiplier, trace, True)
    folder.mkdir()
    args = [from_dlpack(t, assumed_align=32) for t in data]
    args.append(cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    options = f"--gpu-arch=sm_103a --keep-ptx --keep-cubin --dump-dir={folder}"
    fn = cute.compile(project, *args, 96, pair, mode, sms * multiplier // pair, trace, True,
                      indexed, early, ahead, options=options)
    counts = audit(folder, "sm_103a", data[0].size(0), K, pair, 96, True)
    asm = (folder / "kernel.sass").read_text()
    ptx, = folder.glob("*.ptx")
    clc = mode == "clc"
    counts["UGETNEXTWORKID"] = asm.count("UGETNEXTWORKID")
    counts["UTMACCTL.PF"] = asm.count("UTMACCTL.PF")
    assert ("clusterlaunchcontrol.try_cancel" in ptx.read_text()) == clc, "硬件取消策略不符"
    assert counts["UGETNEXTWORKID"] == int(clc) and counts["UTMACCTL.PF"] == 4, "取消或预取指令数不符"
    assert ("UGETNEXTWORKID.BROADCAST" in asm) == (clc and pair == 2), "双CTA取消必须广播"
    return fn, args, counts


def capture(case: Path, specs: list, inputs: dict, truth: torch.Tensor, first: torch.Tensor | None, sms: int) -> tuple:
    """背景：混合模式对同一输出发射最多两次，计时单位仍为完成一次整个分片。
    前因：复用输出缓冲可能掩盖漏写，原子计数又会干扰正式计时。
    过程：先清空并执行正式核，再独立执行带逐任务计数的核，最后清空并重放64次分组投影。
    后果：三次均核对全量输出，保留每个网格的任务所有者和原生FP32对照误差。
    """
    case.mkdir()
    calls, audits = [], []
    out = inputs[specs[0][0]][4]
    for spec in specs:
        key = spec[0]
        data = inputs[key]
        assert data[4] is out, "两个网格需写回同一缓冲"
        fn, args, counts = compile_part(case / key, data, spec, sms, False)
        calls.append((fn, args))
        test, params, _ = compile_part(case / (key + "-audit"), data, spec, sms, True)
        audits.append((test, params, counts))
    out.fill_(float("nan"))
    for fn, args in calls:
        fn(*args)
    if first is None:
        first = out.clone()
    reference = first.view(torch.int16)  # [M,N | 22144,2048 | int16 | 原单CTA的BF16位模式]
    actual = out.view(torch.int16)  # [M,N | 22144,2048 | int16 | 全部物理行]
    assert torch.equal(actual, reference), "正式核输出不符"
    out.fill_(float("nan"))
    for (key, _, _, _, _), (test, params, _) in zip(specs, audits, strict=True):
        hits, owners = inputs[key][-1].chunk(2)
        hits.zero_()
        owners.fill_(-1)
        test(*params)
    checks = []
    for (key, mode, multiplier, _, _), (_, _, counts) in zip(specs, audits, strict=True):
        pair = 2 if key in ("main", "cta2") else 1
        check = validate(inputs[key], truth, first, mode, pair, sms * multiplier)
        (case / (key + "-owners.json")).write_text(json.dumps(check.pop("owners")))
        checks.append(dict(check, part=key, sass=counts, rows=128 * pair * inputs[key][6].numel()))
    assert sum(c["rows"] for c in checks) == out.size(0), "两张表的行数和不符"
    graph = torch.cuda.CUDAGraph()
    out.fill_(float("nan"))
    graph.capture_begin()
    for _ in range(REPEATS):
        for fn, args in calls:
            fn(*args)
    graph.capture_end()
    graph.replay()
    assert torch.equal(actual, reference), "图重放输出不符"
    return graph, calls, checks, first
