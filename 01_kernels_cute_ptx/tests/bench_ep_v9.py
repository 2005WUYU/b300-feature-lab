"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第4/4步】
背景：同一层反复运行会复用约108MiB压缩权重。前因：解码图实际要轮转40层。
过程：独立量化40套权重，图外刷新缓存，按ABBA测量相同输入并逐层核验。
后果：报告单卡每层事件时间，不包含跨卡归约和共享专家的计算时间。
"""
import argparse
import ctypes as ct
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import statistics

import torch

E, L, H, I, S, RANKS, DECODE, PREFILL = 64, 40, 2048, 512, 8, 4, 64, 1160
BF, INT = torch.bfloat16, torch.int32
P, N = ct.c_void_p, ct.c_int
HERE = Path(__file__).resolve().parent
ROOT = next((p for p in HERE.parents if (p / ".lab/cache/ep_nvfp4.so").is_file()), Path.cwd())
CACHE = Path(os.environ.get("B300_KERNEL_DIR", ROOT / ".lab/cache"))
V9 = HERE / "ep_nvfp4_v9.so" if (HERE / "ep_nvfp4_v9.so").is_file() else CACHE / "ep_nvfp4_v9.so"


@dataclass
class Sample:
    """40层的输入、路由分数和可选共享值均独立。"""
    x: torch.Tensor
    logits: torch.Tensor
    extra: torch.Tensor | None
    rank: int


@dataclass
class Buffers:
    """仅有效前缀被写入，容量为8倍词数。"""
    prob: torch.Tensor
    ids: torch.Tensor
    order: torch.Tensor
    inverse: torch.Tensor
    ends: torch.Tensor
    work: torch.Tensor
    dispatch: torch.Tensor
    hidden: torch.Tensor
    rows: torch.Tensor
    out: torch.Tensor


def bind(cache: Path, path: Path) -> tuple:
    """背景：三个基准库与候选库独立。前因：指针为64位。
    过程：逐个声明C入口，发射均传当前流。后果：避免地址截断或错误符号混用。
    """
    old, ep, ds = (ct.CDLL(str(cache / f"{name}.so")) for name in ("ep_nvfp4", "ep_route", "ep_route_dsmem"))
    new = ct.CDLL(str(path.resolve()))
    old.quant_ep_nvfp4.argtypes = [P]*4 + [N]*3 + [P]
    old.ep_nvfp4_gemv_grouped.argtypes = [P]*6 + [N]*5 + [P]
    ep.move_ep.argtypes, ep.combine_ep.argtypes = [P]*4 + [N, P], [P]*5 + [N, P]
    ds.launch_route_dsmem.argtypes = [P, N, N] + [P]*6
    ds.launch_route_gemm_dsmem.argtypes = [P]*3 + [N] + [P]*6
    ds.init_route_gemm.argtypes = new.init_route_gemm.argtypes = []
    new.launch_route_v9.argtypes = [P]*3 + [N] + [P]*7
    new.project_ep_v9.argtypes = [P]*12 + [N, P]
    new.gather_prefill_v9.argtypes = [P]*8
    new.combine_ep_v9.argtypes = [P]*5 + [N, P]
    if ds.init_route_gemm() or new.init_route_gemm():
        raise RuntimeError("96KiB路由器共享内存初始化失败")
    return old, ep, ds, new


def weights(args: argparse.Namespace, old: ct.CDLL) -> list:
    """背景：40层合计4530MB。前因：各路径须读相同字节。过程：用基准库压缩真实分片或合成权重。
    后果：40层6段地址互异，所有对照共享同一组持久权重。
    """
    result = []
    if args.model_dir:
        from safetensors import safe_open
        index = json.loads((args.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    for layer in range(L):
        fields = []
        for name, n, k in (("gate_up_proj", 2 * I, H), ("down_proj", H, I)):
            if args.model_dir:
                key = f"model.language_model.layers.{layer}.mlp.experts.{name}"
                with safe_open(args.model_dir / index[key], framework="pt", device="cpu") as src:
                    w = src.get_slice(key)[args.rank*E:(args.rank+1)*E].contiguous().cuda()  # [E,N,K | 64,1024,2048 | bf16 | 本卡切片]
            else:
                w = torch.empty((E, n, k), dtype=BF, device="cuda").normal_(0, 0.02)
            assert w.shape == (E, n, k) and w.dtype == BF, "权重形状或精度错误"
            q = w.new_empty((E, n, k // 2), dtype=torch.uint8)  # [E,N,K/2 | 64,1024,1024 | u8 | E2M1]
            sf = w.new_empty((E, n, k // 16), dtype=torch.uint8)  # [E,N,K/16 | 64,1024,128 | u8 | E4M3]
            gain = w.new_empty((E,), dtype=torch.float32)
            rc = old.quant_ep_nvfp4(w.data_ptr(), q.data_ptr(), sf.data_ptr(), gain.data_ptr(),
                                     E, n, k, torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(f"基准量化发射失败{rc}")
            fields.extend((q, sf, gain))
        result.append(fields)
    assert len({q.data_ptr() for fields in result for q in fields}) == 6 * L, "权重地址不能复用"
    assert sum(t.nbytes for fields in result for t in fields) + 1266391552 == 5796260352, "压缩布局总字节数改变"
    return result


def sample(t: int, layer: int, rank: int, counts: list[int] | None = None) -> Sample:
    """背景：每词全局8个不同专家。前因：独立均匀抽样无法逼近热门专家。
    过程：每卡固定一个热点命中12至20词，或按给定计数循环分配不重复的词号。
    后果：回放历史计数时严格保留分段长度，词槽和概率为合成数据。
    """
    x = torch.randn((t, H), device="cuda", dtype=BF) * 0.5
    z = torch.randn((t, RANKS * E), device="cuda", dtype=BF)
    if counts is None:
        z[:, ::E] = -8
        for r in range(RANKS):
            hot = (12 + (layer + 3*r) % 9) * t // DECODE
            z[torch.randperm(t, device="cuda")[:hot], r*E] = 6
    else:
        assert len(counts) == RANKS * E and max(counts) <= t and min(counts) >= 0 and sum(counts) == t*S, "非法度数"
        cols = torch.repeat_interleave(torch.arange(RANKS*E), torch.tensor(counts)).cuda()
        rows = torch.randperm(t, device="cuda")[torch.arange(t*S, device="cuda") % t]
        z[rows, cols] += 16
    return Sample(x, z, torch.randn_like(x) if layer % RANKS == rank else None, rank)


def buffers(item: Sample, routed: bool) -> Buffers:
    """背景：两套输出不能别名。前因：静态边界需正逆表。过程：稳定排序并填哨兵。后果：簇路由另计。"""
    x, t = item.x, len(item.x)
    order = x.new_full((t*S,), -999999, dtype=INT)
    inverse, ends = torch.empty_like(order), order.new_empty((E,))
    if routed:
        ids, prob = x.new_empty((t, S), dtype=torch.long), x.new_empty((t, S))
    else:
        mass, ids = item.logits.softmax(-1, dtype=torch.float32).topk(S)
        prob = (mass / mass.sum(1, keepdim=True)).bfloat16()
        key = ids.flatten() - item.rank * E  # [A | 512 | int64 | 词槽顺序]
        local = (key >= 0) & (key < E)
        positions = torch.argsort(key.masked_fill(~local, E), stable=True)
        active = int(local.sum())
        order[:active] = positions[:active]
        ends = torch.bincount(key[local], minlength=E).cumsum(0, dtype=INT)
        inverse.fill_(-1)
        inverse[positions[:active]] = torch.arange(active, dtype=INT, device=x.device)
    return Buffers(prob, ids, order, inverse, ends, order.new_empty((120,)), x.new_empty((t*S, H)),
                   x.new_empty((t*S, I)), x.new_empty((t*S, H)), torch.empty_like(x))


def launch(libs: tuple, case: Sample, w: list, b: Buffers, mode: str, routed: bool,
           gate: torch.Tensor | None = None) -> None:
    """背景：仅捕获发射。前因：读取行数会打断图。过程：静态布局计入建表。后果：预填充仅更换取词与合并。"""
    old, ep, ds, new = libs
    stream, t, x = torch.cuda.current_stream().cuda_stream, len(case.x), case.x.data_ptr()
    prob, ids, order, inv, ends = [a.data_ptr() for a in (b.prob, b.ids, b.order, b.inverse, b.ends)]
    h, y, work = b.hidden.data_ptr(), b.rows.data_ptr(), b.work.data_ptr()
    u, us, ug, d, dsf, dg = [a.data_ptr() for a in w]
    if routed:
        z, rank = case.logits.data_ptr(), case.rank
        if mode != "base":
            rc = new.launch_route_v9(x if gate is not None else None, None if gate is None else gate.data_ptr(),
                                     z, rank, prob, ids, order, inv, ends, work, stream)
        elif gate is not None:
            rc = ds.launch_route_gemm_dsmem(x, gate.data_ptr(), z, rank, prob, ids, order, inv, ends, stream)
        else:
            rc = ds.launch_route_dsmem(z, rank, t, prob, ids, order, inv, ends, stream)
        if rc:
            raise RuntimeError(f"路由发射失败{rc}")
    if mode == "base":
        r = b.dispatch.data_ptr()
        rc = ep.move_ep(x, order, ends, r, t, stream)
        rc = rc or old.ep_nvfp4_gemv_grouped(r, u, us, ug, ends, h, E, 2*I, H, 1, t*S, stream)
    elif t == PREFILL:
        rc = new.gather_prefill_v9(x, order, u, us, ug, ends, h, stream)
    else:
        rc = new.project_ep_v9(x, order, None if routed else ends, work, u, us, ug, d, dsf, dg,
                               h, y, int(mode == "coop"), stream)
    if mode == "base" or t == PREFILL:
        rc = rc or old.ep_nvfp4_gemv_grouped(h, d, dsf, dg, ends, y, E, H, I, 0, t*S, stream)
    extra = None if case.extra is None else case.extra.data_ptr()
    combine = ep.combine_ep if mode in ("base", "oldmerge") else new.combine_ep_v9
    rc = rc or combine(y, inv, prob, extra, b.out.data_ptr(), t, stream)
    if rc:
        raise RuntimeError(f"{mode}专家发射失败{rc}")


def check(a: Buffers, b: Buffers, label: str) -> None:
    """背景：仅比较最终结果会漏掉被零概率掩盖的差异。前因：浮点相等还忽略正负零。
    过程：比较布局、两级有效行和合并的16位字，再检查空片、续片与NaN尾部。
    后果：任意一位不同或越界写入即终止，不报成功时间。
    """
    n = int(a.ends[-1])
    for ref, test in ((a.ids, b.ids), (a.order[:n], b.order[:n]), (a.inverse, b.inverse), (a.ends, b.ends)):
        assert torch.equal(ref, test), f"{label}路由布局不同"
    for name, ref, test in (("prob", a.prob, b.prob), ("hidden", a.hidden[:n], b.hidden[:n]),
                            ("down", a.rows[:n], b.rows[:n]), ("out", a.out, b.out)):
        left = ref.view(torch.int16)  # [M,N | 128,2048 | i16 | 逐位参考]
        right = test.view(torch.int16)  # [M,N | 128,2048 | i16 | 逐位候选]
        assert torch.isfinite(ref).all() and torch.equal(left, right), f"{label}/{name}异常或位差{int((left!=right).sum())}"
    for tail in (a.dispatch, a.hidden, b.hidden, a.rows, b.rows):
        assert torch.isnan(tail[n:]).all(), f"{label}写入无效尾行"
    assert torch.isnan(b.dispatch).all(), f"{label}候选误写派发区"
    if len(a.out) == DECODE:
        desc, start = [], 0
        for e, end in enumerate(a.ends.tolist()):
            desc.extend(e | (row << 6) | (min(8, end-row) << 15) for row in range(start, end, 8))
            start = end
        want = [d | ((j+60 < len(desc)) << 19) for j, d in enumerate(desc)]
        want.extend([0] * (60 - len(want)))
        assert b.work[:len(want)].tolist() == want, f"{label}片表不同"


def capture(libs: tuple, items: list, layers: list, mode: str, routed: bool,
            gate: torch.Tensor | None = None) -> tuple:
    """背景：预热后捕获。前因：初始化不能进入计时。过程：非默认流重放前填NaN。后果：核验图输出。"""
    slots = [buffers(item, routed) for item in items]
    jobs = list(zip(items, layers, slots, strict=True))
    for x, w, b in jobs:
        launch(libs, x, w, b, mode, routed, gate)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for x, w, b in jobs:
            launch(libs, x, w, b, mode, routed, gate)
    for b in slots:
        for y in (b.dispatch, b.hidden, b.rows, b.out):
            y.fill_(float("nan"))
        b.work.fill_(-1)
        if routed:
            b.order.fill_(-999999)
    graph.replay()
    return graph, slots


def measure(a: torch.cuda.CUDAGraph, b: torch.cuda.CUDAGraph, rounds: int, flush: torch.Tensor) -> dict:
    """背景：轮转40层。前因：发射顺序可能偏置。过程：图外冲刷256MiB并预热3轮再按ABBA配对。
    后果：输出中位数、最近秩高分位与每轮原始差值，正数代表候选节省。
    """
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    old, new, delta = [], [], []
    for i in range(rounds + 3):
        values = []
        for j, graph in enumerate((a, b, b, a)):
            flush.fill_((i * 4 + j) & 255)
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            values.append(start.elapsed_time(stop) * 1000 / L)
        if i >= 3:
            old.extend(values[::3])
            new.extend(values[1:3])
            delta.append((sum(values[::3]) - sum(values[1:3])) / 2)
    p = math.ceil(0.95 * len(old)) - 1
    return dict(base_us=statistics.median(old), v9_us=statistics.median(new), paired_saved_us=statistics.median(delta),
                p95_base_us=sorted(old)[p], p95_v9_us=sorted(new)[p], abba_delta_us=delta)


def poison(libs: tuple, layer: list, rank: int) -> None:
    """背景：56段9行和8段1行正好120片。前因：旧片表可能残留。过程：重放满载、全空和长尾。
    后果：空专家增益置NaN，尾部置NaN，每次核对两种调度的全部有效位。
    """
    for t, owner in ((DECODE, rank), (DECODE, rank+1), (PREFILL, rank), (PREFILL, rank+1)):
        item = sample(t, owner, rank)
        modes = ("base", "direct", "coop") if t == DECODE else ("base", "direct")
        graphs = [capture(libs, [item], [layer], m, t == DECODE) for m in modes]
        cases = [[t]*S, [], [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64], [9]*56 + [1]*8, [t], []]
        for local in cases:
            counts = [0] * (E*RANKS)
            counts[rank*E:rank*E+len(local)] = local
            other = (rank + 1) % RANKS * E
            full, rem = divmod(t*S - sum(local), t)
            counts[other:other+full+1] = [t]*full + [rem]
            case = sample(t, rank, rank, counts)
            item.logits.copy_(case.logits)
            static = buffers(case, False)
            empty = torch.tensor(local + [0]*(E-len(local)), device="cuda") == 0
            gains = [layer[2], layer[5]]
            saved = [g.clone() for g in gains]
            for gain in gains:
                gain[empty] = float("nan")
            for graph, (b,) in graphs:
                if t == PREFILL:
                    for dst, src in zip((b.prob, b.ids, b.order, b.inverse, b.ends),
                                        (static.prob, static.ids, static.order, static.inverse, static.ends), strict=True):
                        dst.copy_(src)
                else:
                    b.order.fill_(-999999)
                for buf in (b.dispatch, b.hidden, b.rows, b.out):
                    buf.fill_(float("nan"))
                graph.replay()
            for gain, backup in zip(gains, saved, strict=True):
                gain.copy_(backup)
            assert int(graphs[0][1][0].ends[-1]) == sum(local), "投毒未构造目标行数"
            for _, (test,) in graphs[1:]:
                check(graphs[0][1][0], test, f"poison-{t}-{local}")
    gate = torch.randn((RANKS*E, H), device="cuda", dtype=BF) * 0.02
    x = sample(DECODE, (rank+1) % RANKS, rank)
    _, (ref,) = capture(libs, [x], [layer], "base", True, gate)
    _, (got,) = capture(libs, [x], [layer], "direct", True, gate)
    check(ref, got, "ordered-router")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="B300单卡40层冷权重ABBA与BF16逐位核验")
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--library", type=Path, default=Path(os.environ.get("B300_EP_V9_LIB", V9)))
    cli.add_argument("--model-dir", type=Path, help="Qwen3.5-35B-A3B-Base本地权重目录，缺省合成")
    cli.add_argument("--rank", type=int, choices=range(RANKS), default=0)
    cli.add_argument("--rounds", type=int, default=12)
    cli.add_argument("--seed", type=int, default=2026)
    cli.add_argument("--ends-dir", type=Path, help="可选历史4卡ends-0.json至ends-3.json目录")
    cli.add_argument("--step", type=int, choices=range(1, 32), default=1)
    args = cli.parse_args()
    if not __debug__ or args.rounds < 1 or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("需在sm_103a上启用断言并设置正轮数")
    torch.manual_seed(args.seed)
    torch.cuda.set_stream(torch.cuda.Stream())
    handles = bind(args.cache, args.library)
    packed = weights(args, handles[0])
    poison(handles, packed[0], args.rank)
    flush = torch.empty(256 << 20, device="cuda", dtype=torch.uint8)
    report = dict(seed=args.seed, rank=args.rank, gpu=torch.cuda.get_device_name(), weights=str(args.model_dir or "synthetic"),
                  rounds=args.rounds, ends_dir=str(args.ends_dir), step=args.step, poison=True, ordered_router=True, results={})
    batches = [(DECODE, False, "layout"), (DECODE, True, "dsmem"), (PREFILL, False, "prefill")]
    if args.ends_dir:
        ends = [json.loads((args.ends_dir / f"ends-{r}.json").read_text()) for r in range(RANKS)]
        batches.append((DECODE, True, "replayed_counts"))
    for size, routed, scope in batches:
        batch = []
        for i in range(L):
            degrees = None
            if scope == "replayed_counts":
                bounds = [r[args.step * L + i] for r in ends]
                degrees = [b-a for seq in bounds for a, b in zip([0]+seq[:-1], seq, strict=True)]
            batch.append(sample(size, i, args.rank, degrees))
        ga, refs = capture(handles, batch, packed, "base", routed)
        hist = [torch.diff(r.ends, prepend=r.ends.new_zeros((1,))).tolist() for r in refs]
        for mode in (("direct", "coop") if size == DECODE else ("direct",)):
            gb, tests = capture(handles, batch, packed, mode, routed)
            for i, (ref, test) in enumerate(zip(refs, tests, strict=True)):
                check(ref, test, f"{scope}-{i}-{mode}")
            metrics = measure(ga, gb, args.rounds, flush)
            for i, (ref, test) in enumerate(zip(refs, tests, strict=True)):
                check(ref, test, f"{scope}-{i}-{mode}-after")
            metrics.update(t=size, exact_bits=True, rows=[sum(h) for h in hist], hottest=[max(h) for h in hist])
            report["results"][scope + "_" + mode] = metrics
            if mode == "direct":
                gc, control = capture(handles, batch, packed, "oldmerge", routed)
                for i, (ref, test) in enumerate(zip(refs, control, strict=True)):
                    check(ref, test, f"{scope}-{i}-oldmerge")
                report["results"][scope + "_combine_ablation"] = measure(gc, gb, args.rounds, flush)
                del gc, control
            del gb, tests
        del ga, refs
    print(json.dumps(report, allow_nan=False, indent=2))
