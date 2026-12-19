"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第4/4步】
背景：单卡EP4解码的有效行数由Top8决定，重复一层会复用缓存。
前因：权重量化、融合舍入和两次投影的误差不能用同一个指标解释。
过程：首层分别核对字节、FP32反量化参考和真实BF16基线，再轮转40层按ABBA测量。
后果：解码计时含现成路由布局之后的全部本地投影与合并，不含路由器、共享计算或跨卡归约。
"""
import argparse
import ctypes as ct
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Callable

from safetensors import safe_open
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / d) for d in ("02_whitebox_engine", "03_countdown_ablation")]
import b300_ep_fp8 as fp
import b300_ep_nvfp4 as v9

E, H, I, S, L = fp.LOCAL, fp.WIDTH, fp.INNER, fp.TOP, fp.LAYERS
INT = torch.int32
MODEL = ROOT / ".lab/models/Qwen3.5-35B-A3B-Base"
SIZES = (64, 128, 256, 512)


@dataclass
class Layer:
    """同一分片的路由器、两份主权重和两种推理影子。"""
    router: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    q8: fp.LayerFp8
    q4: v9.LayerNvfp4


@dataclass
class Case:
    """正表按专家排序，逆表按原词槽排序，负索引为非本卡槽。"""
    x: torch.Tensor
    order: torch.Tensor
    inverse: torch.Tensor
    ends: torch.Tensor
    prob: torch.Tensor
    extra: torch.Tensor | None


def load(folder: Path, rank: int, lib: ct.CDLL, old: ct.CDLL) -> list[Layer]:
    """背景：40层权重必须地址独立。前因：完整载入256个专家会放大读盘和显存。
    过程：按索引只读本卡64个专家，保留首层副本检查刷新。后果：三条路径共享同一BF16来源。
    """
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    layers = []
    for i in range(L):
        tensors = []
        for name in ("gate.weight", "experts.gate_up_proj", "experts.down_proj"):
            key = f"model.language_model.layers.{i}.mlp.{name}"
            with safe_open(folder / index[key], framework="pt", device="cpu") as src:
                shard = slice(rank * E, (rank + 1) * E) if name.startswith("experts.") else slice(None)
                tensors.append(src.get_slice(key)[shard].contiguous().cuda())
        router, up, down = tensors
        if i == 0:
            originals = up.clone(), down.clone()
        q8 = fp.pack_layer(up, down, lib)
        if i == 0:
            assert fp.pack_layer(up, down, out=q8) is q8, "影子刷新必须保留原地址"
            assert torch.equal(up, originals[0]) and torch.equal(down, originals[1]), "量化改写了主权重"
        layers.append(Layer(router, up, down, q8, v9.pack_layer(up, down, old)))
    assert len({w.q8.gate_up.w_fp8.data_ptr() for w in layers}) == L, "40层不得共用同一影子"
    return layers


def route(w: Layer, t: int, rank: int, kind: str = "real") -> Case:
    """背景：真实Top8之外还需构造4096行和全空路由。前因：随机路由不保证覆盖末行。
    过程：满载最后一个词的第8槽单独指向专家63，偏斜样本跨8和16的边界。
    后果：尾槽填非法源索引，逆表保留负哨兵，空卡可选加共享值。
    """
    x = w.router.new_empty((t, H)).normal_(0, 0.5)
    logits = F.linear(x, w.router).float()
    scores, ids = logits.topk(S)
    if kind != "real":
        ids = (torch.arange(S, device=x.device) + (rank + 1) % 4 * E).repeat(t, 1)
        if kind == "full":
            ids[:] = torch.arange(S, device=x.device) + rank * E
            ids[-1, -1] = rank * E + E - 1
        elif kind == "skew":
            for j, count in enumerate((t, 1, 7, 8, 9, 15, 16, 17)):
                ids[:count, j] = rank * E + j
        scores = logits.gather(1, ids)
    key = ids.flatten().int() - rank * E  # [A | 4096 | i32 | 原词槽号顺序]
    remote = (key < 0) | (key >= E)
    keys, order = key.masked_fill(remote, E).sort(stable=True)
    ends = torch.searchsorted(keys, torch.arange(E, device=x.device, dtype=INT), right=True, out_int32=True)
    inv = torch.empty_like(key).scatter_(0, order, torch.arange(t * S, device=x.device, dtype=INT))
    extra = torch.randn_like(x) if kind in ("skew", "shared") else None
    return Case(x, order.int().masked_fill_(keys == E, -999999), inv.masked_fill_(remote, -1),
                ends, scores.softmax(-1).bfloat16(), extra)


def relative(got: torch.Tensor, ref: torch.Tensor) -> float:
    """背景：空路由范数为0。前因：直接相除会出现非数。过程：保护分母。后果：全零匹配误差为0。"""
    return ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)).item()


def dequant(w: torch.Tensor, q: fp.QuantWeight) -> tuple[torch.Tensor, float]:
    """背景：首层每个通道有独立刻度。前因：仅反量化核输出不能发现错误量化。
    过程：以FP32张量除法重算行刻度和E4M3字节，再反向重排实际影子逐位比较。
    后果：约2.52%的权重误差与经过门控和下投影后的误差分开报告。
    """
    raw = w.float()
    peak = raw.abs().amax(-1)
    scale = (peak / torch.full_like(peak, 448.0)).clamp_min_(1e-30)
    assert torch.equal(q.scale, scale), "逐通道刻度与FP32除法不一致"
    want = (raw / scale[..., None]).clamp_(-448, 448).to(torch.float8_e4m3fn)
    actual = fp.unpack_fp8(q.w_fp8)
    bits = want.view(torch.uint8)  # [E,N,K | 64,1024,2048 | u8 | 原列序参考]
    got = actual.view(torch.uint8)  # [E,N,K | 64,1024,2048 | u8 | 解包字节]
    assert torch.equal(got, bits), f"量化或重排错误{int((got != bits).sum())}字节"
    decoded = actual.float() * scale[..., None]
    error = relative(decoded, raw)
    assert abs(error - 0.0252) < 0.003, f"首层权重相对L2偏离预期{error}"
    return decoded, error


def reference(c: Case, up: torch.Tensor, down: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """背景：FP16输入与解码后的逐行FP32权重相乘。前因：TF32或遗漏BF16舍入会改变参考。
    过程：逐专家做两次FP32矩阵乘，保留门、值、SiLU、乘积和下投影的舍入。
    后果：直接核对两个有效前缀，避免小概率槽掩盖错误。
    """
    bounds = [0] + c.ends.tolist()
    x = c.x.index_select(0, c.order[:bounds[-1]] // S).float().clamp(-65504, 65504).half().float()
    h, y = c.x.new_empty((len(x), I)), c.x.new_empty((len(x), H))
    for e, (start, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        if start == end:
            continue
        both = (x[start:end] @ up[e].T).bfloat16()
        g, u = both.chunk(2, -1)  # [M,I | 16,512 | bf16 | 门控和值]
        h[start:end] = F.silu(g) * u
        a = h[start:end].float().clamp(-65504, 65504).half().float()
        y[start:end] = a @ down[e].T
    return h, y


def combine_ref(c: Case, rows: torch.Tensor) -> torch.Tensor:
    """背景：每槽乘积由两个BF16产生。前因：并行归约可能改变加法次序。
    过程：按槽号逐一FP32累加，跳过远端槽，最后加共享值。后果：可单独核验合并结果。
    """
    acc = torch.zeros_like(c.x, dtype=torch.float32)
    for j in range(S):
        r = c.inverse[j::S]
        if len(rows):
            v = rows.index_select(0, r.clamp_min(0)).masked_fill_((r < 0)[:, None], 0)
            acc.addcmul_(v.float(), c.prob[:, j:j + 1].float())
    if c.extra is not None:
        acc.add_(c.extra)
    return acc.bfloat16()


def bf16(c: Case, w: Layer, ep: ct.CDLL) -> tuple[torch.Tensor, torch.Tensor]:
    """背景：基线使用两次F.grouped_mm。前因：计时边界应包含实际派发、激活与合并。
    过程：用原生向量核只派发和激活有效前缀。后果：各路径消费相同的正逆表。
    """
    t, stream = len(c.x), torch.cuda.current_stream().cuda_stream
    rows, hidden = c.x.new_empty((t * S, H)), c.x.new_empty((t * S, I))
    up = w.up.transpose(1, 2)  # [E,K,N | 64,2048,1024 | bf16 | 列主序]
    down = w.down.transpose(1, 2)  # [E,K,N | 64,512,2048 | bf16 | 列主序]
    if ep.move_ep(c.x.data_ptr(), c.order.data_ptr(), c.ends.data_ptr(), rows.data_ptr(), t, stream):
        raise RuntimeError("BF16派发失败")
    both = F.grouped_mm(rows, up, offs=c.ends)
    if ep.move_ep(both.data_ptr(), None, c.ends.data_ptr(), hidden.data_ptr(), t, stream):
        raise RuntimeError("BF16门控失败")
    y = F.grouped_mm(hidden, down, offs=c.ends)
    out = torch.empty_like(c.x)
    extra = None if c.extra is None else c.extra.data_ptr()
    if ep.combine_ep(y.data_ptr(), c.inverse.data_ptr(), c.prob.data_ptr(), extra, out.data_ptr(), t, stream):
        raise RuntimeError("BF16合并失败")
    return y, out


def verify(c: Case, w: Layer, up: torch.Tensor, down: torch.Tensor, ep: ct.CDLL) -> dict:
    """背景：空专家刻度和无效行均可含NaN。前因：固定容量下只比较最终输出会漏检越界写。
    过程：两种片宽复用投毒工作区，核对片表、有效行、未写尾部和逐槽结果。
    后果：两种片宽要求逐值相同，FP32参考误差与真实BF16路径偏差分别设限。
    """
    t, n = len(c.x), int(c.ends[-1])
    h, y = reference(c, up, down)
    out_ref = combine_ref(c, y)
    buf = fp.allocate_workspace(c.x)
    empty = torch.diff(c.ends, prepend=c.ends.new_zeros(1)) == 0
    scales = (w.q8.gate_up.scale, w.q8.down.scale)
    saved = [s.clone() for s in scales]
    for s in scales:
        s.masked_fill_(empty[:, None], float("nan"))
    for bm in (8, 16):
        out = torch.empty_like(c.x)
        buf.work.fill_(-1)
        for target in (buf.hidden, buf.rows, out):
            target.fill_(float("nan"))
        rows = fp.project_v10(c.x, c.order, c.ends, w.q8, buf, bm)
        fp.merge_v10(rows, c.inverse, c.prob, c.extra, out, w.q8.lib)
        want = fp.expected_descriptors(c.ends.tolist(), t, bm)
        assert buf.work[:len(want)].tolist() == want, "片表不匹配"
        assert torch.isnan(buf.hidden[n:]).all() and torch.isnan(rows[n:]).all(), "尾行被改写"
        got = (buf.hidden[:n], rows[:n], out)
        assert all(torch.isfinite(a).all() for a in got), "空专家或尾部NaN进入有效结果"
        assert torch.equal(out, combine_ref(c, rows[:n])), "逐槽合并不一致"
        if bm == 8:
            single = [a.clone() for a in got]
        else:
            assert all(torch.equal(a, b) for a, b in zip(single, got, strict=True)), "BM16改变了结果"
    for s, original in zip(scales, saved, strict=True):
        s.copy_(original)
    errors = [relative(a, b) for a, b in zip(got, (h, y, out_ref), strict=True)]
    assert max(errors) < 0.005, f"反量化参考误差超限{errors}"
    result = dict(active=n, empty=int(empty.sum()), hidden_l2=errors[0], rows_l2=errors[1], out_l2=errors[2])
    if n:
        by, bo = bf16(c, w, ep)
        wd = w.down.transpose(1, 2)  # [E,K,N | 64,512,2048 | bf16 | 同一门控结果的下投影对照]
        same = F.grouped_mm(buf.hidden, wd, offs=c.ends)
        result["bf16_down_only_l2"] = relative(rows[:n], same[:n])
        assert abs(result["bf16_down_only_l2"] - 0.0252) < 0.005, "单次下投影偏离预期"
        result.update(bf16_rows_l2=relative(rows[:n], by[:n]), bf16_out_l2=relative(out, bo))
        assert max(result["bf16_rows_l2"], result["bf16_out_l2"]) < 0.065, "两次投影累计量化误差异常"
    return result


def decode(batch: list[Case], layers: list[Layer], mode: str, ep: ct.CDLL, lib9: ct.CDLL) -> list[torch.Tensor]:
    """背景：每层有独立输入与权重。前因：合并前不能覆盖中间行。
    过程：依次发射同一模式的40层。后果：保留每层输出供图重放后核对。
    """
    results = []
    for c, w in zip(batch, layers, strict=True):
        if mode == "bf16":
            results.append(bf16(c, w, ep)[1])
            continue
        out = torch.empty_like(c.x)
        if mode == "v9":
            work = c.ends.new_empty(120)
            rows = v9.project_v9(c.x, c.order, c.ends, w.q4, work, False, lib9)
            v9.merge_v9(rows, c.inverse, c.prob, c.extra, out, lib9)
        else:
            ws = fp.allocate_workspace(c.x)
            rows = fp.project_v10(c.x, c.order, c.ends, w.q8, ws, 8 if mode == "bm8" else 16)
            fp.merge_v10(rows, c.inverse, c.prob, c.extra, out, w.q8.lib)
        results.append(out)
    return results


def refresh(layers: list[Layer], experts: int) -> list[torch.Tensor]:
    """背景：EP8每卡32专家。前因：不能按EP4时间等比例估计。
    过程：分别捕获32和64个专家的80次原址量化。后果：只计40层实际读写耗时。
    """
    for w in layers:
        for src, q in ((w.up, w.q8.gate_up), (w.down, w.q8.down)):
            target = fp.QuantWeight(q.w_fp8[:experts], q.scale[:experts])
            fp.quant_bf16_to_fp8_channel(src[:experts], w.q8.lib, target)
    return []


def capture(action: Callable[[], list[torch.Tensor]]) -> tuple[torch.cuda.CUDAGraph, list[torch.Tensor]]:
    """背景：图捕获需要预热。前因：初始化不应计时。过程：非默认流捕获再重放。后果：返回持久输出。"""
    action()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = action()
    graph.replay()
    return graph, outputs


def abba(a: torch.cuda.CUDAGraph, b: torch.cuda.CUDAGraph, rounds: int, flush: torch.Tensor) -> dict:
    """背景：256MiB超过L2容量。前因：固定顺序会混入时钟漂移。
    过程：每次重放前在事件外冲刷缓存，丢弃3轮预热。后果：同时报告40层毫秒和每层微秒。
    """
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    left, right, delta = [], [], []
    for i in range(rounds + 3):
        times = []
        for j, graph in enumerate((a, b, b, a)):
            flush.fill_((4 * i + j) % 256)
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            times.append(start.elapsed_time(stop))
        if i >= 3:
            left.extend(times[::3])
            right.extend(times[1:3])
            delta.append((sum(times[::3]) - sum(times[1:3])) * 500 / L)
    med = [statistics.median(v) for v in (left, right)]
    p95 = [sorted(v)[math.ceil(len(v) * 0.95) - 1] * 1000 / L for v in (left, right)]
    return dict(total_ms=med, layer_us=[v * 1000 / L for v in med], p95_us=p95,
                speedup=med[0] / med[1], median_saved_us=statistics.median(delta))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="B300单卡真实40层W8A16首层验证、解码与量化冷L2计时")
    cli.add_argument("--library", type=Path, default=fp.LIB)
    cli.add_argument("--model-dir", type=Path, default=MODEL)
    cli.add_argument("--rank", type=int, choices=range(4), default=0)
    cli.add_argument("--seed", type=int, default=2026)
    cli.add_argument("--rounds", type=int, default=12)
    args = cli.parse_args()
    if not __debug__ or args.rounds < 1 or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("需要sm_103a、开启断言及正轮数")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    torch.cuda.set_stream(torch.cuda.Stream())
    route_lib = ct.CDLL(str(fp.CACHE / "ep_route.so"))
    route_lib.move_ep.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_void_p]
    route_lib.combine_ep.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_void_p]
    legacy = v9.bind_ep_v9(False)
    weights = load(args.model_dir, args.rank, fp.bind_fp8(args.library), v9.bind_nvfp4())
    first = weights[0]
    for source in (first.up, first.down):
        zero = fp.quant_bf16_to_fp8_channel(torch.zeros_like(source[:1]), first.q8.lib)
        assert zero.scale.eq(1e-30).all() and not zero.w_fp8.any(), "全零行须使用刻度下界并编码为零"
    gu, err_gu = dequant(first.up, first.q8.gate_up)
    dn, err_dn = dequant(first.down, first.q8.down)
    report = dict(seed=args.seed, rank=args.rank, rounds=args.rounds, model=str(args.model_dir),
                  weight_rel_l2=dict(gate_up=err_gu, down=err_dn), layer0={}, decode={})
    for size in SIZES:
        for pattern in ("real", "full", "skew", "empty", "shared"):
            item = route(first, size, args.rank, pattern)
            report["layer0"][f"{size}_{pattern}"] = verify(item, first, gu, dn, route_lib)
    del gu, dn
    eviction = torch.empty(256 << 20, device="cuda", dtype=torch.uint8)
    qa, _ = capture(lambda: refresh(weights, E // 2))
    qb, _ = capture(lambda: refresh(weights, E))
    report["quant_ep8_vs_ep4"] = abba(qa, qb, args.rounds, eviction)
    report["quant_bytes"] = [fp.storage_bytes(e) for e in (E // 2, E)]
    for size in SIZES:
        cases = [route(w, size, args.rank) for w in weights]
        graphs, results = {}, {}
        modes = ["bf16", "bm8", "adaptive"] + (["v9"] if size == 64 else [])
        for name in modes:
            graphs[name], results[name] = capture(lambda: decode(cases, weights, name, route_lib, legacy))
        for name in modes:
            if name != "adaptive":
                metrics = abba(graphs[name], graphs["adaptive"], args.rounds, eviction)
                report["decode"][f"{size}_{name}_vs_adaptive"] = metrics
        for name in modes:
            assert torch.isfinite(torch.stack(results[name])).all(), f"{size}词{name}图输出非数"
        assert all(torch.equal(a, b) for a, b in zip(results["bm8"], results["adaptive"], strict=True)), "图重放片宽差异"
        del graphs, results
    print(json.dumps(report, indent=2, allow_nan=False))
