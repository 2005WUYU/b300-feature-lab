"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：B300在sm_103a独占打包BF16x2指数，256维TMEM注意力受SFU吞吐约束。
前因：仅测标量FP32指数无法量化MUFU.EX2.BF16x2的精度与真实提速。
过程：先核验attention.so的SASS，再在35B真实256维形状核对FP64误差并用CUDAGraph做ABBA计时。
后果：输出各模式SASS计数、FP64误差与中位微秒，支持纯CPU单跑SASS校验。
"""
import argparse, ctypes as ct, json, math, os, re, statistics, subprocess
from pathlib import Path
import torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIB = Path(os.environ.get("B300_KERNEL_DIR", ROOT / ".lab/cache")) / "attention.so"

MODES = {"shared": 0, "tmem": 1, "ex2": 2, "ex2_bf16x2": 3}
NAMES = ("sdpa", "shared", "tmem", "ex2", "ex2_bf16x2")
SHAPES = ((8, 141), (8, 192), (8, 256), (64, 173))


def inspect_sass(lib_path: Path) -> dict:
    """背景：打包与标量指数仅差模板参数。前因：若回退到标量或溢出，计时结论将失真。
    过程：用cuobjdump解析全部模板并统计张量核、TMEM、TMA、指数与禁用指令。
    后果：确认ex2_bf16x2仅发MUFU.EX2.BF16x2且每分支SFU次数为ex2一半，禁用指令为零。
    """
    sass = subprocess.check_output(["cuobjdump", "--dump-sass", str(lib_path)], text=True)
    pat = r"_Z9attentionILi(\d+)ELi(\d+)ELb(\d)ELi(\d)ELb(\d)EE"
    summary, counts = {}, {}
    keys = ("UTCHMMA ", "UTCHMMA tmem[", "UTMALDG.4D", "LDTM.x16", "STTM.x8",
            "MUFU.EX2 ", "MUFU.EX2.BF16x2", "FFMA", "HGMMA", "DFMA", "DADD", "DMUL", "STL", "LDL")
    for block in sass.split("Function : ")[1:]:
        match = re.match(pat, block)
        if not match:
            continue
        d, n, res, em, probe = map(int, match.groups())
        ops = {k: block.count(k) for k in keys}
        assert sum(ops[k] for k in ("HGMMA", "DFMA", "DADD", "DMUL", "STL", "LDL")) == 0, "发现禁用指令或溢出"
        assert ops["UTCHMMA "] == (d + n) // 16 and ops["UTCHMMA tmem["] == res * n // 16, "UTCHMMA错误"
        assert ops["UTMALDG.4D"] == 3 * d // 64 and ops["LDTM.x16"] > 0 and bool(ops["STTM.x8"]) == bool(res), "TMEM错"
        assert em != 2 or (ops["MUFU.EX2.BF16x2"] > 0 and ops["MUFU.EX2 "] == 0), "未发射MUFU.EX2.BF16x2"
        if probe == 0:
            counts[(d, n, res, em)] = ops
            if d == 256 and n in (192, 256):
                summary[f"D{d}_N{n}_r{res}_e{em}"] = ops
    for d in (128, 256):
        for n in (128, 192, 256):
            sc = counts[(d, n, 1, 1)]["MUFU.EX2 "]
            assert counts[(d, n, 1, 2)]["MUFU.EX2.BF16x2"] in (sc // 2, sc), "打包SFU次数异常"
    return summary


def run_mode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lib: ct.CDLL,
             name: str, probe: torch.Tensor | None = None) -> torch.Tensor:
    """背景：SDPA与自研CUDA核输出布局不同。前因：对照需统一头优先视图且避免拷贝。
    过程：SDPA走GQA因果路径，自研模式传原始指针步长并启动内核。后果：返回BF16输出张量。
    """
    if name == "sdpa":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    b, h, t, d = q.shape
    out = q.new_empty((b, t, h, d))
    st = lib.launch(q.data_ptr(), *q.stride()[:3], k.data_ptr(), *k.stride()[:3], v.data_ptr(), *v.stride()[:3],
                    out.data_ptr(), b, h, k.size(1), t, d, MODES[name], torch.cuda.current_stream().cuda_stream,
                    probe.data_ptr() if probe is not None else None)
    assert st == 0, f"内核{name}启动失败{st}"
    return out.transpose(1, 2)  # [B,H,T,D | 64,4,173,256 | bf16 | 词优先且头内连续]


def verify_case(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lib: ct.CDLL) -> dict:
    """背景：打包BF16x2在指数前量化差值。前因：仅查最终输出可能漏掉上三角泄漏。
    过程：算FP64参考，逐模式测max_abs与rel_l2，并用诊断缓冲核对ex2_bf16x2因果零与行和。
    后果：全部模式相对误差低于0.01且ex2_bf16x2上三角全为零。
    """
    b, h, t, d = q.shape
    kd, vd = k.double().repeat_interleave(h // k.size(1), 1), v.double().repeat_interleave(h // k.size(1), 1)
    scores = q.double() @ kd.transpose(-2, -1)  # [B,H,T,T | 64,4,173,173 | fp64 | 末维为键]
    mask = torch.ones((t, t), device=q.device, dtype=torch.bool).triu(1)
    p_ref = torch.softmax(scores.masked_fill_(mask, -torch.inf) / math.sqrt(d), -1)
    y_ref, stats, outs = p_ref @ vd, {}, {}
    for name in NAMES:
        y = run_mode(q, k, v, lib, name)
        diff = y.double() - y_ref
        assert torch.isfinite(diff).all(), f"{name}输出非有限"
        rel = (diff.norm() / y_ref.norm()).item()
        stats[name] = dict(max_abs=round(diff.abs().max().item(), 6), rel_l2=round(rel, 6))
        assert rel < 0.01, f"{name}相对误差超限"
        outs[name] = y
    assert torch.equal(outs["shared"], outs["tmem"]), "shared与tmem输出应一致"
    raw = torch.full((b, h, (t + 127) // 128 * 128, 257), torch.nan, device=q.device, dtype=torch.float32)
    assert torch.equal(run_mode(q, k, v, lib, "ex2_bf16x2", raw), outs["ex2_bf16x2"]), "诊断实例改变输出"
    act = raw[:, :, :t, :t].double() * raw[:, :, :t, 256:].double()
    assert torch.count_nonzero(act.triu(1)).item() == 0 and act.min().item() >= 0.0, "ex2_bf16x2因果掩码异常"
    stats["ex2_bf16x2"].update(row_sum_max=round((act.sum(-1) - 1.0).abs().max().item(), 7),
                               p_max=round((act - p_ref).abs().max().item(), 6))
    assert stats["ex2_bf16x2"]["row_sum_max"] < 1e-5, "ex2_bf16x2行和归一化偏离过大"
    return stats


def bench_abba(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lib: ct.CDLL, rounds: int) -> dict:
    """背景：微秒级算子受频点与顺序缓存影响。前因：串行测各模式会混入热漂移。
    过程：捕获五模式CUDAGraph并校验重放，随后按正序加逆序ABBA成对计时。
    后果：返回各模式中位微秒及ex2_bf16x2相对ex2与sdpa加速比。
    """
    graphs = {}
    for name in NAMES:
        eager, g = run_mode(q, k, v, lib, name), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            y = run_mode(q, k, v, lib, name)
        g.replay()
        assert torch.equal(eager, y), f"{name}图重放不一致"
        graphs[name] = g
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = {name: [] for name in NAMES}
    for step in range(12 + rounds):
        for name in (*NAMES, *NAMES[::-1]):
            e0.record()
            for _ in range(8):
                graphs[name].replay()
            e1.record()
            e1.synchronize()
            if step >= 12:
                times[name].append(e0.elapsed_time(e1) * 125.0)
    med = {name: round(statistics.median(v), 3) for name, v in times.items()}
    return dict(median_us=med, speedup_vs_ex2=round(med["ex2"] / med["ex2_bf16x2"], 4),
                speedup_vs_sdpa=round(med["sdpa"] / med["ex2_bf16x2"], 4))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    cli.add_argument("--rounds", type=int, default=32)
    cli.add_argument("--sass-only", action="store_true")
    args = cli.parse_args()
    report = dict(lib=str(args.lib), sass=inspect_sass(args.lib), cases={})
    if not args.sass_only:
        torch.cuda.set_stream(torch.cuda.Stream())
        torch.set_grad_enabled(False)
        torch.manual_seed(55)
        lib, ptr, num = ct.CDLL(str(args.lib)), ct.c_void_p, ct.c_int
        lib.launch.argtypes = [ptr, num, num, num] * 3 + [ptr] + [num] * 6 + [ptr, ptr]
        lib.launch.restype = num
        for batch, length in SHAPES:
            raw = [torch.randn(batch, length, h, 256, device="cuda", dtype=torch.bfloat16) for h in (4, 1, 1)]
            q, k, v = (x.transpose(1, 2) for x in raw)  # [B,H,T,D | 64,4,173,256 | bf16 | 词优先且头内连续]
            report["cases"][f"B{batch}_T{length}"] = dict(
                accuracy=verify_case(q, k, v, lib), timing=bench_abba(q, k, v, lib, args.rounds))
    print(json.dumps(report, indent=2, ensure_ascii=False))
