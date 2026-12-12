"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第2/2步】
背景：35B真实Top8路由具有不等长专家行段，双CTA补齐开销随分片变化。
前因：混合网格降低补齐量，同时要多启动一次，必须与原生和原分块同轮实测。
过程：固定路由与量化输入，交错计时整片下投影，分开采集NCU并按发射顺序核对操作数。
后果：结果只解释单卡分片内的计算，不包含路由、量化和跨卡通信。
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cutlass as cl
import pynvml as nv
import torch

from ablation import MOE
from compare_gemm import REPEATS, measure
from moe_reference import K, WIDTH, matrices, native_args, native_fp4, native_graph, native_timing
from moe_tail import capture, compile_part, layouts, partition, variants, verify
from prepare_assets import LAB, ROOT, check_storage
from profile_gemm import FP4_OPS, METRICS, counters
from profile_moe import routed


def controls() -> dict:
    """背景：路由可能仅含空专家、整对块或单块，两个任务表都可能为空。
    前因：仅用真实路由的总量校验难以发现跨专家配对、丢尾与重叠。
    过程：覆盖128和256两侧的边界，并故意造出四种错误的压缩任务表。
    后果：保存通过的分块数和应被拒绝的具体原因。
    """
    result = {}
    for rows in ([], [1, 128], [129, 256], [0, 127, 128, 129, 255, 256, 257]):
        counts = rows + [0] * (64 - len(rows))
        table = [i for i, n in enumerate(rows) for _ in range(0, n, 128)]
        main, tail, _, _ = partition(counts, table)
        assert len(main) == sum(((n + 127) // 128) // 2 for n in rows), "未配对全部完整行块"
        result[str(rows)] = dict(pairs=len(main), tails=len(tail))
    for reason, main, tail in (("跨专家配对", [0], []), ("重复行块", [], [0, 0]),
                               ("缺少行块", [], [0]), ("越界行块", [], [0, 129])):
        try:
            verify([0, 1], main, tail)
        except AssertionError as err:
            assert str(err) == reason, "错误归因与预期不同"
            result[reason] = "已拒绝"
        else:
            raise AssertionError(f"未阻止{reason}")
    return result


def benchmark(case: Path, xs: list, weight: torch.Tensor, origin: dict, handle: object, sms: int) -> dict:
    """背景：同一分片只量化一次，256行布局在128行布局上按专家追加零块。
    前因：对全部物理行直接比较会把额外零块和有效结果混在一起。
    过程：先按各自布局与逐专家参考核对，再去掉追加零块逐位核对两条基线。
    后果：三个原生参照及全部白盒路径的时延都对应同一有效行数。
    """
    case.mkdir()
    xs_graph, bf_buffers, err = native_graph(xs, weight)
    data, truth = matrices(xs, weight, 1)
    inputs, wide, dst, mapping = layouts(data, truth, origin["counts"])
    (case / "layout.json").write_text(json.dumps(mapping))
    graphs, checks, keep, first = {"bf16": xs_graph}, {}, {}, {}
    for key, pair, ref in (("cta1", 1, truth), ("cta2", 2, wide)):
        label = f"native-pad{128 * pair}"
        graphs[label], keep[label], checks[label] = native_timing(inputs[key], ref, pair)
    for name, specs in variants(inputs).items():
        is_wide = specs[0][0] == "cta2"
        ref = wide if is_wide else truth
        graph, calls, detail, first[is_wide] = capture(case / name, specs, inputs, ref, first.get(is_wide), sms)
        graphs[name], keep[name] = graph, calls
        checks[name] = dict(parts=detail, padded=ref.size(0), relative_l2=detail[0]["relative_l2"])
    blocks = first[True].view(-1, 128, WIDTH)  # [R,M,N | 202,128,2048 | bf16 | 256行布局分成128行块]
    compact = blocks.index_select(0, dst).flatten(0, 1)  # [M,N | 22144,2048 | bf16 | 去掉额外零块]
    raw = compact.view(torch.int16)  # [M,N | 22144,2048 | int16 | 原双CTA结果]
    expected = first[False].view(torch.int16)  # [M,N | 22144,2048 | int16 | 原单CTA结果]
    assert torch.equal(raw, expected), "去掉零块后两种布局的输出不一致"
    result = measure(graphs, handle, case, 2 * sum(origin["counts"]) * WIDTH * K, sms)
    result.update(origin=origin, checks=checks, native_bf16_error=err, layouts_bitwise_equal=True)
    (case / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def trace(case: Path, xs: list, weight: torch.Tensor, origin: dict, sms: int) -> None:
    """背景：正式图每次包含64轮，一次混合投影会执行两个核。
    前因：若计数器只取主体，实际乘加和等待都会漏掉单CTA尾核。
    过程：重建同一分片，核对实际机器码，再在每个NVTX范围内按原顺序发射一次完整投影。
    后果：只有通过与正式运行路由、权重及二进制比对的内核进入采样。
    """
    measured = json.loads((case / "result.json").read_text())
    assert measured["origin"] == origin, "分片路由或权重发生变化"
    data, truth = matrices(xs, weight, 1)
    inputs, _, _, mapping = layouts(data, truth, origin["counts"])
    assert json.loads((case / "layout.json").read_text()) == mapping, "工作表已变化"
    tasks = {}
    for key, pair in (("cta1", 1), ("cta2", 2)):
        params = native_args(inputs[key], pair)
        tasks[f"native-pad{pair * 128}"] = [(native_fp4, (params,))]
    for name, specs in variants(inputs).items():
        tasks[name] = []
        for spec in specs:
            key = spec[0]
            dst = case / name / (key + "-profile")
            fn, args, _ = compile_part(dst, inputs[key], spec, sms, False)
            old, = (case / name / key).glob("*.cubin")
            new, = dst.glob("*.cubin")
            assert old.read_bytes() == new.read_bytes(), f"{name}的{key}机器码发生变化"
            tasks[name].append((fn, args))
    assert list(tasks) == list(measured["checks"]), "待测范围与计时不符"
    for calls in tasks.values():
        for fn, args in calls:
            fn(*args)
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile():
        for name, calls in tasks.items():
            with torch.cuda.nvtx.range(name):
                for fn, args in calls:
                    fn(*args)
        torch.cuda.synchronize()


def profile(folder: Path, binary: str, shard: int) -> list[str]:
    """背景：K96白盒固定执行576列，原生NVFP4自行决定内部分块。
    前因：混合同一范围下两个核的操作数之和无法区分主体与尾部的实际分配。
    过程：采集逐核计数器，再按正式记录中的行数核对每个白盒核的乘加操作数。
    后果：计数器不用于估计时延，记录原始报告和工具版本。
    """
    version = subprocess.check_output([binary, "--version"], text=True).strip().splitlines()[-1]
    cmd = [binary, "--cache-control", "none", "--clock-control", "none", "--nvtx", "--profile-from-start", "off",
           "--target-processes", "application-only", "--devices", "0", "--metrics", ",".join(METRICS),
           "--export", str(folder / "kernels"), sys.executable, __file__, *sys.argv[1:], "--child", str(folder)]
    (folder / "ncu.json").write_text(json.dumps(dict(version=version, command=cmd), indent=2))
    with (folder / "profiler.log").open("x") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
    measured = json.loads((folder / f"ep{shard}/result.json").read_text())
    ops = 2 * sum(measured["origin"]["counts"]) * WIDTH * K
    labels = [dict(scope=k, us=measured["time"][k]["median_us"], ops=ops) for k in measured["checks"]]
    table = counters(folder, binary, labels)
    with (folder / "counters.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert list(dict.fromkeys(row["scope"] for row in rows)) == list(measured["checks"]), "采集有遗漏或错序"
    for label, check in measured["checks"].items():
        if label.startswith("native"):
            continue
        actual = [float(row[FP4_OPS]) for row in rows if row["scope"] == label]
        expected = [2 * part["rows"] * WIDTH * 576 for part in check["parts"]]
        assert actual == expected, f"{label}逐核操作数与理论不符"
    return ["", f"分片{shard}，{version}。", ""] + table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="真实EP4专家分片的混合CTA下投影")
    parser.add_argument("--routes", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(MOE).name)
    parser.add_argument("--shards", type=int, choices=range(4), nargs="+", default=[2, 0, 1, 3])
    parser.add_argument("--ncu", help="采集首个分片的FP4计数器，传入Nsight Compute路径")
    parser.add_argument("--measured", type=Path, help="单独对先前完成的计时目录补采NCU")
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("需通过run_local.sh启动并保留断言")
    assert torch.cuda.get_device_capability() == (10, 3), "需在B300上执行"
    assert len(set(args.shards)) == len(args.shards), "请勿重复指定分片"
    check_storage(LAB / "runs", 1 << 30)
    torch.set_grad_enabled(False)
    torch.cuda.set_stream(torch.cuda.Stream())
    props = torch.cuda.get_device_properties(0)
    sms = props.multi_processor_count
    if args.child:
        assert args.child.resolve(strict=True).parent == LAB / "runs", "采集仅允许本地记录目录"
        xs, w, origin = routed(args.model_dir, args.routes, args.shards[0])
        trace(args.child / f"ep{args.shards[0]}", xs, w, origin, sms)
        sys.exit(0)
    if args.measured:
        folder = args.measured.resolve(strict=True)
        assert args.ncu and folder.parent == LAB / "runs" and folder.name.startswith("profile-moe-tail-"), "需要本机计时结果与NCU路径"
        assert not (folder / "ncu.json").exists(), "禁止覆盖已有采集"
        measured = json.loads((folder / "run.json").read_text())
        assert args.shards[0] in measured["shards"] and measured["gpu"] == props.name, "需同型设备与相同分片"
        assert measured["sources"][Path(__file__).name] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "计时脚本已变化"
        lines = profile(folder, args.ncu, args.shards[0])
        with (folder / "record.md").open("a") as record:
            record.write("\n".join(lines) + "\n")
        sys.exit(0)
    folder = Path(tempfile.mkdtemp(prefix="profile-moe-tail-", dir=LAB / "runs"))
    print(folder, flush=True)
    stamp = datetime.now(timezone.utc).isoformat()
    lines = ["# 35B真实专家混合CTA下投影", "", f"{stamp}，{props.name}，{sms}个SM，每图{REPEATS}次。",
             "单卡分片内计时，排除门控、量化、工作表生成与通信。", "",
             "|片|方案|有效行|物理行|中位数/μs|P90/μs|", "|---:|---|---:|---:|---:|---:|"]
    record = folder / "record.md"
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(props.uuid))
        files = [Path(__file__).with_name(name + ".py") for name in
                 ("profile_moe_tail", "moe_tail", "profile_moe", "moe_reference", "profile_gemm", "compare_gemm")]
        files += [ROOT / "01_kernels_cute_ptx" / name for name in ("moe_clc.py", "blackwell_gemm.py")]
        info = dict(utc=stamp, gpu=props.name, sms=sms, model=MOE, torch=torch.__version__, cuda=torch.version.cuda,
                    cutlass=cl.__version__, driver=str(nv.nvmlSystemGetDriverVersion()), repeats=REPEATS, step=96,
                    shards=args.shards, controls=controls(), sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])))
        (folder / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
        for rank in args.shards:
            xs, w, origin = routed(args.model_dir, args.routes, rank)
            result = benchmark(folder / f"ep{rank}", xs, w, origin, handle, sms)
            rows = sum(origin["counts"])
            for label, times in result["time"].items():
                physical = result["checks"].get(label, {}).get("padded", rows)
                lines.append(f"|{rank}|{label}|{rows}|{physical}|{times['median_us']:.3f}|{times['p90_us']:.3f}|")
                print(lines[-1], flush=True)
            record.write_text("\n".join(lines) + "\n")
    finally:
        nv.nvmlShutdown()
    if args.ncu:
        lines += profile(folder, args.ncu, args.shards[0])
        record.write_text("\n".join(lines) + "\n")
