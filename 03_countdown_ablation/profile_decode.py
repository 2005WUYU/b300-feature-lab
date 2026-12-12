"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：4B的64行TP4解码中，激活打包、独立增益和门控都产生额外发射。
前因：矩阵乘提速不等于整个MLP提速，图内节点少也不能保证同步代价低。
过程：取第0层第0片，交错计时全层图。可另外搜索原生矩阵乘或按NVTX采集真实操作数。
后果：保留时间、图节点、输出差值、权重摘要和硬件计数，区分热缓存与八卡实测。
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cutlass
import pynvml as nv
from safetensors import safe_open
import torch
import torch.nn.functional as F

from ablation import DENSE
from b300_mlp import Packed, Plan, create, join_weights, mlp, pack, pack_decode
from b300_tp import select
from compare_gemm import REPEATS, SEED, measure, operands
from native_gemm import WORKSPACE, compare_native, libraries
from nvfp4 import LIBRARY, PACK_TYPE, SF_TYPE
from prepare_assets import LAB, ROOT, check_storage
from profile_gemm import FP4_OPS, METRICS, counters
from profile_pack import count_kernels

PREFIX = "layers.0."
OPS = 3 * 2 * 64 * 2304 * 2560
VARIANTS = ("bf16", "bf16-join", "native", "plain", "split", "grid", "split-inline",
            "split-join", "split-join-inline", "grid-join-inline")
TRACE = ("native", "plain", "split-join-inline", "grid-join-inline")


def inputs(model: Path, plan: Plan) -> tuple:
    """背景：gate和up沿输出切4份，down沿输入切4份。
    前因：单层只用3份BF16矩阵，加载整模型会额外占用显存。
    过程：从索引定位第0层的3个张量，共用引擎分片逻辑，记录实际测量的字节摘要。
    后果：原生BF16保留独立与合并版本，所有NVFP4版本共用相同分片与增益。
    """
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    weights, hashes = {}, {}
    for op in ("gate", "up", "down"):
        key = PREFIX + f"mlp.{op}_proj.weight"
        name = "model.language_model." + key
        shard = index[name]
        assert Path(shard).name == shard and shard.endswith(".safetensors"), "须使用同目录的安全张量分片"
        with safe_open(model / shard, framework="pt", device="cpu") as f:
            w = select(key, f.get_tensor(name), 0).contiguous()
        raw = w.view(torch.uint8)  # [N,2K | 2304,5120 | uint8 | 第0片原始字节]
        hashes[key] = hashlib.sha256(raw.numpy()).hexdigest()
        weights[op] = w.cuda()
        plan.tensors[key] = pack(weights[op], "weight", plan)
    join_weights(plan, PREFIX)
    weights["joint"] = torch.cat((weights["gate"], weights["up"]))  # [N,K | 4608,2560 | bf16 | 先门后值]
    x = torch.randn((64, 1, 2560), device="cuda", dtype=torch.bfloat16)  # [B,T,H | 64,1,2560 | bf16 | 固定种子]
    return x, weights, hashes


def scaled(a: Packed, b: Packed) -> torch.Tensor:
    """背景：每16个E2M1数共用一个块刻度，每个张量另有1个FP32增益。
    前因：强制原生库计算128行会让它多做64行无用输出。
    过程：沿用128行物理缩放表，传入前64行有效数据，调用原生双层缩放投影。
    后果：原生结果直接以BF16交给后续门控。
    """
    recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    layout = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    x = a[0][:64].view(PACK_TYPE)  # [M,K/2 | 64,1280 | E2M1x2 | K连续]
    w = b[0].view(PACK_TYPE)  # [N,K/2 | 2304,1280 | E2M1x2 | K连续]
    sx = a[1].view(SF_TYPE)  # [S | 20480 | UE4M3 | 128行交错]
    sw = b[1].view(SF_TYPE)  # [S | 368640 | UE4M3 | 128行交错]
    gx = a[2].reshape(1)  # [G | 1 | fp32 | 张量共享]
    gw = b[2].reshape(1)  # [G | 1 | fp32 | 张量共享]
    return F.scaled_mm(x, w.T, [sx, gx], recipe, [sw, gw], recipe, layout, layout, output_dtype=torch.bfloat16)


def layer(label: str, x: torch.Tensor, w: dict, plan: Plan) -> torch.Tensor:
    """背景：单层包括2次打包和3次投影，gate与up共享第一份激活。
    前因：把打包排除在原生整层计时外会改变比较范围。
    过程：BF16走原生线性层，原生FP4复用分步打包，白盒按名称独立切换3个开关。
    后果：每条路径都返回64行BF16结果，计时均不含TP4归约。
    """
    if label.startswith("bf16"):
        if label == "bf16-join":
            gate, up = F.linear(x, w["joint"]).chunk(2, dim=-1)
        else:
            gate, up = F.linear(x, w["gate"]), F.linear(x, w["up"])
        return F.linear(F.silu(gate) * up, w["down"])
    if label == "native":
        plan.decode = "split"
        a = pack_decode(x[:, 0], None, plan)
        gate = scaled(a, plan.tensors[PREFIX + "mlp.gate_proj.weight"])
        up = scaled(a, plan.tensors[PREFIX + "mlp.up_proj.weight"])
        h = pack_decode(gate, up, plan)
        return scaled(h, plan.tensors[PREFIX + "mlp.down_proj.weight"])[:, None]
    plan.decode = label.partition("-")[0]
    plan.join = "join" in label
    plan.inline = "inline" in label
    return mlp(x, PREFIX, plan)


def capture(x: torch.Tensor, w: dict, plan: Plan) -> tuple:
    """背景：一次重放包含64个相同层调用，每条路径需先编译和预热。
    前因：只检查首次直接调用可能漏掉CUDA图内指针或增益错误。
    过程：重放后逐位比较各白盒路径，原生FP4记录与白盒的差异，另报相对BF16误差。
    后果：数值检查通过才进入计时，内核数从图节点类型独立统计。
    """
    graphs, results, counts = {}, {}, {}
    for label in VARIANTS:
        layer(label, x, w, plan)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(REPEATS):
                y = layer(label, x, w, plan)
        graph.replay()
        graphs[label], results[label] = graph, y
        nodes = count_kernels(graph)
        assert nodes % REPEATS == 0, f"{label}图内核数不是调用次数的整数倍"
        counts[label] = nodes // REPEATS
    ref = results["plain"]
    bits = ref.view(torch.int16)  # [B,T,H | 64,1,2560 | int16 | BF16位模式]
    errors = {}
    for name, value in results.items():
        if not name.startswith("bf16") and name != "native":
            got = value.view(torch.int16)  # [B,T,H | 64,1,2560 | int16 | BF16位模式]
            assert torch.equal(got, bits), f"{name}与原路径输出位不符"
        errors[name] = ((value.float() - ref.float()).norm() / ref.float().norm()).item()
    assert errors["native"] < 0.02, "原生NVFP4整层输出差异过大"
    return graphs, results, counts, errors


def pack_instructions(folder: Path) -> dict:
    """背景：一次解码有两种列数，每种都有分步两核和协作单核。
    前因：256位类型与指数函数只表示源码意图，编译结果需要逐个核查。
    过程：按模板参数区分6个内核，核对向量读取、归约、指数、量化及网格同步。
    后果：保留共享库的完整反汇编和静态计数，独立于动态操作数。
    """
    asm = subprocess.check_output(["cuobjdump", "--dump-sass", str(LIBRARY)], text=True)
    (folder / "pack.sass").write_text(asm)
    table = {}
    for k in (2560, 2304):
        for phase in range(3):
            symbol = f"decode6encodeILi{k // 16}ELi{phase}E"
            code, = (block for block in asm.split("Function :") if symbol in block.partition("\n")[0])
            gate = k == 2304 and phase != 1
            ops = ("LDG.E.ENL2.256", "CREDUX.MAX", "MUFU.EX2", "F2FP.SATFINITE.E2M1", "MEMBAR.ALL.GPU")
            counts = {name: code.count(name) for name in ops}
            assert counts[ops[0]] >= 1 + int(gate) and counts[ops[1]] > 0, "缺少256位读取或Warp归约"
            assert counts[ops[2]] == 16 * int(gate) and counts[ops[3]] == 8 * int(phase != 0), "门控或FP4转换计数异常"
            assert bool(counts[ops[4]]) == (phase == 2), "协作网格同步检查失败"
            table[f"k{k}-phase{phase}"] = counts
    return table


def tune(folder: Path, w: dict, handle: object, sms: int) -> list[str]:
    """背景：TP4的gate与down是2种不同的64行投影。
    前因：只测原生默认算法无法判断短行分块本身的差距。
    过程：逐形状复用两版cuBLASLt的算法搜索，并以相同量化字节对照两种白盒步长。
    后果：只记录独立矩阵乘，调优、打包与增益预乘均在计时外。
    """
    lib, lt = libraries("cublas_reference.so")
    libs = [libraries("cublas_local.so")[1], lt]
    assert [v.lt_version() for v in libs] == [130101, 131100], "请先准备两版cuBLASLt基准"
    scratch = torch.empty(WORKSPACE, dtype=torch.uint8, device="cuda")  # [B | 268435456 | uint8 | 原生工作区]
    rows = ["", "单独投影的搜索和数值检查见对应子目录。", "", "|投影|算法|中位数/μs|", "|---|---|---:|"]
    for op in ("gate", "down"):
        case = folder / op
        case.mkdir()
        data, ref, info = operands(64, w[op], lib)
        stats = compare_native(case, data, ref, 64, len(info["probe_columns"]), scratch, libs, handle, sms, [])
        stats.update(inputs=info, m=64, n=w[op].size(0), k=w[op].size(1), workspace=WORKSPACE)
        (case / "result.json").write_text(json.dumps(stats, indent=2))
        rows.extend(f"|{op}|{label}|{v['median_us']:.3f}|" for label, v in stats["time"].items())
    return rows


def profile(folder: Path, binary: str, cfg: dict) -> list[str]:
    """背景：无分析器的64次图计时与单次直接发射需要分别采集。
    前因：分析器重放会改变频率与缓存，时间不能参与正式排序。
    过程：同种子重建输入，按4个NVTX范围采集，与原图节点数交叉验证。
    后果：保存采集命令、版本、逐核计数器与报告，用逻辑64行计算实际操作数比例。
    """
    version = subprocess.check_output([binary, "--version"], text=True).strip().splitlines()[-1]
    cmd = [binary, "--cache-control", "none", "--clock-control", "none", "--nvtx", "--profile-from-start", "off",
           "--target-processes", "application-only", "--devices", "0", "--metrics", ",".join(METRICS),
           "--export", str(folder / "kernels"), sys.executable, __file__, *sys.argv[1:], "--child", str(folder)]
    (folder / "ncu.json").write_text(json.dumps(dict(command=cmd, version=version), indent=2))
    with (folder / "profiler.log").open("x") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=180, check=True)
    labels = [dict(scope=s, us=cfg["stats"]["time"][s]["median_us"], ops=OPS) for s in TRACE]
    lines = counters(folder, binary, labels)
    with (folder / "counters.csv").open() as f:
        rows = list(csv.DictReader(f))
    counts = Counter(r["scope"] for r in rows)
    step = cfg["step"]
    depth = (2560 + step - 1) // step * step
    expected = 2 * 128 * (4608 * depth + 2560 * 2304)
    for scope in TRACE:
        assert counts[scope] == cfg["counts"][scope], f"{scope}直接发射与图内核数不同"
        if scope != "native":
            ops = sum(float(r[FP4_OPS]) for r in rows if r["scope"] == scope)
            assert ops == expected, f"{scope}FP4操作数{ops}与128行及K尾块推算的{expected}不同"
    return ["", version + "，逐核数据见counters.csv。", ""] + lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="4B单词解码本地MLP的热缓存对照")
    parser.add_argument("--model-dir", type=Path, default=LAB / "models" / Path(DENSE).name)
    parser.add_argument("--step", choices=(64, 96), type=int, default=96)
    parser.add_argument("--tune", action="store_true", help="单独比较两版cuBLASLt与两种白盒步长的64行投影，不测整层")
    parser.add_argument("--ncu", type=str, help="另外用指定的Nsight Compute采集4条路径")
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tune and (args.ncu or args.child):
        parser.error("双库投影与整层计数器须分进程测量")
    if not __debug__ or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请从run_local.sh启动且启用断言")
    check_storage(LAB / "runs", 2 << 30)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(SEED)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    props = torch.cuda.get_device_properties(0)
    assert torch.cuda.get_device_capability() == (10, 3), "本对照要求B300"
    folder = args.child or Path(tempfile.mkdtemp(prefix="profile-decode-", dir=LAB / "runs"))
    assert folder.resolve(strict=True).parent == LAB / "runs", "记录限定在本仓库数据盘"
    stamp = datetime.now(timezone.utc).isoformat()
    notes = ["# 4B单词解码的本卡MLP", "", f"{stamp}，{props.name}，CUDA{torch.version.cuda}，CUTLASS{cutlass.__version__}。",
             f"第0层第0片，种子{SEED}的64个随机输入，白盒步长{args.step}，每图{REPEATS}次，轮换顺序。",
             "含激活打包和门控，省略权重打包与归约。参考为plain。原始事件与NVML采样见timing.json。", ""]
    if args.tune:
        notes = notes[:3] + [f"两版cuBLASLt独立投影，逻辑64行，种子{SEED}，每图{REPEATS}次。"]
    record = folder / "record.md"
    if not args.child:
        print(folder, flush=True)
        record.write_text("\n".join(notes + ["采集未完成。\n"]))
    plan = create(args.step, True, "split")
    x, weights, hashes = inputs(args.model_dir, plan)
    if args.child:
        config = json.loads((folder / "run.json").read_text())
        assert hashes == config["weights"] and str(props.uuid) == config["uuid"], "两次采集设备或输入不一致"
        for key in TRACE:
            layer(key, x, weights, plan)
        torch.cuda.synchronize()
        with torch.cuda.profiler.profile():
            for key in TRACE:
                with torch.cuda.nvtx.range(key):
                    layer(key, x, weights, plan)
            torch.cuda.synchronize()
    else:
        static = pack_instructions(folder)
        if not args.tune:
            graphs, results, counts, errors = capture(x, weights, plan)
        else:
            stats, counts, errors = {"time": {}}, {}, {}
        nv.nvmlInit()
        try:
            handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(props.uuid))
            driver = nv.nvmlSystemGetDriverVersion()
            if args.tune:
                notes += tune(folder, weights, handle, props.multi_processor_count)
            else:
                stats = measure(graphs, handle, folder, OPS, props.multi_processor_count)
        finally:
            nv.nvmlShutdown()
        files = [Path(__file__), ROOT / "02_whitebox_engine/b300_mlp.py", ROOT / "01_kernels_cute_ptx/round_fp4.cu",
                 ROOT / "01_kernels_cute_ptx/blackwell_gemm.py", LIBRARY]
        config = dict(utc=stamp, gpu=props.name, uuid=str(props.uuid), driver=str(driver), torch=torch.__version__,
                      cuda=torch.version.cuda, cutlass=cutlass.__version__, step=[64, 96] if args.tune else args.step, seed=SEED, model=DENSE,
                      repeat=REPEATS, pack_sass=static, stats=stats, counts=counts, weights=hashes, relative_to_plain=errors,
                      kernels=plan.directory.name, command=sys.argv, sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                      commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])))
        (folder / "run.json").write_text(json.dumps(config, indent=2, allow_nan=False))
        if not args.tune:
            notes += ["|路径|中位数/μs|P90/μs|内核数|相对L2|", "|---|---:|---:|---:|---:|"]
        notes += [f"|{k}|{t['median_us']:.3f}|{t['p90_us']:.3f}|{counts[k]}|{errors[k]:.6f}|" for k, t in stats["time"].items()]
        record.write_text("\n".join(notes + (["", "计数器采集未完成。"] if args.ncu else [])) + "\n")
        if args.ncu:
            notes += profile(folder, args.ncu, config)
            record.write_text("\n".join(notes) + "\n")
        print(record.read_text())
