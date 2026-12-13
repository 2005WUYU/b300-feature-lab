"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：一次检查包含数据、代码、本地CUDA库和多进程数值对账。
前因：在不同提交之间复用旧日志或旧二进制，无法复现某版结果。
过程：逐次新建独立目录，保存提交号、输入路径、每项输出和失败状态。
后果：只读使用既有权重，默认不占用GPU，不下载文件或触发训练。
"""

import argparse
from dataclasses import FrozenInstanceError, asdict, replace
from datetime import datetime, timezone
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from ablation import DENSE, INFERENCE, MOE, V0_TO_V13, gemm_policy, model_ladder, v0, v1, v2, v13
from ablation import verify_single_variable_ladder
from prepare_assets import LAB, ROOT, check_storage
from rewards import COUNTDOWN, GSM8K, countdown, evaluate, gsm8k, load_splits

PYTHON = sys.executable
SCRIPTS = Path("03_countdown_ablation")
KERNELS = Path("01_kernels_cute_ptx")
ENGINE = Path("02_whitebox_engine")


def contracts(directory: Path, cd: Path, gsm: Path) -> dict:
    """背景：数据与开关出错会同时污染14档对照。
    前因：只检查默认输入未覆盖重复、双开关、非法算式或缺答等情况。
    过程：对合法配置逐档检查，主动构造错误配置与回答并要求拒绝。
    后果：在申请GPU前发现可由CPU复现的问题。
    """
    for bad in (v0, v2, replace(v1, use_grpo_tis_clip=True)):
        try:
            verify_single_variable_ladder((v0, bad, *V0_TO_V13[2:]))
        except ValueError:
            continue
        raise AssertionError("未拒绝零变化或多字段变化")
    try:
        v0.use_grpo_tis_clip = True
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("基线不能在运行中修改")
    assert len(asdict(v0)) == 13 and not any(asdict(v0).values()), "基线开关数量或初始值错误"
    assert len(model_ladder(MOE)) == 14 and len(model_ladder(DENSE)) == 13, "稠密模型应跳过CLC"
    assert all(not c.use_moe_clc_scheduler for c in model_ladder(DENSE).values()), "稠密模型不得继承CLC"
    assert gemm_policy(v13, "decode", 64, True)["cluster_size"] == 1, "Decode必须保持单CTA"
    assert gemm_policy(v13, "train", 256, True)["cluster_size"] == 2, "256行应允许双CTA"
    assert countdown("<answer>1/3*3</answer>", [1, 3, 3], 1) == 1, "分数未精确抵消"
    assert countdown("<answer>1+3*3</answer>", [1, 3, 3], 1) == 0.1, "算错仅给格式分"
    for invalid in ("1//3+3", "1/(3-3)", "1+3", "1**3+3", "f(1,3,3)", "1+3+3</answer><answer>1"):
        assert countdown(f"<answer>{invalid}</answer>", [1, 3, 3], 1) == 0, "非法算式不得计分"
    assert not gsm8k("#### 1,20,0", "#### 1200"), "千位分组错误"
    assert gsm8k("<answer>1,200</answer>", "#### 1200"), "千位分隔应等价"
    tasks, math_rows, overlap = load_splits(cd, gsm)
    assert all(gsm8k("####" + r["answer"].rpartition("####")[2], r["answer"]) for r in math_rows), "原始标签解析失败"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        link = Path(tmp) / "redirect"
        link.symlink_to(ROOT, target_is_directory=True)
        for target, size in ((link / "test", 1), (ROOT, 1), (directory, 1 << 62)):
            try:
                check_storage(target, size)
            except (ValueError, OSError):
                continue
            raise AssertionError("越界路径、重定向或空间不足时必须拒绝写入")
        source = Path(tmp) / "incomplete.jsonl"
        for n in (1, 2):
            source.write_text((json.dumps({"index": 0, "completion": ""}) + "\n") * n)
            try:
                evaluate("countdown", tasks, overlap, source)
            except ValueError:
                continue
            raise AssertionError("重复或缺失索引必须拒绝")
    return {"countdown": len(tasks), "overlap": len(overlap), "gsm8k": len(math_rows)}


def execute(folder: Path, name: str, command: list[str]) -> None:
    """背景：torchrun会产生多进程诊断日志。
    前因：混合标准输出和诊断行会破坏逐行JSON。
    过程：每条命令单独保存两个流，失败直接返回原进程错误码。
    后果：相邻步骤不会相互覆盖，未执行的项目不生成通过记录。
    """
    print(name, flush=True)
    with (folder / f"{name}.out").open("x") as output, (folder / f"{name}.log").open("x") as log:
        result = subprocess.run(command, stdout=output, stderr=log, cwd=ROOT)
    if result.returncode:
        raise SystemExit(f"{name}退出码{result.returncode}，请核对{folder}内的同名输出和日志")


def locate(repo: str) -> Path:
    """背景：同一个模型可位于共享只读目录或本地数据盘。
    前因：硬编码本地目录会遗漏既有共享副本。
    过程：沿用准备脚本的只读盘点，缺文件则停止依赖该文件的检查。
    后果：不会在验证期间产生隐式联网或大文件下载。
    """
    result = subprocess.run([PYTHON, str(SCRIPTS / "prepare_assets.py"), repo], text=True, capture_output=True)
    if result.returncode:
        raise FileNotFoundError(f"{repo}未就绪，{result.stdout}{result.stderr}")
    return Path(result.stdout.strip().partition(" ")[2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="通过run_local.sh运行，默认只执行CPU检查")
    parser.add_argument("--gpu", action="store_true", help="使用空闲的8张B300验证CUDA与多进程数值路径")
    parser.add_argument("--elf", action="store_true", help="附加安装包及全部独立cubin审计")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("检查依赖显式断言，禁止优化模式")
    if Path.cwd() != ROOT or os.environ.get("TMPDIR") != str(LAB / "tmp"):
        raise RuntimeError("请通过03_countdown_ablation/run_local.sh运行以隔离缓存")
    check_storage(LAB / "runs", 0)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    label = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(tempfile.mkdtemp(prefix=f"{label}-{revision[:8]}-", dir=LAB / "runs"))
    print(folder, flush=True)
    info = {"revision": revision, "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
            "gpu": args.gpu, "elf": args.elf}
    (folder / "inputs.json").write_text(json.dumps(info, indent=2))
    execute(folder, "readability", [PYTHON, str(SCRIPTS / "check_readability_gate.py")])
    execute(folder, "grpo-evidence", [PYTHON, str(SCRIPTS / "verify_grpo_evidence.py")])
    execute(folder, "attention-evidence", [PYTHON, str(SCRIPTS / "verify_attention_evidence.py")])
    execute(folder, "hadamard-evidence", [PYTHON, str(SCRIPTS / "verify_hadamard_evidence.py")])
    execute(folder, "links-evidence", [PYTHON, str(SCRIPTS / "verify_links_evidence.py")])
    execute(folder, "fusion-evidence", [PYTHON, str(SCRIPTS / "verify_fusion_evidence.py")])
    execute(folder, "mesh-evidence", [PYTHON, str(SCRIPTS / "verify_mesh_evidence.py")])
    for model in (DENSE, MOE, INFERENCE):
        execute(folder, Path(model).name, [PYTHON, str(SCRIPTS / "ablation.py"), "--model", model])
    cd, gsm = locate(COUNTDOWN), locate(GSM8K)
    results = contracts(folder, cd, gsm)
    assets = {"countdown": str(cd), "gsm8k": str(gsm)}
    if args.gpu:
        assets["dense"] = str(locate(DENSE))
    (folder / "assets.json").write_text(json.dumps(assets, indent=2))
    if args.elf:
        execute(folder, "elf", [PYTHON, "04_slime_traces/audit_elf.py", "--cubins"])
    if args.gpu:
        dense_dir = assets["dense"]
        os.environ["B300_KERNEL_DIR"] = str(folder)
        for kernel in ("multimem", "round_fp4", "ep_route", "fusion", "fusion_grad", "peer_sum"):
            execute(folder, f"build-{kernel}", [
                "nvcc", "-O3", "-std=c++17", "-gencode", "arch=compute_103a,code=sm_103a", "--shared",
                "-Xcompiler=-fPIC", str(KERNELS / f"{kernel}.cu"), "-o", str(folder / f"{kernel}.so"),
            ])
        include = os.environ.get("CUTLASS_INCLUDE_DIR")
        if not include:
            package = find_spec("flashinfer")
            assert package and package.origin, "需指定CUTLASS_INCLUDE_DIR或使用本机FlashInfer内置头文件"
            include = str(Path(package.origin).parent / "data/cutlass/include")
        execute(folder, "build-attention", [
            "nvcc", "-std=c++17", "--expt-relaxed-constexpr", "-gencode", "arch=compute_103a,code=sm_103a",
            "-O3", "-Xptxas=-v", "--shared", "-Xcompiler=-fPIC", "-I" + include,
            str(KERNELS / "attention.cu"), "-lcuda", "-o", str(folder / "attention.so"),
        ])
        execute(folder, "attention", [PYTHON, str(SCRIPTS / "verify_attention.py")])
        eight = ["torchrun", "--standalone", "--nproc-per-node", "8"]
        four = ["torchrun", "--standalone", "--nproc-per-node", "4"]
        execute(folder, "norm-grad", [PYTHON, str(SCRIPTS / "check_norm_grad.py")])
        execute(folder, "connect", [*eight, str(ENGINE / "b300_micro_rl.py")])
        execute(folder, "multimem", [*eight, str(KERNELS / "multimem.py")])
        execute(folder, "peer-order", [*four, str(SCRIPTS / "profile_order.py")])
        execute(folder, "peer", [*four, str(SCRIPTS / "profile_peer.py")])
        execute(folder, "ep4", [*four, str(SCRIPTS / "verify_ep.py")])
        execute(folder, "nvfp4", [PYTHON, str(KERNELS / "nvfp4.py")])
        execute(folder, "linear", [PYTHON, str(SCRIPTS / "verify_linear.py"), "--model-dir", dense_dir])
        execute(folder, "prefill", [PYTHON, str(ENGINE / "b300_infer.py"), "--model-dir", dense_dir])
        execute(folder, "train-head", [*four, str(ENGINE / "b300_train.py"), "--model-dir", dense_dir])
        execute(folder, "dense-tp4", [*four, str(SCRIPTS / "check_dense_tp.py"), "--model-dir", dense_dir, "--attention"])
    if revision != subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip():
        raise RuntimeError("检查期间提交发生变化，不发布该轮通过记录")
    summary = dict(info, data=results, status="passed")
    (folder / "passed.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
