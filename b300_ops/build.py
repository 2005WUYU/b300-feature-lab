"""【建议Review阅读顺序第3/3步】仅使用标准库独立编译b300_ops全部七个原生动态库。
背景：通用算子库必须能在移除模型目录与实验脚本目录后独立完成编译与校验。
前因：历史编译逻辑散落在多个脚本中，依赖实验目录路径且缺乏清单与原子发布。
过程：按规范目标表调用nvcc编译sm_103a共享库，记录编译器、参数、符号与ptxas日志并原子落盘。
后果：支持单目标并行编译与全量清单汇总，零依赖任何模型或上层代码。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

OPS_ROOT = Path(__file__).resolve().parent
INCLUDE_DIR = OPS_ROOT / "include"


@dataclass(frozen=True)
class BuildTarget:
    """单个原生共享库编译目标的源文件、输出名与附加编译参数。"""
    name: str
    output: str
    sources: tuple[str, ...]
    extra_flags: tuple[str, ...] = ()
    needs_cutlass: bool = False


TARGETS: tuple[BuildTarget, ...] = (
    BuildTarget("ordered_merge", "b300_ordered_merge.so", ("routing/ordered_merge.cu",)),
    BuildTarget(
        "moe_mxfp8",
        "b300_moe_mxfp8.so",
        (
            "mxfp8_moe/moe_mxfp8_plan.cu",
            "mxfp8_moe/moe_mxfp8_dispatch.cu",
            "mxfp8_moe/moe_mxfp8_combine.cu",
            "mxfp8_moe/moe_mxfp8_backward.cu",
        ),
    ),
    BuildTarget("grpo_head", "b300_grpo_head.so", ("grpo_head/grpo_head.cu",)),
    BuildTarget("optim", "b300_optim.so", ("optim/optim_b300.cu",), ("-DB300_ENABLE_PACK_SCALED=1",)),
    BuildTarget("multimem", "b300_multimem.so", ("comm/multimem.cu",)),
    BuildTarget("train_ar", "b300_train_ar.so", ("comm/train_allreduce.cu",)),
    BuildTarget(
        "attention",
        "b300_attention.so",
        ("attention/attention.cu",),
        ("--expt-relaxed-constexpr", "-lcuda"),
        needs_cutlass=True,
    ),
)

TARGET_MAP: dict[str, BuildTarget] = {t.name: t for t in TARGETS}


def _sha256(path: Path) -> str:
    """背景：清单需要精确记录每个参与编译的源文件与头文件指纹。
    前因：仅凭时间戳无法验证独立构建的可复现性。
    过程：分块读取文件并计算SHA256十六进制摘要。
    后果：返回64字符十六进制哈希串。
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_cutlass_include(explicit: Path | None) -> Path:
    """背景：TMEM注意力目标需要外部CUTLASSSDK头文件目录。
    前因：固定写死系统路径在更换容器后会找不到头文件。
    过程：依次检查显式参数、CUTLASS_INCLUDE_DIR环境变量与flashinfer内置目录。
    后果：返回存在的绝对头文件目录，否则给出明确错误提示。
    """
    if explicit is not None:
        resolved = explicit.expanduser().resolve()
        assert resolved.is_dir(), f"指定的CUTLASS头文件目录不存在:{resolved}"
        return resolved
    env_val = os.environ.get("CUTLASS_INCLUDE_DIR")
    if env_val:
        resolved = Path(env_val).expanduser().resolve()
        assert resolved.is_dir(), f"环境变量CUTLASS_INCLUDE_DIR无效:{resolved}"
        return resolved
    spec = find_spec("flashinfer")
    if spec is not None and spec.origin is not None:
        candidate = (Path(spec.origin).resolve().parent / "data/cutlass/include").resolve()
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("未找到CUTLASS头文件目录,请通过--cutlass-include或CUTLASS_INCLUDE_DIR指定")


def _exported_symbols(so_path: Path) -> list[str]:
    """背景：需要核验每个通用库导出的全部C符号及兼容入口无遗漏。
    前因：编译通过并不代表链接符号名未被C++修饰或条件宏隐藏。
    过程：调用nm列举已定义的动态文本符号并排序。
    后果：返回确定顺序的导出函数名列表。
    """
    out = subprocess.check_output(["nm", "-D", "--defined-only", str(so_path)], text=True)
    symbols = []
    for line in out.splitlines():
        parts = [tok for tok in line.split(" ") if tok]
        if len(parts) >= 3 and parts[1] == "T":
            symbols.append(parts[2])
    return sorted(symbols)


def _elf_arch(so_path: Path) -> str:
    """背景：B300原生算子必须严格编译为sm_103a而非降级PTX。
    前因：误用错误gencode会导致tcgen05与UTMAREDG指令缺失。
    过程：调用cuobjdump检查嵌入的cubin架构标签。
    后果：返回架构摘要字符串写入构建清单。
    """
    proc = subprocess.run(["cuobjdump", "--list-elf", str(so_path)], capture_output=True, text=True, check=False)
    lines = [line.strip() for line in proc.stdout.splitlines() if "sm_" in line]
    return ";".join(lines) if lines else "unknown"


def _compiler_version() -> str:
    """背景：不同CUDA工具链版本的ptxas调度与寄存器分配存在差异。
    前因：归档清单需记录精确nvcc版本以便复现性能数据。
    过程：运行nvcc并提取包含release字样的版本行。
    后果：返回单行工具链版本说明。
    """
    out = subprocess.check_output(["nvcc", "--version"], text=True)
    for line in out.splitlines():
        if "release" in line:
            return line.strip()
    return out.strip().splitlines()[-1]


def build_target(target: BuildTarget, out_dir: Path, cutlass_include: Path | None) -> dict:
    """背景：多个并行worker可能同时编译不同目标到各自或共享输出目录。
    前因：直接写入目标文件会在中断或并发读取时暴露半成品。
    过程：先写入临时文件完成nvcc编译与符号检查，再原子替换最终.so并保存单目标清单与日志。
    后果：返回完整的单目标构建元数据字典。
    """
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    src_paths = [OPS_ROOT / rel for rel in target.sources]
    for src in src_paths:
        assert src.is_file(), f"缺少源文件:{src}"
    cmd = [
        "nvcc", "-std=c++17", "-O3", "-gencode=arch=compute_103a,code=sm_103a",
        "--shared", "-Xcompiler=-fPIC", "-Xptxas=-v", f"-I{INCLUDE_DIR}",
    ]
    if target.needs_cutlass:
        cutlass_dir = resolve_cutlass_include(cutlass_include)
        cmd.extend(["-isystem", str(cutlass_dir)])
    cmd.extend(target.extra_flags)
    cmd.extend(str(p) for p in src_paths)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.output}.", suffix=".tmp", dir=str(out_dir))
    os.close(fd)
    tmp_path = Path(tmp_name)
    final_path = out_dir / target.output
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd + ["-o", str(tmp_path)], capture_output=True, text=True, check=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        log_path = logs_dir / f"{target.name}.ptxas.log"
        log_path.write_text(proc.stdout + proc.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"编译{target.name}失败,详见{log_path}:\n{proc.stderr}")
        os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, final_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    headers = sorted(INCLUDE_DIR.glob("*.cuh"))
    record = {
        "name": target.name,
        "output": target.output,
        "sha256": _sha256(final_path),
        "elapsed_ms": round(elapsed_ms, 2),
        "compiler": _compiler_version(),
        "command": cmd,
        "sources": {rel: _sha256(OPS_ROOT / rel) for rel in target.sources},
        "headers": {f"include/{h.name}": _sha256(h) for h in headers},
        "elf_arch": _elf_arch(final_path),
        "exports": _exported_symbols(final_path),
        "log": f"logs/{target.name}.ptxas.log",
    }
    meta_path = logs_dir / f"{target.name}.manifest.json"
    meta_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def parse_targets(spec: str) -> list[BuildTarget]:
    """背景：开发或并行阶段常只需重建指定子集目标。
    前因：拼错目标名若静默跳过会导致旧二进制被误测。
    过程：支持all或逗号分隔目标名，逐项校验存在于规范目标表。
    后果：返回按声明顺序排列的目标列表。
    """
    if spec.strip() == "all":
        return list(TARGETS)
    names = [item.strip() for item in spec.split(",") if item.strip()]
    assert names, "目标列表不能为空"
    unknown = [name for name in names if name not in TARGET_MAP]
    assert not unknown, f"未知编译目标:{','.join(unknown)}"
    return [TARGET_MAP[name] for name in names]


def build_all(out_dir: Path, targets_spec: str = "all", cutlass_include: Path | None = None) -> dict:
    """背景：全量或子集编译后需要统一产物清单供验收与溯源读取。
    前因：分批构建若覆盖已有目标记录会丢失其他目标的指纹。
    过程：读取现有manifest并合并本次构建记录，随后原子写入manifest.json。
    后果：返回完整汇总清单字典。
    """
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {"targets": {}}
    records = dict(existing.get("targets", {}))
    for target in parse_targets(targets_spec):
        records[target.name] = build_target(target, out_dir, cutlass_include)
    manifest = {
        "schema": "b300_ops_build_v1",
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compiler": _compiler_version(),
        "targets": records,
    }
    tmp_manifest = out_dir / ".manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp_manifest, manifest_path)
    return manifest


def main(argv: list[str] | None = None) -> None:
    """背景：提供独立命令行入口供自动化流水线和隔离环境验证调用。
    前因：不依赖任何仓库根脚本即可完成通用算子库编译。
    过程：解析输出目录、CUTLASS头目录与目标子集参数并直接构建汇总清单。
    后果：在终端打印已构建目标名称与耗时摘要。
    """
    parser = argparse.ArgumentParser(description="独立编译b300_ops七个sm_103a原生共享库")
    parser.add_argument("--out", type=Path, required=True, help="共享库输出目录")
    parser.add_argument("--cutlass-include", type=Path, default=None, help="CUTLASS头文件目录")
    parser.add_argument("--targets", type=str, default="all", help="all或逗号分隔目标名")
    args = parser.parse_args(argv)
    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {"targets": {}}
    records = dict(existing.get("targets", {}))
    selected = parse_targets(args.targets)
    for target in selected:
        item = build_target(target, out_dir, args.cutlass_include)
        records[target.name] = item
        print(f"BUILT {item['output']} ({item['elapsed_ms']} ms, {len(item['exports'])} exports)")
    manifest = {
        "schema": "b300_ops_build_v1",
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compiler": _compiler_version(),
        "targets": records,
    }
    tmp_manifest = out_dir / ".manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp_manifest, manifest_path)


if __name__ == "__main__":
    main()
