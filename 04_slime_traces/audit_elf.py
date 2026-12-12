"""【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
背景：预编译库可能同时含sm_100、sm_103和sm_103a三种不同目标。
前因：只搜索文件名中的103会混淆通用代码、架构专用代码与主机库。
过程：逐个调用cuobjdump列出真实ELF，再按库与目标汇总，可选归档已采集的本地文件。
后果：覆盖率分母仅含带设备ELF的文件，报告不推断实际运行指令或吞吐。
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from importlib.util import find_spec
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

from prepare_assets import LAB, ROOT, check_storage

MODULES = ("deep_ep", "deep_ep_cpp", "torch", "flashinfer", "flashinfer_jit_cache",
           "flashinfer_cubin", "sglang", "sgl_kernel", "transformer_engine")
TARGETS = re.compile(r"^ELF file\s+\d+:.*\.(sm_\d+[af]?)\.cubin\s*$", re.MULTILINE)
WORKERS = 4


def binaries(module: str, cubins: bool) -> list[Path]:
    """背景：deep_ep的扩展在包旁边，FlashInfer还提供独立cubin。
    前因：只检查Python包内部的so文件会漏掉二者。
    过程：按导入路径只读列举包内共享库和显式启用的独立cubin。
    后果：不执行外部包初始化，不修改已安装库。
    """
    spec = find_spec(module)
    if not spec or not spec.origin:
        return []
    origin = Path(spec.origin)
    if origin.suffix == ".so":
        return [origin]
    files = {p.resolve() for p in origin.parent.rglob("*.so*")
             if p.is_file() and re.search(r"\.so(?:\.\d+)*$", p.name)}
    if cubins:
        files.update(p.resolve() for p in origin.parent.rglob("*.cubin") if p.is_file())
    return sorted(files)


def inspect_file(path: Path) -> tuple[str, list[str], str]:
    """背景：一个so可以包含数百个设备ELF，也可以只含CPU代码。
    前因：工具失败与主机库都可能产生空目标列表。
    过程：核对退出码，区分明确的无设备代码提示与未知格式。
    后果：未知目标单独记录，不作为缺少sm_103a的有效样本。
    """
    try:
        proc = subprocess.run(["cuobjdump", "--list-elf", str(path)], capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired:
        return path.name, [], "timeout"
    output = proc.stdout + proc.stderr
    targets = TARGETS.findall(output)
    if not targets and proc.returncode in (0, 255) and "does not contain device code" in output:
        return path.name, [], ""
    if proc.returncode:
        return path.name, [], f"exit={proc.returncode} {output[:120]}"
    if not targets:
        return path.name, [], f"unparsed {output[:120]}"
    return path.name, targets, ""


def summarize(paths: list[Path]) -> dict:
    """背景：3个设备库中若只有1个带sm_103a，文件覆盖率是1/3。
    前因：该库可能含10个同架构ELF，直接累加条目会高估覆盖率。
    过程：每文件每目标只记1次命中，另存ELF总数、主机库数和失败详情。
    后果：无可用样本时覆盖率为null，不填伪造的0%。
    """
    by_arch = Counter()
    entries = Counter()
    errors = []
    device_files = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for name, targets, error in pool.map(inspect_file, paths):
            if error:
                errors.append({"file": name, "reason": error})
            elif targets:
                device_files += 1
                entries.update(targets)
                by_arch.update(set(targets))
    return {"files": len(paths), "device_files": device_files,
            "no_device_elf": len(paths) - len(errors) - device_files,
            "files_by_arch": dict(sorted(by_arch.items())), "elf_by_arch": dict(sorted(entries.items())),
            "sm_103a_file_fraction": by_arch["sm_103a"] / device_files if device_files else None,
            "errors": errors}


def pack_traces(run: str, audit: dict) -> Path:
    """背景：同一模型应同时留存默认配置和关闭重算卸载配置的4类文件。
    前因：直接归档整个.lab会混入约153GB权重和无关缓存。
    过程：只选本次两组时间线、快照、机器码与实测账本，估算空间后独占创建归档。
    后果：缺少成对输入时明确报错，原始文件和既有压缩包不被改写。
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run):
        raise ValueError("运行名只允许单层目录名")
    directory = LAB / "runs" / run
    destination = directory / "traces.tar.gz"
    check_storage(destination, 0)
    selected = []
    for mode in ("default", "resident"):
        for patterns in (("*.nsys-rep",), ("*.json", "*.json.gz"), ("*.pickle", "*.pickle.gz"), ("*.sass",)):
            files = sorted(path for pattern in patterns for path in (directory / mode).glob(pattern))
            if not files:
                raise FileNotFoundError(f"{mode}缺少{patterns}")
            selected.extend(files)
    selected.extend(sorted((directory / "ablation").glob("*.json")))
    for path in selected:
        if not path.is_file() or path.resolve() != path or path.stat().st_size == 0:
            raise ValueError(f"只归档本次非空的普通文件，收到{path}")
    total = sum(p.stat().st_size for p in selected)
    check_storage(destination, total + total // 50 + (1 << 20))
    # 背景：一次采集可能包含多GB时间线。
    # 前因：压缩中断后残缺的正式归档会误导后续离线分析。
    # 过程：先独占创建临时文件，将清单直接写入包内，完成后无覆盖发布。
    # 后果：已有归档保持不变，压缩失败不产生新的正式包。
    temporary = destination.with_suffix(".partial")
    check_storage(temporary, 0)
    if destination.exists():
        raise FileExistsError(destination)
    payload = json.dumps(audit, indent=2).encode()
    info = tarfile.TarInfo("elf.json")
    info.size = len(payload)
    with tarfile.open(temporary, "x:gz", compresslevel=1) as archive:
        archive.addfile(info, io.BytesIO(payload))
        for path in selected:
            archive.add(path, arcname=str(path.relative_to(directory)), recursive=False)
    destination.hardlink_to(temporary)
    temporary.unlink()
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="只读审计已安装库，按需打包既有本地Trace")
    parser.add_argument("--cubins", action="store_true", help="同时逐个扫描独立cubin")
    parser.add_argument("--pack", help="选择.lab/runs内已有的成对采集目录")
    args = parser.parse_args()
    report = {"status": "static_elf_only", "loose_cubins": args.cubins,
              "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
              "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "slime": version("slime"), "modules": {}}
    failed = 0
    for module in MODULES:
        result = summarize(binaries(module, args.cubins))
        result["installed"] = find_spec(module) is not None
        report["modules"][module] = result
        failed += len(result["errors"])
    print(json.dumps(report, indent=2))
    if failed:
        raise SystemExit(f"有{failed}个文件审计失败，见errors")
    if args.pack:
        pack_traces(args.pack, report)
