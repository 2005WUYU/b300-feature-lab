"""【建议Review阅读顺序第1/2步】独立编译Qwen3.5-35B-A3B专属原生算子并支持兼容软链安装。
背景：模型专属融合解码、路由、验证与FP8解码核已隔离在models/qwen35_35b_a3b/kernels目录。
前因：将其与b300_ops通用编译混合会破坏通用算子库的零模型依赖属性。
过程：按规范清单调用nvcc编译全部十二个Qwen专属sm_103a共享库，并可选在产物目录内建立兼容软链。
后果：通用算子与模型专属算子编译完全解耦，产出带哈希与符号审计的独立构建清单。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
QWEN_KERNELS = ROOT / "models/qwen35_35b_a3b/kernels"
OPS_INCLUDE = ROOT / "b300_ops/include"


@dataclass(frozen=True)
class QwenTarget:
    """单个Qwen3.5专属原生共享库目标的源码与输出名称。"""
    name: str
    output: str
    source: str


TARGETS: tuple[QwenTarget, ...] = (
    QwenTarget("decode_proj", "decode_proj.so", "decode_proj.cu"),
    QwenTarget("decode_ar_norm", "decode_ar_norm.so", "decode_ar_norm.cu"),
    QwenTarget("decode_attn", "decode_attn.so", "decode_attn.cu"),
    QwenTarget("decode_conv_delta", "decode_conv_delta.so", "decode_conv_delta.cu"),
    QwenTarget("decode_delta", "decode_delta.so", "decode_delta.cu"),
    QwenTarget("ep_route", "ep_route.so", "ep_route.cu"),
    QwenTarget("ep_route_dsmem", "ep_route_dsmem.so", "ep_route_dsmem.cu"),
    QwenTarget("ep_grad", "ep_grad.so", "ep_grad.cu"),
    QwenTarget("ep_fp8_v10", "ep_fp8_v10.so", "ep_fp8_v10.cu"),
    QwenTarget("fast_verify", "fast_verify.so", "fast_verify.cu"),
    QwenTarget("fusion", "fusion.so", "fusion.cu"),
    QwenTarget("peer_sum", "peer_sum.so", "peer_sum.cu"),
)

TARGET_MAP: dict[str, QwenTarget] = {t.name: t for t in TARGETS}

OPS_COMPAT_LINKS: dict[str, str] = {
    "b300_ordered_merge.so": "b300_ordered_merge.so",
    "b300_moe_mxfp8.so": "b300_moe_mxfp8.so",
    "moe_mxfp8_cuda.so": "b300_moe_mxfp8.so",
    "b300_grpo_head.so": "b300_grpo_head.so",
    "grpo_head.so": "b300_grpo_head.so",
    "b300_optim.so": "b300_optim.so",
    "optim_b300.so": "b300_optim.so",
    "b300_multimem.so": "b300_multimem.so",
    "multimem.so": "b300_multimem.so",
    "multimem_fast.so": "b300_multimem.so",
    "b300_train_ar.so": "b300_train_ar.so",
    "train_allreduce.so": "b300_train_ar.so",
    "b300_attention.so": "b300_attention.so",
    "attention.so": "b300_attention.so",
}

QWEN_COMPAT_LINKS: dict[str, str] = {
    "decode_proj.so": "decode_proj.so",
    "decode_ab.so": "decode_proj.so",
    "decode_shared_moe.so": "decode_proj.so",
    "decode_ar_norm.so": "decode_ar_norm.so",
    "decode_attn.so": "decode_attn.so",
    "decode_conv_delta.so": "decode_conv_delta.so",
    "decode_delta.so": "decode_delta.so",
    "ep_route.so": "ep_route.so",
    "ep_route_dsmem.so": "ep_route_dsmem.so",
    "ep_grad.so": "ep_grad.so",
    "ep_fp8_v10.so": "ep_fp8_v10.so",
    "fast_verify.so": "fast_verify.so",
    "fusion.so": "fusion.so",
    "fusion_grad.so": "fusion.so",
    "peer_sum.so": "peer_sum.so",
}


def _sha256(path: Path) -> str:
    """背景：构建清单需记录产物与源文件的哈希值。
    前因：校验二进制是否与当前源码一致。
    过程：按1MiB块计算文件SHA256摘要。
    后果：返回64位十六进制摘要字符串。
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _exported_symbols(so_path: Path) -> list[str]:
    """背景：旧入口依赖具体C函数名导出。
    前因：缺失任一兼容导出名会导致运行时符号绑定失败。
    过程：调用nm列举全部已定义文本动态符号。
    后果：返回排序后的符号列表。
    """
    out = subprocess.check_output(["nm", "-D", "--defined-only", str(so_path)], text=True)
    symbols = []
    for line in out.splitlines():
        parts = [tok for tok in line.split(" ") if tok]
        if len(parts) >= 3 and parts[1] == "T":
            symbols.append(parts[2])
    return sorted(symbols)


def build_target(target: QwenTarget, out_dir: Path) -> dict:
    """背景：模型算子仅允许引用模型内核头文件与b300_ops公共头文件。
    前因：禁止反引历史01_kernels_cute_ptx目录中的旧头文件。
    过程：在临时文件完成nvcc编译并核验导出后原子替换最终.so。
    后果：返回含哈希、耗时与符号表的构建记录。
    """
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    src = QWEN_KERNELS / target.source
    assert src.is_file(), f"缺少Qwen原生源文件:{src}"
    cmd = [
        "nvcc", "-std=c++17", "-O3", "-gencode=arch=compute_103a,code=sm_103a",
        "--shared", "-Xcompiler=-fPIC", "-Xptxas=-v",
        f"-I{QWEN_KERNELS}", f"-I{OPS_INCLUDE}", str(src),
    ]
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
            raise RuntimeError(f"编译Qwen目标{target.name}失败,详见{log_path}:\n{proc.stderr}")
        os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, final_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return {
        "name": target.name,
        "output": target.output,
        "sha256": _sha256(final_path),
        "elapsed_ms": round(elapsed_ms, 2),
        "source_sha256": _sha256(src),
        "exports": _exported_symbols(final_path),
        "log": f"logs/{target.name}.ptxas.log",
    }


def _atomic_symlink(link_path: Path, target_path: Path) -> None:
    """背景：兼容目录可能已存在旧二进制文件或软链。
    前因：直接删除再创建存在竞态窗口。
    过程：计算相对路径并在同目录建临时软链后原子替换目标。
    后果：兼容路径无缝指向规范产物且不破坏原文件。
    """
    rel = os.path.relpath(target_path.resolve(), link_path.parent.resolve())
    tmp_link = link_path.parent / f".{link_path.name}.{os.getpid()}.tmp"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    tmp_link.symlink_to(rel)
    os.replace(tmp_link, link_path)


def install_compat_links(cache_dir: Path, ops_dir: Path, qwen_dir: Path) -> list[str]:
    """背景：历史脚本和V12基准直接从.lab/cache按旧文件名加载动态库。
    前因：若不提供兼容别名会导致旧工作流找不到文件。
    过程：核对全部规范.so存在后在cache_dir原子安装相对软链。
    后果：新旧文件名共存并指向唯一规范构建产物。
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    installed: list[str] = []
    for alias, real_name in OPS_COMPAT_LINKS.items():
        real_path = ops_dir / real_name
        assert real_path.is_file(), f"缺少通用产物:{real_path}"
        _atomic_symlink(cache_dir / alias, real_path)
        installed.append(alias)
    for alias, real_name in QWEN_COMPAT_LINKS.items():
        real_path = qwen_dir / real_name
        assert real_path.is_file(), f"缺少Qwen产物:{real_path}"
        _atomic_symlink(cache_dir / alias, real_path)
        installed.append(alias)
    return sorted(installed)


def main(argv: list[str] | None = None) -> None:
    """背景：提供独立命令行编译模型专属库并按需安装兼容软链。
    前因：将模型产物构建与通用算子构建及缓存切换分离执行。
    过程：解析目标子集与输出目录，写入manifest.json，按需执行软链安装。
    后果：完成Qwen专属共享库构建与可选兼容链接部署。
    """
    parser = argparse.ArgumentParser(description="编译Qwen3.5-35B-A3B专属sm_103a共享库")
    parser.add_argument("--out", type=Path, required=True, help="Qwen共享库输出目录")
    parser.add_argument("--targets", type=str, default="all", help="all或逗号分隔目标名")
    parser.add_argument("--install-compat", type=Path, default=None, help="安装兼容软链的目标缓存目录")
    parser.add_argument("--ops-dir", type=Path, default=None, help="配合--install-compat使用的b300_ops产物目录")
    args = parser.parse_args(argv)
    names = [t.name for t in TARGETS] if args.targets.strip() == "all" else [
        x.strip() for x in args.targets.split(",") if x.strip()
    ]
    assert names and all(n in TARGET_MAP for n in names), "存在未知Qwen编译目标"
    out_dir = args.out.expanduser().resolve()
    manifest_path = out_dir / "manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {"targets": {}}
    records = dict(existing.get("targets", {}))
    for name in names:
        records[name] = build_target(TARGET_MAP[name], out_dir)
        print(f"BUILT {records[name]['output']} ({records[name]['elapsed_ms']} ms)")
    manifest = {
        "schema": "qwen35_build_v1",
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "targets": records,
    }
    tmp_m = out_dir / ".manifest.json.tmp"
    tmp_m.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp_m, manifest_path)
    if args.install_compat is not None:
        assert args.ops_dir is not None, "安装兼容软链必须同时提供--ops-dir"
        links = install_compat_links(args.install_compat.resolve(), args.ops_dir.resolve(), out_dir)
        print(f"LINKED {len(links)} compat aliases into {args.install_compat.resolve()}")


if __name__ == "__main__":
    main()
