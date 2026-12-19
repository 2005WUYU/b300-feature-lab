"""【建议Review阅读顺序第2/2步】静态校验三层架构单向依赖、原生头文件与通用层纯净度。
背景：三层解耦要求b300_ops独立、rl_runtime零模型感知、models隔离全部Qwen专属细节。
前因：仅靠人工约定极易通过别名导入、同级模型互引或尖括号头文件重新引入跨层泄漏。
过程：用AST解析全部Python导入及别名、约束各层外部白名单、递归核查原生包含与软链物理路径。
后果：任何破坏三层单向边界的改动都在CI门禁阶段即时报错并给出精确文件路径与行号。
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

ALLOWED_OPS_EXTERNAL = {"torch", "cutlass", "cuda"}
ALLOWED_RUNTIME_EXTERNAL = {"torch"}
ALLOWED_MODEL_EXTERNAL = {"torch", "safetensors", "causal_conv1d", "fla", "flash_attn"}
LEGACY_TOP_PREFIXES = ("01_kernels_cute_ptx", "02_whitebox_engine", "03_countdown_ablation", "04_slime_traces")
FORBIDDEN_LEGACY_NAMES = {
    "ablation", "prepare_assets", "native_gemm", "compare_gemm", "multimem", "nvfp4",
    "colocate_loop", "colocate_data", "countdown_loop", "countdown_step", "countdown_data",
    "countdown_options", "grpo_log", "hard_math_data", "rewards", "watch_mesh",
}
FORBIDDEN_RUNTIME_MODEL_PATTERNS = (
    re.compile(r"\bqwen\b", re.IGNORECASE),
    re.compile(r"\bGatedDeltaNet\b|\blinear_attn\b|\bself_attn\.\b"),
    re.compile(r"\bEXPERT_OWNERS\b|\bSHARD_BYTES\b"),
    re.compile(r"\b(?:LAYERS|NUM_LAYERS)\s*=\s*40\b"),
    re.compile(r"\b(?:VOCAB|VOCAB_SIZE)\s*=\s*248320\b"),
    re.compile(r"\b(?:EXPERTS|LOCAL_EXPERTS)\s*=\s*64\b"),
    re.compile(r"\b(?:WIDTH|HIDDEN_SIZE)\s*=\s*2048\b"),
    re.compile(r"\.lab/"),
    re.compile(r"ep_grad\.so|ep_fp8_v10\.so|decode_delta\.so|decode_attn\.so|fast_verify\.so"),
)
FORBIDDEN_OPS_MODEL_PATTERNS = (
    re.compile(r"\bqwen\b", re.IGNORECASE),
    re.compile(r"\bGatedDeltaNet\b|\bEXPERT_OWNERS\b|\bSHARD_BYTES\b"),
    re.compile(r"\b(?:LAYERS|NUM_LAYERS)\s*=\s*40\b"),
    re.compile(r"\b(?:VOCAB|VOCAB_SIZE)\s*=\s*248320\b"),
    re.compile(r"\bEXPERTS\s*=\s*64\b"),
    re.compile(r"\.lab/"),
    re.compile(r"ep_grad\.so|ep_fp8_v10\.so|decode_delta\.so|decode_attn\.so|fast_verify\.so"),
)
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*(["<])([^">]+)[">]')
STD_CUDA_HEADERS = {
    "cuda.h", "cuda_runtime.h", "cuda_runtime_api.h", "cuda_bf16.h", "cuda_fp16.h", "cuda_fp8.h",
    "cooperative_groups.h", "cublas_v2.h", "curand_kernel.h", "mma.h", "nccl.h",
    "algorithm", "array", "atomic", "cassert", "cctype", "cerrno", "cfloat", "climits", "cmath",
    "cstddef", "cstdint", "cstdio", "cstdlib", "cstring", "functional", "iostream", "limits",
    "memory", "numeric", "string", "tuple", "type_traits", "utility", "vector",
    "assert.h", "errno.h", "float.h", "limits.h", "math.h", "stddef.h", "stdint.h", "stdio.h",
    "stdlib.h", "string.h", "unistd.h",
}
FFI_CALL_RE = re.compile(r"(?:^|\.)(?:lib|_lib|grad_lib|head_lib|route_lib|norm_lib|native|cdll|dll)\.\w+\(")
DYNAMIC_IMPORT_TARGETS = {"__import__", "importlib.import_module", "importlib.util.spec_from_file_location"}


def classify_layer(rel_path: str) -> str:
    """背景：不同目录层级对应不同的允许依赖集合。
    前因：统一归类路径前缀可避免各检查函数重复切分字符串。
    过程：按仓库相对路径前缀映射为标准层名。
    后果：返回ops、runtime、model、test_ops、test_runtime、test_arch、legacy或other。
    """
    if rel_path.startswith("b300_ops/"):
        return "ops"
    if rel_path.startswith("rl_runtime/"):
        return "runtime"
    if rel_path.startswith("models/"):
        return "model"
    if rel_path.startswith("tests/b300_ops/"):
        return "test_ops"
    if rel_path.startswith("tests/rl_runtime/"):
        return "test_runtime"
    if rel_path.startswith("tests/architecture/"):
        return "test_arch"
    if rel_path.startswith(LEGACY_TOP_PREFIXES):
        return "legacy"
    return "other"


def _resolve_relative_import(rel_path: str, module: str | None, level: int) -> str:
    """背景：包内相对导入同样可能跨越允许边界。
    前因：直接取node.module对from ..models import x会遗漏真实目标包。
    过程：根据当前文件包路径与向上层级level还原规范模块前缀。
    后果：返回解析后的完整点分模块名。
    """
    parts = Path(rel_path).with_suffix("").parts
    pkg_parts = parts[:-1]
    if level == 0:
        return module or ""
    up = level - 1
    if up > len(pkg_parts):
        return "<ESCAPE>"
    base = pkg_parts[: len(pkg_parts) - up]
    return ".".join((*base, module)) if module else ".".join(base)


def _check_import_target(layer: str, rel_path: str, target: str) -> str | None:
    """背景：三层架构要求单向依赖，模型插件亦须彼此隔离并遵守外部依赖白名单。
    前因：未约束model层外部依赖会放行colocate_loop或跨模型互引models.other。
    过程：核验黑名单旧名、跨层目标、同级模型隔离与每层白名单。
    后果：违规时返回中文错误说明，合规则返回None。
    """
    if target == "<ESCAPE>":
        return "相对导入越出仓库根目录"
    parts = [p for p in target.split(".") if p]
    if not parts:
        return None
    top = parts[0]
    if top in FORBIDDEN_LEGACY_NAMES or (top.startswith("b300_") and top != "b300_ops"):
        if layer in ("ops", "runtime", "model", "test_ops", "test_runtime"):
            return f"规范层禁止导入旧扁平模块{target}"
    if top.startswith(("01_", "02_", "03_", "04_")):
        if layer in ("ops", "runtime", "model", "test_ops", "test_runtime"):
            return f"规范层禁止导入编号旧目录{target}"
    if layer == "ops":
        if top in ("rl_runtime", "models", "tests"):
            return f"b300_ops禁止依赖上层模块{target}"
        if top not in sys.stdlib_module_names and top not in ALLOWED_OPS_EXTERNAL and top != "b300_ops":
            return f"b300_ops包含未授权外部依赖{target}"
    elif layer == "runtime":
        if top in ("models", "tests"):
            return f"rl_runtime禁止依赖模型层{target}"
        if top not in sys.stdlib_module_names and top not in ALLOWED_RUNTIME_EXTERNAL and top not in ("b300_ops", "rl_runtime"):
            return f"rl_runtime包含未授权外部依赖{target}"
    elif layer == "model":
        if top == "tests":
            return f"models禁止依赖测试包{target}"
        if top == "models" and len(parts) >= 2:
            cur_parts = Path(rel_path).parts
            cur_model = cur_parts[1] if len(cur_parts) >= 3 else ""
            if cur_model and parts[1] != cur_model:
                return f"模型插件{cur_model}禁止跨模型导入{target}"
        allowed = ALLOWED_MODEL_EXTERNAL | {"b300_ops", "rl_runtime", "models"}
        if top not in sys.stdlib_module_names and top not in allowed:
            return f"models包含未授权外部依赖{target}"
    elif layer == "test_ops":
        if top in ("rl_runtime", "models"):
            return f"tests/b300_ops禁止依赖上层{target}"
    elif layer == "test_runtime":
        if top == "models":
            return f"tests/rl_runtime禁止依赖具体模型插件{target}"
    return None


def _collect_bindings(tree: ast.AST, rel_path: str) -> tuple[dict[str, str], set[str]]:
    """背景：别名导入和局部绑定可绕过直接名称匹配。
    前因：import sys as s或from importlib import import_module as im会避开静态字面量检查。
    过程：一次遍历收集全部导入别名映射与原生库绑定变量名集合。
    后果：供主检查器还原真实调用目标并识别assert中的原生句柄调用。
    """
    aliases: dict[str, str] = {}
    native_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]] = alias.name
        elif isinstance(node, ast.ImportFrom):
            parts = Path(rel_path).with_suffix("").parts[:-1]
            if node.level == 0:
                base = node.module or ""
            elif node.level - 1 > len(parts):
                base = "<ESCAPE>"
            else:
                head = parts[: len(parts) - (node.level - 1)]
                base = ".".join((*head, node.module)) if node.module else ".".join(head)
            for alias in node.names:
                if alias.name != "*":
                    aliases[alias.asname or alias.name] = f"{base}.{alias.name}" if base else alias.name
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = ast.unparse(node.value.func)
            if any(k in fn for k in ("CDLL", "load_library", "bind_native", "bind_", "ctypes.CDLL")):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        native_vars.add(tgt.id)
    return aliases, native_vars


def check_python_source(rel_path: str, source: str) -> list[str]:
    """背景：单文件检查需同时支持全仓扫描与负向单测字符串验证。
    前因：把文件IO与纯源码检查分离才能在测试中用内存字符串验证拦截能力。
    过程：解析AST及别名映射，检查全部导入、动态加载、sys路径篡改、断言FFI与禁用模型词。
    后果：返回带文件与行号的违规说明列表。
    """
    layer = classify_layer(rel_path)
    if layer not in ("ops", "runtime", "model", "test_ops", "test_runtime"):
        return []
    tree = ast.parse(source)
    aliases, native_vars = _collect_bindings(tree, rel_path)
    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                reason = _check_import_target(layer, rel_path, alias.name)
                if reason:
                    errors.append(f"{rel_path}:{node.lineno} {reason}")
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_relative_import(rel_path, node.module, node.level)
            reason = _check_import_target(layer, rel_path, resolved)
            if reason:
                errors.append(f"{rel_path}:{node.lineno} {reason}")
        elif isinstance(node, ast.Assert) and layer in ("ops", "runtime", "model"):
            test_src = ast.unparse(node.test)
            hit_var = any(re.search(rf"\b{re.escape(v)}\.\w+\(", test_src) for v in native_vars)
            if hit_var or FFI_CALL_RE.search(test_src):
                errors.append(f"{rel_path}:{node.lineno} 禁止在assert内调用原生FFI函数")
        elif isinstance(node, ast.Attribute) and layer in ("ops", "runtime", "model"):
            if isinstance(node.value, ast.Name) and aliases.get(node.value.id, node.value.id) == "sys" and node.attr in ("path", "modules"):
                errors.append(f"{rel_path}:{node.lineno} 规范包禁止直接操作sys.{node.attr}")
        elif isinstance(node, ast.Call) and layer in ("ops", "runtime", "model"):
            callee = ast.unparse(node.func)
            head = callee.split(".", 1)[0]
            expanded = callee.replace(head, aliases[head], 1) if head in aliases else callee
            if callee in DYNAMIC_IMPORT_TARGETS or expanded in DYNAMIC_IMPORT_TARGETS:
                errors.append(f"{rel_path}:{node.lineno} 规范包禁止动态加载绕过边界:{expanded}")
    patterns = FORBIDDEN_OPS_MODEL_PATTERNS if layer == "ops" else (
        FORBIDDEN_RUNTIME_MODEL_PATTERNS if layer == "runtime" else ()
    )
    for lineno, line in enumerate(source.splitlines(), 1):
        code_part = line.split("#", 1)[0]
        for pat in patterns:
            if pat.search(code_part):
                errors.append(f"{rel_path}:{lineno} 通用层代码含禁用模型硬编码或路径:{pat.pattern}")
    return errors


def check_cuda_source(rel_path: str, source: str, root: Path = ROOT) -> list[str]:
    """背景：CUDA双引号与尖括号头文件包含均可能绕过Python导入图。
    前因：通用算子或另一模型若通过相对路径或尖括号越界包含头文件会破坏独立构建。
    过程：按当前模型动态确定允许根，检查全部引号包含及非系统尖括号项目包含。
    后果：越界包含或越界软链直接返回精确行号错误。
    """
    layer = classify_layer(rel_path)
    if layer not in ("ops", "model"):
        return []
    src_dir = (root / rel_path).parent
    allowed_roots = [(root / "b300_ops").resolve()]
    search_bases = [src_dir, root / "b300_ops/include"]
    if layer == "model":
        rel_parts = Path(rel_path).parts
        model_root = (root / "models" / rel_parts[1]).resolve() if len(rel_parts) >= 3 else (root / "models").resolve()
        allowed_roots.append(model_root)
        search_bases.append(model_root / "kernels")
    errors: list[str] = []
    for lineno, line in enumerate(source.splitlines(), 1):
        match = INCLUDE_RE.match(line)
        if not match:
            continue
        delim, inc = match.group(1), match.group(2)
        if delim == "<":
            if inc in STD_CUDA_HEADERS or inc.startswith(("cuda/", "cuda/std/", "cute/", "cutlass/", "thrust/", "cub/", "sys/", "bits/")):
                continue
            if not (inc.endswith((".cuh", ".h")) and ("/" in inc or ".." in inc or inc.startswith(("b300_", "ep_", "moe_", "decode_")))):
                continue
        if ".." in Path(inc).parts and layer == "ops":
            errors.append(f"{rel_path}:{lineno} 通用原生代码禁止向上穿透包含:{inc}")
            continue
        found: Path | None = None
        for base in search_bases:
            cand = base / inc
            if cand.is_file():
                found = cand.resolve()
                break
        if found is None:
            errors.append(f"{rel_path}:{lineno} 无法在允许头文件目录解析包含:{inc}")
            continue
        if not any(found.is_relative_to(r) for r in allowed_roots):
            errors.append(f"{rel_path}:{lineno} 原生包含越出允许层边界:{inc}->{found}")
    return errors


def scan_repository(root: Path = ROOT) -> tuple[int, list[str]]:
    """背景：需要与check_readability_gate保持一致的文件发现范围并核验软链物理归属。
    前因：规范层源码若软链指向旧目录或上层目录会绕过文本检查。
    过程：列举全部已追踪与未忽略的新文件，校验物理落点后分别检查Python与CUDA源码。
    后果：返回扫描文件总数及全部违规列表。
    """
    raw = subprocess.check_output(["git", "ls-files", "-coz", "--exclude-standard"], cwd=root)
    checked = 0
    violations: list[str] = []
    for rel in sorted(set(raw.decode().split("\0"))):
        if not rel:
            continue
        path = root / rel
        if not path.is_file() or path.suffix not in {".py", ".cu", ".cuh"}:
            continue
        layer = classify_layer(rel)
        if layer not in ("ops", "runtime", "model", "test_ops", "test_runtime"):
            continue
        checked += 1
        real = path.resolve()
        expected_root = (root / Path(rel).parts[0]).resolve()
        if not real.is_relative_to(expected_root):
            violations.append(f"{rel}:1 规范源码软链物理路径越出本层:{real}")
        text = path.read_text()
        if path.suffix == ".py":
            violations.extend(check_python_source(rel, text))
        else:
            violations.extend(check_cuda_source(rel, text, root))
    return checked, violations


if __name__ == "__main__":
    total_checked, found_violations = scan_repository(ROOT)
    for entry in found_violations:
        print(entry)
    print(f"架构边界扫描{total_checked}个文件,违规{len(found_violations)}项")
    raise SystemExit(int(bool(found_violations)))
