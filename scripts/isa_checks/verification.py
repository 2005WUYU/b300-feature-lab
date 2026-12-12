"""Apply per-symbol thresholds and architecture exceptions, then audit coverage."""

import collections
import re
from typing import Dict, List, Set, Tuple

from .models import KernelIsaRule, RuleCheckResult
from .catalog import ALL_KERNEL_ISA_RULES

# Outside a rule's SM range, these kernels can compile entirely to stubs.
# Mixed kernels must still have at least one active or exempt instance.
_STUB_ALLOWED = (
    "wgmma",
    "tcgen05",
    "tmem_bw",
    "clc_try_cancel",
    "tma_",
    "nvls_multimem",
    "cluster_dsmem",
    "st_async_cluster",
)


def parse_sm_numeric(arch: str) -> int:
    m = re.search(r"(\d+)", arch)
    return int(m.group(1)) if m else 90


def _exempt_instance(kernel: str, symbol: str, sm: int) -> bool:
    """Match the runtime exclusions, including nvcc's numeric enum mangling."""
    # Blackwell Ultra omits tcgen05.mma.kind::i8 (Tcgen05KindE10).
    if sm == 103 and "tcgen05" in kernel and ("kInt8" in symbol or "Tcgen05KindE10" in symbol):
        return True
    # Older SMs lack the FP4 conversion.
    if sm < 100 and "kCvtE2m1x2Roundtrip" in symbol:
        return True
    # On Blackwell ptxas can emulate FP8 warp MMA, skipped by the calibrator.
    return (
        sm >= 100
        and "warp_mma" in kernel
        and any(tag in symbol for tag in ("WarpMmaKindE4", "WarpMmaKindE5", "kFp8"))
    )


def _check_rule(
    rule: KernelIsaRule,
    matched: Dict[str, collections.Counter],
    backend: str,
    arch: str,
    sm: int,
    enforce_all: bool,
) -> RuleCheckResult:
    kernel = rule.kernel_substring
    label = f"[{rule.domain}] {kernel}"
    total = len(matched)
    gated = backend == "nvidia" and not rule.min_nvidia_sm <= sm <= rule.max_nvidia_sm

    if not matched:
        if not gated:
            detail = f"MISSING kernel symbol '{kernel}' in binary"
        elif sm > rule.max_nvidia_sm:
            detail = f"Skipped on {arch} (Hopper sm90-only, max sm_{rule.max_nvidia_sm})"
        else:
            detail = f"Skipped on {arch} (requires sm_{rule.min_nvidia_sm}+)"
        return RuleCheckResult(label, rule.domain, kernel, 0, 0, gated, detail)

    if backend == "metax":
        ops, minimum = rule.metax_opcodes, rule.metax_min_count
    else:
        ops, minimum = rule.nvidia_opcodes, rule.nvidia_min_count

    failures = []
    for symbol, counter in sorted(matched.items()):
        # Exempt template instances count as satisfied in the historical report.
        if backend == "nvidia" and _exempt_instance(kernel, symbol, sm):
            continue
        count = sum(counter[op] for op in ops)
        if count < minimum:
            failures.append((symbol, count))

    satisfied = total - len(failures)
    passed = not failures if enforce_all else satisfied > 0
    if gated and failures and (satisfied or any(tag in kernel for tag in _STUB_ALLOWED)):
        passed = True
        detail = (
            f"Hopper-only on {arch} ({len(failures)} wgmma stubs)"
            if sm > rule.max_nvidia_sm
            else f"{satisfied}/{total} active on {arch} "
            f"({len(failures)} sm_{rule.min_nvidia_sm}+ only branches stubbed)"
        )
    elif passed:
        detail = f"100% ({satisfied}/{total}) instances verified (>= {minimum} target ops)"
    else:
        sample = ", ".join(f"{name}(ops={count})" for name, count in failures[:3])
        detail = (
            f"ONLY {satisfied}/{total} template instances satisfied >= {minimum} "
            f"of {ops[:5]}; failed: {sample}"
        )
    return RuleCheckResult(label, rule.domain, kernel, total, satisfied, passed, detail)


def verify_isa_kernels(
    kernels: Dict[str, collections.Counter],
    backend: str = "nvidia",
    arch: str = "sm_90a",
    enforce_all_instances: bool = True,
    audit_uncovered_probes: bool = True,
) -> Tuple[bool, List[RuleCheckResult], List[str]]:
    """Return overall status, ordered rule results and sorted uncovered probes."""
    results: List[RuleCheckResult] = []
    covered: Set[str] = set()
    sm = parse_sm_numeric(arch)
    for rule in ALL_KERNEL_ISA_RULES:
        matched = {k: v for k, v in kernels.items() if rule.kernel_substring in k}
        covered.update(matched)
        results.append(_check_rule(rule, matched, backend, arch, sm, enforce_all_instances))

    uncovered = []
    if audit_uncovered_probes:
        uncovered = sorted(k for k in kernels if "probe_" in k and k not in covered)
    return all(result.passed for result in results) and not uncovered, results, uncovered
