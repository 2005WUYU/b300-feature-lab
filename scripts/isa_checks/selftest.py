"""Synthetic cross-architecture positive and negative regression cases."""

from typing import List

from .parsers import parse_isa_dump
from .catalog import ALL_KERNEL_ISA_RULES
from .verification import verify_isa_kernels


def _build_synthetic_sass_for_sm(sm_target: int = 90) -> str:
    blocks: List[str] = []
    for rule in ALL_KERNEL_ISA_RULES:
        if sm_target < rule.min_nvidia_sm or sm_target > rule.max_nvidia_sm:
            # Emit stubbed EXIT kernel for arch-gated kernels if they were instantiated
            sym = (
                f"_ZN8gpucalib6domain{len(rule.kernel_substring)}{rule.kernel_substring}ILi0EEEvPji"
            )
            blocks.append(f"        Function : {sym}\n        /*0000*/                   EXIT ;")
            continue
        op = rule.nvidia_opcodes[0]
        count = max(rule.nvidia_min_count, 2)
        num_instances = 14 if rule.kernel_substring == "probe_isa_latency_kernel" else 2
        for inst_id in range(num_instances):
            sym = f"_ZN8gpucalib6domain{len(rule.kernel_substring)}{rule.kernel_substring}ILi{inst_id}EEEvPji"
            lines = [
                f"        Function : {sym}",
                f'        .headerflags @"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM{sm_target}"',
            ]
            for extra_op in rule.nvidia_opcodes[:2]:
                lines.append(f"        /*0000*/                   {extra_op} R2, R2 ;")
            for k in range(count):
                lines.append(f"        /*{(k + 2) * 16:04x}*/                   {op} R4, R4, R5 ;")
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _build_synthetic_full_sm90a_sass() -> str:
    return _build_synthetic_sass_for_sm(90)


def _build_synthetic_full_metax_asm() -> str:
    blocks: List[str] = []
    for idx, rule in enumerate(ALL_KERNEL_ISA_RULES):
        raw_op = rule.metax_opcodes[0]
        op = "v_fma_f32" if raw_op.endswith("_*") else raw_op
        count = max(rule.metax_min_count, 2)
        addr = (idx + 1) * 0x1000
        sym = f"_ZN8gpucalib6domain{len(rule.kernel_substring)}{rule.kernel_substring}ILi0EEEvPji"
        lines = [f"{addr:016x} <{sym}>:"]
        for k in range(count):
            lines.append(f"  {addr + k * 4:x}:\t7e000200 \t{op} v0, v1, v2")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def run_self_test() -> int:
    print(
        f"=== Cross-Architecture ISA/SASS Verifier Self-Test ({len(ALL_KERNEL_ISA_RULES)} Kernel Rules) ==="
    )

    # 1. Full positive Hopper sm_90a verification
    full_sass = _build_synthetic_full_sm90a_sass()
    backend, kernels = parse_isa_dump(full_sass, backend="auto")
    assert backend == "nvidia", f"Expected nvidia backend, got {backend}"
    ok, results, uncovered = verify_isa_kernels(kernels, backend="nvidia", arch="sm_90a")
    if not ok or uncovered or len(results) != len(ALL_KERNEL_ISA_RULES):
        print("[SELF-TEST FAIL] Case 1 (full sm_90a SASS suite) failed unexpectedly!")
        for r in results:
            if not r.passed:
                print(f"  BROKEN RULE: {r.rule_name} -> {r.detail}")
        return 1
    print(f"  [PASS] Case 1: All {len(results)} sm_90a rules & multi-instance templates verified.")

    # 2. Defect 7 regression: 14 of 15 template instances valid, 1 instance DCE-stripped to 0 ops
    partial_dce_sass = full_sass + """
        Function : _ZN8gpucalib6domain24probe_isa_latency_kernelILi99EEEvPji
        /*0000*/                   EXIT ;
    """
    _, partial_kernels = parse_isa_dump(partial_dce_sass, backend="nvidia")
    ok_partial, res_partial, _ = verify_isa_kernels(
        partial_kernels, backend="nvidia", arch="sm_90a"
    )
    if ok_partial:
        print(
            "[SELF-TEST FAIL] Case 2 (1-of-15 empty template instance) was NOT caught by default!"
        )
        return 1
    failed_lat = [
        r for r in res_partial if r.kernel_substring == "probe_isa_latency_kernel" and not r.passed
    ]
    assert len(failed_lat) == 1 and "14/15" in failed_lat[0].detail
    print(
        f"  [PASS] Case 2: Caught single DCE-stripped template instance ({failed_lat[0].detail})."
    )

    # 3. Missing kernel detection
    missing_kernels = {k: v for k, v in kernels.items() if "probe_tma_bulk_1d_bw_kernel" not in k}
    ok_missing, _, _ = verify_isa_kernels(missing_kernels, backend="nvidia", arch="sm_90a")
    if ok_missing:
        print("[SELF-TEST FAIL] Case 3 (missing TMA kernel on sm_90a) was NOT caught!")
        return 1
    print("  [PASS] Case 3: Caught missing kernel symbol on sm_90a.")

    # 4. Uncovered `probe_*` symbol audit detection
    rogue_sass = full_sass + """
        Function : _ZN8gpucalib6domain30probe_unregistered_new_kernelEv
        /*0000*/                   FFMA R4, R4, R5, R6 ;
    """
    _, rogue_kernels = parse_isa_dump(rogue_sass, backend="nvidia")
    ok_rogue, _, uncovered_rogue = verify_isa_kernels(
        rogue_kernels, backend="nvidia", arch="sm_90a"
    )
    if ok_rogue or len(uncovered_rogue) != 1:
        print("[SELF-TEST FAIL] Case 4 (uncovered probe_* symbol audit) failed!")
        return 1
    print(f"  [PASS] Case 4: Uncovered symbol audit caught '{uncovered_rogue[0]}'.")

    # 5. MetaX xcore1002 disassembly verification
    full_metax = _build_synthetic_full_metax_asm()
    mx_backend, mx_kernels = parse_isa_dump(full_metax, backend="auto")
    assert mx_backend == "metax", f"Expected metax backend, got {mx_backend}"
    ok_mx, res_mx, uncov_mx = verify_isa_kernels(mx_kernels, backend="metax", arch="xcore1002")
    if not ok_mx or uncov_mx:
        print("[SELF-TEST FAIL] Case 5 (MetaX xcore1002 disassembly suite) failed!")
        for r in res_mx:
            if not r.passed:
                print(f"  BROKEN METAX RULE: {r.rule_name} -> {r.detail}")
        return 1
    print(
        f"  [PASS] Case 5: MetaX xcore1002 disassembly parser & all {len(res_mx)} rules verified."
    )

    # 6. Full positive Blackwell Ultra sm_103a verification (wgmma stubbed, tcgen05/tmem/clc active, i8 excluded)
    sm103_sass = _build_synthetic_sass_for_sm(103) + """
        Function : _ZN8gpucalib7compute27probe_tcgen05_mma_1sm_kernelILNS0_11Tcgen05KindE10kInt8M128N128K32ELb0EEEvPji
        /*0000*/                   EXIT ;
    """
    _, sm103_kernels = parse_isa_dump(sm103_sass, backend="nvidia")
    ok_103, res_103, uncov_103 = verify_isa_kernels(sm103_kernels, backend="nvidia", arch="sm_103a")
    if not ok_103 or uncov_103:
        print("[SELF-TEST FAIL] Case 6 (Blackwell Ultra sm_103a SASS suite) failed unexpectedly!")
        for r in res_103:
            if not r.passed:
                print(f"  BROKEN SM103 RULE: {r.rule_name} -> {r.detail}")
        return 1
    print(
        f"  [PASS] Case 6: Blackwell Ultra sm_103a rules ({len(res_103)}) verified (incl. wgmma skip & sm_103 i8 skip)."
    )

    # 7. Missing tcgen05 on sm_103a MUST be caught!
    bad_103_kernels = {
        k: v for k, v in sm103_kernels.items() if "probe_tcgen05_mma_1sm_kernel" not in k
    }
    ok_bad_103, _, _ = verify_isa_kernels(bad_103_kernels, backend="nvidia", arch="sm_103a")
    if ok_bad_103:
        print("[SELF-TEST FAIL] Case 7 (missing tcgen05 on sm_103a) was NOT caught!")
        return 1
    print("  [PASS] Case 7: Caught missing tcgen05 kernel on sm_103a.")

    print("[SELF-TEST PASSED] All 7 positive & negative static ISA verification checks succeeded.")
    return 0
