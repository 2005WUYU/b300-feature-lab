#!/usr/bin/env python3
"""Compatibility entry point for the original NVIDIA SASS verifier."""

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if __package__:
    from . import verify_isa as _isa
else:
    if SCRIPT_DIR not in sys.path:
        sys.path.insert(0, SCRIPT_DIR)
    import verify_isa as _isa

ALL_KERNEL_ISA_RULES = _isa.ALL_KERNEL_ISA_RULES
RuleCheckResult = _isa.RuleCheckResult
main = _isa.main
parse_sass_dump = _isa.parse_nvidia_sass_dump
run_self_test = _isa.run_self_test
verify_isa_kernels = _isa.verify_isa_kernels


def verify_kernels(kernels, strict_sm90a: bool = True):
    """Compatibility wrapper: enforces 100% template-instance pass by default."""
    arch = "sm_90a" if strict_sm90a else "sm_80"
    ok, results, _ = verify_isa_kernels(
        kernels,
        backend="nvidia",
        arch=arch,
        enforce_all_instances=True,
        audit_uncovered_probes=True,
    )
    return ok, results


if __name__ == "__main__":
    sys.exit(main())
