#!/usr/bin/env python3
"""
Backward-compatible entry point forwarding to `scripts/verify_isa.py`.

All verification rules now enforce 100% template-instance checking by default
(`satisfied_instances == total_instances`) across all 80 kernels in the suite.
"""

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from verify_isa import (  # noqa: E402
    ALL_KERNEL_ISA_RULES,
    RuleCheckResult,
    main,
    parse_nvidia_sass_dump as parse_sass_dump,
    run_self_test,
    verify_isa_kernels,
)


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
