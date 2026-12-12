"""CLI shared by verify_isa.py and the historical verify_sass.py entry point."""

import argparse
import subprocess
import sys
from typing import Optional, Sequence

from .disassembly import dump_binary_disassembly
from .parsers import parse_isa_dump
from .selftest import run_self_test
from .verification import verify_isa_kernels


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify 100% of compiled GPU micro-probe template instances in SASS / MACA ISA."
    )
    parser.add_argument(
        "binary", nargs="?", help="Compiled GPU binary path (e.g. build/gpu_calibrator)"
    )
    parser.add_argument(
        "--dump-file", "--sass-file", dest="dump_file", help="Offline SASS or objdump text file"
    )
    parser.add_argument(
        "--backend", choices=["auto", "nvidia", "metax"], default="auto", help="Disassembly format"
    )
    parser.add_argument(
        "--arch", default="sm_90a", help="Target GPU architecture (default: sm_90a)"
    )
    parser.add_argument("--cuobjdump", default="cuobjdump", help="Path to NVIDIA cuobjdump")
    parser.add_argument("--objdump", default="llvm-objdump", help="Path to MetaX / LLVM objdump")
    parser.add_argument(
        "--strict-sm90a",
        action="store_true",
        help="Compatibility flag (100% strict sm_90a instance checking is now ON by default)",
    )
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test suite")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    arch = "sm_90a" if args.strict_sm90a else args.arch

    if args.dump_file:
        with open(args.dump_file, "r", encoding="utf-8", errors="replace") as f:
            raw_text = f.read()
        backend, kernels = parse_isa_dump(raw_text, backend=args.backend)
    elif args.binary:
        try:
            detected_backend, raw_text = dump_binary_disassembly(
                args.binary,
                backend=args.backend,
                cuobjdump_bin=args.cuobjdump,
                objdump_bin=args.objdump,
            )
            backend, kernels = parse_isa_dump(raw_text, backend=detected_backend)
        except FileNotFoundError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2
        except subprocess.CalledProcessError as exc:
            print(f"[ERROR] Disassembler command failed:\n{exc.stderr}", file=sys.stderr)
            return 2
    else:
        parser.print_help()
        return 1

    print(
        f"Parsed {len(kernels)} kernel symbols (backend={backend}, target_arch={arch}, "
        f"strict_100pct_instances=True)."
    )
    ok, results, uncovered = verify_isa_kernels(
        kernels,
        backend=backend,
        arch=arch,
        enforce_all_instances=True,
        audit_uncovered_probes=True,
    )

    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"  [{tag}] {r.rule_name:<52} | {r.detail}")

    if uncovered:
        print("\n  [FAIL] Uncovered `probe_*` kernel symbols lacking ISA rules:")
        for sym in uncovered:
            print(f"         - {sym}")

    if not ok:
        print(
            "\n[VERIFICATION FAILED] One or more kernel template instances were eliminated, "
            "missing, or uncovered."
        )
        return 1

    print(
        f"\n[VERIFICATION PASSED] All {len(results)} kernel rules (100% template instances) "
        "verified with zero uncovered probes."
    )
    return 0
