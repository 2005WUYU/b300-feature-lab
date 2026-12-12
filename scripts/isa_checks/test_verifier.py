"""CPU-only regression cases. Run from the repository root with
python3 -m unittest discover -s scripts/isa_checks -v
"""

import io
import subprocess
import sys
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import mock_open, patch

if not __package__:
    # Support direct execution and unittest discovery from outside the repository.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts import verify_isa as isa
from scripts import verify_sass as sass


class ParsingTests(unittest.TestCase):
    def test_nvidia_predicates_modifiers_empty_and_repeated_functions(self):
        backend, kernels = isa.parse_isa_dump("""
            /*0000*/ EXIT ;
            Function : a
            /*0010*/ @!UP0 LDG.E.STRONG.SYS R1, [R2] ;
            Function : b
            Function : a
            /*0020*/ @P2 LDG R3, [R4] ;
        """)
        self.assertEqual(backend, "nvidia")
        self.assertEqual(kernels, {"a": Counter({"LDG": 2, "LDG.E.STRONG.SYS": 1}), "b": Counter()})

    def test_metax_prefixes_and_comments(self):
        backend, kernels = isa.parse_isa_dump(
            "00001000 <f>:\n  1004: 7e000200 V_FMA_F32 v0, v1, v2\n"
            "  // comment\n  .text\n  global_load_dword v0, v1\n"
        )
        self.assertEqual(backend, "metax")
        self.assertEqual(
            kernels["f"], Counter(["v_fma_f32", "v_*", "global_load_dword", "global_*"])
        )

    def test_backend_override_and_defaults(self):
        self.assertEqual(isa.parse_isa_dump(""), ("nvidia", {}))
        self.assertEqual(isa.parse_isa_dump("Function : example", "metax"), ("metax", {}))
        self.assertEqual(isa.parse_sm_numeric("unknown"), 90)


class VerificationTests(unittest.TestCase):
    @staticmethod
    def check_one(name, symbols, arch="sm_103a"):
        kernels = {name + suffix: counter for suffix, counter in symbols.items()}
        _, results, _ = isa.verify_isa_kernels(kernels, arch=arch)
        return next(r for r in results if r.kernel_substring == name)

    def test_original_seven_examples(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(isa.main(["--self-test"]), 0)
        self.assertIn(f"({len(isa.ALL_KERNEL_ISA_RULES)} Kernel Rules)", output.getvalue())
        self.assertEqual(output.getvalue().count("[PASS] Case"), 7)

    def test_domain_order_and_population(self):
        rules = isa.ALL_KERNEL_ISA_RULES
        domains = [
            ("core", 5),
            ("01_compute", 15),
            ("02_memory", 32),
            ("03_movement", 18),
            ("04_interconnect", 8),
            ("05_consistency", 10),
        ]
        self.assertEqual([r.domain for r in rules], [d for d, n in domains for _ in range(n)])
        self.assertEqual(len({r.kernel_substring for r in rules}), len(rules))

    def test_blackwell_generated_opcodes_and_minima(self):
        cases = [
            ("probe_clock_overhead_kernel", ["CS2R", "S2UR"]),
            ("probe_global_strided_kernel", ["STG"]),
            ("probe_tcgen05_tmem_overlap_kernel", ["F2FP"] * 4),
            ("probe_nvls_multimem_kernel", ["LDGMC"]),
            ("probe_nvls_multimem_kernel", ["REDMC"]),
            ("probe_nvls_multimem_kernel", ["STG"]),
            ("probe_rdma_receiver_coherence_idiom_kernel", ["LDG"]),
        ]
        for name, ops in cases:
            with self.subTest(name=name, ops=ops):
                self.assertTrue(self.check_one(name, {"": Counter(ops)}).passed)
                self.assertFalse(self.check_one(name, {"": Counter(ops[:-1])}).passed)

    def test_mangled_and_named_exemptions_are_arch_specific(self):
        for name, suffixes, exempt, active in [
            ("probe_tcgen05_mma_1sm_kernel", ["Tcgen05KindE10", "kInt8"], "sm_103a", "sm_100a"),
            (
                "probe_warp_mma_kernel",
                ["WarpMmaKindE4", "WarpMmaKindE5", "kFp8"],
                "sm_103a",
                "sm_90a",
            ),
            ("probe_isa_latency_kernel", ["kCvtE2m1x2Roundtrip"], "sm_90a", "sm_100a"),
        ]:
            with self.subTest(name=name):
                stubs = {s: Counter() for s in suffixes}
                self.assertEqual(self.check_one(name, stubs, exempt).satisfied_kernels, len(stubs))
                self.assertFalse(self.check_one(name, stubs, active).passed)

    def test_missing_vs_stubbed_vs_partially_active(self):
        wgmma = "probe_wgmma_kernel"
        for symbols in ({}, {"": Counter()}):
            self.assertTrue(self.check_one(wgmma, symbols, "sm_103a").passed)
            self.assertFalse(self.check_one(wgmma, symbols, "sm_90a").passed)
        warp = "probe_warp_mma_kernel"
        mixed = {"stub": Counter()}
        self.assertFalse(self.check_one(warp, mixed, "sm_80").passed)
        mixed["active"] = Counter(HMMA=32)
        self.assertTrue(self.check_one(warp, mixed, "sm_80").passed)
        self.assertFalse(self.check_one(warp, mixed, "sm_90a").passed)

    def test_partial_and_coverage_switches_are_independent(self):
        kernels = isa.parse_nvidia_sass_dump(isa._build_synthetic_full_sm90a_sass())
        kernels["probe_isa_latency_kernel_stub"] = Counter()
        kernels["probe_z"] = kernels["probe_a"] = kernels["helper"] = Counter()
        for strict in (False, True):
            for audit in (False, True):
                ok, _, unknown = isa.verify_isa_kernels(
                    kernels, enforce_all_instances=strict, audit_uncovered_probes=audit
                )
                self.assertEqual(ok, not strict and not audit)
                self.assertEqual(unknown, ["probe_a", "probe_z"] if audit else [])


class EntryPointTests(unittest.TestCase):
    def test_legacy_api(self):
        self.assertIs(sass.ALL_KERNEL_ISA_RULES, isa.ALL_KERNEL_ISA_RULES)
        kernels = sass.parse_sass_dump(isa._build_synthetic_full_sm90a_sass())
        for strict, arch in [(True, "sm_90a"), (False, "sm_80")]:
            self.assertEqual(
                sass.verify_kernels(kernels, strict), isa.verify_isa_kernels(kernels, arch=arch)[:2]
            )

    def test_dump_alias_and_strict_flag(self):
        for flag in ("--dump-file", "--sass-file"):
            output = io.StringIO()
            with patch(
                "builtins.open", mock_open(read_data=isa._build_synthetic_full_sm90a_sass())
            ):
                with redirect_stdout(output):
                    status = sass.main([flag, "example", "--strict-sm90a", "--arch", "sm_103a"])
            self.assertEqual(status, 0)
            self.assertIn("target_arch=sm_90a", output.getvalue())

    @patch("subprocess.run")
    def test_auto_disassembler_and_custom_paths(self, run):
        run.return_value.stdout = "example"
        for available, backend, cmd in [
            (["cu", "llvm"], "nvidia", ["cu", "--dump-sass"]),
            (["llvm"], "metax", ["llvm", "-d"]),
            ([], "nvidia", ["cu", "--dump-sass"]),
        ]:
            with patch("shutil.which", side_effect=lambda s: s in available):
                self.assertEqual(
                    isa.dump_binary_disassembly(__file__, "auto", "cu", "llvm"),
                    (backend, "example"),
                )
            self.assertEqual(run.call_args[0][0], cmd + [__file__])

    def test_cli_error_codes(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(isa.main([]), 1)
            self.assertEqual(isa.main([__file__ + "/missing"]), 2)
            error = subprocess.CalledProcessError(1, "cuobjdump", stderr="invalid ELF")
            with patch("subprocess.run", side_effect=error):
                self.assertEqual(isa.main([__file__, "--backend", "nvidia"]), 2)


if __name__ == "__main__":
    unittest.main()
