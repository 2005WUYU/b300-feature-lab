"""Synthetic tests without a result package or a CUDA installation."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import atomics, clocks, files, models
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from calibration_checks import atomics, clocks, files, models
    finally:
        sys.path.pop(0)


CLI = Path(__file__).resolve().parents[1] / "check_calibration.py"


def index_fixture():
    return {
        "schema": "b300_node_audit_v2", "timing_records": 1960, "timing_named_lut_slots": 704,
        "short_curves_only": [0, 1], "nvfp4_scalar_changed": [2, 3, 5, 7],
        "profile_index": [
            {"gpu": g, "uuid": f"GPU-00000000-0000-0000-0000-{g:012x}", "file": f"model/gpu{g}_audit.json"}
            for g in range(8)
        ],
    }


class CalibrationChecks(unittest.TestCase):
    def test_optimized_cli_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            model.mkdir()
            (model / "analysis.py").write_text("raise RuntimeError('must never import this')")
            index = index_fixture()
            index["profile_index"][5]["uuid"] = index["profile_index"][1]["uuid"]
            (model / "node_audit.json").write_text(json.dumps(index))
            for args, error in (([], "UUID"), (["--raw"], "完整")):
                result = subprocess.run([sys.executable, "-O", str(CLI), str(model), *args],
                                        text=True, capture_output=True, cwd=tmp)
                self.assertEqual(result.returncode, 1)
                self.assertIn(error, result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_scope_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs/b300_audit_20261212_1051"
            model = run / "model"
            model.mkdir(parents=True)
            (model / "node_audit.json").write_text('{"test":0,"test":1}')
            self.assertEqual(files.locate(tmp)[1].root, run.resolve())
            self.assertEqual(files.locate(run)[0].root, model.resolve())
            folder, parent = files.locate(model)
            self.assertIsNone(parent)
            with self.assertRaisesRegex(ValueError, "重复键"):
                folder.json("node_audit.json")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                folder.verify("node_audit.json", "0" * 64)
            with self.assertRaisesRegex(ValueError, "非法路径"):
                folder.path("../model/node_audit.json")
            (model / "foreign").symlink_to(Path(tmp).resolve())
            with self.assertRaisesRegex(ValueError, "超出目录"):
                folder.path("foreign")

    def test_duplicate_cases_and_wrong_lut(self):
        table = {"schema": "b300_tcgen05_timing_audit_v2",
                 "records": [{"gpu": g, "case": str(i)} for g in range(8) for i in range(245)]}
        self.assertEqual(len(models.group_cases(table)), 8)
        table["records"][-1] = table["records"][0]
        with self.assertRaisesRegex(ValueError, "重复"):
            models.group_cases(table)
        units, cases = {}, {}
        for unit, fmt in (("f16", "fp16"), ("bf16", "bf16"), ("fp8", "e4m3"), ("nvfp4", "nvfp4")):
            table = {f"{fmt}_g{i}": 41 for i in range(22)}
            units["mma_" + unit] = {"initiation_interval_lut_by_mnk": table}
            cases.update({k: {"initiation_interval_cycles": {"median": 41}} for k in table})
        self.assertEqual(models.check_luts(units, cases), 88)
        table["nvfp4_g9"] = 40
        with self.assertRaisesRegex(ValueError, "nvfp4_g9"):
            models.check_luts(units, cases)

    def test_clock_order_and_binary_truncation(self):
        pairs = {}
        for trial in range(21):
            pairs[trial, 256] = clocks.Sample(10, 12, 5, 13)
            pairs[trial, 4096] = clocks.Sample(3850, 12 + 3840 * (trial + 2), 7, 7693)
        cycles, issue, groups, rate = clocks.paired(pairs, 256, 4096, 1000)
        self.assertEqual((cycles[10], issue, groups, rate), (12, 1, 2, 1.92))
        rec = {"cta_group": 2, "m": 256, "n": 64, "issuer_smid": 1}
        row = dict(groups=74, bad=0, fail=0, seen=74*256*64, first=1, expected=1,
                   issue=5, complete=9, smid=1, event_us=1)
        blob = clocks.CLOCK.pack(5, 9, 1) * 74
        self.assertEqual(clocks.read_sample(io.BytesIO(blob), row, rec, "xyz").group_median, 9)
        with self.assertRaisesRegex(ValueError, "截断"):
            clocks.read_sample(io.BytesIO(blob[:-1]), row, rec, "xyz")

    def test_atomic_units_warmups_and_address_count(self):
        rows = [dict(gpu=3, case_name=f"case{i}", trial=t, errors=0, return_errors=0, ops=1000000,
                     blocks=100, threads=100, loops=100, unique_words=1000000,
                     ms=1/(t+4), Gops=t+4) for i in range(23) for t in range(-3, 21)]
        self.assertEqual(atomics.sample_medians(rows, 3)["case5"], 14)
        with self.assertRaisesRegex(ValueError, "21"):
            atomics.sample_medians(rows[:-1], 3)
        rows[-1]["Gops"] = 1000
        with self.assertRaisesRegex(ValueError, "Gops"):
            atomics.sample_medians(rows, 3)
        rows[-1]["unique_words"] = 125000
        with self.assertRaisesRegex(ValueError, "独占字"):
            atomics.sample_medians(rows, 3)


if __name__ == "__main__":
    unittest.main()
