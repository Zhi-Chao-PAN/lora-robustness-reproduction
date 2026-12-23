"""Exercise the documented report CLI with copies of the public analysis."""

import json
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports" / "研究分析报告.md"
OLD_REPORT = b"existing report\n"


class ReportPublicationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.analysis = json.loads((ROOT / "reports/analysis.json").read_text(encoding="utf-8"))

    def render(self, destination, *flags):
        source = self.directory / "analysis.json"
        source.write_text(json.dumps(self.analysis), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-B", ROOT / "make_report.py", "--analysis", source, "--out", destination, *flags],
            cwd=self.directory, capture_output=True, text=True,
        )

    def test_published_analysis_rebuilds_identical_report(self):
        destination = self.directory / "report.md"
        result = self.render(destination)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(destination.read_bytes(), ARCHIVE.read_bytes())

    def assert_incomplete_run_rejected(self):
        for flags in ((), ("--allow-incomplete",)):
            for existing in (False, True):
                with self.subTest(flags=flags, existing=existing):
                    destination = self.directory / f"report-{len(flags)}-{existing}.md"
                    if existing:
                        destination.write_bytes(OLD_REPORT)
                    result = self.render(destination, *flags)
                    self.assertNotEqual(result.returncode, 0)
                    if existing:
                        self.assertEqual(destination.read_bytes(), OLD_REPORT)
                    else:
                        self.assertIn("456", result.stderr)
                        self.assertFalse(destination.exists())

    def test_missing_seed_with_stale_complete_status(self):
        self.analysis["records"] = [r for r in self.analysis["records"] if r["name"] != "full-e12-seed456"]
        self.assert_incomplete_run_rejected()

    def test_duplicate_seed_with_stale_complete_count(self):
        records = self.analysis["records"]
        missing = next(i for i, row in enumerate(records) if row["name"] == "full-e12-seed456")
        records[missing] = next(row for row in records if row["name"] == "full-e12-seed42")
        self.assert_incomplete_run_rejected()

    def test_missing_paired_or_stress_result_prevents_publication(self):
        comparison = "lora_r8_minus_full-e12"
        pairs = self.analysis["paired_seed_bootstrap_conditional"][comparison]
        seed = pairs.pop("456")
        destination = self.directory / "report.md"
        result = self.render(destination)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(comparison, result.stderr)
        self.assertFalse(destination.exists())

        pairs["456"] = seed
        missing = self.analysis["paws"]["records"].pop()["name"]
        result = self.render(destination)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(missing, result.stderr)
        self.assertFalse(destination.exists())

    def test_final_and_preview_preserve_existing_output(self):
        destination = self.directory / "previous.md"
        for preview in (False, True):
            with self.subTest(preview=preview):
                flags = ()
                if preview:
                    self.analysis.update(analysis_status="INCOMPLETE", paws={"status": "NOT_REQUESTED"})
                    flags = ("--allow-incomplete",)
                destination.write_bytes(OLD_REPORT)
                self.assertNotEqual(self.render(destination, *flags).returncode, 0)
                self.assertEqual(destination.read_bytes(), OLD_REPORT)

    def test_declared_incomplete_needs_explicit_preview(self):
        self.analysis.update(analysis_status="INCOMPLETE", paws={"status": "NOT_REQUESTED"})
        destination = self.directory / "preview.md"
        self.assertNotEqual(self.render(destination).returncode, 0)
        self.assertFalse(destination.exists())
        preview = self.render(destination, "--allow-incomplete")
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("未完成进度报告，不可作正式结论", destination.read_text(encoding="utf-8"))

    def test_rerun_uses_its_own_training_scores(self):
        rows = [r for r in self.analysis["records"] if r["method"] == "full" and r["epochs"] == 12]
        changed = next(r for r in rows if r["seed"] == 42)
        changed["summary"]["selected_model_training_metrics"] = {"accuracy": 1.0, "binary_f1": 1.0}
        changed["gaps"]["training_minus_internal_dev_f1"] = 1.0 - changed["summary"]["selected_internal_dev"]["binary_f1"]
        expected = statistics.mean(r["summary"]["selected_model_training_metrics"]["binary_f1"] for r in rows)
        destination = self.directory / "rerun.md"
        result = self.render(destination)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"|full|{expected:.4f}|", destination.read_text(encoding="utf-8"))
        self.assertNotEqual(destination.read_bytes(), ARCHIVE.read_bytes())


if __name__ == "__main__":
    unittest.main()
