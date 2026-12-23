"""Exercise the public CLI with synthetic changes to temporary aggregate records."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = Path("reports/analysis.json")


class PublicBundleAuditTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.bundle = Path(temp.name)
        # The CLI also audits the published MRPC matrix and six PAWS summaries.
        for pattern in (
            "verify_public_bundle.py",
            "evidence/suite_progress.json",
            "evidence/runs/*/summary.json",
            "evidence/runs/*/history.json",
            "evidence/stress/*-summary.json",
        ):
            for source in ROOT.glob(pattern):
                dest = self.bundle / source.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
        self.analysis = json.loads((ROOT / ANALYSIS).read_text(encoding="utf-8"))
        (self.bundle / ANALYSIS).parent.mkdir()
        self.records = self.analysis["paws"]["records"]
        self.by_name = {row["name"]: row for row in self.records}
        self.run_name = "full-e12-seed42"

    def assert_audit(self, *failed_runs, incomplete=False, serialized=None):
        expect_failure = bool(failed_runs) or incomplete
        data = serialized if serialized is not None else json.dumps(self.analysis)
        (self.bundle / ANALYSIS).write_text(data, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "verify_public_bundle.py"], cwd=self.bundle,
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 1 if expect_failure else 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "FAIL" if expect_failure else "PASS")
        for name in failed_runs:
            self.assertIn(name, "\n".join(report["errors"]))
        return report

    def assert_incomplete(self, dataset, split, *, method="full", epochs=12, missing_seed=None):
        report = self.assert_audit(incomplete=True)
        self.assertTrue(report["errors"])
        self.assertEqual(report["coverage"]["status"], "INCOMPLETE")
        group, = [row for row in report["coverage"]["matrix"]
                  if (row["dataset"], row["split"], row["method"], row["epochs"])
                  == (dataset, split, method, epochs)]
        self.assertEqual(group["status"], "INCOMPLETE")
        if missing_seed is not None:
            self.assertNotIn(missing_seed, group["verified_seeds"])

    def test_record_order_is_irrelevant(self):
        self.records.reverse()
        self.analysis["records"].reverse()
        coverage = self.assert_audit()["coverage"]
        self.assertEqual(coverage["status"], "COMPLETE")
        self.assertEqual(coverage["expected_seeds"], [42, 123, 456])
        expected = {("MRPC", split, method, epochs)
                    for split in ("train", "internal_dev", "validation")
                    for method in ("head", "full", "lora_r8") for epochs in (4, 12)}
        expected.update(("PAWS-Wiki", "test", method, 12) for method in ("full", "lora_r8"))
        matrix = coverage["matrix"]
        self.assertCountEqual(
            [(r["dataset"], r["split"], r["method"], r["epochs"]) for r in matrix], expected,
        )
        for row in matrix:
            self.assertEqual(row["status"], "COMPLETE", row)
            self.assertEqual(row["verified_seeds"], [42, 123, 456], row)

    def test_swapped_seed_scores_preserve_mean_but_fail_audit(self):
        other_run = "full-e12-seed123"
        first = self.by_name[self.run_name]["metrics"]
        second = self.by_name[other_run]["metrics"]
        key = "balanced_accuracy"
        self.assertNotEqual(first[key], second[key])
        first[key], second[key] = second[key], first[key]
        self.assert_audit(self.run_name, other_run)

    def test_missing_record(self):
        self.records.remove(self.by_name[self.run_name])
        self.assert_audit(self.run_name)

    def test_duplicate_record(self):
        self.records.append(self.by_name[self.run_name])
        self.assert_audit(self.run_name)

    def test_unexpected_record(self):
        extra = dict(self.by_name[self.run_name], name="synthetic-extra-run")
        self.records.append(extra)
        self.assert_audit(extra["name"])

    def test_failed_record(self):
        self.by_name[self.run_name]["passed"] = False
        self.assert_audit(self.run_name)

    def test_missing_balanced_accuracy(self):
        del self.by_name[self.run_name]["metrics"]["balanced_accuracy"]
        self.assert_audit(self.run_name)

    def test_summary_seed_disagrees_with_filename(self):
        path = self.bundle / "evidence/stress" / f"{self.run_name}-summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary["seed"] = 123
        path.write_text(json.dumps(summary), encoding="utf-8")
        self.assert_audit(self.run_name)

    def test_missing_primary_run_with_stale_complete_counts(self):
        self.analysis["records"] = [r for r in self.analysis["records"] if r["name"] != self.run_name]
        self.assert_incomplete("MRPC", "validation", missing_seed=42)

    def test_missing_middle_epoch_in_completed_run(self):
        path = self.bundle / "evidence/runs" / self.run_name / "history.json"
        history = json.loads(path.read_text(encoding="utf-8"))
        history.pop(5)
        path.write_text(json.dumps(history), encoding="utf-8")
        self.assert_incomplete("MRPC", "validation", missing_seed=42)

    def test_duplicate_primary_seed_replaces_a_different_seed(self):
        rows = self.analysis["records"]
        first = next(row for row in rows if row["name"] == self.run_name)
        index = next(i for i, row in enumerate(rows) if row["name"] == "full-e12-seed456")
        rows[index] = first
        self.assert_incomplete("MRPC", "validation", missing_seed=456)

    def test_primary_run_identity(self):
        row = next(r for r in self.analysis["records"] if r["name"] == self.run_name)
        for field, wrong in (("method", "head"), ("epochs", 4), ("kind", "repeat")):
            with self.subTest(field=field):
                original = row[field]
                row[field] = wrong
                self.assert_incomplete("MRPC", "validation", missing_seed=42)
                if field == "method":
                    self.assert_incomplete("MRPC", "validation", method="head", missing_seed=42)
                row[field] = original

    def test_aggregate_requires_three_matching_seed_values_and_sample_sd(self):
        group = self.analysis["aggregates_complete_three_seed_only"]["full-e12"]
        accuracy = group["accuracy"]
        wrong_values = dict(accuracy["per_seed"])
        wrong_values["42"], wrong_values["123"] = wrong_values["123"], wrong_values["42"]
        self.assertNotEqual(wrong_values, accuracy["per_seed"])
        missing_value = {k: v for k, v in accuracy["per_seed"].items() if k != "456"}
        for field, wrong in (("per_seed", wrong_values), ("per_seed", missing_value), ("sd", 0.0)):
            with self.subTest(field=field, wrong=wrong):
                group["accuracy"] = {**accuracy, field: wrong}
                self.assert_incomplete("MRPC", "validation")

    def test_train_dev_and_validation_f1_remain_distinct(self):
        record = next(r for r in self.analysis["records"] if r["name"] == self.run_name)
        summary = record["summary"]
        train = summary["selected_model_training_metrics"]
        dev = summary["selected_internal_dev"]
        validation = record["metrics"]
        for split, dest, source in (("train", train, dev), ("internal_dev", dev, validation),
                                    ("validation", validation, train)):
            with self.subTest(split=split):
                original = dest["binary_f1"]
                self.assertNotEqual(original, source["binary_f1"])
                dest["binary_f1"] = source["binary_f1"]
                self.assert_incomplete("MRPC", split, missing_seed=42)
                dest["binary_f1"] = original

    def test_duplicate_progress_row(self):
        path = self.bundle / "evidence/suite_progress.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        rows.append(rows[0])
        path.write_text(json.dumps(rows), encoding="utf-8")
        self.assertEqual(self.assert_audit(incomplete=True)["coverage"]["status"], "INCOMPLETE")

    def test_duplicate_seed_key_in_json(self):
        analysis = json.dumps(self.analysis)
        marker = '"per_seed": {'
        self.assertIn(marker, analysis)
        duplicate = analysis.replace(marker, marker + '"42": 0, ', 1)
        result = self.assert_audit("duplicate JSON key '42'", serialized=duplicate)
        self.assertEqual(result["coverage"]["status"], "INCOMPLETE")

    def test_missing_paired_seed_in_report(self):
        comparison = "lora_r8_minus_full-e12"
        del self.analysis["paired_seed_bootstrap_conditional"][comparison]["456"]
        coverage = self.assert_audit(comparison)["coverage"]
        self.assertEqual(coverage["status"], "INCOMPLETE")
        group, = [row for row in coverage["paired_f1"] if row["comparison"] == comparison]
        self.assertEqual(group["status"], "INCOMPLETE")
        self.assertEqual(group["verified_seeds"], [42, 123])

    def test_stress_summary_split(self):
        path = self.bundle / "evidence/stress" / f"{self.run_name}-summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary["split"] = "MRPC internal development"
        path.write_text(json.dumps(summary), encoding="utf-8")
        self.assert_incomplete("PAWS-Wiki", "test", missing_seed=42)

    def test_missing_stress_summary_file(self):
        (self.bundle / "evidence/stress" / f"{self.run_name}-summary.json").unlink()
        self.assert_incomplete("PAWS-Wiki", "test", missing_seed=42)

    def test_missing_aggregate_section(self):
        del self.analysis["aggregates_complete_three_seed_only"]
        self.assert_incomplete("MRPC", "validation")


if __name__ == "__main__":
    unittest.main()
