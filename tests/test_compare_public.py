"""Independent arithmetic and CLI checks against the published aggregate records."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from compare_public import build_report, paired_summary
from verify_public_bundle import check_selection, scores_from_counts


ROOT = Path(__file__).resolve().parents[1]


class StatisticalChecks(unittest.TestCase):
    def test_constant_positive_classifier(self):
        scores = scores_from_counts([[0, 4], [0, 2]], (4, 2))
        self.assertEqual(scores["balanced_accuracy"], 0.5)
        self.assertEqual(scores["binary_f1"], 0.5)
        self.assertEqual(scores["mcc"], 0)
        self.assertEqual(scores["predicted_positive_rate"], 1)

    def test_invalid_counts(self):
        for counts in (None, [[1, 1]], [[1, 1], [1, 1, 1]], [[True, 1], [0, 2]],
                       [[2.0, 0], [0, 2]], [[3, -1], [0, 2]], [[1, 0], [1, 2]]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                scores_from_counts(counts, (2, 2))

    def test_pairing_and_omission_are_by_seed_not_position(self):
        stats = paired_summary({456: 0.5, 123: 0.25, 42: 0.5}, {42: 0.25, 123: 0.5, 456: 0.5})
        self.assertEqual(stats["difference"], 0)
        self.assertEqual(stats["sample_sd"], 0.25)
        self.assertEqual(stats["omit_seed"], {"42": -0.125, "123": 0.125, "456": 0})
        self.assertEqual(stats["by_seed"], {"42": 0.25, "123": -0.25, "456": 0})

    def test_checkpoint_ties_prefer_accuracy_then_earliest_epoch(self):
        history = [{"epoch": i, "dev": {"binary_f1": f1, "accuracy": acc}}
                   for i, (f1, acc) in enumerate([(0.8, 0.9), (0.9, 0.6), (0.9, 0.8), (0.9, 0.8)], 1)]
        for i in range(1, 5):
            summary = {"selected_epoch": i, "selected_internal_dev": history[i-1]["dev"]}
            self.assertEqual(check_selection("sample", history, summary, []), i == 3)

    def test_every_public_mrpc_pair_against_independent_observations(self):
        analysis = json.loads((ROOT / "reports/analysis.json").read_bytes())
        pairs = analysis["paired_seed_bootstrap_conditional"]
        report = build_report()
        mrpc = report["mrpc_validation"]
        self.assertEqual(len(mrpc["runs"]), 18)
        self.assertCountEqual([p["id"] for p in mrpc["comparisons"]], pairs)
        for pair in mrpc["comparisons"]:
            for seed, metrics in pairs[pair["id"]].items():
                for key, score in metrics.items():
                    delta = pair["metrics"][key]["by_seed"][seed]
                    self.assertAlmostEqual(delta, score["observed_difference"], places=12)
        paws = report["paws_test"]
        self.assertEqual(len(paws["runs"]), 6)
        self.assertEqual(len(paws["comparisons"]), 1)
        self.assertAlmostEqual(paws["comparisons"][0]["metrics"]["balanced_accuracy"]["difference"],
                               0.5009418400666029 - 0.5003029092806132, places=12)
        self.assertAlmostEqual(paws["runs"]["full-e12-seed42"]["scores"]["predicted_positive_rate"],
                               7985 / 8000)


class ComparisonCommand(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", ROOT / "compare_public.py", *args],
                              cwd=ROOT.parent, capture_output=True)

    def test_json_is_deterministic_and_identifies_analysis_bytes(self):
        first = self.run_cli("--format", "json")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout, self.run_cli("--format", "json").stdout)
        expected = hashlib.sha256((ROOT / "reports/analysis.json").read_bytes()).hexdigest()
        self.assertEqual(json.loads(first.stdout)["analysis_sha256"], expected)

    def test_markdown_matches_stdout_and_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "comparison.md"
            command = self.run_cli("--out", out)
            self.assertEqual(command.returncode, 0, command.stderr)
            result = out.read_bytes()
            self.assertEqual(result, self.run_cli().stdout)
            self.assertIn(b"-0.001699 to +0.001015", result)
            self.assertIn(b"99.8125%", result)
            self.assertNotEqual(self.run_cli("--format", "json", "--out", out).returncode, 0)
            self.assertEqual(out.read_bytes(), result)


if __name__ == "__main__":
    unittest.main()
