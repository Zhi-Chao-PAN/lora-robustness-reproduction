"""Describe training-seed sensitivity from the published aggregate counts."""

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

from verify_public_bundle import (
    MRPC_COMPARISONS, MRPC_SUPPORT, PAWS_SUPPORT, PRIMARY_SEEDS, REPORT_METRICS, ROOT,
    check_report_coverage, scores_from_counts, unique_keys,
)


SCOPE = (
    "Exploratory comparisons on fixed splits with three training seeds. "
    "Omitting one seed shows sensitivity only. These values cannot establish significance "
    "or equivalence. Raw predictions and checkpoint bytes are unavailable."
)


def paired_summary(left, right):
    """Each matched seed has equal weight, including when a seed is held out."""
    delta = {s: left[s] - right[s] for s in PRIMARY_SEEDS}
    return {
        "left_mean": statistics.mean(left.values()),
        "right_mean": statistics.mean(right.values()),
        "difference": statistics.mean(delta.values()),
        "sample_sd": statistics.stdev(delta.values()),
        "by_seed": {str(s): delta[s] for s in PRIMARY_SEEDS},
        "omit_seed": {str(s): statistics.mean(d for k, d in delta.items() if k != s)
                      for s in PRIMARY_SEEDS},
    }


def compare_split(records, support, comparisons):
    runs = {}
    for row in records:
        counts = row["metrics"]["confusion_matrix"]
        runs[row["name"]] = {"counts": counts, "scores": scores_from_counts(counts, support)}

    def group_scores(group, metric):
        return {s: runs[f"{group}-seed{s}"]["scores"][metric] for s in PRIMARY_SEEDS}

    results = []
    for name, ((method_a, epochs_a), (method_b, epochs_b)) in comparisons.items():
        left, right = f"{method_a}-e{epochs_a}", f"{method_b}-e{epochs_b}"
        metrics = {
            key: paired_summary(group_scores(left, key), group_scores(right, key))
            for key in (*REPORT_METRICS, "predicted_positive_rate")
        }
        results.append({"id": name, "left": left, "right": right, "metrics": metrics})
    return {"class_counts": list(support), "runs": runs, "comparisons": results}


def build_report():
    data = (ROOT / "reports/analysis.json").read_bytes()
    analysis = json.loads(data, object_pairs_hook=unique_keys)
    if not isinstance(analysis, dict):
        raise ValueError("expected an analysis object")
    errors = []
    check_report_coverage(analysis, errors, verify_archive=True)
    if errors:
        raise ValueError("\n".join(errors))
    primary = [r for r in analysis["records"] if r["kind"] == "primary"]
    return {
        "schema_version": 1,
        "analysis_sha256": hashlib.sha256(data).hexdigest(),
        "seeds": list(PRIMARY_SEEDS),
        "scope": SCOPE,
        "mrpc_validation": compare_split(primary, MRPC_SUPPORT, MRPC_COMPARISONS),
        "paws_test": compare_split(analysis["paws"]["records"], PAWS_SUPPORT, {
            "lora_r8_minus_full-e12": (("lora_r8", 12), ("full", 12)),
        }),
    }


def markdown(report):
    lines = [
        "# Robustness across training seeds", "", SCOPE, "",
        "Each difference is left minus right on the same split. The last column gives "
        "the range of the three means obtained by dropping one matched seed at a time.", "",
    ]
    for split, heading, key in (
        ("mrpc_validation", "MRPC validation · binary F1", "binary_f1"),
        ("paws_test", "PAWS-Wiki test · balanced accuracy", "balanced_accuracy"),
    ):
        seeds = " | ".join(f"Δ {s}" for s in report["seeds"])
        lines.extend([
            f"## {heading}", "",
            f"| Left | Right | {seeds} | Mean Δ | Sample SD | Omit-one range |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for pair in report[split]["comparisons"]:
            summary = pair["metrics"][key]
            omit = summary["omit_seed"].values()
            changes = " | ".join(f"{summary['by_seed'][str(s)]:+.6f}" for s in report["seeds"])
            lines.append(f"| {pair['left']} | {pair['right']} | {changes} | "
                         f"{summary['difference']:+.6f} | {summary['sample_sd']:.6f} | "
                         f"{min(omit):+.6f} to {max(omit):+.6f} |")
        lines.append("")
    lines.extend([
        "### PAWS-Wiki class behavior", "",
        "A constant positive prediction gives balanced accuracy 0.5. "
        "The predicted positive rate counts both true and false positives.", "",
        "| Run | TN | FP | FN | TP | Negative recall | Positive recall | Predicted positive |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, row in sorted(report["paws_test"]["runs"].items()):
        (tn, fp), (fn, tp) = row["counts"]
        m = row["scores"]
        lines.append(f"| {name} | {tn} | {fp} | {fn} | {tp} | {m['negative_recall']:.4%} | "
                     f"{m['positive_recall']:.4%} | {m['predicted_positive_rate']:.4%} |")
    lines.extend(["", f"Source `reports/analysis.json` SHA-256 `{report['analysis_sha256']}`", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--out", type=Path, help="Create a new output file. Default is stdout.")
    args = parser.parse_args()
    try:
        report = build_report()
        output = (markdown(report) if args.format == "markdown"
                  else json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        if args.out is None:
            sys.stdout.write(output)
        else:
            with args.out.open("x", encoding="utf-8", newline="\n") as dest:
                dest.write(output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot produce comparison: {exc}\n")


if __name__ == "__main__":
    main()
