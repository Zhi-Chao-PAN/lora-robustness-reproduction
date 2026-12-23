"""Audit the small public bundle without downloading data or loading models."""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PRIMARY_METHODS = ("head", "full", "lora_r8")
PRIMARY_EPOCHS = (4, 12)
PRIMARY_SEEDS = (42, 123, 456)
MRPC_SUPPORT = (129, 279)
PAWS_SUPPORT = (4464, 3536)
REPORT_METRICS = ("accuracy", "binary_f1", "balanced_accuracy", "mcc", "negative_recall", "positive_recall")
FORBIDDEN_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".parquet", ".npz"}
ABSOLUTE_PATH = re.compile(
    r"(?:^|[\"'(=:\s])(?:/mnt/|/home/|/tmp/|[A-Za-z]:[\\/](?![\\/]))"
)
LOCAL_LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)|!\[[^\]]*\]\(([^)]+)\)")


def unique_keys(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON key {key!r}")
        fields[key] = value
    return fields


def load(relative: str):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


# Names are the keys in the public analysis. Left minus right, matched by training seed.
MRPC_COMPARISONS = {
    f"{method}_e12_minus_e4": ((method, 12), (method, 4)) for method in PRIMARY_METHODS
}
MRPC_COMPARISONS.update({
    f"{left}_minus_{right}-e{epochs}": ((left, epochs), (right, epochs))
    for epochs in PRIMARY_EPOCHS
    for left, right in (("lora_r8", "full"), ("full", "head"), ("lora_r8", "head"))
})


def scores_from_counts(matrix, support):
    """Rows are true class 0 and 1. Keep the original zero-denominator MCC convention."""
    if (not isinstance(matrix, list) or len(matrix) != 2
            or any(not isinstance(row, list) or len(row) != 2 for row in matrix)
            or any(type(x) is not int or x < 0 for row in matrix for x in row)):
        raise ValueError("confusion_matrix must contain two rows of two nonnegative integers")
    if tuple(map(sum, matrix)) != support:
        raise ValueError(f"confusion_matrix class counts differ from {support}")
    (tn, fp), (fn, tp) = matrix
    negatives, positives = support
    n = negatives + positives
    denominator = math.sqrt((tp + fp) * positives * negatives * (tn + fn))
    return {
        "accuracy": (tn + tp) / n,
        "binary_f1": 2 * tp / (2 * tp + fp + fn),
        "balanced_accuracy": (tn / negatives + tp / positives) / 2,
        "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
        "negative_recall": tn / negatives,
        "positive_recall": tp / positives,
        "predicted_positive_rate": (tp + fp) / n,
    }


def check_counts(metrics, support, label, errors):
    try:
        scores = scores_from_counts(metrics.get("confusion_matrix"), support)
    except ValueError as exc:
        errors.append(f"{label}: {exc}")
        return
    for key in REPORT_METRICS:
        value = metrics.get(key)
        if type(value) not in (int, float) or not -1 <= value <= 1:
            errors.append(f"{label} invalid {key}")
        else:
            close(value, scores[key], f"{label} {key} vs confusion_matrix", errors)


def check_paired_coverage(pairs, valid_scores, errors):
    groups = []
    for name, (left, right) in MRPC_COMPARISONS.items():
        before = len(errors)
        rows = pairs.get(name) if isinstance(pairs, dict) else None
        if not isinstance(rows, dict):
            rows = {}
        if set(rows) != {str(seed) for seed in PRIMARY_SEEDS}:
            errors.append(f"{name} paired seed keys {list(rows)!r}, expected {PRIMARY_SEEDS}")
        verified = []
        for seed in PRIMARY_SEEDS:
            row = rows.get(str(seed))
            start = len(errors)
            for key in REPORT_METRICS:
                field = row.get(key) if isinstance(row, dict) else None
                difference = field.get("observed_difference") if isinstance(field, dict) else None
                scores = [valid_scores.get(group, {}).get(seed, {}).get(key) for group in (left, right)]
                label = f"{name} seed {seed} observed {key} difference"
                if any(type(x) not in (int, float) or not -1 <= x <= 1 for x in scores):
                    errors.append(f"{label} missing valid paired validation inputs")
                elif type(difference) not in (int, float) or not -2 <= difference <= 2:
                    errors.append(f"{label} missing or invalid")
                else:
                    close(difference, scores[0] - scores[1], label, errors)
            if len(errors) == start:
                verified.append(seed)
        groups.append({
            "comparison": name, "verified_seeds": verified,
            "status": "COMPLETE" if len(errors) == before else "INCOMPLETE",
        })
    return groups


def check_validation_aggregate(group, scores_by_seed, label, errors):
    if not isinstance(group, dict):
        errors.append(f"{label} missing or invalid validation aggregate")
        return []
    verified = set(scores_by_seed)
    expected_keys = {str(seed) for seed in PRIMARY_SEEDS}
    for metric in REPORT_METRICS:
        field = f"{label} validation {metric}"
        entry = group.get(metric)
        per_seed = entry.get("per_seed") if isinstance(entry, dict) else None
        if not isinstance(per_seed, dict):
            errors.append(f"{field} is missing per_seed scores")
            verified.clear()
            continue
        if set(per_seed) != expected_keys:
            errors.append(f"{field} per_seed keys {list(per_seed)}, expected {sorted(expected_keys)}")

        values = []
        for seed, metrics in scores_by_seed.items():
            source, reported = metrics.get(metric), per_seed.get(str(seed))
            lower = -1 if metric == "mcc" else 0
            if any(type(v) not in (int, float) or not lower <= v <= 1 for v in (source, reported)):
                errors.append(f"{field} missing or invalid score for seed {seed}")
                verified.discard(seed)
            elif not close(reported, source, f"{field} seed {seed}", errors):
                verified.discard(seed)
            else:
                values.append(source)

        if len(values) == len(PRIMARY_SEEDS) and set(per_seed) == expected_keys:
            for stat, expected in (("mean", statistics.mean(values)), ("sd", statistics.stdev(values))):
                value = entry.get(stat)
                if type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max:
                    close(value, expected, f"{field} {stat}", errors)
                else:
                    errors.append(f"{field} missing or invalid {stat}")
    return sorted(verified)


def close(actual: float, expected: float, label: str, errors: list[str]) -> bool:
    if math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
        return True
    errors.append(f"{label}: {actual!r} != {expected!r}")
    return False


def check_paws_coverage(paws, errors: list[str], *, verify_archive=True) -> list[dict]:
    methods = ("full", "lora_r8")
    by_name = {f"{m}-e12-seed{s}": [] for m in methods for s in PRIMARY_SEEDS}
    initial_errors = len(errors)
    if not isinstance(paws, dict):
        paws = {}
    if paws.get("status") != "COMPLETE" or paws.get("missing_runs") or paws.get("failed_runs"):
        errors.append("PAWS analysis reports incomplete results")
    if paws.get("test_rows") != 8000:
        errors.append("PAWS analysis test row count differs from 8000")
    records = paws.get("records")
    if not isinstance(records, list):
        errors.append("missing or invalid PAWS analysis records")
        records = []
    for record in records:
        name = record.get("name") if isinstance(record, dict) else None
        if isinstance(name, str) and name in by_name:
            by_name[name].append(record)
        else:
            errors.append(f"unexpected PAWS analysis run: {name!r}")
    if verify_archive:
        locks = index_runs(read_artifact("evidence/stress/locked_model_selection.json", errors),
                           "run", by_name, "PAWS checkpoint lock", errors)
        expected_files = {f"{name}-summary.json" for name in by_name}
        for path in sorted((ROOT / "evidence/stress").glob("*-summary.json")):
            if path.name not in expected_files:
                errors.append(f"unexpected PAWS stress summary: {path.name}")
    matrix_ok = len(errors) == initial_errors

    groups = []
    for method in methods:
        scores = {}
        for seed in PRIMARY_SEEDS:
            name = f"{method}-e12-seed{seed}"
            matches = by_name[name]
            if len(matches) != 1:
                problem = "duplicate" if matches else "missing"
                errors.append(f"{problem} PAWS analysis run: {name}")
                continue
            record = matches[0]
            run_errors = len(errors)
            archived = None
            if verify_archive:
                summary = read_artifact(f"evidence/stress/{name}-summary.json", errors)
                if not isinstance(summary, dict):
                    errors.append(f"missing or invalid PAWS stress summary: {name}")
                    continue
                if (summary.get("run"), summary.get("method"), summary.get("seed")) != (name, method, seed):
                    errors.append(f"PAWS stress summary run identity differs: {name}")
                if summary.get("split") != "PAWS-Wiki labeled_final public test" or summary.get("rows") != 8000:
                    errors.append(f"PAWS stress summary test split or row count differs: {name}")
                if summary.get("status") != "COMPLETE" or summary.get("no_paws_training") is not True:
                    errors.append(f"PAWS stress summary incomplete or training exclusion missing: {name}")
                source = read_artifact(f"evidence/runs/{name}/summary.json", errors)
                lock = locks.get(name, {})
                digest = source.get("best_checkpoint_sha256") if isinstance(source, dict) else None
                if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                        or (lock.get("method"), lock.get("seed")) != (method, seed)
                        or any(item.get("checkpoint_sha256") != digest or
                               item.get("selected_mrpc_dev_epoch") != source.get("selected_epoch")
                               for item in (lock, summary))):
                    errors.append(f"{name} PAWS checkpoint lock disagrees with MRPC selection")
                archived = summary.get("metrics")
                if not isinstance(archived, dict):
                    errors.append(f"missing PAWS stress summary metrics: {name}")
                    continue
            checks = record.get("checks")
            if (not isinstance(checks, dict) or checks.get("rows") != 8000
                    or checks.get("expected_rows") != 8000 or checks.get("no_training_declared") is not True
                    or checks.get("checkpoint_locked_selection") is not True):
                errors.append(f"incomplete PAWS analysis checks: {name}")
            reported = record.get("metrics")
            if not isinstance(reported, dict):
                errors.append(f"missing PAWS metrics: {name}")
                continue
            check_counts(reported, PAWS_SUPPORT, f"{name} PAWS", errors)
            if record.get("passed") is not True or reported.get("n") != 8000:
                errors.append(f"PAWS analysis run did not pass or test row count differs: {name}")
            for metric in REPORT_METRICS:
                actual = reported.get(metric)
                values = (actual,) if archived is None else (actual, archived.get(metric))
                lower = -1 if metric == "mcc" else 0
                if any(type(x) not in (int, float) or not lower <= x <= 1 for x in values):
                    errors.append(f"invalid PAWS {metric}: {name}")
                elif archived is not None:
                    close(actual, archived[metric], f"{name} PAWS {metric} (analysis vs summary)", errors)
            if len(errors) == run_errors:
                scores[seed] = (archived if archived is not None else reported)["balanced_accuracy"]

        complete = matrix_ok and len(scores) == len(PRIMARY_SEEDS)
        if complete and verify_archive:
            headline = {"full": 0.5003029092806132, "lora_r8": 0.5009418400666029}[method]
            complete = close(statistics.mean(scores.values()), headline, f"{method} PAWS mean balanced accuracy", errors)
        groups.append({
            "dataset": "PAWS-Wiki", "split": "test", "method": method, "epochs": 12,
            "verified_seeds": list(scores), "status": "COMPLETE" if complete else "INCOMPLETE",
        })
    return groups


def read_artifact(relative, errors):
    try:
        return load(relative)
    except (OSError, ValueError) as exc:
        errors.append(f"cannot read {relative}: {exc}")
        return None


def index_runs(rows, field, expected, label, errors):
    """Only unique expected names can contribute a run to a report group."""
    if not isinstance(rows, list):
        errors.append(f"missing or invalid {label}")
        return {}
    index = {}
    for row in rows:
        name = row.get(field) if isinstance(row, dict) else None
        if not isinstance(name, str) or name not in expected:
            errors.append(f"unexpected {label} run: {name!r}")
        elif name in index:
            errors.append(f"duplicate {label} run: {name}")
            index[name] = None
        else:
            index[name] = row
    for name in sorted(expected.keys() - index.keys()):
        errors.append(f"missing {label} run: {name}")
    return {name: row for name, row in index.items() if row is not None}


def check_run(name, config, record, summary, errors):
    method, epochs, seed, kind = config
    identity = ("method", "epochs", "seed")
    embedded = record.get("summary")
    if not isinstance(embedded, dict):
        errors.append(f"missing analysis run summary: {name}")
        return False
    before = len(errors)
    for label, row in (("record", record), ("embedded summary", embedded), ("summary", summary)):
        if tuple(row.get(k) for k in identity) != (method, epochs, seed):
            errors.append(f"{name} {label} has a different method, epoch budget or seed")
    if record.get("kind") != kind or record.get("valid") is not True:
        errors.append(f"{name} analysis run has the wrong kind or is invalid")
    if any(row.get("status") != "COMPLETE" for row in (summary, embedded)):
        errors.append(f"incomplete run: {name}")
    if summary.get("correct_tokenizer_guard_passed") is not True or summary.get("test_evaluated") is not False:
        errors.append(f"{name} tokenizer guard or MRPC test exclusion failed")
    expected_epochs = list(range(1, epochs + 1))
    selection = record.get("selection_check")
    if not isinstance(selection, dict) or selection.get("history_epochs") != expected_epochs:
        errors.append(f"{name} incomplete or incorrect epoch history (expected 1 through {epochs})")
    elif (selection.get("matches") is not True
          or selection.get("selected_epoch_reported") != summary.get("selected_epoch")
          or selection.get("selected_epoch_recomputed") != summary.get("selected_epoch")):
        errors.append(f"{name} selection audit disagrees with selected epoch")
    if (type(summary.get("selected_epoch")) is not int or summary.get("selected_epoch") not in expected_epochs
            or embedded.get("selected_epoch") != summary.get("selected_epoch")):
        errors.append(f"{name} invalid or inconsistent selected epoch")
    return len(errors) == before


def check_mrpc_splits(name, record, summary, errors):
    splits = {}
    for split, field in (("train", "selected_model_training_metrics"),
                         ("internal_dev", "selected_internal_dev"), ("validation", "metrics")):
        reported = record.get("metrics") if split == "validation" else record["summary"].get(field)
        archived = summary.get(field)
        before = len(errors)
        if split == "validation":
            if summary.get("validation_rows") != 408 or not isinstance(reported, dict) or reported.get("n") != 408:
                errors.append(f"{name} validation split requires 408 rows")
        if not isinstance(reported, dict) or not isinstance(archived, dict):
            errors.append(f"{name} missing {split} metrics")
            continue
        if split == "validation":
            check_counts(reported, MRPC_SUPPORT, f"{name} validation", errors)
        for metric in ("binary_f1", "accuracy"):
            left, right = reported.get(metric), archived.get(metric)
            if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in (left, right)):
                errors.append(f"{name} missing or invalid {split} {metric}")
            else:
                close(left, right, f"{name} {split} {metric}", errors)
        if len(errors) == before:
            splits[split] = reported
    return splits


def check_selection(name, history, summary, errors):
    """Replay the protocol tie-breaks using internal dev only."""
    for row in history:
        dev = row.get("dev")
        if not isinstance(dev, dict) or any(
                type(dev.get(k)) not in (int, float) or not 0 <= dev[k] <= 1
                for k in ("binary_f1", "accuracy")):
            errors.append(f"{name} invalid dev scores at epoch {row['epoch']}")
            return False
    best = max(history, key=lambda r: (r["dev"]["binary_f1"], r["dev"]["accuracy"], -r["epoch"]))
    if summary.get("selected_epoch") != best["epoch"] or summary.get("selected_internal_dev") != best["dev"]:
        errors.append(f"{name} selected checkpoint differs from dev winner at epoch {best['epoch']}")
        return False
    return True


def check_mrpc_coverage(analysis, errors, *, verify_archive):
    expected = {f"{m}-e{e}-seed{s}": (m, e, s, "primary")
                for m in PRIMARY_METHODS for e in PRIMARY_EPOCHS for s in PRIMARY_SEEDS}
    expected.update({
        "lora_r2-e12-seed42": ("lora_r2", 12, 42, "diagnostic"),
        "lora_r16-e12-seed42": ("lora_r16", 12, 42, "diagnostic"),
        "lora_r8-e4-seed42-repeat": ("lora_r8", 4, 42, "repeat"),
    })
    progress_by_run = {}
    if verify_archive:
        progress = read_artifact("evidence/suite_progress.json", errors)
        progress_by_run = index_runs(progress, "run", expected, "suite progress", errors)
    records = index_runs(analysis.get("records"), "name", expected, "analysis", errors)
    sources = {}
    summary_count = 0
    for name, config in expected.items():
        record = records.get(name)
        summary = record.get("summary") if record is not None else None
        if verify_archive:
            summary = read_artifact(f"evidence/runs/{name}/summary.json", errors)
            if not isinstance(summary, dict):
                errors.append(f"missing or invalid run summary: {name}")
                continue
            summary_count += 1
            if name not in progress_by_run:
                continue
            if progress_by_run[name].get("status") != "COMPLETE":
                errors.append(f"incomplete suite progress: {name}")
                continue
            history = read_artifact(f"evidence/runs/{name}/history.json", errors)
            epochs = config[1]
            if (not isinstance(history, list) or len(history) != epochs or
                    [r.get("epoch") for r in history if isinstance(r, dict)] != list(range(1, epochs + 1))):
                errors.append(f"{name} incomplete or incorrect epoch history (expected 1 through {epochs})")
                continue
            if not check_selection(name, history, summary, errors):
                continue
        if record is None:
            continue
        if check_run(name, config, record, summary, errors) and config[3] == "primary":
            sources[config[:3]] = check_mrpc_splits(name, record, summary, errors)

    if analysis.get("analysis_status") != "COMPLETE" or analysis.get("missing_runs") or analysis.get("problems"):
        errors.append("analysis declares incomplete results")
    repeat = analysis.get("repeat_consistency")
    if not isinstance(repeat, dict) or repeat.get("status") != "PASS":
        errors.append("analysis reports an incomplete deterministic repeat")
    if analysis.get("expected_runs") != len(expected) or analysis.get("found_runs") != len(records):
        errors.append("analysis run counts disagree with the verified matrix")

    aggregates = analysis.get("aggregates_complete_three_seed_only")
    if not isinstance(aggregates, dict):
        errors.append("missing or invalid MRPC validation aggregates")
        aggregates = {}
    extra = aggregates.keys() - {f"{m}-e{e}" for m in PRIMARY_METHODS for e in PRIMARY_EPOCHS}
    if extra:
        errors.append(f"unexpected MRPC validation aggregates: {sorted(extra)}")
    headlines = {"full-e12": 0.9081034721173129, "lora_r8-e12": 0.9073889667558408}
    matrix = []
    valid_scores = {}
    # The report groups valid primary records by their metadata, independently of their names.
    rows = analysis.get("records")
    if not isinstance(rows, list):
        rows = []
    primary = [r for r in rows if isinstance(r, dict) and r.get("valid") and r.get("kind") == "primary"]
    for method in PRIMARY_METHODS:
        for epochs in PRIMARY_EPOCHS:
            label = f"{method}-e{epochs}"
            assigned = [r.get("seed") for r in primary if r.get("method") == method and r.get("epochs") == epochs]
            group_ok = len(assigned) == len(PRIMARY_SEEDS) and all(assigned.count(s) == 1 for s in PRIMARY_SEEDS)
            if not group_ok:
                errors.append(f"{label} primary analysis seeds {assigned}, expected one each of {PRIMARY_SEEDS}")
            for split in ("train", "internal_dev", "validation"):
                scores = {seed: sources[method, epochs, seed][split] for seed in PRIMARY_SEEDS
                          if assigned.count(seed) == 1 and split in sources.get((method, epochs, seed), {})}
                verified = list(scores)
                before = len(errors)
                if split == "validation":
                    valid_scores[method, epochs] = scores
                    verified = check_validation_aggregate(aggregates.get(label), scores, label, errors)
                    if verify_archive and label in headlines and group_ok and len(verified) == len(PRIMARY_SEEDS):
                        close(statistics.mean(s["binary_f1"] for s in scores.values()),
                              headlines[label], f"{label} headline F1", errors)
                complete = group_ok and len(verified) == len(PRIMARY_SEEDS) and len(errors) == before
                matrix.append({"dataset": "MRPC", "split": split, "method": method, "epochs": epochs,
                               "verified_seeds": verified, "status": "COMPLETE" if complete else "INCOMPLETE"})
    pairs = check_paired_coverage(analysis.get("paired_seed_bootstrap_conditional"), valid_scores, errors)
    return matrix, pairs, len(progress_by_run), summary_count


def check_report_coverage(analysis, errors, *, verify_archive):
    """Check the supplied analysis. The public audit also verifies the frozen archive."""
    mrpc, pairs, run_count, summary_count = check_mrpc_coverage(analysis, errors, verify_archive=verify_archive)
    paws = check_paws_coverage(analysis.get("paws"), errors, verify_archive=verify_archive)
    coverage = {"status": "INCOMPLETE" if errors else "COMPLETE", "expected_seeds": list(PRIMARY_SEEDS),
                "matrix": mrpc + paws, "paired_f1": pairs}
    if not verify_archive:
        return coverage, {}
    checks = {
        "run_matrix": run_count,
        "run_summaries": summary_count,
        "stress_summaries": sum(len(row["verified_seeds"]) for row in paws),
        "headline_metrics_recomputed": sum(
            row["status"] == "COMPLETE" for row in mrpc + paws
            if row["split"] in ("validation", "test") and row["epochs"] == 12
            and row["method"] in ("full", "lora_r8")
        ),
    }
    return coverage, checks


def main() -> int:
    errors: list[str] = []
    analysis = read_artifact("reports/analysis.json", errors)
    if not isinstance(analysis, dict):
        errors.append("missing or invalid report analysis")
        analysis = {}
    coverage, checks = check_report_coverage(analysis, errors, verify_archive=True)

    for path in ROOT.rglob("*"):
        if not path.is_file() or path.name in {"SHA256SUMS", Path(__file__).name}:
            continue
        relative = path.relative_to(ROOT).as_posix()
        lower = path.name.lower()
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or "predictions.jsonl" in lower:
            errors.append(f"forbidden artifact included: {relative}")
        if path.stat().st_size > 5 * 1024 * 1024:
            errors.append(f"unexpected file over 5 MiB: {relative}")
        if path.suffix.lower() in {".md", ".py", ".json", ".jsonl", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            for line_number, line in enumerate(text.splitlines(), 1):
                if ABSOLUTE_PATH.search(line):
                    errors.append(f"local absolute path in {relative}:{line_number}")

    for path in ROOT.rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        for match in LOCAL_LINK.finditer(text):
            target = match.group(1) or match.group(2)
            target = target.strip().split("#", 1)[0]
            if not target or "://" in target or target.startswith("mailto:") or "@" in target:
                continue
            if not (path.parent / target).resolve().exists():
                errors.append(f"broken local link in {path.relative_to(ROOT)}: {target}")

    status = "PASS" if not errors else "FAIL"
    print(json.dumps({
        "status": status,
        "checks": {
            **checks,
            "publication_exclusions_checked": True,
            "local_paths_checked": True,
            "local_markdown_links_checked": True,
        },
        "coverage": coverage,
        "errors": errors,
        "scope": "Included aggregate evidence only; no raw-prediction audit, model loading, or retraining.",
    }, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())

