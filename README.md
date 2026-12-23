# LoRA robustness after a tokenizer correction

This repository is an auditable research artifact for one bounded study: after
correcting the RoBERTa input pipeline, how do training budget and
parameterization affect MRPC performance and zero-shot behavior on PAWS-Wiki?

The [English method-to-implementation note](method_note_en.md) identifies the
LoRA update, adapted projections, data split, and differences from the authors'
MRPC script. It also explains why the results are a bounded reproduction and
extension rather than a numerical replication of every paper result.

[Public evidence audit](https://github.com/Zhi-Chao-PAN/lora-robustness-reproduction/actions/workflows/public-audit.yml) checks the published file hashes, aggregate evidence, and two post-release single-run replay records on every push. It does not train in CI. The first [source replay](PUBLIC_SOURCE_REPLAY_2026-09-23.md) used retained, hash-verified assets; the later [upstream-fetch replay](PUBLIC_UPSTREAM_REPLAY_2026-09-23.md) ran from a new asset directory using the pinned public download script. Both were AI-agent runs on the same machine, and both matched the archived `lora_r8` seed-42 run on all 24 non-timing summary fields.

The study covers an 18-run primary matrix (classification head, full fine
tuning, and query/value LoRA-r8; 4 and 12 epochs; seeds 42, 123, and 456), two
single-seed rank diagnostics, and one deterministic repeat. It is a controlled
method study and exploratory extension. It does **not** reproduce every result
in the LoRA paper.

## Main result and boundary

At 12 epochs, mean MRPC F1 was 0.9074 for LoRA-r8 and 0.9081 for full fine
tuning. That small difference is descriptive and is not evidence of statistical
equivalence or universal parity. On PAWS-Wiki, the same frozen model selections
had mean balanced accuracy of 0.5009 and 0.5003, respectively. Both were near
the constant-classifier baseline of 0.5 and almost always predicted the positive
class. The ordinary MRPC result therefore did not transfer to reliable word
order discrimination in this stress test.

MRPC's public validation labels had already been observed before the corrected
extensions were run. All corrected MRPC comparisons are consequently reported
as exploratory. There are three training seeds, one internal split, one backbone,
fixed method-specific learning rates, and one out-of-distribution stress set.

The earlier v3 pipeline instantiated a tokenizer backend with zero BPE merges;
all 4,076 MRPC rows disagreed with the pinned `tokenizer.json`. The normal-model
interpretation of those runs was withdrawn. The corrected pipeline checks every
cached row against the raw tokenizer asset. See [CORRECTION.md](CORRECTION.md).

This work was implemented, executed, and analyzed with AI assistance. The
artifact does not claim unaided personal authorship or prove any individual's
independent mastery.

## Quick audit (no downloads, training, GPU, or third-party packages)

From the root of a clean checkout, run the same command as CI. It uses a POSIX
shell, Python 3, and either `sha256sum` or `shasum` with `--strict` support.

```bash
sh audit_public.sh
```

The command checks the files listed in `SHA256SUMS` first, then runs the three
offline audits. It stops on the first failure and exits zero only when all four
checks pass.

`python3 verify_public_bundle.py` prints the report's coverage matrix as JSON.
Each group requires one primary run per seed (42, 123, 456).

| Dataset and split | Methods | Epoch budgets | What is checked |
|---|---|---|---|
| MRPC train and internal development | head, full, LoRA-r8 | 4, 12 | Each run's train and development scores against the corresponding fields in its archived summary |
| MRPC official validation | head, full, LoRA-r8 | 4, 12 | 408 rows per run, six per-seed metrics, their means and sample standard deviations |
| PAWS-Wiki public test | full, LoRA-r8 | 12 | Six metrics per run against the named 8,000-row test summaries and both balanced-accuracy means |

The audit replays checkpoint selection for all 21 runs, including the two rank
diagnostics and the deterministic repeat. It ranks internal development scores
by F1, then accuracy, then earliest epoch. For the six stress runs, the MRPC
winner, frozen selection record and PAWS summary must agree on the checkpoint
digest and epoch.

For the 18 primary validation results and six stress results, the audit rebuilds
all six metrics from integer confusion matrices. It checks the class counts
(129 negative and 279 positive on MRPC, 4,464 and 3,536 on PAWS). It also checks
the observed same-seed differences for all nine MRPC comparisons across six
metrics and three seeds. The published bootstrap intervals require row-level
predictions to recompute. A missing epoch, duplicate seed or mismatched split
makes coverage `INCOMPLETE` and the command exits nonzero. The affected groups
list their verified seeds. No scores are imputed.

The same verifier checks the corrected-tokenizer guards, publication
exclusions, local paths, and Markdown links. `verify_public_source_replay.py` and
`verify_public_upstream_replay.py` check the published single-run replay records
against the archived summary, their audits, and frozen source hashes. The
upstream-fetch check compares the recorded download to the fixed asset manifest
and log. These checks establish consistency within the archive. Authenticating
the original transfer would require evidence beyond the local log. An independent
training run requires the upstream data, weights, and environment described
under **Full rerun**.

The detailed report is [reports/研究分析报告.md](reports/研究分析报告.md). JSON values
used to generate it are in [reports/analysis.json](reports/analysis.json), and
the per-run aggregate records are under `evidence/`. The exact scope of
publication-time source and input checks is in [REPRODUCTION_QA.md](REPRODUCTION_QA.md).

### How much does one training seed change the comparison?

After the quick audit, run the comparison from any clean checkout. It uses only
the Python standard library. The first command prints Markdown. The second
creates a new JSON file and refuses to overwrite an existing file.

```bash
python3 -B compare_public.py
python3 -B compare_public.py --format json --out replay-comparison.json
```

The tool checks report coverage before writing anything. It derives each score
from the published counts and subtracts the right method or budget from the
left for the same seed. The four- and twelve-epoch schedules are separate runs.
Dropping one matched seed at a time gives three two-seed means.

| MRPC validation F1 | Mean difference | Lowest two-seed mean | Highest two-seed mean |
|---|---:|---:|---:|
| LoRA-r8 minus full, 12 epochs | −0.000715 | −0.001699 | +0.001015 |
| LoRA-r8, 12 minus 4 epochs | +0.017748 | +0.013519 | +0.020311 |

The first comparison changes sign depending on which seed is omitted. The
second stays positive for these three omissions. These ranges describe
sensitivity to the available seeds. They cannot establish equivalence or
supply a confidence interval. The PAWS table shows why balanced accuracy
matters here. Across six runs, 99.5750% to 99.9125% of predictions were positive.

JSON includes the input analysis SHA-256, seed IDs, counts in
`[[TN, FP], [FN, TP]]` order and seven scores per run (the six audited metrics
plus predicted positive rate). Each comparison contains the two method means,
the paired mean difference, sample SD of differences, differences by seed and
means keyed by omitted seed. The source digest identifies the analysis bytes.
Use `sh audit_public.sh` to verify the full file manifest and replay records.

### Test the audit commands on CPU

```bash
python3 -B -m unittest discover -s tests -v
```

The command tests use tiny synthetic files to check success and verify that a
bad checksum or failing audit stops the sequence. The PAWS tests use temporary
copies of the published summaries and analysis. Reordering the six records
should pass. Swapping balanced accuracy between two seeds should fail and
identify both runs, even though the method mean stays the same. These synthetic
changes test the verifier and produce no new experimental measurements.

## Full rerun

The original pinned environment used Python 3.12, CUDA/BF16, one RTX 4060
Laptop GPU, and the exact versions in `requirements-lock.txt`. Later package or
GPU versions may not be bitwise deterministic. A full run downloads about
500 MB of pretrained model assets plus datasets, then creates substantially
larger runtime checkpoints and predictions.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt

.venv/bin/python prepare_assets.py --asset-dir ./assets
.venv/bin/python prepare_paws_mirror.py --out ./paws-data
.venv/bin/python audit_tokenization.py --asset-dir ./assets --out ./replay-tokenization-audit.json
.venv/bin/python check_implementation.py --asset-dir ./assets --out ./replay-implementation-checks.json

.venv/bin/python run_suite.py \
  --asset-dir ./assets \
  --out-root ./runtime-replay \
  --export-dir ./experiments-replay

.venv/bin/python verify_cache.py \
  --asset-dir ./assets \
  --cache-dir ./runtime-replay/cache \
  --out ./replay-cache-verification.json

.venv/bin/python audit_stress_input.py \
  --asset-dir ./assets \
  --paws-dir ./paws-data \
  --out ./replay-stress-input-audit.json

.venv/bin/python evaluate_stress.py \
  --asset-dir ./assets \
  --paws-dir ./paws-data \
  --run-root ./runtime-replay/runs \
  --out-root ./experiments-replay/stress

.venv/bin/python analyze_results.py \
  --asset-dir ./assets \
  --runtime-root ./runtime-replay \
  --results-dir ./experiments-replay/results \
  --paws-dir ./paws-data \
  --out ./analysis-replay

.venv/bin/python make_report.py \
  --analysis ./analysis-replay/analysis.json \
  --out ./analysis-replay/report.md
```

The renderer checks the supplied analysis for run, seed, split, and paired
comparison coverage before creating a final report. The output path must
be new. For an analysis marked `INCOMPLETE`, use `--allow-incomplete` and a
new filename to save a labeled progress report. Use `sh audit_public.sh` to
check the published archive against its frozen evidence and headline values.

Use new output directories as shown. `run_suite.py` refuses an existing runtime
or export directory and checks the frozen source and asset hashes before
training. Four-epoch and twelve-epoch runs have separately defined schedules;
the first four epochs of a twelve-epoch run are not the four-epoch experiment.
PAWS is evaluated only after MRPC internal-development checkpoint selection and
is not used for training, epoch selection, or threshold tuning.

## Repository contents

- `protocol.json`, `pre_training_manifest.json`, and `asset_manifest.json`
  freeze the protocol, source, upstream revisions, and expected asset hashes.
- `run_experiment.py` and `run_suite.py` implement the training matrix.
- `audit_*.py`, `verify_cache.py`, and `check_implementation.py` check the input
  and LoRA implementation.
- `analyze_results.py` and `make_report.py` rebuild the full analysis after a
  rerun with predictions and runtime checkpoints present.
- `evidence/` contains aggregate, non-textual result records only.
- `reports/` contains the public analysis JSON, report, and figures.
- `vendor/loralib/` is a pinned MIT-licensed upstream snapshot.

## Data, weights, and licensing

Raw MRPC/PAWS records, tokenized caches, predictions, pretrained assets, and
trained weights are deliberately absent. This avoids redistributing data and
model artifacts whose permissions or downstream terms require separate review.
The scripts download pinned assets from their upstream locations and verify the
recorded hashes. Access remains subject to each upstream provider's current
terms and availability.

The vendored Microsoft LoRA library retains its MIT license in
`vendor/LICENSE.md`. PAWS's upstream notice is preserved in `PAWS-LICENSE.txt`.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for provenance. No license
has been selected for the original study code and reports, so no permission to
reuse those original portions is granted by this repository until the rights
holder adds an explicit project license.

