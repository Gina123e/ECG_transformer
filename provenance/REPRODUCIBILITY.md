# GitHub layout and reproducibility audit — 2026-12-08

Authoritative project: `/work/11260/jiafeng24/ML.course/transformer.EEG`.
GitHub destination: `https://github.com/Gina123e/ECG_transformer`.
This audit prepares files and Git configuration; it does not publish or retrain models.

## Repository organization

Existing task directories are the canonical structure. They are deliberately not renamed:
frozen manifests, historical command lines and source snapshots refer to their original paths.
This avoids duplicate runnable copies and preserves the chain from method to experiment to result.

| Task | Code / entry | Configuration / input identity | Results / evidence |
|---|---|---|---|
| 01 Data checks, normalization and NPZ export | `1_data_check/`, shared `scripts/normalization/` | `data/manifests/`, source audit in `1_data_check/normalization_input_audit/` | audit JSON, checksums, logs and signal figures in `1_data_check/` |
| 02 Historical token-scale experiments | `2_transformer_implementation/` | each run's frozen config/source | per-run histories and reports; legacy entry |
| 03 Main model and architectures | `model/train.py`, `model/train.slurm` | `model/configs/`, `model/registry.yaml` | `model/runs/`, `model/reports/`, `model/logs/` |
| 04 Hyperparameter search | `hypersearch_bench/` | frozen campaigns and protocols | campaign archives, tables and logs; 43-run V2 collection |
| 05 Matched baselines and statistics | `baseline_bench/benchmark.py`, `benchmark.slurm` | `baseline_bench/protocols/` | `comparisons/`, confidence intervals and plots |
| 06 Controlled module ablations | `hypo1_ablation/reproduce.py`, `reproduce.sh` | frozen bundle and selected runs | `hypo1_ablation/provenance/`, results and figures |
| 07 Attribution / Grad-CAM analyses | `hypo1_ablation/attribution_overlap/`, `gradcam/` | each analysis run's manifest | run-specific arrays, numerical checks, reports and figures |
| 08 Subgroup/error analysis | `subgroup_analysis/analyze.py`, `run_analysis.slurm` | frozen cohorts, metadata and cached predictions | `results/`, `figures/`, `REPORT.md`, logs |
| 09 Legacy experiment provenance | `models/`, `3_benchmarking/`, `provenance/legacy_*` | historical source/config snapshots | preserved histories; not the current training interface |
| Shared validation / environment | `tests/`, `.github/workflows/`, `requirements.txt`, `pyproject.toml` | `requirements.lock`, `provenance/ENVIRONMENT.md` | this audit and timestamped logs |

The Mac workspace also has a convenience `IG/` front end and a
`transformer_eeg_normalization/` mirror, plus `hypo1_ablation/attention/`. The remote
inventory confirmed those three are absent from the
specified TACC folder; remote data preparation uses `scripts/normalization/`.
The remote cross-institution IG run is preserved under
`hypo1_ablation/attribution_overlap/runs/main_v2_cross_institution_correct_v1/`,
including its frozen analyzer; it does not require a remote `IG/` wrapper to
preserve its evidence. Internal patch-IG convenience analyses in the local `IG/`
folder are additional local evidence. Unrelated coursework in the Mac workspace
is excluded by `.gitignore`.

## What is reproducible

**A test pass is scoped evidence, not proof of a fresh end-to-end training run.**
Git includes code, configurations, protocols, small/medium reports, figures and
historical metadata. Waveforms, model weights, prediction arrays and large archives
remain in the owner-controlled artifact store and are ignored, not deleted.
A clone cannot compute artifact-dependent results until those inputs are restored.
See `data/README.md` and `provenance/artifact_manifest.json` for exact data identities.

| Subtask | Current conclusion | Remaining requirement |
|---|---|---|
| Normalization / export | 25 synthetic tests passed on the remote reference environment; original data decisions and manifests recorded | Raw waveform stores, official manifests, repair/quarantine records; legacy Slurm site paths require editing or direct portable CLI use |
| Token-scale historical models | Histories/config/source evidence retained | Mean/CLS runs must use their matching frozen source; checkpoints and normalized data required for reevaluation; legacy site wrapper |
| Main model / alternatives | Complete CPU runtime/trainer suite passed: 129 tests, zero skips | Restore data and weights for prediction, allocated GPU for training; no fresh training performed by this audit |
| Hyperparameter search | Checkpoint-free report reproduction passed; 1,153 V2 metadata hashes and 43 histories verified | A new search requires data/GPU and will produce a new record; replaying saved tables is not a new search |
| Baseline benchmark | Stored protocols/results auditable; current and historical protocols kept separate | Full metrics/CI replay requires matched prediction caches and selected checkpoint hashes; interrupted historical runs remain incomplete |
| Full V2 + three module ablations | Frozen bundle verified; seven CPU architecture tests passed in this audit | Restore external data for new training/inference; old bundle remains byte-for-byte unchanged |
| Attribution overlap | 26 analytic/numerical tests passed in this audit | Fresh IG/occlusion requires waveforms, checkpoints and compute; preserved arrays permit report-level reproduction |
| Attention (local-only supplement) | 110 local completed-run files verified | Absent from the specified remote folder; not deployed or claimed as a remote subtask |
| Full-model/cross-institution input IG and Grad-CAM | Run manifests and archived output sizes examined | Size/existence checks alone are not full hash verification or a new inference run; restored arrays/data and per-task commands required |
| Subgroups | Exact cohort joins/preflight passed; all 30 saved output hashes checked | Full bootstrap replay needs frozen metadata and prediction caches; XLSX presentation exporter additionally needs Node tooling |

The observed split is PTB-XL official folds 1–8/9/10, 14,204/1,787/1,798
four-class records. Normalization is fitted on the original training population
before four-class filtering. Primary external cohorts are Chapman–Shaoxing 8,795
and Georgia 8,486. Keep the 8,544-record Georgia sensitivity set separate.
Class order is Normal/CD/STTC/HYP. Test cohorts were observed during development;
they are not described as untouched final holdouts.

## Environment and runnable checks

Use Python 3.11 for the recorded Linux reference. Full Python dependencies and
non-Python requirements are in [ENVIRONMENT.md](ENVIRONMENT.md).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

Alternatively, create a separate Python 3.11 environment for the recorded CUDA
12.6 variant and install both lists together (not sequentially into the general
environment above):

```bash
python -m pip install -r requirements.txt -r requirements.lock
python -m pip install --no-deps -e .
```

Run checks with the chosen environment:

```bash
# Portable audit: one CPU, no GPU, saved command/environment/hashes and status.
ECG_PYTHON=python bash provenance/audit_repository.sh --checks
# Add CPU runtime/trainer and normalization fixtures (still no model training):
ECG_PYTHON=python bash provenance/audit_repository.sh --checks runtime

# Full synthetic model/trainer tests. This is CPU computation, no ECG training.
ECG_PYTHON=python bash tests/validate.slurm

# Normalization synthetic fixtures, from the remote/GitHub structure.
PYTHONPATH=scripts/normalization python -m unittest discover \
  -s scripts/normalization -p test_normalize_ecg.py -v

# Rebuild historical D256/W2 tables (36 configurations, 42 training runs).
# This reads saved metadata, without waveform data or model fitting.
PYTHON_BIN=python bash hypersearch_bench/benchmark.slurm \
  --output-dir /tmp/ecg-hypersearch-reproduction

# Verify the separate completed V2 archive: 43 histories and metadata hashes.
PYTHON_BIN=python bash hypersearch_bench/reproduce_v2_43.slurm verify --checkpoints none

# Require true weight payloads during artifact tests; missing weights must fail.
ECG_ARTIFACT_TESTS=1 python -m unittest discover -s tests \
  -p test_v2_training_archive.py -v

HYPO1_PYTHON=python bash hypo1_ablation/reproduce.sh verify
HYPO1_PYTHON=python bash hypo1_ablation/reproduce.sh test
HYPO1_PYTHON=python bash hypo1_ablation/attribution_overlap/run.slurm \
  test --device cpu --threads 1
PYTHON_BIN=python bash subgroup_analysis/run_analysis.slurm --validate-only
```

The V2 archive method and replay modes are documented in
[`hypersearch_bench/campaigns/main_v2_valf1_43_runs/README.md`](../hypersearch_bench/campaigns/main_v2_valf1_43_runs/README.md).

Cluster execution of the audit can use `sbatch --account=YOUR_ACCOUNT
--partition=YOUR_CPU_PARTITION provenance/audit_repository.sh --checks` with
`ECG_PROJECT_ROOT` and `ECG_PYTHON` exported. Do not run model training on login
nodes. Existing training wrappers document their GPU, account and partition
requirements. Legacy wrappers containing fixed site paths are historical records;
review their variables before submitting at another site. Ordinary metadata CI
explicitly skips Torch and absent-checkpoint tests; the artifact-required mode
fails on missing checkpoint payloads instead of silently passing.

## Changes and validation records

- Expanded `requirements.txt` to the direct dependencies actually used by ECG
  code; kept the original CUDA lock and environment package record.
- Added SciPy to package runtime metadata and Pillow/ReportLab to plotting extras.
- Expanded Git ignore rules to exclude original waveform stores, checkpoints,
  array payloads, archives, caches and unrelated coursework. Files remain on disk.
- Fixed `test_v2_training_archive.py` for a checkpoint-free GitHub checkout;
  `ECG_ARTIFACT_TESTS=1` still enforces payload availability.
- CI checks metadata discovery and archive metadata integrity without pretending
  it has run GPU experiments.
- Fixed `subgroup_analysis/run_analysis.slurm` root resolution:
  explicit `ECG_PROJECT_ROOT`, then valid `SLURM_SUBMIT_DIR`, then script location.
  Original production manifest/hash records remain unchanged, so the old wrapper
  hash refers to the actual historic source, not this portability fix.
- Existing core ablation files, model architectures, training code, frozen
  configurations, checkpoint selections and result payloads were not rewritten.

Detailed local validation: `provenance/logs/github_analysis_validation_20261208.log`:
270 frozen bundle files + 55 request hashes, 7 model tests, 26 IG tests,
subgroup exact-join preflight and Slurm root handling passed. An additional 110
attention files were checked locally, but that local-only task is absent remotely.
`github_existing_artifacts_retry_20261209T020843Z.log`: 129 tests, 41 Torch skips,
remaining tests passed with existing weights. Relocated checkpoint-free checkout:
`github_clean_metadata_checkout_retry_20261209T020815Z.log`: 119 tests,
42 explicit skips; 1,153 archive metadata files and 43 histories verified.
The timestamp uses UTC; this task started on 2026-12-08 America/Chicago.

Failed attempts are retained: initial sandbox SSH/DNS denial; unauthenticated
fresh SSH connection denial; macOS sandbox `/dev/fd` logging restriction;
a test export that initially omitted manifest-bound PNGs; and a deliberately
failed strict artifact check with absent weights. The corrected checks passed.
The initial full remote inventory completed before a stop request reached it;
the stop returned “no such process”. Subsequent checks use Git candidate
inventory so raw waveform trees are not traversed unnecessarily.

## Completed remote reference-environment check

Slurm step **3649318.27**, one CPU and GPUs hidden, completed on
2026-12-09 02:24:36 UTC (2026-12-08 America/Chicago), exit status **0**.

| Check | Result |
|---|---|
| Git candidate inventory / Python AST / Bash syntax / publish size / links | 9,866 files, 1,307,857,028 uncompressed bytes; zero errors; 49 internal directory-link notes |
| Metadata unittest | 129 tests, 41 explicit Torch skips; passed |
| Fresh hypersearch metadata report | Passed, new output location, no waveform reads or fitting |
| Full synthetic runtime/trainer suite | **129 tests passed, zero skips** |
| Normalization synthetic fixtures | **25 tests passed, zero skips** |

[Machine-readable result](github_handoff.json) binds the command, environment,
source hashes and logs. Detailed transcripts are published under
`provenance/logs/github_remote_{unittest_metadata,hypersearch_report,synthetic_runtime,normalization_synthetic}_20261208.log`.
The complete initial remote filesystem inventory covered 363,374 regular files
and 88,979,430,388 bytes; ignored waveform/weight/cache files remain on disk.
The publish size above is uncompressed and includes repeated cohort metadata;
Git deduplicates identical content. Later documentation/log additions may change
the final staged count slightly. No selected file exceeded the conservative
100,000,000-byte audit limit.

## Exact Git checkout validation

Slurm step **3649318.29** exported the staged index with `git checkout-index` into
an empty directory. That checkout contained no waveform, checkpoint or NumPy array
payloads. Its inventory/source/syntax/size/link checks passed with zero errors;
metadata discovery passed **119 tests with 42 explicit skips**, and historical
hypersearch report reconstruction passed. The first archive verification failed:
the frozen archive's nested `.gitignore` excluded its own manifest-bound
`environment/requirements.lock`. An earlier staging check (step 3649318.28) had
also found two packaging-file trailing blank lines; these were corrected.

The lock was added explicitly with `git add -f`; the nested ignore file, archive
manifest and environment bytes remain unchanged. Step **3649318.30** verified that
this lock was the **only** difference from the previously checked tree, exported
it into the same clean checkout, and reran the failed archive check successfully:
**1,153 metadata artifacts and all 43 histories verified**, zero checkpoint
payloads requested. The lock SHA256 is
`ab9d60cf0548f7453bd1b946e576cef35cd9ceca0df6caedef377c1c8d7d8fae`.

The validated tree is `79fa93206c549003633d0c77da741f1ea6dbb759`:
**9,879 tracked entries, 1,308,037,918 uncompressed bytes**. Subsequent changes
contain only this handoff documentation, validation summaries and logs. Final
staged/commit identities are saved in `provenance/reproducibility_audit/final_git_state.json`.
The generated checkout is removed after retaining its reports; no original
project files are removed. Both failures and successful retry are retained in
[`logs/github_staged_checkout_20261208.log`](logs/github_staged_checkout_20261208.log),
with the clean metadata/report transcripts under `provenance/logs/github_clean_*`.
The result is also recorded in [`github_handoff.json`](github_handoff.json).

## Remaining limitations

1. The known waveform-loader `expected_hash` gap and new-evaluation source/config
   identity gap from `model/reports/main_model_check_20261207.md` remain explicit.
   This packaging audit does not modify frozen training semantics. Verify the
   input payload hashes before reuse and use the exact recorded config/source.
2. Some legacy launchers and optional figure exporters use site-specific paths.
   `IG/render_paper_table.py` in the local convenience mirror needs macOS fonts
   and Poppler. Optional Node `@oai/artifact-tool` XLSX exporters are outside pip.
3. Cached report reconstruction, synthetic tests, checkpoint reevaluation and
   retraining are different reproduction levels. Only the named checks above
   are claimed as executed; full raw-data processing, inference, HPO and model
   training have not been repeated during this audit.
4. Exact dependency pins are observed reference versions. A clean install from
   PyPI, cross-platform wheels and cross-hardware numerical equality require
   separate verification; existing-environment passes do not prove them.
5. Dataset access/licenses and third-party notices in
   `model/architectures/REFERENCE_LICENSES.txt` remain applicable. No new blanket
   license is invented for the project.

## Git handoff

Target remote is `https://github.com/Gina123e/ECG_transformer.git`. The remote
folder is prepared on `codex/github-reproducibility`, using the existing Git
author identity from the owner's local workspace. This is a new local repository;
its first commit contains the organized project and preserved historical records.
No push or force-push is performed. The remote was not anonymously readable in
this session (`could not read Username`, prompts disabled), so its existing
branches and history remain unverified. Plugin discovery also returned GitHub
`DISABLED_BY_ADMIN` / `NOT_AVAILABLE`; normal Git authentication is still usable
once configured by the owner.

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
git remote -v
git status --short
git log -1 --oneline
# After configuring your normal GitHub authentication:
git push -u origin HEAD
```

This publishes the prepared feature branch; it does not replace `origin/main`.
If the destination already has a main branch, fetch and review that history
before integrating: this independently initialized repository does not imply a
shared ancestor. Do not force-push over existing work. A verified clean checkout
and successful commit do not prove remote authentication or a completed upload.

The manifest-bound nested requirements file is intentionally tracked despite its
unchanged historical ignore policy. If rebuilding the repository from plain files
without `.git`, stage it explicitly after `git add .`:

```bash
git add -f -- hypersearch_bench/campaigns/main_v2_valf1_43_runs/environment/requirements.lock
```

The normal clone keeps it tracked automatically. Generated publish candidate
hashes, retained command scripts, validation reports and final Git state are in
`provenance/reproducibility_audit/` on disk.
