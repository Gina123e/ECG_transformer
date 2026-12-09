# Four-class ECG Transformer experiments

This repository studies **Normal / CD / STTC / HYP** classification from 12-lead ECGs sampled at 500 Hz, using the first five seconds of each recording. The historical project folder is named `transformer.EEG`; the signals in this project are ECGs.

The current Main V2 uses independent 25-sample patch projection to 256 dimensions, positional encoding, CNN fusion and a two-layer W2 Transformer. The published comparisons include matched BiLSTM/ResNet baselines and three controlled ablations: remove positional encoding, CNN fusion or Transformer fusion. The selected configuration is [best_hyperpara.yaml](model/configs/best_hyperpara.yaml).

## What is included

| Location | Subtask | Published content |
|---|---|---|
| `1_data_check/`, `scripts/normalization/` | Raw-source checks, train-only normalization, four-class NPZ export and signal-distribution analysis | Source, tests and historical Bash/Slurm entries |
| `model/` | Model definitions, training and evaluation | Source, configurations, six final checkpoints and their config/selection/history/environment records |
| `hypersearch_bench/` | Current V2 hyperparameter search | Search/replay tools, metadata and leaderboard for 43 completed runs; complete frozen archive in the Release below |
| `baseline_bench/` | Matched-model and ablation statistics | Protocols, run lists and selected aggregate reports |
| `hypo1_ablation/` | Controlled ablations, integrated gradients and Grad-CAM | Source, synthetic tests, bundle identity and selected written conclusions |
| `subgroup_analysis/` | Age/sex, quality, site/device and error analysis | Source, method, selected aggregate tables and report |
| `data/`, `configs/`, `tests/`, `provenance/` | Data specification, runtime settings and reproducibility | Frozen input hashes/statistics, licenses, environment requirements and validation instructions |

This is a selected research repository, not a copy of the full working filesystem. Raw waveforms, row-level cohorts, prediction/attribution arrays, old experiments and most execution logs remain external. The preserved [Transformer model.md](<Transformer model.md>) is a historical design document; the current configuration and this README define the released implementation. Historical task READMEs may refer to external artifacts; [the reproduction guide](provenance/REPRODUCIBILITY.md) describes what a fresh clone can actually run.

## Install

Use Python 3.11 for the recorded Linux reference environment:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pip check
```

For a separate environment matching the recorded CUDA 12.6 build, install `-r requirements.lock -r requirements.txt` together instead. See [ENVIRONMENT.md](provenance/ENVIRONMENT.md) for Python versions, GPU/Slurm, fonts, Poppler and optional Node requirements. The pins are observed versions; installation into a clean environment has not been independently validated.

## Checkpoints and the complete V2 search archive

Six final `best.pt` files are ordinary Git files under `model/runs/`: Main V2, BiLSTM, ResNet and the three Main V2 ablations. All use seed 44. Their exact paths, SHA256 and companion-file identities are in [checkpoint_release_manifest.json](provenance/checkpoint_release_manifest.json). Compatibility aliases are byte-identical regular-file copies of these canonical files. No retraining or checkpoint reserialization was used to prepare them.

The **complete current V2 archive** is distributed separately at [v2-artifacts-20261208](https://github.com/Gina123e/ECG_transformer/releases/tag/v2-artifacts-20261208):

- `main_v2_valf1_43_runs.tar.gz`
- `SHA256SUMS`

It contains 42 fresh HPO runs plus one earlier compatible training run: **43 unique checkpoints, 37 parameter/class-weight configurations and 890 recorded epochs**. The archive also retains a byte-identical best-checkpoint alias, frozen runtime, histories, original environment and provenance. It excludes waveforms and external-test prediction caches. The 43-run collection is not a 43-trial adaptive search; fixed-candidate replay and repeating the original adaptive search are different operations.

This repository is private: use authenticated GitHub CLI or download both assets in a signed-in browser with repository read access. From the repository root:

```bash
# Requires GitHub authentication and read access to this private repository.
mkdir -p downloads
gh release download v2-artifacts-20261208 --repo Gina123e/ECG_transformer \
  --pattern 'main_v2_valf1_43_runs.tar.gz' --pattern 'SHA256SUMS' --dir downloads
(cd downloads && sha256sum --check SHA256SUMS)
# macOS alternative: (cd downloads && shasum -a 256 -c SHA256SUMS)
tar -xzf downloads/main_v2_valf1_43_runs.tar.gz -C .
PYTHON_BIN=python bash hypersearch_bench/reproduce_v2_43.slurm verify --checkpoints all
```

The archive uses repository-relative paths beginning with `hypersearch_bench/campaigns/main_v2_valf1_43_runs/`; do not strip that prefix. Extract into a clean clone with unmodified search metadata. Full archive verification needs Bash and standard-library Python, not a GPU. The small Git search subset alone is deliberately insufficient for the frozen archive verifier. [Detailed download, verification and report commands](provenance/REPRODUCIBILITY.md#checkpoints-and-release-archive).

## Data and scientific protocol

The [data guide](data/README.md) gives acquisition, licenses, hashes and preprocessing commands. A model checkpoint or search archive does not include the waveform inputs.

| Cohort | Role | Four-class records |
|---|---|---:|
| PTB-XL folds 1–8 | Training | 14,204 |
| PTB-XL fold 9 | Selection and early stopping | 1,787 |
| PTB-XL fold 10 | Internal testing | 1,798 |
| Chapman–Shaoxing | External testing | 8,795 |
| Georgia | Primary external testing | 8,486 |

The Georgia sensitivity set contains 8,544 records and is kept separate. Normalization statistics were fitted on all valid time samples of 17,418 original PTB-XL training records before four-class filtering, then reused across cohorts. Do not normalize the frozen arrays again or regenerate the stored single-label assignments.

Current model selection uses the highest fold-9 Macro-F1, with strict-improvement patience 12 and at most 100 epochs. Test cohorts, including per-epoch fold-10 loss diagnostics, were observed during development; they are not described as untouched final holdouts. Bootstrap intervals reflect test-sample uncertainty conditional on the fitted models, not training-seed variability.

## Reproduction and results

Start with [REPRODUCIBILITY.md](provenance/REPRODUCIBILITY.md). It distinguishes source/synthetic checks, report reconstruction, checkpoint reevaluation and retraining, and lists the missing inputs for each subtask.

- [Current V2 43-run leaderboard](hypersearch_bench/campaigns/main_v2_valf1_43_runs/reports/SUMMARY.md)
- [Matched Main V2 / BiLSTM / ResNet report](baseline_bench/comparisons/matched_best_hyperpara_valf1/reports/README.md)
- [Controlled ablation summary](baseline_bench/comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md)
- [Attribution-overlap conclusions](hypo1_ablation/attribution_overlap/RESULTS_ZH.md)
- [Subgroup and error report](subgroup_analysis/REPORT.md)

The selected checkout was checked in the recorded CPU environment; exact test counts, explicit skips and integrity results are recorded in [PUBLICATION_VALIDATION.json](provenance/PUBLICATION_VALIDATION.json). The complete V2 archive additionally passed all 10 relocation, report-rebuild and tamper-rejection tests. These checks do **not** establish fresh end-to-end reproduction of every analysis or a clean installation of all reporting dependencies. CI covers the checks configured in [.github/workflows/](.github/workflows/), and does not run full experiment training.

Retain [model reference notices](model/architectures/REFERENCE_LICENSES.txt) and the [dataset license files](data/manifests/original/data_normalized_500hz/licenses/) when redistributing relevant material. Data-source terms and third-party code notices remain separate; no blanket project license is inferred from publication.
