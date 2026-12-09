# Environment and dependencies

The root [`requirements.txt`](../requirements.txt) covers direct Python dependencies of the ECG training, preparation, statistics, attribution and figure programs. Pins come from the observed reference package record, [`logs/remote_environment_packages.txt`](logs/remote_environment_packages.txt), rather than an inferred latest package list. Unrelated local coursework is outside this repository's ECG environment.

**Fresh-environment installation has not been verified.** Successful historical execution in an existing environment and bounded audit checks do not establish that a fresh installation, a different GPU, or every legacy figure renderer works. The requirements file pins direct dependencies; it is not a complete transitive lock. Preserve each frozen run's own environment record when reproducing its scientific results.

## Recorded environments

| Environment | Recorded evidence | Reproduction scope |
|---|---|---|
| Linux training reference | Python 3.11.18; PyTorch 2.8.0+cu126; NVIDIA A100-PCIE-40GB; recorded driver 570.195.03. See [`requirements.lock`](../requirements.lock), [`configs/runtime.example.yaml`](../configs/runtime.example.yaml), and the selected run's [`environment.json`](../model/runs/main_v2/main_v2_valf1_earlystop_seed44/environment.json). | Reference for current training/evaluation; requires frozen data, checkpoints for reevaluation, and allocated GPU resources. Deterministic settings and any nondeterministic-kernel warnings remain part of the run evidence. |
| Historical normalization | Python 3.9.7, NumPy 1.21.2, SciPy 1.6.1, as recorded by the original normalization README, statistics and manifests. | Records the environment that generated the frozen inputs. Newer dependency pins do not claim byte-identical regeneration of those inputs. |
| Local CPU audit, inspected 2026-12-08 America/Chicago | Python 3.12.14 on macOS arm64, `/private/tmp/ecg-attention-venv/bin/python`; NumPy 2.3.5, SciPy 1.18.1, PyTorch 2.8.0, scikit-learn 1.9.1, PyYAML 6.0.4, Matplotlib 3.10.7, pandas 2.2.3, Pillow 13.0.0, ReportLab 4.4.9; openpyxl 3.1.5 is also installed. | Existing alternate environment used for bounded CPU checks. Its versions differ from the Linux training reference. Passed checks establish only their stated scope, not identical GPU training or installation from the root requirements. |

Use Python 3.11 for the reference setup. The project metadata accepts Python `>=3.11,<3.13`; Python 3.12 is an allowed alternate interpreter, but cross-version scientific equivalence requires validation. Do not assume a shell's `python3` selects either environment: record `python --version`, the executable path and package versions in each execution log. The local bundled base interpreter differs from the temporary audit virtual environment; use the latter explicitly when reproducing the local checks.

## Direct Python dependency evidence

| Distribution / reference version | Source examples and role |
|---|---|
| `numpy==2.2.5` | Normalization arrays, `model/common/`, benchmark statistics and attribution calculations. |
| `scipy==1.15.3` | `scripts/normalization/normalize_ecg.py` uses `scipy.io.loadmat` and `scipy.signal.resample_poly`; `baseline_bench/patch_sensitivity.py` uses `scipy.stats.rankdata`. |
| `torch==2.8.0` | `model/train.py`, model architectures, legacy trainers and attribution forward/backward passes. The recorded Linux build is `2.8.0+cu126`. |
| `scikit-learn==1.9.1` | `sklearn` imports in model metrics and `2_transformer_implementation/token_scale_transformer.py`. |
| `PyYAML==6.0.3` | `yaml` import in `model/train.py` for training configurations. |
| `matplotlib==3.11.2` | Signal distributions, learning curves, benchmark and attribution figures. |
| `pandas==2.3.3` | Legacy model/report code and the local `IG/analyze.py` analysis entry. |
| `Pillow==12.1.1` | `PIL` imports in `model/render_model_comparison_table.py` and `model/plot_ptbxl_partitions.py`. |
| `reportlab==5.1.0` | `baseline_bench/confusion_report.py`, `model/plot_ptbxl_partitions.py`, and local `IG/render_paper_table.py` PDF/vector reports. |

The code reads WFDB headers and waveform payloads through its existing normalization implementation; it does not import the Python `wfdb` package. No `openpyxl` import was found in the audited ECG Python sources, so openpyxl is not a required dependency here. Its presence in an existing environment or unrelated coursework does not make it a runtime dependency. The historical XLSX builder described below uses Node, not openpyxl.

## Installation recipes

From the repository root, for a general Python environment:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pip check
```

This recipe uses a PyPI-compatible `torch==2.8.0` requirement; it does not explicitly select a CUDA wheel. Wheel availability and system compatibility remain installation checks. Do not use a CPU/macOS result as evidence that the Linux/CUDA training environment was reproduced.

For the recorded Linux/CUDA 12.6 environment, use both files in the same installation request:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock -r requirements.txt
python -m pip install --no-deps -e .
python -m pip check
```

[`requirements.lock`](../requirements.lock) remains the unchanged historical direct-runtime record, including the PyTorch CUDA index and `torch==2.8.0+cu126`. The public-version requirement `torch==2.8.0` in `requirements.txt` permits that recorded local-version build. Combining the two also installs analysis/figure dependencies omitted from the older training-only file. The complete observed package list is evidence of the pre-existing environment, not a tested portable lockfile.

Installations should run in a new environment and preserve the complete command, package resolution output, interpreter/platform, start/end time and exit status in a task log. Record the resulting `python -m pip freeze`; retain failed attempts. After dependency installation, use the existing [`tests/validate.slurm`](../tests/validate.slurm) entry for the relevant synthetic CPU validation and the documented subtask wrappers for scientific work. Artifact identity checks and full data-dependent replay are separate from dependency installation.

## System tools and execution dependencies

- **GPU and scheduler:** CUDA training needs compatible NVIDIA hardware/driver and a suitable PyTorch build. Bash, Slurm (`sbatch`, `srun`, `squeue` and related accounting commands), cluster account/partition settings, and optionally `tmux`/`idev` for historical allocation launchers are system/site dependencies, not pip packages. The current `model/train.slurm` requires an allocated GPU job. Supply site-specific resources; do not resubmit historical job IDs or reuse frozen output directories.
- **Artifact access:** SSH/rsync and authorized access to the owner-controlled artifact store are needed for the documented restoration path. Python dependencies do not provide waveform arrays, labels, checkpoints or prediction caches. Follow [`data/README.md`](../data/README.md) and verify the recorded SHA256 identities.
- **PDF rasterization:** `baseline_bench/confusion_report.py` and `model/plot_ptbxl_partitions.py` call Poppler's `pdftoppm`; install it through the operating system or make it available on `PATH`/the explicit CLI option. It is not provided by ReportLab or the requirements file.
- **Fonts:** Some historical/local table and partition renderers explicitly use macOS files in `/System/Library/Fonts/Supplemental/`. Installing Pillow/ReportLab does not provide those fonts on Linux. The confusion-report renderer uses fonts bundled with ReportLab. Preserve font hashes for exact figure replay; adapting a platform-specific font is a separate figure change, not an identical historical rendering.
- **Legacy XLSX:** `3_benchmarking/build_hyperparameter_workbook.mjs` needs Node.js and `@oai/artifact-tool`. Its wrapper contains a local Codex runtime path; the builder also accepts `CODEX_ARTIFACT_NODE_MODULES`. These are optional, environment-specific dependencies not expressible in `requirements.txt`. The historical Python summary can produce CSV/JSON/Markdown without `--workbook`; the saved XLSX remains a historical artifact, not proof of portable regeneration.

## Remote/local source layout

The authoritative remote task root is `/work/11260/jiafeng24/ML.course/transformer.EEG`. Its preparation layout differs from the earlier local mirror:

| Remote task location | Earlier local mirror location |
|---|---|
| `scripts/normalization/{normalize_ecg,prepare_sources,audit_waveform_values,load_normalized,test_normalize_ecg}.py` and normalization Bash launcher | `transformer_eeg_normalization/` |
| `1_data_check/1_extract_ptbxl.py`, extraction launcher, `4_plot_signal_distributions.py` and figure launcher | Corresponding files under `transformer_eeg_normalization/` |
| `1_data_check/3_export_training_npz.py` and launcher | Recovered copies under `data/manifests/original/1_data_check/` |
| `1_data_check/2_normalize_ecg.py` / `.slurm` | Remote numbered entry points into the shared normalization implementation; not an independent preprocessing algorithm. |
| Current training/benchmark tasks (`model/`, `baseline_bench/`, `hypersearch_bench/`, `hypo1_ablation/`, `subgroup_analysis/`) | Same task directories. Local `IG/` is a dedicated convenience/reporting entry; remote attribution implementations also exist under the ablation and benchmark tasks. |

Use the paths actually present in the checkout and the task's README. Historical wrappers hardcode the original remote paths, Python executables and Slurm account; installing packages alone does not make them portable. Keep frozen source snapshots, logs and hashes unchanged, and record any new portable invocation separately.
