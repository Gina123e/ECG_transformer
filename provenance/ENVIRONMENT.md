# Environment and dependencies

[`requirements.txt`](../requirements.txt) lists the nine direct Python dependencies used by the published ECG code. These exact versions were observed in the Linux reference environment. All nine exact versions were confirmed available from PyPI during publication. This is not a full transitive lock, and **installation of all reporting dependencies into a clean environment has not been independently validated**.

## Recorded environments

| Environment | Evidence and scope |
|---|---|
| Current training reference | Python 3.11.18, PyTorch 2.8.0+cu126, NVIDIA A100-PCIE-40GB, recorded driver 570.195.03. See [`requirements.lock`](../requirements.lock), [`runtime.example.yaml`](../configs/runtime.example.yaml), and the published Main V2 [`environment.json`](../model/runs/main_v2/main_v2_valf1_earlystop_seed44/environment.json). |
| Original normalization | Python 3.9.7, NumPy 1.21.2 and SciPy 1.6.1, recorded in the historical normalization metadata. Newer packages do not imply byte-identical regeneration of frozen inputs. |
| Local CPU validation | Python 3.12.14/macOS arm64; NumPy 2.3.5, SciPy 1.18.1, PyTorch 2.8.0, scikit-learn 1.9.1, PyYAML 6.0.4, Matplotlib 3.10.7, pandas 2.2.3, Pillow 13.0.0 and ReportLab 4.4.9. This alternate existing environment was used for bounded checks, not as proof of installation from the Linux pins. |

The package metadata accepts Python `>=3.11,<3.13`; Python 3.11 is the reference choice. Frozen run environment records take precedence when reproducing a particular experiment. The complete historical installed-package list is included in the [V2 Release archive](https://github.com/Gina123e/ECG_transformer/releases/tag/v2-artifacts-20261208) at `hypersearch_bench/campaigns/main_v2_valf1_43_runs/environment/remote_environment_packages.txt`. Historical comments referring to `provenance/logs/remote_environment_packages.txt` name its original working-copy location; that full log tree is not part of the selected Git repository.

## Direct dependencies

| Distribution | Pinned version | Used for |
|---|---:|---|
| NumPy | 2.2.5 | Arrays, normalization, statistics and attribution |
| SciPy | 1.15.3 | MAT reading, resampling and rank statistics |
| PyTorch | 2.8.0 | Models, training, inference and gradients |
| scikit-learn | 1.9.1 | Classification metrics |
| PyYAML | 6.0.3 | Training configurations |
| Matplotlib | 3.11.2 | Analysis figures and learning curves |
| pandas | 2.3.3 | Retained analysis/reporting utilities |
| Pillow | 12.1.1 | Table and image rendering (`PIL` imports) |
| ReportLab | 5.1.0 | PDF/vector reports |

The normalization implementation parses WFDB records itself using NumPy/SciPy; it does not require the Python `wfdb` package. No `openpyxl` import was found in the audited ECG Python sources. Optional XLSX presentation tools use Node and are separate from the Python runtime.

## Install one environment

General Python setup, from the repository root:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pip check
python -m pip freeze
```

Alternatively, for a separate Linux environment matching the recorded CUDA 12.6 variant:

```bash
python3.11 -m venv .venv-cu126
. .venv-cu126/bin/activate
python -m pip install -r requirements.lock -r requirements.txt
python -m pip install --no-deps -e .
python -m pip check
python -m pip freeze
```

`requirements.txt` uses `torch==2.8.0` without choosing a CUDA build. The unchanged historical `requirements.lock` adds the CUDA wheel index and requires `torch==2.8.0+cu126`; this satisfies the public-version requirement in the other file. Install both lists together for that environment. Wheel availability, driver compatibility and fresh resolution are checks to perform, not results already established by this repository.

Save installation commands, resolution output, executable path, package versions, platform, start/end time and exit status in a task log. Retain failed attempts. A successful `pip check` is a dependency-consistency check, not evidence of scientific reproduction.

## System requirements

- **Training/evaluation:** a compatible NVIDIA GPU/driver and BF16 support for the recorded profiles. `model/train.slurm` requires an allocated Slurm job and eight CPUs. Account, partition and GPU reservation flags are cluster-specific; provide them explicitly. CPU synthetic tests have a separate one-CPU entry, `tests/validate.slurm`.
- **Shell and transfer tools:** Bash, Git, `tar` and SHA256 tooling; authenticated GitHub CLI (`gh`) or a signed-in browser with repository read access for the private Release, and `curl` for public data-source downloads; SSH/rsync only for the owner-controlled supplementary-artifact route. Historical launchers may additionally require `tmux`, `flock`, `idev` and Slurm utilities.
- **PDF previews:** Poppler's `pdftoppm` is called by selected figure/report utilities; it is an operating-system package, not supplied by ReportLab.
- **Fonts:** some retained table renderers use macOS font paths under `/System/Library/Fonts/Supplemental/`. They need those fonts or an explicitly recorded adaptation on another platform. The confusion-report renderer uses ReportLab-bundled fonts. Font substitution is not identical historical rendering.
- **Optional XLSX:** Node.js and `@oai/artifact-tool` are needed by retained spreadsheet presentation exporters. Their original Codex runtime paths are environment-specific. The CSV/JSON scientific results do not require this exporter.

Raw-source preparation uses the actual published `scripts/normalization/` and `1_data_check/` paths. Several original `.slurm` files hardcode TACC paths and interpreters; adapt resource/environment settings or invoke the documented Python CLI through a suitable logged CPU submission. Installing packages alone does not make those legacy wrappers portable.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for task commands and [data/README.md](../data/README.md) for required external inputs. Equal seeds and environment settings do not promise bitwise-identical GPU retraining where the original attention kernels reported nondeterminism.
