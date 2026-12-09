# Data Checks, Normalization, and Training Input Export

This Git checkout includes source code, the original Bash/Slurm entry points, and method documentation for four steps. Raw ECG data, normalized arrays, record-level label tables, historical logs, and statistical figures are not included in the Git release. Restore the required inputs using the [data instructions](../data/README.md) before running a step. Historical completion records describe the original TACC runs; they do not mean that these outputs are present in a new checkout.

| Step | Python / Bash entry point | Inputs and outputs |
|---|---|---|
| Original PTB-XL splits | `1_extract_ptbxl.py` / `1_extract_ptbxl.slurm` | Official CSV, 500 Hz WFDB, and source SHA256 inventory → `ptbxl_splits_500hz/{train,validation,test}.npz` |
| Normalization using training statistics | `2_normalize_ecg.py` / `2_normalize_ecg.slurm` | Raw WFDB and the frozen quarantine plan → NPY files, indices, metadata, and manifest in `data_normalized_500hz/` |
| Four-class training inputs | `3_export_training_npz.py` / `3_export_training_npz.slurm` | Normalized data and frozen BenchMD labels → `data_normalized_500hz/{train,validation,test}.npz` |
| Distribution checks | `4_plot_signal_distributions.py` / `4_plot_signal_distributions.slurm` | Normalized waveforms, labels, and manifest → a new run directory under `signal_distributions_500hz/` |

The second step uses relative symbolic links to `../scripts/normalization/`. The first and third steps also reuse that directory's reader modules and tests. The complete repository is therefore required; copying this directory alone is insufficient. Normalization reads raw WFDB directly, not the NPZ files exported by the first step.

## Fixed data rules

Official PTB-XL folds 1–8 are used for training, fold 9 for selection, and fold 10 for internal testing. Per-lead means and population standard deviations are estimated only from the full training set of 17,418 recordings, each containing 5,000 samples, and then applied to every dataset. They are not refitted after selecting four classes or cropping to five seconds.

The four-class training export retains Normal/CD/STTC/HYP and maps the original BenchMD labels `0,1,3,6` to `0,1,2,3`. Inputs contain the first 2,500 samples (500 Hz, five seconds) in standard lead order, stored as float32 `[N,12,2500]`. No additional filtering, resampling, padding, or augmentation is applied. Fixed four-class counts are 14,204 training, 1,787 validation, and 1,798 internal test recordings, with no patients or recordings shared across partitions. The external primary analyses contain 8,795 Chapman and 8,486 Georgia recordings; Georgia excludes the predefined 58 all-zero target-class recordings.

## Prerequisites and entry points

Inspect arguments from the repository root without loading complete waveforms:

```bash
python 1_data_check/1_extract_ptbxl.py --help
python 1_data_check/2_normalize_ecg.py --help
python 1_data_check/3_export_training_npz.py --help
python 1_data_check/4_plot_signal_distributions.py --help
```

The existing `.slurm` files and `render_focus_band.sh` retain the original TACC root directory, account, partition, and Python paths. **When moving to another host, adapt these settings and the log directories first; overriding `sbatch --chdir` alone does not change absolute paths inside the scripts.** After restoring the original environment or adapting these settings, submit through the corresponding Bash/Slurm entry point to record resources, commands, environment, source hashes, job IDs, and exit status. Extraction, export, and distribution checks are CPU tasks with no GPU requirement; see each script header for resources.

Required restored inputs include the raw data and official checksum inventory, `normalization_input_audit/benchmd_labels/`, the original quarantine plan, and the normalization directory manifest. The third step requires normalized NPY files and recording metadata. `--verify` checks restored outputs; it does not download missing files. `--render-only` and `--focus-bands` also require their corresponding saved statistical arrays. The 43-run HPO Release does not include these waveforms or preparation-stage archives.

The programs validate existing outputs using source fingerprints and content hashes, and refuse to reuse incompatible results. The training NPZ array `X` cannot be memory-mapped directly; loading it requires enough memory for the entire array. See the [normalization instructions](../scripts/normalization/README.md) and [distribution-check instructions](SIGNAL_DISTRIBUTIONS_README.md) for method details. Historical output paths in those documents refer to external restoration locations.
