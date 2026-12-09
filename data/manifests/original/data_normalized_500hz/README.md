# ECG normalization: methods, entry points, and outputs

Project: `/work/11260/jiafeng24/ML.course/transformer.EEG`

See `1_data_check/README.md` for the two data-check responsibilities: `1_extract_ptbxl.py` exports unnormalized NPZ files by fold; `2_normalize_ecg.py` is the numbered symbolic-link entry for this normalization code. The completed normalization read original WFDB files directly, not the NPZ exports added later.

Dedicated output directory: `/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz/`

**Status: completed and verified. Final full-cohort job `3636120` was `COMPLETED`, with exit code `0:0` and duration 9 minutes 21 seconds. Across five sets, 77,192 usable records were normalized; another 103 were quarantined under the user-approved plan, with originals retained. Compute-node reading-verification job `3636126` also passed.**

All five sets are considered complete only when `complete` is `true` in the root `manifest.json` and the final job/results checks pass. Each set also has a `manifest.json` recording completion, sample counts, and file checksums.

## Data scope and quarantine decision

| Output subdirectory | Role | Original records | Usable normalized records | Quarantined records |
| --- | --- | ---: | ---: | ---: |
| `ptbxl_train/` | PTB-XL folds 1–8, training | 17,418 | 17,418 | 0 |
| `ptbxl_validation/` | PTB-XL fold 9, validation | 2,183 | 2,183 | 0 |
| `ptbxl_test/` | PTB-XL fold 10, internal testing | 2,198 | 2,198 | 0 |
| `external1_ecg_arrhythmia/` | ECG-arrhythmia v1.0.0, external test 1 | 45,152 | 45,055 | 97 |
| `external2_georgia/` | Challenge 2021 Georgia / G12EC, external test 2 | 10,344 | 10,338 | 6 |
| **Total** | | **77,295** | **77,192** | **103** |

These 103 records contain the digital value `-32768`, the WFDB missing-sample code. The user approved **whole-record quarantine**: no interpolation, imputation, partial-segment substitution, or interpretation of missing codes as real voltages during normalization. No PTB-XL records were excluded, so training statistics are unaffected.

Quarantine excludes these records from usable normalized arrays. Original waveforms and headers remain at their original `data/` paths and are not moved or deleted. In output `quarantine/`, `plan.json` stores the explicitly approved list and audit evidence; `records.jsonl` preserves original IDs, sources, labels, metadata, exclusion reasons, missing-sample counts, and source checksums; `manifest.json` stores the list fingerprint and counts. This directory contains no normalized waveforms. For each set and the total, `original count = usable count + excluded count`.

Without an explicit `--quarantine-plan`, the program still rejects missing-sample codes. Training records and external records without confirmed missing codes cannot be excluded.

## Loading data for subsequent training

Each usable-set subdirectory contains:

- `signals.npy`: normalized float32 waveforms shaped `[total time points across records, 12]`.
- `offsets.npy`: int64 boundaries of length `record count + 1`. Record i is `signals[offsets[i]:offsets[i+1]]`.
- `records.jsonl`: IDs, sources, original labels, and metadata in the exact array order.
- `manifest.json`: layout, statistics fingerprint, file SHA256 values, and completion status; quarantined sets additionally record count changes.

Records retain their valid lengths, without cropping, zero padding, or random augmentation, and are read through memory mapping. Root `metadata/` stores label-code descriptions and source-audit evidence; `licenses/` stores source licenses.

```python
from load_normalized import NormalizedECGDataset

root = "/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz"
train = NormalizedECGDataset(root, "ptbxl_train")
validation = NormalizedECGDataset(
    root, "ptbxl_validation", expected_stats_id=train.stats_id
)
signal, metadata = train[0]  # signal.shape == (12, timepoints)
```

Add the output directory or `scripts/normalization/` to the Python search path to import the reader. Waveforms are read-only views; use `signal.copy()` before training augmentation. When batching variable-length records, crop or pad within the training code and retain masks. Original diagnostic labels have not yet been converted to task-specific targets.

Run training and complete-set loading on Slurm compute nodes. The external test 1 array occupies approximately 10.8 GB. Memory mapping does not load all waveforms into physical memory at once, but sufficient virtual address space is required. A login-node address-space limit previously caused `Errno 12`; the same data and reader passed after retrying on a compute node.

**These waveforms are already normalized. Do not normalize them again during subsequent training or testing.**

## Statistical method and fixed parameters

Each lead independently uses `z = (x - train_mean) / train_std`. Statistics are estimated only from all valid time points in PTB-XL train (folds 1–8); all five sets reuse the same 12 means and standard deviations.

| Parameter | Setting |
| --- | --- |
| Aggregation | Across training records and time, retaining the lead dimension; equal weight per valid time point |
| Statistical precision / standard deviation | Float64 accumulation; population standard deviation `ddof=0` |
| Physical input units | Converted to mV using header gain, baseline, and units |
| Sampling rate | 500 Hz; native PTB-XL `records500` |
| Other sampling-rate conversion | Default `scipy.signal.resample_poly` settings |
| Lead order | `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6` |
| Additional processing | No additional filtering, cropping, padding, random augmentation, or missing-value imputation |
| Variance guard | `epsilon=1e-8`; zero or near-zero training standard deviation raises an error |
| Saved precision | float32 |
| External test 2 | User-specified Georgia only; no PTB-XL, Chapman-Shaoxing, or Ningbo additions |

Saved training statistics are reused from `normalization_stats.json`, with this `stats_id`:

```text
3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5
```

All five sets must reference the same `stats_id`. PTB-XL patient partitions are disjoint. Saved training data have a mean of approximately 0 and a standard deviation of approximately 1 per lead. Validation and test distributions need not satisfy those values and are never used to refit statistics. Unsupported formats, missing leads, NaN/Inf values, or unapproved missing-sample codes raise errors.

References: [official PTB-XL partitions](https://physionet.org/content/ptb-xl/1.0.3/), [ECG-arrhythmia](https://physionet.org/content/ecg-arrhythmia/1.0.0/), [Challenge 2021 data sources](https://physionet.org/content/challenge-2021/1.0.3/), [WFDB header format](https://wfdb.io/spec/header-files.html).

## Task structure and single production entry

The task reuses existing locations: implementation in `scripts/normalization/`, audits/logs in `1_data_check/normalization_input_audit/`, and outputs in `data_normalized_500hz/`. Before modifying or rerunning, inspect existing directories, completion status, parameters, and logs, then reuse the existing entry points.

The production workflow has **one main program, `normalize_ecg.py`, and one Bash submission script, `run_normalization.slurm`**. The Bash file includes Slurm directives, fixes paths and parameters, checks or reuses source audits, runs the main program, and organizes reproduction materials. The PI or a subsequent AI can start from this README and Bash entry.

The following helpers come from earlier source repair, data loading, and validation work. They are retained for provenance and reproduction, not additional production submission entries:

| Existing file | Purpose |
| --- | --- |
| `prepare_sources.py` | Official SHA256 audit, missing downloads, and corrupted-file repair; invoked by production Bash when needed |
| `audit_waveform_values.py` | Earlier one-time scan of missing external waveform values, producing `waveform_quality_audit.json` and the evidence for the approved quarantine list |
| `load_normalized.py` | Data reader for subsequent training; no PyTorch dependency |
| `test_normalize_ecg.py` | Synthetic-data regression tests; 15 passed at normalization acceptance, covering statistic isolation, calibration, header repair, quarantine, labels, and caches; see `1_data_check/README.md` for 4 subsequently added NPZ extraction checks |

Uses the existing server environment: Python 3.9.7, NumPy 1.21.2, SciPy 1.6.1. Loading generated arrays requires only NumPy. Actual dependency versions, sampling rate, and preprocessing parameters are recorded in `normalization_stats.json` and the `configuration` field in `manifest.json`. Logs for the 15 synthetic-data tests are in `scripts/normalization/synthetic_tests.log`.

Submit from the project root:

```bash
sbatch scripts/normalization/run_normalization.slurm
```

The sources passed a complete audit. By default, production Bash reuses the verified audit when sampling rate and source selection agree, and explicitly passes the approved quarantine list. The main program still checks official SHA256 values when reading usable waveforms. To repeat the source audit, use `sbatch --export=ALL,ECG_REUSE_VERIFIED_AUDIT=0 scripts/normalization/run_normalization.slurm`.

New sets are written to temporary directories and promoted only after checks pass. Reruns reuse existing results only when input/statistics fingerprints agree and integrity checks pass; incompatible data are not overwritten. This quarantine processing reused the three completed PTB-XL sets and fixed training statistics.

## Reproduction logs and source-processing records for the PI / AI

Full log-directory prefix:

`/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/`

| Job | Log files (relative to the directory above) | Recorded result |
| --- | --- | --- |
| `3635999` | `normalization_3635999.log`, `normalization_3635999.err` | All 154,598 source files passed SHA256 checks; the old header parser subsequently stopped, so normalization was not complete |
| `3636020` | `normalization_3636020.log`, `normalization_3636020.err` | After header repair, all three PTB-XL sets completed; external missing-sample codes prevented full completion |
| `3636104` | `waveform_quality_3636104.log`, `waveform_quality_3636104.err` | Waveform-quality scan completed and identified 103 abnormal external records; return code 1 denotes detected anomalies, not an incomplete scan report |
| **Final full-cohort job `3636120`** | `normalization_3636120.log`, `normalization_3636120.err` | **COMPLETED, exit code 0:0, duration 00:09:21**; node `c304-005`; script started 2026-12-03 10:53:28 UTC and ended 11:02:47 UTC |
| Reading verification `3636126` | `delivery_verification_3636120.log` | First/middle/last records from all five sets were readable, float32, 12-lead, and read-only; the log also retains the earlier login-node address-space failure |

Production Bash logs record job IDs, UTC start/end times, node/resources, complete shell commands, code/parameter-file SHA256, Python/dependency versions, program progress, and errors. Source-audit `report.json`, official checksum lists, header-repair evidence, and the quarantine plan remain in the same audit directory. The approved `quarantine_plan.json` matches records by source-file fingerprints.

Slurm accounting reports 1 node and 128 allocated CPUs. Bash requested one task with 4 CPUs and fixed numerical-library threads to 1. Allocation started at 10:53:26 UTC, 2 seconds before the first script log. Final logs, loading-verification logs, and synthetic-test logs were also copied to output `metadata/`; the machine-readable summary is `metadata/run_summary.json`.

Code SHA256 values recorded at the start of job `3636120`:

| File | SHA256 |
| --- | --- |
| `scripts/normalization/normalize_ecg.py` | `99916abf5886a415b19f68fe3a2b46108dc0e3f90860ec06afbcecdb501b81df` |
| `scripts/normalization/run_normalization.slurm` | `dbbb44fe636fed2687424c3a058a723e7e7792c1d19ba752fe822cd2a53363e0` |

The actual code, tests, configuration, and official checksum lists were archived as `normalization_code_3636120.tar.gz` in the audit directory, with SHA256 `e9b2cb51f6b041c98c62ea6149b65c3e86b93b7e3d3bcfcbfe5b94ceda55ae36`. Preserve this snapshot when modifying production code; it restores the implementation corresponding to these logs.

Two ECG-arrhythmia headers matched official checksums but had malformed formats. One was repaired using technical fields from the complete official Challenge 2021 header for the identical record, whose `.mat` SHA256 matched exactly. The other required only a missing newline, retaining all fields. Repairs apply only to specified checksums; original files, IDs, and diagnostic labels are preserved. Evidence is in audit `header_repairs/` and output `metadata/header_repairs/`. The duplicate source was used only to verify formatting and was not added to the Georgia external test set.

Previously missing source files must pass checksum verification. Backups of replaced corrupted files are in audit `replaced_originals/`. Output `metadata/source_integrity_report.json` preserves the source audit, and `quarantine/` records the explicit handling decision for missing-sample records.

Acceptance checks jointly inspect root `manifest.json`, `quality_report.json`, `normalization_stats.json`, and `quarantine/manifest.json`: completion, counts above, shared statistics fingerprint, finite usable values, per-lead training statistics, and formula spot-checks. Here `complete` means every original record is accounted for, usable records are normalized, and approved quarantined records retain their originals. It does not mean normalized waveforms were generated for the 103 abnormal records.

Independent verification of existing complete data uses the same main program and parameters:

```bash
/opt/apps/intel19/python3/3.9.7/bin/python3 scripts/normalization/normalize_ecg.py \
  --project-root /work/11260/jiafeng24/ML.course/transformer.EEG \
  --output-dir /work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz \
  --sampling-rate 500 --challenge-sources georgia \
  --source-manifest-dir /work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/official_manifests \
  --header-repairs /work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/header_repairs/header_repairs.json \
  --quarantine-plan /work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/normalization_input_audit/quarantine_plan.json \
  --verify
```

`--verify` checks existing outputs without refitting statistics or modifying normalized arrays; run it on a compute node.

Final verification confirmed consistent completion flags, statistics fingerprints, record counts, and quarantine counts across the root and five sets. All saved waveforms were finite. Across 12 training leads, the maximum absolute mean was `4.4214439701664206e-10`, and the maximum standard-deviation deviation from 1 was `1.4125647318508072e-09`, both below the `1e-5` tolerance. The main program completed 15 exact original-waveform/fixed-formula comparisons; the reader separately checked 15 records; all 15 synthetic tests passed. Details are in output `metadata/run_summary.json`; execution, failures, and retries are in audit `delivery_verification_3636120.log`.

## Step three: normalized NPZ files for four-class model training

This step converts the completed normalized PTB-XL data into training, validation, and internal-test NPZ files that the model can read directly. The entry point is `1_data_check/3_export_training_npz.py`, and the Bash submission script is `1_data_check/3_export_training_npz.slurm`. It reads the existing normalized NPY arrays and record metadata. Tests were added to the existing `scripts/normalization/test_normalize_ecg.py`.

Output paths, relative to the project root:

- `data_normalized_500hz/train.npz`
- `data_normalized_500hz/validation.npz`
- `data_normalized_500hz/test.npz`
- A corresponding `{split}.npz.manifest.json` for each file, the aggregate `training_npz_manifest.json`, and the exclusion details in `training_npz_exclusions.csv`.

The main fields in each NPZ are `X`, a float32 array of shape `[N,12,2500]`, and `y`, an int64 array of shape `[N]`. Inputs contain the first 5 seconds at 500 Hz in the standard lead order. No additional filtering, padding, resampling, random augmentation, or second normalization is applied. Metadata retain the record ID, official ECG ID, actual patient ID, fold, index in the original split, original BenchMD label, class name, and fingerprint of the fixed normalization statistics. All arrays can be read with `np.load(..., allow_pickle=False)` without pickle.

Labels come from `ptbxl_splits.csv` saved at BenchMD commit `2d1fe92290c65b685ad524b2f3c42306c704e212`, with SHA256 `e48f07e91d6b2616707483bfff3863d4c3bd02866274ccf935d8363269713ba9`. The original file and source records are stored in `1_data_check/normalization_input_audit/benchmd_labels/`. The official `ecg_id` is matched to `HR%05d`, and the original `filename_hr` and normalized metadata are checked. The old file inventory is not used as an inclusion whitelist.

The established single-label, four-class task is retained: original BenchMD labels `0,1,3,6` are mapped to `y=0,1,2,3`, corresponding to Normal, CD, STTC, and HYP. Labels `2,4,5` are excluded from this task, with the reason recorded for each excluded record. Labels are not recomputed by taking an argmax over multilabel diagnoses, and label priorities are not redefined. The BenchMD train/val columns are not used for this project's split. The official patient-stratified folds are used: 1–8 for training, 9 for validation, and 10 for testing. Actual patient IDs and record IDs are checked for overlap across splits.

Normalization continues to use the existing `normalization_stats.json`, fitted only on the complete PTB-XL training set of 17,418 records with 5,000 samples each. Its fingerprint is `3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5`. These statistics are not re-estimated after four-class filtering or cropping. The cropped four-class training subset is not required to have exactly zero mean and unit standard deviation for every lead (0 and 1, respectively). External data are not used to fit the statistics or included in this training-file export.

Reproduce from the project root:

```bash
sbatch 1_data_check/3_export_training_npz.slurm
```

The submission script uses account MCB25081 and the development partition, with 1 node, 1 task, 4 requested CPUs, no GPU, and a maximum runtime of 30 minutes. Numerical-library threads are set to 1, and the login node's address-space limit is not propagated. The existing environment uses Python 3.9.7, NumPy 1.21.2, and SciPy 1.6.1. NPZ files are uncompressed by default, with X written as a ZIP64 stream. Output X is checked record by record without loading the entire array into memory; source NPY arrays use read-only mmap. Setting `TRAINING_NPZ_COMPRESSION=deflate` selects level 1 compression. Existing files with incompatible configurations are not overwritten.

Verify existing outputs only:

```bash
sbatch --export=ALL,TRAINING_NPZ_VERIFY=1 1_data_check/3_export_training_npz.slurm
```

Existing and newly added synthetic-data tests run before execution. Production checks cover source-file SHA256 values, label-source SHA256 values, every record's identity and fold, patient independence, all NPZ fields and dtypes, waveform finiteness, and exact record-by-record equality between every exported waveform and the first 2500 samples of its source waveform. Temporary files are published only after verification. Existing compatible outputs must pass complete verification before reuse; incompatible or damaged files are not overwritten. Completion requires the completion marker in `training_npz_manifest.json`, the manifests for all three splits, and a successful job exit status.

Logs remain in `1_data_check/normalization_input_audit/`, named `training_npz_<job_id>.log` / `.err`. Code, dependency modules, tests, and label sources are archived as `training_npz_code_<job_id>.tar.gz`. Logs record resources, environment, commands, parameters, code/input checksums, job IDs, start/end times, progress, and errors. Failed attempts and retries are retained.

Loading example:

```python
import numpy as np

root = "/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz"
with np.load(root + "/train.npz", allow_pickle=False) as data:
    X = data["X"]  # float32 [N, 12, 2500], already normalized
    y = data["y"]  # int64 [N], values 0..3
    patient_id = data["patient_id"]

# PyTorch: X_batch = torch.from_numpy(X[start:stop])
#          y_batch = torch.from_numpy(y[start:stop])
```

Reading the entire `X` field from an NPZ loads it into memory; NPZ files cannot be directly memory-mapped like standalone NPY files. For model training, load each split once or use the existing NPY loader to read records on demand. Do not unpack the entire X array again for every batch.

### Training NPZ generation results (job 3638952)

Completed. Job `3638952` finished with `COMPLETED / 0:0`, running from 2026-12-03 13:39:49 to 13:40:54 America/Chicago for 65 seconds. All 25 tests passed. Every exported waveform in all three files exactly matched the first 2500 samples of its normalized source waveform. Labels/metadata, finite values, and source/output checksums passed verification, and the official patient splits had no overlap.

| File | X shape | Normal | CD | STTC | HYP | Bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `train.npz` | `[14204, 12, 2500]` | 9249 | 1383 | 1630 | 1942 | 1713178123 |
| `validation.npz` | `[1787, 12, 2500]` | 1130 | 173 | 224 | 260 | 215546087 |
| `test.npz` | `[1798, 12, 2500]` | 1139 | 176 | 226 | 257 | 216800919 |

The four-class cohort contains 17,789 records. Of the original 21,799 PTB-XL records, 4,010 were excluded because their saved labels were outside the four target classes; details are in `data_normalized_500hz/training_npz_exclusions.csv`. This exclusion is distinct from the quarantine of abnormal external waveforms. The BenchMD label table also contains 38 records absent from the current normalized PTB-XL 1.0.3 records. Waveforms are not fabricated from label-table entries.

This run did not overwrite the original NPZ files, normalized NPY arrays, normalization statistics, or data splits, and did not train a model. The three NPZ files total 2,145,525,129 bytes, approximately 2.15 GB; the training set alone is approximately 1.71 GB. Do not normalize these data again during subsequent training.

Job logs are `1_data_check/normalization_input_audit/training_npz_3638952.log` and `.err`. The standalone program log, code snapshots, and submission/tracking logs are retained in the same audit directory. The complete training-data manifest is `data_normalized_500hz/training_npz_manifest.json`, and the delivery record is `data_normalized_500hz/metadata/training_npz_run_summary.json`.

## Four-class Transformer benchmark

The verified training NPZs are used by `../3_benchmarking/transformer/run_transformer_benchmark.py`. See [the benchmark README](../3_benchmarking/transformer/README.md) for the pinned reference architecture, course protocol, Slurm submission, validation policy, output paths and completion criteria. The original jobs 3639023/3639051 and CPU check 3639180 were cancelled. The user explicitly authorized updating the existing mosaic environment for GPU on 2026-12-03: current setup job 3639287, followed by direct real GPU training job 3639381. The user requested no separate diagnostic tests; old GPU job 3639265 was cancelled before execution. Current status and successor jobs are recorded in the benchmark README and logs. No additional normalization is applied.
