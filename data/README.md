# Data acquisition and frozen input specification

The Git repository publishes data specifications, training normalization statistics, input hashes and license texts. It does **not** include raw waveforms, normalized arrays, row-level label/cohort tables or prediction caches. The V2 search Release adds the original search archive and its frozen metadata, not waveform datasets or all downstream analysis inputs.

Prefer the original normalized artifacts for exact checkpoint reevaluation. They are already normalized; do not normalize them again. [`manifests/frozen_data_protocol.json`](manifests/frozen_data_protocol.json) summarizes the contract. The byte-exact [`training_npz_manifest.json`](manifests/original/data_normalized_500hz/training_npz_manifest.json) identifies the actual four-class training files; the other root `manifest.json` describes the broader normalized source population.

## Frozen cohorts and labels

| Input | Shape / records | Role |
|---|---|---|
| `train.npz` | float32 `X[14204,12,2500]`, int64 `y[14204]` | PTB-XL folds 1–8; 12,685 patients |
| `validation.npz` | `X[1787,12,2500]` | PTB-XL fold 9; 1,632 patients |
| `test.npz` | `X[1798,12,2500]` | PTB-XL fold 10; 1,604 patients |
| `external1_ecg_arrhythmia/` | Ragged source store: 45,055 records | Exact frozen Chapman–Shaoxing label membership selects 8,795 records |
| `external2_georgia/` | Ragged source store: 10,338 records | 8,544 mapped records; primary mask retains 8,486 |

Patients and recording IDs are disjoint across the PTB-XL splits. Each model input is 12 leads at 500 Hz, first 2,500 samples (five seconds), with lead order `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`.

Class order is **Normal, CD, STTC, HYP**. Use the stored BenchMD labels 0, 1, 3, 6 and map them to 0, 1, 2, 3. The frozen source is [BenchMD commit 2d1fe92290c65b685ad524b2f3c42306c704e212](https://github.com/rajpurkarlab/BenchMD/tree/2d1fe92290c65b685ad524b2f3c42306c704e212/src/datasets/ecg), with `ptbxl_splits.csv`, `ChapmanShaoxing_splits.csv` and `Ga_splits.csv`. Do not regenerate its single-label assignments or introduce a new tie-breaking rule. External evaluation uses all eligible reference records, not just the upstream `val` subset. Prefix matching is not an acceptable substitute for the Chapman membership table.

Georgia primary evaluation excludes 58 mapped records whose seven frozen label indicators are all zero. Keep the 8,544-record sensitivity set separate. Georgia bootstrap groups are records because a true patient mapping is unavailable; PTB-XL uses patient clusters. Test cohorts were observed during development and are not newly blinded holdouts.

Normalization is per-lead `(physical_mV - train_mean) / train_std`, population standard deviation (`ddof=0`), fitted on all valid time points of **17,418 original PTB-XL training records before four-class filtering**. All cohorts use stats ID `3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5`. The 14,204 model-training records are a filtered subset of that fitting population.

## Obtain the original normalized inputs

The owner-controlled source is `/work/11260/jiafeng24/ML.course/transformer.EEG`. Access requires permission or a separately supplied artifact copy; this path is not a public download service. Do not put credentials in the repository. An authorized user can run:

```bash
export ECG_SSH_TARGET=YOUR_AUTHORIZED_HOST
export ECG_REMOTE_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
export ECG_DATA_DIR=/absolute/path/to/data_normalized_500hz
export ECG_LABEL_DIR=/absolute/path/to/benchmd_labels
mkdir -p "$ECG_DATA_DIR" "$ECG_LABEL_DIR"
for item in train.npz validation.npz test.npz training_npz_manifest.json \
            train.npz.manifest.json validation.npz.manifest.json test.npz.manifest.json \
            normalization_stats.json manifest.json \
            external1_ecg_arrhythmia external2_georgia licenses; do
  rsync -a --ignore-existing \
    "${ECG_SSH_TARGET}:${ECG_REMOTE_PROJECT}/data_normalized_500hz/${item}" \
    "$ECG_DATA_DIR/"
done
rsync -a --ignore-existing \
  "${ECG_SSH_TARGET}:${ECG_REMOTE_PROJECT}/1_data_check/normalization_input_audit/benchmd_labels/" \
  "$ECG_LABEL_DIR/"
```

Keep existing files until checksum verification determines their identity; `--ignore-existing` is not a verification mechanism. For a public-source route to the frozen label CSVs:

```bash
mkdir -p "$ECG_LABEL_DIR"
ECG_LABEL_URL=https://raw.githubusercontent.com/rajpurkarlab/BenchMD/2d1fe92290c65b685ad524b2f3c42306c704e212/src/datasets/ecg
for name in ptbxl_splits.csv ChapmanShaoxing_splits.csv Ga_splits.csv; do
  curl --fail --location "$ECG_LABEL_URL/$name" --output "$ECG_LABEL_DIR/$name"
done
```

Validate every label hash against the published data protocol. Analyses that explicitly read the original `provenance_manifest.json` additionally need that file from the owner-controlled label directory; downloading the three CSVs does not reconstruct its audit evidence.

Initial transfer verification must compare the NPZ SHA256 to the frozen training manifest, the two external stores' `signals.npy`, `offsets.npy` and `records.jsonl` hashes to their manifests, and CSV hashes to the frozen protocol. Also compare the transferred normalization/root/external manifests with the corresponding original files under `data/manifests/original/data_normalized_500hz/`. Reject mismatches rather than updating reference hashes. These scans read large files and should run on an allocated CPU/storage node with command/output logs. The training loader does not rescan every waveform byte on every run.

`configs/runtime.example.yaml` documents paths; it is not automatically loaded. Pass `--data-dir "$ECG_DATA_DIR" --label-dir "$ECG_LABEL_DIR"` explicitly to the trainer/evaluator.

## Raw-source acquisition and preparation

Obtain the exact source versions and follow each source's access/license terms:

| Source | Version / documentation | Expected raw path relative to `ECG_RAW_PROJECT` |
|---|---|---|
| PTB-XL | [1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | `data/1.data/physionet.org/files/ptb-xl/1.0.3/`; use `records500` |
| ECG-arrhythmia | [1.0.0](https://physionet.org/content/ecg-arrhythmia/1.0.0/) | `data/2.data/physionet.org/files/ecg-arrhythmia/1.0.0/` |
| Challenge 2021 Georgia | [1.0.3](https://physionet.org/content/challenge-2021/1.0.3/) | `data/3.data/training/`; Georgia source only |

The preparation tool uses the official sources and checksum manifests and can retrieve missing files or repair checksum failures. Supply a dedicated raw-data workspace and audit directory:

```bash
export ECG_RAW_PROJECT=/absolute/path/to/raw_project
export ECG_AUDIT_DIR="$ECG_RAW_PROJECT/1_data_check/normalization_input_audit"
python scripts/normalization/prepare_sources.py \
  --project-root "$ECG_RAW_PROJECT" --audit-dir "$ECG_AUDIT_DIR" \
  --sampling-rate 500 --challenge-sources georgia --repair --workers 4
```

Exact original normalization also needs the preserved technical `header_repairs/header_repairs.json` and approved `quarantine_plan.json`, available from the original audit directory. These decisions are not generated by package installation or a normal clone. The plan excludes 103 whole external records containing the WFDB missing-sample code: 97 ECG-arrhythmia and six Georgia. It never excludes training records, interpolates missing samples, or changes labels. Keep original files and the repair/quarantine evidence.

After recovering those audit files:

```bash
python scripts/normalization/normalize_ecg.py \
  --project-root "$ECG_RAW_PROJECT" --output-dir "$ECG_DATA_DIR" \
  --sampling-rate 500 --challenge-sources georgia \
  --source-manifest-dir "$ECG_AUDIT_DIR/official_manifests" \
  --header-repairs "$ECG_AUDIT_DIR/header_repairs/header_repairs.json" \
  --quarantine-plan "$ECG_AUDIT_DIR/quarantine_plan.json"

python 1_data_check/3_export_training_npz.py \
  --project-root "$ECG_RAW_PROJECT" --source-root "$ECG_DATA_DIR" \
  --output-dir "$ECG_DATA_DIR" \
  --label-csv "$ECG_LABEL_DIR/ptbxl_splits.csv" --compression stored
```

The first program writes the full ragged normalized stores. The exporter writes the four-class first-five-second NPZs without a second normalization. `1_data_check/1_extract_ptbxl.py` instead extracts earlier **unnormalized ten-second** PTB-XL arrays; those are not interchangeable model inputs. Signal-distribution analysis is optional and reads normalized stores/labels through `1_data_check/4_plot_signal_distributions.py`.

Use the existing Bash/Slurm entries after adapting their site paths, resources and Python environment, or run these explicit commands inside an equivalent logged CPU submission. Record source hashes, input/decision hashes, versions, job ID, parameters, start/end time and exit status. Full raw preprocessing and exporter replay were not repeated for this release. Newly generated manifests can differ in execution/environment fields; validate a new data identity instead of rewriting frozen configuration hashes.

## Downstream supplementary artifacts

- **Baseline/ablation CI:** the evaluation directories named in `baseline_bench/protocols/*_runs.json`, including prediction NPZs, metrics and evaluation plans. The six published checkpoints alone do not recreate cached confidence intervals.
- **Subgroups:** the selected Main V2 evaluation cache, original PTB-XL `ptbxl_database.csv`, both external `records.jsonl` files, all three frozen label CSVs with their original provenance file, and `subgroup_analysis/results/subgroup_metadata_audit_20261208.json`. Restore the last file and evaluation cache to their recorded repository-relative paths; the other inputs accept explicit CLI paths.
- **Attribution/Grad-CAM:** the complete original `hypo1_ablation` bundle and the specific analysis run arrays/manifests. These are outside the V2 search Release. For complete frozen-bundle verification, request a separate original bundle from the owner; a checkpoint alias is not a substitute for its omitted metadata, predictions and arrays.

These supplementary artifacts require separate access. [REPRODUCIBILITY.md](../provenance/REPRODUCIBILITY.md) gives task commands and distinguishes input restoration from new inference or fitting.

## Licenses

Retain the supplied [dataset license texts](manifests/original/data_normalized_500hz/licenses/) and source attribution when redistributing source data or derived artifacts. BenchMD labels/code and model references carry their own notices; see [REFERENCE_LICENSES.txt](../model/architectures/REFERENCE_LICENSES.txt). Publication of code/checkpoints does not grant access to another user's data storage or replace upstream license terms.
