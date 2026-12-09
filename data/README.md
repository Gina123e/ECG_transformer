# Data required to reproduce the ECG benchmarks

The repository records the exact cohorts and normalization; it does not embed the large waveform arrays. Prefer the **already normalized, frozen artifacts** used by the completed experiments. Do not normalize them again or regenerate labels from diagnosis indicators.

`manifests/frozen_data_protocol.json` is a readable summary derived from frozen experiment records. `manifests/original/` preserves recovered original metadata and label files; its `data_normalized_500hz/training_npz_manifest.json` is the authoritative four-class NPZ manifest. The root manifest for all normalized source records is a different file with a different scope.

## Three reproduction levels

| Level | Required inputs | What it establishes |
|---|---|---|
| Rebuild reports from caches | Canonical `model/runs/` histories, selections, prediction NPZs and benchmark protocols | Search tables, stored-checkpoint metrics and bootstrap CI. No waveform arrays or GPU are needed. |
| Reevaluate checkpoints | Above plus selected `best.pt`, frozen normalized data and label CSVs | New forward predictions for the same frozen checkpoints and cohorts. It does not retrain the model. |
| Retrain from scratch | Verified normalized train/validation/test inputs, external inputs for final evaluation, configuration, environment and allocated GPU | A new recorded training run, validation selection and held-out evaluation. Cross-hardware bitwise equality is not promised. |

See the benchmark report and execution logs for the levels actually completed. A configuration file or a recovered manifest alone is not evidence that training or data reconstruction passed. A GitHub clone without ignored artifact payloads cannot rebuild every report until the required payloads are obtained.

## Exact model inputs

PTB-XL inputs are float32 `X[N,12,2500]` and int64 `y[N]`, 500 Hz, first five seconds. `train.npz`, `validation.npz`, `test.npz` contain14204/1787/1798 records from official folds1–8/9/10. The corresponding patient counts are12685/1632/1604; patients and record IDs are disjoint across splits. The fixed class order is **Normal, CD, STTC, HYP**, retaining stored BenchMD source labels0,1,3,6 and mapping them to0,1,2,3.

Normalization uses per-lead training mean and population standard deviation fitted across all valid time points of the original PTB-XL folds1–8 source population, before four-class filtering. Its stats ID is `3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5`. It is shared by every cohort. The train-only fitting population contains17418 records; it must not be confused with the14204 records retained for four-class model training.

External evaluation reads ragged, normalized `signals.npy`, `offsets.npy`, `records.jsonl`, `manifest.json` from:

- `external1_ecg_arrhythmia/`:45055 normalized source records; the exact frozen Chapman-Shaoxing label membership yields8795 evaluation records. A `JS` prefix or numeric range is not an adequate membership test.
- `external2_georgia/`:10338 normalized source records;8544 mapped four-class records are predicted once, and the fixed main-analysis mask excludes58 all-zero-indicator label records, leaving8486. Keep the8544-record sensitivity analysis separate. Georgia CI is record-level because a true patient map is unavailable.

The source label CSVs are frozen at BenchMD commit `2d1fe92290c65b685ad524b2f3c42306c704e212`: `ptbxl_splits.csv`, `ChapmanShaoxing_splits.csv`, `Ga_splits.csv`. Use their stored `label` unchanged; do not rerun a random tie-breaking label generator. External evaluation uses all eligible matched records, not only the upstream CSV's `val` subset. Per-file hashes are recorded in the data protocol and original label provenance manifest.

## Obtain the existing frozen artifacts

Original owner-controlled location: `/work/11260/jiafeng24/ML.course/transformer.EEG`. The teacher needs permission to that artifact store or a separately supplied copy. The repository does not contain or provision credentials. Set `ECG_SSH_TARGET` to an authorized SSH host/account and choose writable destinations; these commands are examples for the data owner to run, not evidence of a new transfer:

```bash
export ECG_REMOTE_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
export ECG_DATA_DIR=/absolute/path/to/data_normalized_500hz
export ECG_LABEL_DIR=/absolute/path/to/benchmd_labels
mkdir -p "$ECG_DATA_DIR" "$ECG_LABEL_DIR"
for item in train.npz validation.npz test.npz training_npz_manifest.json \
            normalization_stats.json manifest.json \
            external1_ecg_arrhythmia external2_georgia licenses; do
  rsync -a --info=progress2 \
    "${ECG_SSH_TARGET}:${ECG_REMOTE_PROJECT}/data_normalized_500hz/${item}" \
    "$ECG_DATA_DIR/"
done
rsync -a \
  "${ECG_SSH_TARGET}:${ECG_REMOTE_PROJECT}/1_data_check/normalization_input_audit/benchmd_labels/" \
  "$ECG_LABEL_DIR/"
```

After transfer, compare the byte SHA256 of each NPZ to `training_npz_manifest.json` and each external file to its own manifest. Compare label CSV SHA256 to the frozen label provenance. Do not treat a matching filename/size as a checksum verification. The training loader checks data identity, dimensions, class order and patient isolation, but deliberately does not rescan entire large waveform files each run; therefore initial artifact transfer validation matters. Record transfer commands and checksum results in the task log.

The new runtime template is `configs/runtime.example.yaml`. It documents CLI flags and `ECG_*` environment variables; it is not automatically loaded by `train.py`. Supply `--data-dir "$ECG_DATA_DIR" --label-dir "$ECG_LABEL_DIR"` explicitly. Slurm account, partition and Python environment are site-specific.

## Reconstructing from raw sources

This is a distinct, larger task from using the approved frozen inputs. The historical normalization source remains in `transformer_eeg_normalization/`; the preserved four-class exporter is `manifests/original/1_data_check/3_export_training_npz.py`. The old `.slurm` wrappers contain original machine paths and must not be advertised as portable submissions unchanged.

The original raw versions/layout are:

| Source | Version / project-relative raw directory |
|---|---|
| PTB-XL |1.0.3; `data/1.data/physionet.org/files/ptb-xl/1.0.3`, using `records500` |
| ECG-arrhythmia |1.0.0; `data/2.data/physionet.org/files/ecg-arrhythmia/1.0.0` |
| Challenge2021 Georgia |1.0.3; `data/3.data`, Georgia source only |

Raw acquisition/preparation uses the existing `prepare_sources.py` with official SHA256 manifests. Normalization additionally requires the original byte-pinned technical header repairs and the approved103-record quarantine plan:97 ECG-arrhythmia and6 Georgia records with WFDB missing-sample codes. Keep originals, omit those whole records, and do not interpolate or silently replace them. The original audit artifacts must be recovered before claiming a complete raw-data replay; the compact training metadata package alone does not include all of them.

The existing acquisition/audit entry supports missing-file retrieval and checksum-based repair through:

```bash
python transformer_eeg_normalization/prepare_sources.py \
  --project-root "$ECG_RAW_PROJECT" --audit-dir "$ECG_AUDIT_DIR" \
  --sampling-rate 500 --challenge-sources georgia --repair --workers 4
```

It uses the recorded official sources, the required directory layout and their published checksums. It does not replace the separately frozen header/quarantine decisions or the four-class export.

For an already populated/audited raw project, the actual parameterized normalization command is:

```bash
python transformer_eeg_normalization/normalize_ecg.py \
  --project-root "$ECG_RAW_PROJECT" --output-dir "$ECG_DATA_DIR" \
  --sampling-rate 500 --challenge-sources georgia \
  --source-manifest-dir "$ECG_AUDIT_DIR/official_manifests" \
  --header-repairs "$ECG_AUDIT_DIR/header_repairs/header_repairs.json" \
  --quarantine-plan "$ECG_AUDIT_DIR/quarantine_plan.json"
```

That produces the full normalized ragged source datasets, **not** the14204/1787/1798 four-class training NPZs. Once its manifest is complete, run the recovered original exporter with explicit paths:

```bash
python data/manifests/original/1_data_check/3_export_training_npz.py \
  --project-root "$ECG_RAW_PROJECT" --source-root "$ECG_DATA_DIR" \
  --output-dir "$ECG_DATA_DIR" \
  --label-csv "$ECG_LABEL_DIR/ptbxl_splits.csv" --compression stored
```

This exporter copies the first2500 already-normalized samples, keeps official folds and frozen labels, and writes exclusions plus per-split manifests. Its original code hash is recorded in the training NPZ manifest. These commands document the computation; execute them only through a resource/environment/logging submission appropriate to the target cluster. This reorganization has not rerun normalization or the exporter. Raw-to-input replay and new-platform artifact byte identity remain separately verifiable levels.

Freshly generated manifests may differ in environment, paths or execution metadata even when the scientific preparation matches. The frozen training configurations verify the original manifest identity; do not rewrite historic hashes to make regenerated inputs appear identical. Validate a regenerated dataset separately and give it an explicit new data/protocol identity when needed.

Data licenses are preserved under `manifests/original/data_normalized_500hz/licenses/` and must accompany redistributed source artifacts. Model reference licenses and exact source commits are in `model/architectures/REFERENCE_LICENSES.txt` (GPL3 reference models and MIT BenchMD); data and model code licenses are separate records.
