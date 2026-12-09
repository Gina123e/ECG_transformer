# Frozen inputs for hypo1_ablation

> Release note: This document preserves the original experiment methods, values, and conclusions. Files marked as external artifacts are not included in the Git release; historical "Completed" statuses do not mean that a fresh checkout contains those artifacts. Restore the required inputs before running or redrawing results; see [Reproduction and restoration scope](../../provenance/REPRODUCIBILITY.md).

The package includes exact labels, split/normalization metadata, manifests, licenses and all saved model prediction caches. It does **not** include normalized ECG waveform arrays. Statistics and figures can be reproduced without those arrays; retraining or new checkpoint inference needs the frozen arrays below.

| Input | Required payload |
|---|---|
| PTB-XL | `train.npz`, `validation.npz`, `test.npz`, `training_npz_manifest.json`, and the three matching `*.npz.manifest.json` files |
| Chapman source | `external1_ecg_arrhythmia/{signals.npy,offsets.npy,records.jsonl,manifest.json}` |
| Georgia source | `external2_georgia/{signals.npy,offsets.npy,records.jsonl,manifest.json}` |
| Normalization provenance | `normalization_stats.json`, root `manifest.json`, `licenses/` |
| Labels | Already included at `manifests/original/1_data_check/normalization_input_audit/benchmd_labels/` |

The approximate waveform payload is 15.43 GB. The owner-controlled source is `/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz` on TACC. Access to that store, or a separately supplied byte-identical archive, is needed for a fresh training run. No credentials are stored in this package.

Packaging validation actually hashed all20 required data/metadata/label files at that store on2026-12-07, using oneCPU in Slurm step3649318.10. Every SHA256 matched the bundled frozen manifests. The full file list and recorded commands are linked from packaging_validation.json (external artifact, not included in the Git release: `hypo1_ablation/provenance/packaging_validation.json`). The arrays remain external; no waveform copy is implied by this check.

Restore from an authorized account, starting in the package root. This is an example for the data owner/recipient to execute; packaging did not perform this large transfer. The Bash block logs the transfer, failures and subsequent checksum validation:

```bash
export HYPO1_PYTHON=/absolute/path/to/python
export ECG_SSH_TARGET=YOUR_AUTHORIZED_SSH_TARGET
export ECG_REMOTE_DATA=/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz
export ECG_DATA_DIR=/absolute/path/to/restored/data_normalized_500hz
export ECG_LABEL_DIR="$PWD/data/manifests/original/1_data_check/normalization_input_audit/benchmd_labels"

bash <<'BASH'
set -Eeuo pipefail
mkdir -p logs "$ECG_DATA_DIR"
TASK_LOG="logs/data_restore_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
exec > >(tee -a "$TASK_LOG") 2>&1
trap 'rc=$?; echo "END_UTC=$(date -u +%FT%TZ) EXIT_STATUS=$rc"; exit "$rc"' EXIT
echo "START_UTC=$(date -u +%FT%TZ) SOURCE=$ECG_SSH_TARGET:$ECG_REMOTE_DATA OUTPUT=$ECG_DATA_DIR"
set -x
for item in train.npz validation.npz test.npz training_npz_manifest.json \
            train.npz.manifest.json validation.npz.manifest.json test.npz.manifest.json \
            normalization_stats.json manifest.json licenses; do
  rsync -a --info=progress2 \
    "${ECG_SSH_TARGET}:${ECG_REMOTE_DATA}/${item}" "$ECG_DATA_DIR/"
done
for cohort in external1_ecg_arrhythmia external2_georgia; do
  mkdir -p "$ECG_DATA_DIR/$cohort"
  for item in signals.npy offsets.npy records.jsonl manifest.json; do
    rsync -a --info=progress2 \
      "${ECG_SSH_TARGET}:${ECG_REMOTE_DATA}/${cohort}/${item}" "$ECG_DATA_DIR/$cohort/"
  done
done
bash reproduce.sh verify-data --data-dir "$ECG_DATA_DIR" --label-dir "$ECG_LABEL_DIR"
BASH
```

Keep the saved labels unchanged: Normal/CD/STTC/HYP correspond to stored source labels0/1/3/6 mapped to0/1/2/3. Do not regenerate labels from diagnostic indicators. Use PTB folds1–8/9/10 with14,204/1,787/1,798 model records. Inputs are float32,12 leads,500 Hz, first2500 samples. The train-only normalization statistics ID is `3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5`; do not normalize already normalized files again.

Chapman has8,795 selected evaluation records; its ragged source contains45,055 records, so prefix matching is not a substitute for the frozen labels. Georgia predicts8,544 selected records and applies the original primary mask to retain8,486; keep the58 exclusions unchanged. Patient bootstrap is used for PTB/Chapman and record bootstrap for Georgia.

`manifests/frozen_data_protocol.json` summarizes the protocol. The files under `manifests/original/` are the byte-exact authoritative metadata. A raw-data reconstruction would additionally require the original acquisition, header-repair and quarantine decisions; this bundle reproduces the approved **frozen-input** experiment and does not claim to reconstruct those upstream decisions from scratch.
