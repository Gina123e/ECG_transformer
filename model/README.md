# ECG Model Training and Evaluation

This Git checkout includes the main training/evaluation program, model implementations, configurations, selection records, and selected run metadata. Waveforms, prediction caches, complete historical runs, and most weights are not included in Git. The presence of metadata does not mean that a model can already be loaded. See [data/README.md](../data/README.md) for data restoration and the [root README](../README.md) for environment installation.

`train.py` is the unified entry point. `train.slurm` records commands, environment, input/source fingerprints, progress, and exit status. `architectures/` contains V2, ablation, and baseline architectures; see [REFERENCE_LICENSES.txt](architectures/REFERENCE_LICENSES.txt) for sources and licenses.

## Current model and data protocol

The currently designated model is V2 seed44 from [best_hyperpara.yaml](configs/best_hyperpara.yaml), with best epoch 11, stopping epoch 23, and fold9 Macro-F1 of 0.4954673944381526. Its architecture comprises independent 25-sample patch encoding, 256-dimensional representations, positional encoding, CNN fusion, a two-layer four-head W2 Transformer, and a CLS+Max classification head.

Training uses AdamW, lr 0.0003, weight decay 0.001, batch 64, dropout 0.3, FFN 2048, and class weights `[1,2,5,2]`. A checkpoint is saved and patience 12 is reset only when fold9 Macro-F1 strictly improves. Ties retain the earlier epoch; training runs for at most 100 epochs and restores the best weights at completion. Historical configurations retain their own protocols and must not be treated as the same experiment.

Inputs contain 12 leads at 500 Hz, cropped to the first five seconds, with fixed Normal/CD/STTC/HYP classes. PTB-XL folds 1–8/9/10 are used for training/selection/testing, respectively; Chapman and Georgia are external test sets. Test loss at each epoch is observational and does not participate in selection. The test sets were inspected during development and cannot be described as untouched final blind test sets.

## Entry points and outputs

Run from the repository root. Synthetic CPU architecture checks do not require real ECG data:

```bash
export ECG_PROJECT_ROOT="$PWD"
export ECG_PYTHON=/absolute/path/to/python
bash model/train.slurm check --config model/configs/best_hyperpara.yaml --device cpu
```

After restoring the frozen waveforms and labels, train with a new run ID. Set the account, partition, and GPU request for the host cluster:

```bash
export ECG_DATA_DIR=/absolute/path/to/data_normalized_500hz
export ECG_LABEL_DIR=/absolute/path/to/benchmd_labels
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  model/train.slurm train --config model/configs/best_hyperpara.yaml \
  --seed 44 --run-id reproduction_seed44 \
  --data-dir "$ECG_DATA_DIR" --label-dir "$ECG_LABEL_DIR" --evaluate-after
```

The original training environment was Linux/A100, Python 3.11, and Torch 2.8.0+cu126. Reference resources are one GPU and 8 CPUs. Retraining across hardware does not guarantee bitwise agreement. New outputs are written to `model/runs/<model>/<run_id>/`, and wrapper logs to `model/logs/`. Do not overwrite frozen results by reusing original run IDs.

`evaluate` requires the matching config, checkpoint, original training selection record, waveforms, and labels. See `python model/train.py --help` for arguments. `--run-dir` and a new `--evaluation-id` control evaluation outputs. Prediction caches bind recording IDs, labels, primary-analysis masks, and weight hashes; statistical reports are calculated centrally by [baseline_bench](../baseline_bench/README.md).

## Weights and archive scope

The complete 43-run V2 archive is provided as `main_v2_valf1_43_runs.tar.gz` in the [v2-artifacts-20261208 Release](https://github.com/Gina123e/ECG_transformer/releases/tag/v2-artifacts-20261208). Restore it at the same relative path in the repository; see the [HPO instructions](../hypersearch_bench/README.md) for details. Attachments in the private repository require an authorized browser login or authenticated `gh release download`. Its `run_043` is the original compatible training run for this model. The archive does not contain all evaluation caches for other baseline/ablation models or raw ECG data. Published compatibility aliases such as `model/hyper_best_checkpoint.pt` are ordinary files with identical bytes. Their identity is still determined by the hashes in the [selection record](configs/best_hyperpara.selection.json); they do not replace missing prediction caches or data.

Original run manifests and selection records in Git document artifact identity. Do not rewrite these hashes when payloads are missing. See [hypo1_ablation](../hypo1_ablation/README.md) for ablation definitions and summaries, and [baseline_bench](../baseline_bench/README.md) for matched-comparison summaries.
