# Three Module Ablations of the Current V2

This Git release retains ablation source code, configurations, experimental protocols, tests, integrity inventories, and attribution-analysis entry points. **It is not the original complete 270-file reproducibility bundle.** Checkpoints, prediction caches, data metadata, historical logs, reports, and some frozen snapshots from that bundle must still be restored from the external TACC archive; they are not included in this HPO Release.

Selected results are collected at the repository's top level: the [ablation summary](../baseline_bench/comparisons/main_v2_ablation_v1/ABLATION_SUMMARY.md) and [statistical reports](../baseline_bench/comparisons/main_v2_ablation_v1/reports/README.md). Git does not duplicate every run directory and image from the original bundle. Run paths mentioned in the original method documentation refer to external artifacts.

## Experimental definitions

The reference model uses `model/configs/best_hyperpara.yaml`, seed44, best epoch11, and stopping epoch23. All three ablations are trained from scratch, while the full-model reference reuses an existing run:

| Model | Ablation scope | Parameters |
|---|---|---:|
| Full V2 | Complete model | 3,250,853 |
| no_positional | Removes explicit sinusoidal positional encoding and its learnable scale | 3,250,852 |
| no_cnn_fusion | Removes the complete Conv1d / BN / GELU / SE fusion module while retaining the independent patch encoder | 2,774,917 |
| no_transformer_fusion | Removes the two-layer Transformer encoder, including attention and FFN | 620,709 |

The last variant retains the CLS+Max head. CLS is a trainable constant that does not vary across samples; ECG information comes from patch max pooling. Removing positional encoding does not eliminate the positional structure implicit in CNN boundaries and W2 grouping. Retained parameters have matching initialization, but subsequent stochastic training trajectories are not guaranteed to match.

Shared settings are seed44, AdamW, lr0.0003, weight decay0.001, batch64, dropout0.3, FFN2048 (where present), class weights `[1,2,5,2]`, BF16, and 8 CPUs. Strict improvement in fold9 Macro-F1 triggers checkpoint saving and resets patience12. Training runs for at most 100 epochs and restores the best checkpoint at completion. Data are fixed to PTB-XL folds1–8/9/10 and the original Chapman/Georgia primary analyses.

Statistics use 1,000 paired cluster bootstrap samples. All 9 Macro-F1 difference CIs include 0, while class-specific Recall both improves and declines. These results do not support a claim that the full model is uniformly superior to the ablations. The CIs do not include training-seed variability, and the test sets had previously been inspected.

## Complete-bundle entry points versus Git contents

Before **every verify, test, reports, figures, verify-data, and train subcommand**, `reproduce.py` checks all 270 files bound by `provenance/bundle_manifest.json` and the original request/report fingerprints. Git contains only the manifest and a subset of those files. Running `bash reproduce.sh verify` directly should therefore report missing files; it does not constitute completed bundle verification.

The original frozen manifest also binds the exact bytes of documents such as the original README. This release description differs from that bundle. Restore the complete original bundle into a **separate directory**, preserve every original file, and run from there. Restoring only a few weights or modifying the manifest cannot reproduce the original bundle acceptance checks.

```bash
# Use only with the fully restored, byte-preserved original hypo1_ablation bundle
cd /absolute/path/to/restored/hypo1_ablation
export HYPO1_PYTHON=/absolute/path/to/python
bash reproduce.sh verify
bash reproduce.sh test
bash reproduce.sh reports
bash reproduce.sh figures
```

`reports` recalculates statistics from 12 prediction caches and checks them against the original reports; `figures` redraws plots from the original frozen CSV files. New outputs go to `reproduced/` and logs to `logs/`. Retraining also requires approximately 15.43GB of frozen waveforms, the original labels, and a GPU. See the original bundle's `data/README.md` and `bash reproduce.sh train --help`. These models were not retrained for this release.

## Attribution source code and inputs

`attribution_overlap/analyze.py` / `run.slurm` contain the IG overlap and full-input IG implementations. `gradcam/gradcam.py` / `run.slurm` contain Grad-CAM, and `plotting.py` is the plotting module. Numerical tests can use entirely synthetic data without ECG recordings:

```bash
# Run from this Git repository's root with the required Python numerical dependencies
HYPO1_PYTHON=/absolute/path/to/python \
  bash hypo1_ablation/attribution_overlap/run.slurm test --device cpu --threads 1
```

Actual attribution, report replay, and plot regeneration require the original model, waveforms, or saved arrays and manifests. Some entry points also verify the complete frozen bundle. Related `runs/`, record-level tables, figures, and failure/retry logs are stored in the external archive. The unpublished local `IG/` and supplementary attention directories are outside the scope of this Git delivery.
