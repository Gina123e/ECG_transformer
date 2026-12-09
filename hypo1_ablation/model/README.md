# Model code and complete run artifacts

Use [the package README](../README.md) and `bash reproduce.sh` from the package root. The original `train.py` and `train.slurm` are preserved byte-for-byte. Do not change historical run IDs or source/config/checkpoint hashes when moving the package.

- `architectures/main_model_v2_search.py`: full current-best V2 factory.
- `architectures/main_model_v2_ablation.py`: the three controlled module removals.
- `architectures/main_model_v2.py` and `patch25_transformer_v10.py`: inherited model methods, W2 mask, PE and SE helpers.
- `configs/best_hyperpara.yaml`: current-best seed44 reference settings.
- `configs/ablations/`: three fresh-training ablation configurations.
- `runs/`: four complete available run directories, including selected checkpoints and12 prediction caches.
- `logs/`: original Slurm wrappers/controller logs; each run's detailed logs are also preserved under `runs/<model>/<run>/logs/`.
- `reports/`: completed synthetic-validation and GPU-preflight evidence.

See [the run index](../provenance/run_index.csv) for exact model-to-config/checkpoint/history/log/result paths. The full-model reference package contains its selected best checkpoint; the three ablation runs additionally retain their last checkpoints. Statistical replay needs the selected best checkpoints and predictions, not last checkpoints.
