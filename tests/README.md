# Validation

From the repository root, the default suite uses Python's standard library and
temporary synthetic records. No dataset, historical campaign, or GPU is needed:

```bash
python -m unittest discover -s tests -v
```

Torch-dependent tests explicitly skip unless enabled. With the training
dependencies installed, the existing Bash entry runs all synthetic tests on one
CPU, hides GPUs, limits threads, and saves commands, versions, source hashes and
exit status under `model/reports/validation/`:

```bash
ECG_PYTHON=/path/to/python bash tests/validate.slurm
```

`ECG_VALIDATION_DIR` can redirect those logs. The small byte-identical source
fixtures in `tests/fixtures/` retain historical constructor and scheduler
compatibility checks without publishing entire old campaigns. Their SHA256
values are checked by the default suite. Other tests still execute the current
trainer, architectures and search implementation using synthetic inputs.

Historical artifact checks are separate and explicitly skip by default. Extract
the complete 43-run Release archive and run:

```bash
ECG_ARTIFACT_TESTS=1 ECG_V2_43_ARCHIVE=/absolute/path/to/main_v2_valf1_43_runs \
  python -m unittest discover -s tests -p test_v2_training_archive.py -v
```

This verifies every original checkpoint and alias before corruption and
relocation checks use a temporary copy. Missing or mismatched artifacts fail.
It does not retrain models. Enabling `ECG_ARTIFACT_TESTS=1` for the entire suite
also requires the original d256 seed42/43/44 run metadata at its historical
`model/runs/d256_w2/` paths; that separate legacy audit is not part of the Release
archive. A successful default suite therefore does not certify historical
checkpoint payloads or full dataset reproduction.

GitHub Actions runs both the standard-library suite and the CPU synthetic suite,
and preserves logs as workflow artifacts. Original-data inference and full
training replay remain explicit tasks documented with their artifacts.
