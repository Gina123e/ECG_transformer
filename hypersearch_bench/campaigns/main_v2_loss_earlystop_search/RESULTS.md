# Main V2 sequential search result

Status: complete; validation-only selection.

Selected hyperparameters: `{"dropout":0.3,"feedforward":2048,"lr":0.0003,"weight_decay":0.001}`.
Selected class weights (Normal, CD, STTC, HYP): `[1.0,2.0,5.0,2.0]`.
Mean best fold-9 Macro-F1 across seeds 42/43/44: 0.487020940; sample SD: 0.007338958.

Checkpoint rule: earliest strict maximum validation Macro-F1, independent of training-loss stopping.

Training stops after 12 consecutive epochs without a strictly lower training loss than the best earlier training loss, or after 100 epochs. No delta threshold applies; validation metrics do not control stopping.

All three selected checkpoints remain in their canonical model run directories; paths and SHA256 values are recorded in `selection.json`. No best seed is selected. `selected_configs/seed42.yaml`, `seed43.yaml`, and `seed44.yaml` retain the corresponding exact candidate configurations.

R1 newly trained all nine optimizer-grid runs within this campaign; zero earlier results or checkpoints were imported. R2 added six seed42 settings; R3 added four. HP confirmation selected the top two across all 19 seed42 settings and trained seeds43/44. Weight search then fixed the selected HP, examined 18 vectors, retained the original-ratio baseline in the final mean pool, and confirmed the nonbaseline seed42 finalists.

Counts: 36 unique HP/weight combinations; 44 distinct configuration/seed results, all newly fitted; nine fresh R1 fits and 35 additional fits after R1.

No test waveforms, labels, predictions, or metrics are read for training/selection. Unchanged common trainer inspects heldout identifiers/provenance for split-leakage checks.
Existing original-reference test results were previously viewed; this search does not create a fresh blind holdout. No test evaluations are triggered by this orchestrator.

Ties use full canonical four-HP SHA256 for HP ranking, and full canonical raw-weight-list SHA256 for weight ranking. Final scores are arithmetic three-seed means; sample SD is descriptive, not a confidence interval.

Frozen inputs: `plan.json`, `protocol.json`, and `source_snapshot/`. Adaptive decisions: `stages/`. Every candidate/run mapping, command, failed/retried attempt and training log is retained under `configs/`, `trial_results/`, `attempts/`, and the canonical model run directories.
