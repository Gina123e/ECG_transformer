# Main V2 strict validation-F1 search

Status: trial artifacts complete; verify all six worker and Slurm exits separately.

Selected task: `trial_a484a8772fa72e26deb7`; seed 42.
Hyperparameters: `{"dropout":0.2,"feedforward":2048,"lr":0.0003,"weight_decay":0.001}`.
Class weights Normal/CD/STTC/HYP: `[1.0,5.0,5.0,4.762615859938208]`.
Best fold9 validation Macro-F1: 0.487656162563 at epoch 3.

All 42 results are fresh fits in this campaign; 36 distinct configurations; nine fresh R1 fits and zero imported runs.
Every stage ranks single runs by descending unrounded validation Macro-F1, then ascending task_key. Seed42 screens configurations; limited seed43/44 expansions add candidates. Final selection considers every audited run.
This is a sequential adaptive search, not a full factorial search or proof of the global optimum.
Training stops at 12 consecutive epochs without a strict new global maximum validation Macro-F1, or epoch100. No delta threshold. The same improvement saves the checkpoint; the best full model is restored after stopping.
Each epoch records actual online weighted train loss plus comparable unweighted eval-mode PTB-XL train, fold9 validation and fold10 test losses. Test observations never choose hyperparameters, seeds, checkpoints or stopping time. Previously viewed test data are not a fresh blinded holdout.
No external-cohort inference is performed by this search. `best_config.yaml` is the byte-identical selected configuration; exact run/checkpoint/source identities are recorded in `selection.json` and `run_index.json`.
