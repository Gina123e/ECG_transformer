# Reproduction guide

This guide describes the selected Git repository and the current V2 search Release. It supersedes historical working-copy paths and availability statements in older task READMEs. **File integrity, synthetic tests, cached-report reconstruction, checkpoint reevaluation and fresh training are distinct reproduction levels.** No fresh full-data training, new HPO campaign, complete raw-source preparation or clean dependency installation was performed for publication.

## Subtask map

| Subtask | Available from Git | Additional input and achievable reproduction |
|---|---|---|
| Data preparation / signal distributions | `scripts/normalization/`, `1_data_check/`, frozen input specifications | Synthetic fixtures need NumPy/SciPy. Raw replay needs official waveforms plus original checksum/repair/quarantine decisions; figures additionally need normalized stores and labels. |
| Main V2, matched BiLSTM/ResNet, three ablations | Model source, configurations and six final checkpoints with companion identity files | Weight hashes and synthetic behavior can be checked without ECGs. Reevaluation/retraining needs verified normalized inputs, labels, recorded environment and allocated GPU. |
| Current V2 43-run collection | Configurations, histories, selections, index and aggregate leaderboard | Full archive verification/report reconstruction requires the Release asset. Replaying 43 fixed candidates additionally needs data and GPU resources. |
| Matched baseline / ablation statistics | Statistics source, protocols, run lists and selected aggregate reports | Rebuild confidence intervals from original per-record prediction caches and evaluation identities, obtained separately; no waveform/GPU required for this level. |
| Attribution overlap / integrated gradients / Grad-CAM | Source, synthetic tests, bundle manifest and selected written conclusions | Numerical tests use synthetic inputs. Report replay needs complete saved analysis arrays/manifests. New inference requires the complete original ablation bundle, waveform/label inputs and compute. These are outside the HPO Release. |
| Subgroup/error analysis | Source, method/report and selected aggregate tables | Replay needs original prediction caches, exact metadata/label joins and the original metadata-audit identity file. No GPU or waveform reading is used by the main subgroup statistics program. |

The selected repository omits top-level historical `models/`, `2_transformer_implementation/`, `3_benchmarking/` and most working-copy logs/row-level files. Local-only `IG/`, `hypo1_ablation/attention/` and `transformer_eeg_normalization/` are outside this publication. A historical script referring to an omitted artifact is not automatically a runnable fresh-clone task. Do not fill gaps with different data, alter frozen hashes or claim that a skipped archival check passed.

## Environment and source checks

Install one of the environments in [ENVIRONMENT.md](ENVIRONMENT.md). Use Python 3.11 for the reference Linux/CUDA setup. Run from the repository root:

```bash
# Current selected-checkout contracts; read the reported skip count.
python -m unittest discover -s tests -v

# One-CPU synthetic runtime suite, with persisted command/environment/hash logs.
ECG_PYTHON=python bash tests/validate.slurm

# Normalization fixtures; the extraction source in 1_data_check is also required.
PYTHONPATH=scripts/normalization python -m unittest discover \
  -s scripts/normalization -p test_normalize_ecg.py -v

# Analytic IG/occlusion checks, independent of ECGs and the omitted full bundle.
HYPO1_PYTHON=python bash hypo1_ablation/attribution_overlap/run.slurm \
  test --device cpu --threads 1
```

On a cluster, use the existing CPU submission wrappers and your account/partition. Do not run dataset scans or model training on a login node. The workflow under `.github/workflows/` defines CI's current scope; a green CI result is not a fresh GPU experiment or external-artifact verification. Archive checks require the full archive restored below, not just the Git metadata subset.

## Checkpoints and Release archive

### Six final checkpoints in Git

[checkpoint_release_manifest.json](checkpoint_release_manifest.json) records every canonical weight path, SHA256, companion config/selection/history/manifest/environment file, and compatibility alias. The six models are Main V2, BiLSTM, ResNet, no positional encoding, no CNN fusion and no Transformer fusion, all seed 44. The primary Main V2 checkpoint is shared by the baseline and ablation comparisons. Alias copies preserve the original bytes; they are not independent fitted models.

This standard-library check hashes the six weights and their companion files without loading a checkpoint or using a GPU:

```bash
python - <<'PY_CHECKPOINTS'
import hashlib, json
from pathlib import Path
manifest = json.loads(Path('provenance/checkpoint_release_manifest.json').read_text())
def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()
for item in manifest['checkpoints']:
    path = Path(item['checkpoint_path'])
    assert path.stat().st_size == item['bytes'], path
    assert digest(path) == item['sha256'], path
    for companion in item['companions']:
        assert digest(companion['path']) == companion['sha256'], companion['path']
    print('VERIFIED', item['model'], path)
assert len(manifest['checkpoints']) == 6
PY_CHECKPOINTS
```

### Restore the complete current V2 search archive

Use the private [v2-artifacts-20261208 Release](https://github.com/Gina123e/ECG_transformer/releases/tag/v2-artifacts-20261208), with authenticated repository read access. Download `main_v2_valf1_43_runs.tar.gz` and `SHA256SUMS` using GitHub CLI or a signed-in browser. The following runs from a clean repository checkout with unmodified search metadata:

```bash
mkdir -p downloads
gh release download v2-artifacts-20261208 --repo Gina123e/ECG_transformer \
  --pattern 'main_v2_valf1_43_runs.tar.gz' --pattern 'SHA256SUMS' --dir downloads
(cd downloads && sha256sum --check SHA256SUMS)
# macOS alternative: (cd downloads && shasum -a 256 -c SHA256SUMS)
tar -xzf downloads/main_v2_valf1_43_runs.tar.gz -C .
PYTHON_BIN=python bash hypersearch_bench/reproduce_v2_43.slurm verify --checkpoints all
```

Preserve the `hypersearch_bench/campaigns/main_v2_valf1_43_runs/` prefix; do not use `--strip-components`. If local files differ, use a new clone instead of overwriting modified evidence. Archive contents are ordinary files, including 43 distinct best checkpoints and a duplicated best alias; the frozen verifier rejects symlinks. The complete 1,201-file archive includes 1,153 manifest-bound metadata artifacts, 44 weight paths, the manifest itself and three report files. A successful verification checks every required identity and all 43 training histories; it does not retrain.

After restoration, rebuild the stored ranking and review the fixed-candidate replay plan:

```bash
PYTHON_BIN=python bash hypersearch_bench/reproduce_v2_43.slurm report --checkpoints none
PYTHON_BIN=python bash hypersearch_bench/reproduce_v2_43.slurm \
  plan --output-root /absolute/new/v2_43_replay
```

Report output is the archive's `reports/`; wrapper logs go to `hypersearch_bench/logs/`. `plan` prints assignments without submitting jobs. Even `--checkpoints none` requires the complete archive metadata, which is not all committed to Git. The collection is 42 fresh HPO trials plus one earlier compatible training run, 37 parameter/weight configurations and 890 epochs. The published Main V2 is the earlier compatible run (`run_043`); it is not the fresh 42-run campaign's separate winner.

Fresh fixed-candidate replay is an opt-in compute task. After restoring the waveform inputs specified by the archive's `data_contract.json`, the current wrapper requires exactly three GPU nodes, six tasks and eight CPUs per task:

```bash
ECG_PYTHON=/absolute/path/to/reference/python \
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  --nodes=3 --ntasks=6 --ntasks-per-node=2 --cpus-per-task=8 \
  --gpus-per-node=1 --time=12:00:00 \
  hypersearch_bench/reproduce_v2_43.slurm replay \
  --output-root /absolute/new/v2_43_replay --data-dir "$ECG_DATA_DIR"
```

Adapt the GPU reservation flags to the site. Two workers share each GPU under the recorded protocol. A new output directory is required; the wrapper does not resume or overwrite original runs. This repeats the fixed candidates, not the original adaptive selection decisions. Earlier D256/W2 scripts retained in `hypersearch_bench/` refer to a separate historical search whose full inputs are not this Release.

## Data preparation

Follow [data/README.md](../data/README.md) for exact versions, licenses, owner-store restoration, pinned labels, raw-layout conventions, checksum verification and explicit preparation commands. Inputs are frozen PTB-XL folds 1–8/9/10 with 14,204/1,787/1,798 model records, Chapman–Shaoxing 8,795 and Georgia primary 8,486. The Georgia 8,544-record sensitivity cohort stays separate.

Outputs from `normalize_ecg.py` are full ragged normalized stores; `1_data_check/3_export_training_npz.py` then selects the existing four-class labels and first 2,500 samples. Original normalization used a broader training population before label filtering. Do not replace it with statistics refitted on the four-class subset. Synthetic normalization checks cannot certify raw-data reconstruction when source files, header repairs or the quarantine plan have not been restored.

## Current models: reevaluation and new training

Set these variables to existing verified inputs and the reference interpreter:

```bash
export ECG_PROJECT_ROOT="$PWD"
export ECG_PYTHON=/absolute/path/to/reference/python
export ECG_DATA_DIR=/absolute/path/to/data_normalized_500hz
export ECG_LABEL_DIR=/absolute/path/to/benchmd_labels
```

The configurations for the six final models are:

| Model | Configuration |
|---|---|
| Main V2 | `model/configs/best_hyperpara.yaml` |
| BiLSTM | `model/configs/baselines/bilstm_best_hyperpara_valf1.yaml` |
| ResNet | `model/configs/baselines/resnet_best_hyperpara_valf1.yaml` |
| No positional encoding | `model/configs/ablations/main_v2_no_positional.yaml` |
| No CNN fusion | `model/configs/ablations/main_v2_no_cnn_fusion.yaml` |
| No Transformer fusion | `model/configs/ablations/main_v2_no_transformer_fusion.yaml` |

Reevaluate the published Main V2 checkpoint into a **new** run directory:

```bash
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  model/train.slurm evaluate --config model/configs/best_hyperpara.yaml \
  --seed 44 --data-dir "$ECG_DATA_DIR" --label-dir "$ECG_LABEL_DIR" \
  --run-dir "$PWD/model/reproduced/main_v2_reference" \
  --checkpoint "$PWD/model/runs/main_v2/main_v2_valf1_earlystop_seed44/checkpoints/best.pt" \
  --selection "$PWD/model/runs/main_v2/main_v2_valf1_earlystop_seed44/selection.json" \
  --evaluation-id reevaluation
```

The wrapper expects one allocated GPU and eight CPUs; add the site's GPU request flag if the partition does not supply it. Output includes cohort predictions, manifests and point metrics under the new `evaluations/reevaluation/`; wrapper logs are under `model/logs/`. For the other models, use the corresponding configuration and the checkpoint/selection pair in the release manifest. Preserve the recorded configuration/source identity; the evaluator's checkpoint checks do not prove arbitrary code/config substitutions equivalent.

A deliberate new fit uses a new run ID:

```bash
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  model/train.slurm train --config model/configs/best_hyperpara.yaml \
  --seeds 44 --run-id reproduction_seed44 --output-root "$PWD/model/reproduced" \
  --data-dir "$ECG_DATA_DIR" --label-dir "$ECG_LABEL_DIR" --evaluate-after
```

Repeat only the intended configurations, using new output IDs. Runs record config, source/environment, initialization, histories, checkpoint selection and evaluation. Restore best validation weights after strict Macro-F1 patience 12 or the 100-epoch cap. The saved results are the original evidence; equal seeds do not guarantee bitwise-identical GPU fitting. Historical training/selection semantics were not modified for publication.

## Rebuild baseline and ablation confidence intervals

The two retained run lists are `baseline_bench/protocols/matched_best_hyperpara_valf1_runs.json` and `baseline_bench/protocols/main_v2_ablation_v1_runs.json`. Restore each referenced `evaluation_dir` from the authorized artifact store to its exact repository-relative location, including predictions, evaluation plans, manifests and metrics. The checkpoint/config/selection files are already in Git. A new evaluator output can also be analyzed using a new explicitly constructed run list; do not relabel it as the original cache.

With original caches restored:

```bash
PYTHON_BIN=python bash baseline_bench/benchmark.slurm \
  --protocol baseline_bench/protocols/matched_best_hyperpara_valf1.yaml \
  --runs baseline_bench/protocols/matched_best_hyperpara_valf1_runs.json \
  --bootstrap-repetitions 1000 \
  --output baseline_bench/comparisons/reproduced_matched_seed44

PYTHON_BIN=python bash baseline_bench/benchmark.slurm \
  --protocol baseline_bench/protocols/main_v2_ablation_v1.yaml \
  --runs baseline_bench/protocols/main_v2_ablation_v1_runs.json \
  --bootstrap-repetitions 1000 \
  --output baseline_bench/comparisons/reproduced_ablation_seed44
```

These are one-CPU statistics jobs with no training/inference. They check checkpoint and prediction identities, matched record IDs, labels, groups and primary masks. Each new output contains `reports/`, execution logs, run references and provenance. Never use `--allow-incomplete` to represent a complete comparison. Retained aggregate CSVs are readable without caches but do not substitute for independent metric/CI recomputation.

## Attribution overlap and Grad-CAM

`hypo1_ablation/` in Git contains source/tests and selected conclusions, not the original complete artifact bundle. Its historical `reproduce.sh` verifies every file in `provenance/bundle_manifest.json` before most modes. The checkpoint aliases alone do not satisfy that contract. **The V2 HPO Release is not the complete ablation/attribution bundle.**

For artifact-dependent ablation/IG/Grad-CAM operations, obtain the owner-supplied original bundle into a separate directory, preserving ordinary files and the recorded paths. One authorized restoration route is:

```bash
export ECG_ABLATION_BUNDLE=/absolute/path/to/original_hypo1_ablation
mkdir -p "$ECG_ABLATION_BUNDLE"
rsync -aL "${ECG_SSH_TARGET}:${ECG_REMOTE_PROJECT}/hypo1_ablation/" \
  "$ECG_ABLATION_BUNDLE/"
HYPO1_PYTHON=python bash "$ECG_ABLATION_BUNDLE/reproduce.sh" verify
HYPO1_PYTHON=python bash "$ECG_ABLATION_BUNDLE/reproduce.sh" reports
```

The first command verifies original artifacts; the second recomputes the ablation cached report under the bundle's `reproduced/` tree. They need the entire manifest-bound bundle, including prediction caches. Run analytic IG tests from the selected Git source independently using the command above.

For the existing attribution-overlap report, restore its complete saved run and use the bundle's analyzer:

```bash
HYPO1_PYTHON=python bash "$ECG_ABLATION_BUNDLE/attribution_overlap/run.slurm" \
  report --output "$ECG_ABLATION_BUNDLE/attribution_overlap/runs/main_v2_input_ig_v1" \
  --bootstrap 1000 --device cpu --threads 1

HYPO1_PYTHON=python bash "$ECG_ABLATION_BUNDLE/gradcam/run.slurm" verify \
  --output "$ECG_ABLATION_BUNDLE/gradcam/runs/main_v2_predicted_class_20261208_deterministic"
```

IG report replay uses saved numerical arrays and retains report revisions. Grad-CAM `verify` checks the restored run; `figures`/`channels` render saved results into the chosen output. New `run`, `full-ig`, `internal-ig` or `cross-institution-ig` modes need their documented prerequisite runs, inputs and compute; copying only the six model weights does not meet those prerequisites. The cross-institution implementation and frozen source belong to the original bundle's `attribution_overlap/runs/main_v2_cross_institution_correct_v1/` evidence, not a separate remote `IG/` wrapper. All source-side numerical tests and archived conclusions are narrower evidence than a fresh inference reproduction.

## Subgroup/error analysis

Restore the selected Main V2 prediction evaluation directory and `subgroup_analysis/results/subgroup_metadata_audit_20261208.json` to their original locations. Supply the external metadata and labels described in [the data guide](../data/README.md#downstream-supplementary-artifacts):

```bash
PYTHON_BIN=python bash subgroup_analysis/run_analysis.slurm \
  --ptbxl-csv /absolute/path/to/ptbxl_database.csv \
  --metadata-root "$ECG_DATA_DIR" --label-root "$ECG_LABEL_DIR" --validate-only

PYTHON_BIN=python bash subgroup_analysis/run_analysis.slurm \
  --ptbxl-csv /absolute/path/to/ptbxl_database.csv \
  --metadata-root "$ECG_DATA_DIR" --label-root "$ECG_LABEL_DIR" \
  --bootstrap-repetitions 1000 --bootstrap-seed 42 \
  --output-root "$PWD/subgroup_analysis/reproduced/run1"
```

The first checks exact cohort/label joins; the second produces new aggregate tables, confusion matrices, report, figures and manifest beneath the new output. It uses one CPU, no model inference and no waveform loading. It also writes local row-level joined/error tables; those are not included in this Git release. Optional XLSX/figure presentation utilities have additional Node/Poppler/font dependencies and are not the scientific statistics entry.

## Validation evidence and limits

The recorded checks used existing environments and original artifacts:

| Check | Recorded result | Scope |
|---|---|---|
| Reference CPU suite, Slurm `3649318.27` | 129 runtime/trainer tests, zero skips; 25 normalization tests, zero skips | Synthetic/model contracts in the original source working tree, not an end-to-end dataset rerun or automatic certification of a later trimmed checkout |
| Final checkpoint audit, Slurm `3649318.31` | Six canonical weights and companion identities matched; total 51,218,544 checkpoint bytes | File SHA256 and selected-run identity, no checkpoint inference |
| Full current V2 archive audit, Slurm `3649318.32` | 1,153 metadata artifacts, 44 weight paths, 43 histories; no missing payloads | Complete original frozen archive consistency; 43 unique training checkpoints |
| Earlier analytic/analysis audit | Seven ablation architecture tests and 26 IG numerical tests passed; subgroup preflight and 30 saved output hashes checked | Existing source/inputs; not fresh bootstrap/inference reproduction from a clone |

Steps `.31` and `.32` and their exact file identities are recorded in [checkpoint_release_manifest.json](checkpoint_release_manifest.json). Full working-copy logs remain with the owner; they are not implied to be published by a broken log link. Use the actual CI/publication validation result for this selected checkout. Earlier broad-tree counts and pass totals must not be substituted for its checks.

Known limits remain: the waveform loader relies on recorded manifests instead of rehashing all large files each run; verify transferred bytes independently. Fresh evaluation records source/config identity but does not make an arbitrary changed implementation equivalent to the original selection. Some retained historical launchers are site-specific. Full-data training, raw reconstruction, downstream cache/attribution replay and a clean package installation have not all been independently repeated for this release. Data licenses and artifact access remain prerequisites.

Use new run/output directories for deliberate reproductions. Keep command, parameter, source/input hash, environment, resource/job, progress, error and exit-status logs, including failed attempts. Never rewrite a frozen manifest or previous checkpoint to make a mismatch disappear.
