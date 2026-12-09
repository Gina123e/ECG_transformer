# Hypothesis 1: module-ablation figures

> Release note: This document preserves the original experiment methods, values, and conclusions. Files marked as external artifacts are not included in the Git release; historical "Completed" statuses do not mean that a fresh checkout contains those artifacts. Restore the required inputs before running or redrawing results; see [Reproduction and restoration scope](../../provenance/REPRODUCIBILITY.md).

These figures cover the full best V2 (seed44) and the three completed ablations only. The cancelled patch-embedding experiment is not included. Figure generation reads the frozen report; it does not train, infer, or rerun bootstrap statistics.

## Figures and signs

| Artifact | Content | Difference direction |
|---|---|---|
| Macro-F1 forest plot (external artifact, not included in the Git release: `hypo1_ablation/figures/macro_f1_paired_difference.png`), vector PDF (external artifact, not included in the Git release: `hypo1_ablation/figures/macro_f1_paired_difference.pdf`) | 9 paired contrasts across 3 datasets; all 95% CIs include zero | **Full V2 minus ablation**, raw Macro-F1 units |
| Abnormal recall forest plot (external artifact, not included in the Git release: `hypo1_ablation/figures/abnormal_recall_paired_difference.png`), vector PDF (external artifact, not included in the Git release: `hypo1_ablation/figures/abnormal_recall_paired_difference.pdf`) | 27 paired contrasts, CD / STTC / HYP × 3 datasets × 3 ablations | **Full V2 minus ablation**, percentage points |
| Original Macro-F1 table (external artifact, not included in the Git release: `hypo1_ablation/figures/original/model_ablation_macro_f1_table.png`) | 12 point estimates, unchanged from the earlier presentation | No differences shown |
| Original recall table (external artifact, not included in the Git release: `hypo1_ablation/figures/original/model_ablation_recall_table.png`) | 36 recall percentages and 27 changes, unchanged from the earlier presentation | **Ablation minus full V2**, percentage points |

The forest plots deliberately follow the statistics engine's full-minus-ablation convention. Positive values favor full V2; negative values favor the ablation. **Signs in the original recall table are the reverse of signs in the new forest plots.** Macro-F1 is not multiplied by 100; recall differences are multiplied by 100 to express percentage points.

Exp. 1 removes positional encoding and its learned scalar. Exp. 2 removes the CNN fusion Conv/BN/GELU/SE block. Exp. 3 removes both complete Transformer encoders, while retaining the original CLS+Max classification head. See the bundle's experiment protocol for full boundaries and the sample-independent CLS limitation in Exp. 3.

The 95% intervals use 1,000 identical paired bootstrap draws across models, resampling patients for PTB-XL and Chapman, and records for Georgia. They describe test-sampling uncertainty conditional on one fitted seed44 checkpoint per model. They do not include training-seed variability; comparisons are exploratory and unadjusted for multiplicity. Previously inspected tests are not new blind holdouts.

## Reproduce

From the `hypo1_ablation` directory, with Python 3.11 or newer and Matplotlib installed:

```bash
HYPO1_PYTHON=python3 bash reproduce.sh figures
```

The package entry limits numerical-library threads to one, hides GPUs, writes a timestamped log, and creates a new output below `reproduced/`. The preserved `render.sh` records the original rendering procedure and writes into the frozen `figures/` directory; use the package entry for subsequent runs so original files remain unchanged. The single plotting program also supports explicit roots and a new output:

```bash
python3 figures/plot_results.py --project-root . --output-dir reproduced/new_figure_run
```

For the original TACC environment, an existing allocation can be reused as follows, substituting an active allocation ID:

```bash
HYPO1_PYTHON=/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python \
srun --jobid=ACTIVE_ALLOCATION --partition=gpu-a100-small --account=MCB25081 \
  --time=00:05:00 --nodes=1 --ntasks=1 --cpus-per-task=1 --gres=none \
  --exact --exclusive --export=ALL bash reproduce.sh figures
```

Actual rendering used Python **3.11.18**, Matplotlib **3.11.2**, NumPy **2.2.5**, the bundled DejaVu Sans font, 1 CPU, no GPU. Completed Slurm step **3649318.9**, exit **0:0**, 2026-12-07 23:32:52–23:33:02 UTC. PNGs are 300 dpi (3780×1410 and 3780×2640); PDFs contain vector plotting elements and embedded fonts.

Inputs are `../baseline_bench/comparisons/main_v2_ablation_v1/reports/metrics.csv` and `paired_differences.csv`. The report fingerprint is `db099405c8db4ee5a6c25d0cb7f47e6fb15a3af48f0feee71c459873afb0c71a`. The script validates each plotted contrast against unrounded point estimates and exports the exact 36 input rows to plotted_contrasts.csv (external artifact, not included in the Git release: `hypo1_ablation/figures/plotted_contrasts.csv`). The plot manifest (external artifact, not included in the Git release: `hypo1_ablation/figures/plot_manifest.json`) records all input/output hashes, environment versions, program hash, command, times, and validation counts.

## Archived tables and verification

`original/` preserves the two previous PNGs and their four JSON/Markdown source records byte-for-byte. Those historical metadata correctly describe their initial creation from supplied screenshot tables; this packaging additionally verified **12 Macro-F1 entries, 36 recall entries and all 27 signed recall changes** against the full-precision frozen CSV report. Differences were checked before rounding, not subtracted from rounded table cells. Image and source checksums match the archived JSON. All checks passed.

The historical table renderer used Pillow 13.0.0 and macOS Times New Roman fonts. The archived images can be used directly; the portable new forest plots use Matplotlib's bundled font and do not depend on those macOS fonts. Exact recreation of archival table pixels requires the historical renderer and font versions recorded in the JSON; the numerical contents and new forest figures are reproducible using this folder's code and CSV inputs.

Both new PNGs and both original tables were inspected visually at completion: text is readable, no clipping or overlap is present, every interval is inside the plotting range, and dataset/class/experiment alignment matches the source rows. render log (external artifact, not included in the Git release: `hypo1_ablation/figures/render_20261207T233252Z_3649318_9.log`) preserves the successful command; preparation log (external artifact, not included in the Git release: `hypo1_ablation/figures/preparation_20261207.log`) also preserves the harmless dependency probe and two pre-compute submission retries (missing required TACC queue/time arguments). No training or inference was performed during figure preparation.
