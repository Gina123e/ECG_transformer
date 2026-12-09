# Cross-dataset signal distributions for four classes and 12 leads

This task reuses the data and existing four-class definition in `/work/11260/jiafeng24/ML.course/transformer.EEG/`. Main program: `1_data_check/4_plot_signal_distributions.py`; reproducible Bash/Slurm entry: `1_data_check/4_plot_signal_distributions.slurm`. Local code copies are in this directory.

## Research question

Compare the marginal distributions of normalized amplitudes for the same class and lead across three sources: `P(z_lead | class, dataset)`. This is neither a random display of selected waveforms nor a direct time-point average of recordings without heartbeat alignment.

The overview uses one lead per row and one class per column; PTB-XL is blue, Chapman-Shaoxing orange, and Georgia green. Enlarged 12-lead plots are provided for each class. The horizontal axis is the z-score obtained with the shared PTB-XL training statistics, not mV; the vertical axis is probability density, not case count. Curve height does not directly indicate disease prevalence. Class proportions are displayed separately.

## Inputs and inclusion scope

Read-only inputs: `data_normalized_500hz/{ptbxl_train,ptbxl_validation,ptbxl_test,external1_ecg_arrhythmia,external2_georgia}/signals.npy`, read recordwise using offsets. All arrays already use the same per-lead means/standard deviations from PTB-XL train (folds 1–8). No refitting, dataset-specific renormalization, additional filtering, or resampling is performed.

Fixed-statistics fingerprint: `3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5`.

The four existing project classes are `Normal / CD / STTC / HYP`, corresponding to frozen BenchMD labels 0/1/3/6. These figures do not redefine the single-label task; comorbid recordings retain their stored single-label assignments.

| Source | Four-class records | Selection basis |
| --- | ---: | --- |
| PTB-XL | 17,789 | Labels, record_id, and original_index from existing train/validation/test.npz; only NPZ metadata are read, while waveforms come from the complete normalized NPY arrays |
| Chapman-Shaoxing | 8,795 | Reuses verified four-class membership in `3_benchmarking/resnet/results/seed42/chapman_shaoxing_cohort.json` |
| Georgia | 8,486 | Reuses primary-analysis members in `georgia_cohort.json`, excluding the previously identified 58 records with all-zero seven-class indicators |
| Total | 35,070 | No waveform or record sampling |

PTB-XL train/validation/test are combined only for this descriptive full-cohort distribution analysis; partitions are unchanged and no training or model selection is performed. Train-only-reference figures and separate partition statistics are also provided.

`external1_ecg_arrhythmia` contains 45,055 usable records, a collection larger than the Chapman-Shaoxing label-reference cohort. The 34,808 records without frozen reference labels are not assigned classes; other records outside the four classes are also excluded. The full collection cannot be described as the Chapman cohort in these figures. Original records are retained for Georgia and all other exclusions; `external_exclusions.csv` records the existing selection reasons. The earlier 103 quarantined records have no usable normalized waveforms and are outside these inputs.

## Statistical method

For each included record and lead, build a histogram from all saved valid time points. Divide by the number of time points in that record, average within dataset/class, then divide by bin width to obtain density.

This corresponds to selecting a record with equal probability, then selecting a time point uniformly within that record. Each record therefore has equal weight; longer records do not contribute more. **Patients are not equally weighted**: a PTB-XL patient may have multiple records. No separate waveform-point sample or extra test job was generated.

- Full histogram interval: `[-24,24)`, bin width 0.05, with underflow/overflow bins preserving all probability mass outside the interval.
- Figures display `[-6,6]` without renormalizing to the visible interval. Out-of-view probabilities, extremes, and overflow probabilities are saved in CSV.
- Curves connect densities at histogram-bin centers; no KDE or smoothing is used.
- Exact record-weighted and time-point-weighted means, standard deviations, extrema, and out-of-view probabilities are computed in the same pass. Full histogram counts are saved in NPZ for full-range replotting.
- The same pass computes a sensitivity analysis using the first 2500 points (5 seconds), matching the current model input. The main analysis uses complete saved records.
- Per-record, per-lead mean/std/RMS values are saved without exporting copies of raw waveforms.
- `amplitude_shift_descriptive.csv` contains histogram total variation under the fixed bin definition. It is a descriptive distance, not a significance test or causal assessment.

Amplitude distributions discard temporal ordering and cross-lead dependence. Similar amplitude distributions can correspond to different rhythms/morphologies; differences can arise from case mix, devices, noise, or label definitions. These plots alone cannot establish which factor causes reduced external-model performance.

## Outputs

Remote results: `1_data_check/signal_distributions_500hz/run_<job_id>/`.

| File | Content |
| --- | --- |
| `overview_full_duration.png` | Overview of 12 leads × 4 classes across three datasets |
| `class_Normal.png`, `class_CD.png`, `class_STTC.png`, `class_HYP.png` | Enlarged 12-lead plot for each class |
| `class_proportions.png` | Class proportions and record counts in the three selected cohorts |
| `overview_first_5s.png` | First-5-second sensitivity comparison |
| `overview_full_duration_train_reference.png` | PTB-XL train-only reference |
| `ecg_signal_distributions.pdf` | The 8 vector-figure pages above |
| `distribution_summary.csv`, `class_counts.csv` | Statistics and counts for all leads and classes |
| `distributions.npz` | Full histograms and statistics for two durations and six set definitions |
| `record_features.npz` | Per-lead statistics for all records; no raw waveforms |
| `included_records.csv`, `external_exclusions.csv`, `cohort_audit.json` | Inclusion/exclusion evidence |
| `provenance.json`, `run_status.json`, `execution.log` | Input sources, code/output checksums, environment, progress, and completion status |

## Execution and reproduction

One node, one task, 4 requested CPUs, no GPU, and a 45-minute limit; numerical-library threads are fixed to 1. Uses the existing `mosaic` Python environment without installing or modifying dependencies. Each job writes to its own job directory; existing aggregate results are not recomputed or overwritten.

```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
sbatch 1_data_check/4_plot_signal_distributions.slurm
```

Replot saved statistics without rereading original waveforms:

```bash
/work/11260/jiafeng24/miniconda3/envs/mosaic/bin/python \
  1_data_check/4_plot_signal_distributions.py \
  --project-root /work/11260/jiafeng24/ML.course/transformer.EEG \
  --output-dir 1_data_check/signal_distributions_500hz/run_3646354 \
  --render-only
```

Initial job ID: `3646354`. Slurm logs: `1_data_check/normalization_input_audit/distributions_3646354.log` and `.err`. The program ran on a compute node without using or interrupting an existing GPU training allocation.

## Validation strategy

Reuse the completed normalization and saved cohorts, without another full waveform SHA256 pass or separate complete finite-value scan. During normal statistical reading, check finite values, record IDs/indices, and lengths; also verify label order, shared stats_id, and lead order. After aggregation, check histogram mass for every lead, full time-point counts, equal-record weight sums, first-5-second counts, consistency between PTB partitions and combined counts, and external four-class counts against the existing primary analysis. Then inspect final Slurm state, completion markers, images, and PDF pages.

Initial local-access failures and retries are recorded in `logs/distribution_plot_session_2026-12-05.log`, including inaccessible remote paths, an incorrect SSH alias, sandbox networking restrictions, and a macOS pycache path error with their recoveries. Production errors and retries must also be retained.

## Completed results and acceptance (2026-12-05)

Job 3646354: COMPLETED, exit 0:0, duration 00:03:02, node c304-006; program UTC start 22:48:26 and end 22:51:26. All 35070 records were used: PTB-XL combined train/validation/test 17789, Chapman 8795, Georgia 8486, without random sampling. All runtime counts, histogram mass, weighting, and cohort-consistency checks passed.

| Dataset | Normal | CD | STTC | HYP |
| --- | ---: | ---: | ---: | ---: |
| PTB-XL | 11518 | 1732 | 2080 | 2459 |
| Chapman | 5616 | 1145 | 1239 | 795 |
| Georgia | 3641 | 1137 | 2225 | 1483 |

Downloaded to local `results/signal_distributions_500hz/run_3646354/`; all 16 output SHA256 values listed in run_status.json matched. All 8 PDF pages were rendered and visually checked for axes, legends, and margins. Remote Slurm output and the empty error log were saved under local logs.

Descriptive observations: Chapman has a lower central peak and broader nearby distributions for CD leads V4/V5. Normal accounts for 42.9% in Georgia, 64.7% in PTB-XL, and 63.9% in Chapman. The first observation concerns class-conditional amplitudes; the second concerns class proportions in the selected cohorts. These figures alone cannot attribute differences to devices or populations, or assess rhythm, temporal morphology, or model performance. All class plots and controls are in the 8-page PDF.

## Combined wide-figure revision (2026-12-05)

The user requested merged, wider rows. Each lead uses a continuous horizontal axis with four classes distinguished by line style and three datasets by color; figure size is 30×24 inches with 12 rows. The amplitude range extends to [-24,24]; this remains amplitude probability density rather than a time-domain waveform. Linear and logarithmic vertical-axis versions were added; the log version displays 1e-8–10 and leaves zero-density locations blank. Out-of-range mass remains in the original overflow statistics, with no claim to display exact extreme locations. All statistics reuse distributions.npz; the original 8-page PDF and overview remain unchanged.

Reproduction submission (job 3646368 submitted):
```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
ECG_DISTRIBUTION_OUTPUT=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/signal_distributions_500hz/run_3646354 \
  sbatch 1_data_check/4_plot_signal_distributions.slurm --merged-only
```

New outputs: merged_12leads_wide.png, merged_12leads_wide_log.png, ecg_distributions_merged_wide.pdf (2 pages), and merged_render_status.json. Initial local attempts failed because sandbox process substitution was unsupported and matplotlib was unavailable; logs are in logs/merged_render.log. No dependencies were installed; rendering used the existing remote mosaic environment. The original production-code snapshot was saved separately as 4_plot_signal_distributions_original.py.

Revision acceptance: job 3646368 finished rendering at UTC 22:56:35, exit 0, taking approximately 7 seconds. SHA256 values matched for all 3 downloaded outputs; all 2 PDF pages passed visual review. The maximum out-of-range equal-record probability across dataset × class × lead combinations was approximately 0.04857%. This is not a discarded-data proportion; the original statistics retain those values.

## User correction: time axis and first-10-second bands (2026-12-05)

The two earlier amplitude-distribution versions did not match the requested figure. This revision displays 10 seconds from recording start, without R-peak/heartbeat alignment, as confirmed by the user. Each class has a 12-row figure with three datasets overlaid by color. At every time point, compute the 10%, 50%, and 90% quantiles across all available records; lines show medians and shading shows the 10%–90% range, not confidence intervals. Reuse all 35070 cohort records without sampling: the first 5000 points at 500Hz (time 0–9.998 seconds, axis to 10 seconds), without smoothing or renormalization. For records shorter than 10 seconds, include available time points only, without end padding or interpolation. Valid counts at each time point are saved in NPZ, and short-record counts in CSV. Without heartbeat alignment, the aggregate median may be flat and is not a typical individual ECG.

The same main program and Slurm resource configuration are used; job 3646375:
```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
ECG_DISTRIBUTION_OUTPUT=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/signal_distributions_500hz/run_3646354 \
  sbatch 1_data_check/4_plot_signal_distributions.slurm --time-bands
```

Outputs: time_bands_10s_{Normal,CD,STTC,HYP}.png, the 4-page ecg_time_bands_10s.pdf, time_bands_10s.npz, time_bands_10s_counts.csv, and time_bands_10s_status.json. Logs: normalization_input_audit/distributions_3646375.{log,err}. Original-record reading checks IDs, lead order, sampling rate, stats_id, and finite values; statistical checks require valid counts greater than 0 at every time point and monotonic quantiles.

Time-band acceptance: job 3646375 COMPLETED, exit0:0, duration 00:04:06, ending UTC 2026-12-05T23:05:12. All 35070 records were included. Georgia had 49 records shorter than 10 seconds (Normal24, CD2, STTC12, HYP11), leaving 35021 valid records at the final sample. SHA256 values matched for 7 downloaded outputs. Quantile-array shape (3,4,3,5000,12), finite values, time endpoints, and counts passed checks; all 4 PDF pages passed visual review.

## Selecting the clearest individual plot

At the user request, one class/lead was selected from the saved time bands. Across 4 classes × 12 leads × 3 dataset pairs, totaling 144 combinations, calculate the mean absolute difference in the 10%, 50%, and 90% quantiles across 5000 time points, in original z-score units, weighting all time points and three quantiles equally. Select the maximum. This descriptively ranks band differences; it is not a full signal-distribution distance or a significance test.

The largest difference was CD/V4, Chapman–Georgia, approximately 0.43083. All three datasets remain displayed, with unchanged shading/median definitions. Reuses time_bands_10s.npz without rereading waveforms. Outputs: largest_time_band_difference.png/.pdf, time_band_difference_ranking.csv, and focus_bands_status.json.

Reproduce job 3646388:
```bash
cd /work/11260/jiafeng24/ML.course/transformer.EEG
ECG_DISTRIBUTION_OUTPUT=/work/11260/jiafeng24/ML.course/transformer.EEG/1_data_check/signal_distributions_500hz/run_3646354 \
  sbatch 1_data_check/4_plot_signal_distributions.slurm --focus-bands
```

Execution update: 3646388 remained queued for resources; reducing TimeLimit to 2 minutes did not start it, and the queued job was canceled. Rendering ultimately used render_focus_band.sh with 1 thread and no GPU, reading saved statistics; exit 0, approximately 2 seconds. Reproduce with bash 1_data_check/render_focus_band.sh. Log: normalization_input_audit/focus_render_direct.log. Both image/PDF checksums and rendered-PDF visual review passed. Mean CD/V4 band widths: PTB-XL 1.45, Chapman 2.33, Georgia 1.10, in z-score units.

High-resolution concise version: the requested title is lead V4 — CD (conduction disturbance), with axes time (seconds) and normalized ECG, and only dataset names in the legend. Subtitle, sample counts, band widths, and footnotes were removed. Outputs: lead_V4_CD_high_resolution.png (10200×3900, 600dpi) and the corresponding vector PDF. Reused render_focus_band.sh; exit 0. Original statistics and figures are unchanged. The 2 output SHA256 checks and rendered-PDF visual review passed.
