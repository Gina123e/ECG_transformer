# Cross-institution internal IG comparison

All supplied correctly classified test records are analyzed; frozen-cache classification defines eligibility. Full eligible-pool coverage is recorded by the computation in coverage.csv and plan.json.

**Reference:** PTB-XL fold10 test set. Fold9 was used for validation and is not the reference here. **Comparisons:** Chapman-Shaoxing and Georgia versus PTB-XL, separately for Normal, CD, STTC and HYP and the two internal representation boundaries.

## Main results

- **Transformer input IG:** primary-reference Spearman range 0.730–0.901; top-10 overlap 30.0–80.0%; total profile-mass overlap 88.4–92.9%. 8/8 nominal Spearman intervals lie wholly above zero.
- **Patch embedding IG:** primary-reference Spearman range 0.662–0.898; top-10 overlap 10.0–90.0%; total profile-mass overlap 91.3–94.2%. 8/8 nominal Spearman intervals lie wholly above zero.

A positive correlation supports similar rankings of absolute patch positions among correctly classified records. The top-10 overlap measures whether the highest-ranked positions themselves coincide. These are different questions: a high rank correlation does not guarantee identical top patches, and a low correlation does not identify a clinical cause. The results below are descriptive and do not use an arbitrary threshold to label an institution stable.

![Mean-reference profiles](figures/cross_institution_profiles_mean.png)

![Primary Spearman comparison](figures/cross_institution_spearman_mean.png)

| Class | IG boundary | External institution | Spearman [95% CI] | Top-10 overlap [95% CI] | Mass overlap [95% CI] |
|---|---|---|---:|---:|---:|
| Normal | Transformer input IG | Chapman-Shaoxing | 0.901 [0.857, 0.908] | 0.800 [0.500, 0.800] | 0.929 [0.916, 0.933] |
| Normal | Transformer input IG | Georgia | 0.880 [0.827, 0.889] | 0.300 [0.300, 0.500] | 0.917 [0.903, 0.922] |
| Normal | Patch embedding IG | Chapman-Shaoxing | 0.878 [0.827, 0.900] | 0.500 [0.400, 0.600] | 0.926 [0.915, 0.936] |
| Normal | Patch embedding IG | Georgia | 0.867 [0.807, 0.896] | 0.100 [0.000, 0.400] | 0.915 [0.902, 0.926] |
| CD | Transformer input IG | Chapman-Shaoxing | 0.806 [0.663, 0.814] | 0.800 [0.500, 0.800] | 0.893 [0.842, 0.887] |
| CD | Transformer input IG | Georgia | 0.832 [0.686, 0.833] | 0.700 [0.500, 0.800] | 0.897 [0.844, 0.892] |
| CD | Patch embedding IG | Chapman-Shaoxing | 0.843 [0.674, 0.887] | 0.900 [0.500, 0.900] | 0.915 [0.876, 0.926] |
| CD | Patch embedding IG | Georgia | 0.898 [0.735, 0.925] | 0.700 [0.400, 0.900] | 0.920 [0.879, 0.933] |
| STTC | Transformer input IG | Chapman-Shaoxing | 0.852 [0.744, 0.842] | 0.800 [0.400, 0.800] | 0.921 [0.886, 0.913] |
| STTC | Transformer input IG | Georgia | 0.884 [0.782, 0.873] | 0.600 [0.400, 0.800] | 0.928 [0.889, 0.919] |
| STTC | Patch embedding IG | Chapman-Shaoxing | 0.878 [0.780, 0.914] | 0.900 [0.500, 0.900] | 0.942 [0.914, 0.948] |
| STTC | Patch embedding IG | Georgia | 0.853 [0.763, 0.898] | 0.900 [0.600, 0.900] | 0.942 [0.912, 0.950] |
| HYP | Transformer input IG | Chapman-Shaoxing | 0.730 [0.488, 0.700] | 0.400 [0.200, 0.600] | 0.884 [0.817, 0.863] |
| HYP | Transformer input IG | Georgia | 0.799 [0.569, 0.776] | 0.500 [0.300, 0.700] | 0.895 [0.835, 0.882] |
| HYP | Patch embedding IG | Chapman-Shaoxing | 0.662 [0.368, 0.730] | 0.400 [0.000, 0.700] | 0.917 [0.863, 0.917] |
| HYP | Patch embedding IG | Georgia | 0.785 [0.486, 0.833] | 0.200 [0.000, 0.700] | 0.913 [0.867, 0.923] |

Overlap values in the table range from 0 to 1. Top-10 overlap 0.4 means 4 shared patches out of 10. Mass overlap is the sum of the componentwise minimum of the two unit-mass mean vectors.

## Reference sensitivity

Zero-input-derived references repeat the same calculation on the same eligible records and bootstrap draws. They are a sensitivity analysis, not a second independent validation sample.

- **Transformer input IG:** zero-reference Spearman 0.919–0.977; zero-minus-mean change in Spearman 0.063–0.189; zero-reference top-10 overlap 60.0–90.0%.
- **Patch embedding IG:** zero-reference Spearman 0.946–0.972; zero-minus-mean change in Spearman 0.071–0.284; zero-reference top-10 overlap 50.0–90.0%.

[Zero-reference profiles](figures/cross_institution_profiles_zero.png) · [Zero-reference comparison](figures/cross_institution_spearman_zero.png). Paired uncertainty for the change in each cross-institution metric is in cross_institution_baseline_sensitivity.csv. Within-institution mean-versus-zero profile comparisons are in within_institution_baseline_comparisons.csv.

## Prediction-precision sensitivity

12 of 10493 frozen-cache-correct records became incorrect under the current FP32 forward pass. Primary eligibility remains fixed by the original prediction cache. The intersection of cached-correct and FP32-correct records is re-averaged separately for each class, institution, boundary and reference in fp32_correct_sensitivity.csv; retained sample counts and changes from the primary Spearman/top-10/mass-overlap metrics are reported without extra confidence intervals. Changed record IDs are listed in fp32_argmax_changed_records.csv. The audit is saved in fp32_correctness_audit.json.

## Analyzed sample counts

| Institution | Class | Correct records analyzed | Patient/group units |
|---|---|---:|---:|
| PTB-XL fold10 | Normal | 778 | 719 |
| PTB-XL fold10 | CD | 65 | 62 |
| PTB-XL fold10 | STTC | 145 | 138 |
| PTB-XL fold10 | HYP | 69 | 68 |
| Chapman-Shaoxing | Normal | 3872 | 3872 |
| Chapman-Shaoxing | CD | 330 | 330 |
| Chapman-Shaoxing | STTC | 799 | 799 |
| Chapman-Shaoxing | HYP | 119 | 119 |
| Georgia | Normal | 2032 | 2032 |
| Georgia | CD | 655 | 655 |
| Georgia | STTC | 1292 | 1292 |
| Georgia | HYP | 337 | 337 |

Full test-pool accounting from coverage.csv:

| cohort | true_class | total_primary | correct_primary | selected_correct | n_groups | accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| test | Normal | 1139 | 778 | 778 | 719 | 0.6830553116769096 |
| test | CD | 176 | 65 | 65 | 62 | 0.3693181818181818 |
| test | STTC | 226 | 145 | 145 | 138 | 0.6415929203539823 |
| test | HYP | 257 | 69 | 69 | 68 | 0.26848249027237353 |
| chapman_shaoxing | Normal | 5616 | 3872 | 3872 | 3872 | 0.6894586894586895 |
| chapman_shaoxing | CD | 1145 | 330 | 330 | 330 | 0.28820960698689957 |
| chapman_shaoxing | STTC | 1239 | 799 | 799 | 799 | 0.6448748991121872 |
| chapman_shaoxing | HYP | 795 | 119 | 119 | 119 | 0.14968553459119496 |
| georgia | Normal | 3641 | 2032 | 2032 | 2032 | 0.5580884372425158 |
| georgia | CD | 1137 | 655 | 655 | 655 | 0.5760773966578716 |
| georgia | STTC | 2225 | 1292 | 1292 | 1292 | 0.5806741573033708 |
| georgia | HYP | 1483 | 337 | 337 | 337 | 0.227242076871207 |

## Method and interpretation

The frozen main_v2 classifier is explained using true-class log-odds. Separate straight-line IG calculations start at (1) the patch-embedding representation before positional addition and CNN fusion, and (2) the Transformer-input representation after positional addition and CNN/SE fusion, before the CLS token is prepended. Each has 256 learned features by 100 patches. Raw per-lead temporal-mean or standardized-zero ECG references are propagated to the corresponding boundary; the two reference choices and boundaries are never pooled.

For ECG i and patch p, a_i[p] = sum_d |IG_i[d,p]| and v_i[p] = a_i[p] / sum_p a_i[p]. The class/institution vector is the arithmetic mean of v_i over its correctly classified ECGs. Absolute values are taken before summing features; this measures attribution magnitude, not positive versus negative contribution. Each ECG has total weight one before averaging. Signed attributions are not averaged and then rectified.

Spearman is calculated across the 100 entries of two mean vectors using average ranks for ties. Top-10 sets use descending mass with a stable lower-patch-index tie break. Exactly constant profiles have undefined Spearman and undefined top-10 agreement, rather than an artificial perfect result from tie breaking. No default Spearman p-values are used because adjacent patches are not independent observations. [SciPy Spearman documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html).

Bootstrap: 1000 replicates, seed 20261208. Within each institution and true class, sample G patient/group IDs with replacement from its G observed groups, carrying every record in that class from each sampled group. Compute record-weighted means and recompute both the PTB-XL and external mean vectors in every replicate. Replicate r uses the same PTB-XL draw for both external comparisons and the same group multiplicities for both boundaries and references. Class strata are resampled separately; this report does not estimate joint cross-class covariance. Georgia groups are record-level when patient linkage is unavailable. Nominal percentile 95% intervals are conditional on this fixed model and the observed correct-classification selection; they are not simultaneous and are not adjusted for multiple comparisons. Figures show pointwise profile intervals. Undefined bootstrap correlations are excluded from interval quantiles and their valid-draw counts are retained in the CSV, including zero if every draw is undefined. [SciPy bootstrap documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).

The estimand is consistency of recording-position importance among correctly classified ECGs, not consistency over every test ECG. The correct subsets can have different disease severity and case mix across institutions. Model training uncertainty, errors excluded by the selection, and unobserved patient linkage are not represented in these intervals.

Patch indices 0–99 span the processed 5-second recording (25 samples / 50 ms each at 500 Hz), with no beat or fiducial alignment. A shared patch position therefore does not establish that the model highlighted the same QRS, ST or T-wave region. Transformer-input vectors additionally contain CNN and global SE context. Positional structure, preprocessing and architecture can contribute to agreement. Clinical plausibility cannot be established from these mean patch-position vectors alone; this analysis does not make causal clinical claims.

## Reproducibility and validation

The report refuses maps with failed finite or completeness flags, negative/nonfinite absolute patch masses, zero total attribution, duplicate record IDs, mismatched metadata axes or an empty class. All normalized per-record, group-mean and bootstrap vectors must sum to one. Input hashes and execution metadata are in cross_institution_report_summary.json; compute provenance, model/data hashes, numerical audits and execution logs are recorded by the run in plan.json, summary.json and its log files.

mean_profiles.npz axes are [stage, baseline, institution, class, patch]. bootstrap_mean_profiles.npz adds replicate before patch. Per-record normalized profiles and bootstrap_groups_<class>.npz under each cohort retain group IDs, record-to-group mappings, bootstrap multiplicities and denominators. CSVs retain every mean patch and pointwise interval, every comparison with valid-bootstrap counts, and both reference-sensitivity analyses. PNG and PDF figures are both saved.
