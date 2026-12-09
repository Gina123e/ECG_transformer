# BenchMD ECG reference label audit

These files are reference labels only, NOT counts of the user's downloaded or eligible ECG samples.

Upstream repository: https://github.com/rajpurkarlab/BenchMD
Pinned commit: 2d1fe92290c65b685ad524b2f3c42306c704e212 (2023-06-26T15:08:54Z).
Original CSV byte checksums and exact pinned URLs are recorded in provenance_manifest.json and SHA256SUMS.txt.

## Labels

Use the saved `label` column unchanged. Source order: 0 normal, 1 cd, 2 mi, 3 sttc, 4 other, 5 afib, 6 hyp. For the project retain source labels 0, 1, 3, 6. A possible four-output encoding is 0->0, 1->1, 3->2, 6->3. Do not recreate labels by argmax or by inventing a priority rule.

The upstream `generate_labels.py` constructs `patient` as an uppercase recording basename without extension; this is NOT proof that it is a true person identifier. Its label tie selection uses a row-index random seed and randomly selects a maximum indicator. The saved labels, not a rerun of the generator, are the reference for this audit.

## Normalize real recording IDs before matching

- PTB-XL native 1.0.3: use official `ecg_id` as an integer, join to reference HR + five-digit zero-padded integer. Example `records500/00000/00001_hr.hea` -> ecg_id 1 -> `HR00001`. Validate this proposed bridge using the official metadata / record identity; do not infer patient independence from HR IDs. Use `filename_hr`, not records100, for the 500 Hz waveform. There can be fewer eligible real records because native 1.0.3 removed duplicate records from the original 21,837-record release.
- Chapman-Shaoxing: strip the final .hea/.mat extension and take uppercase basename, then require exact membership in `ChapmanShaoxing_record_ids.txt` or the source CSV `patient` set. The whitelist spans JS00001 through JS10646 but excludes 399 intervening IDs. DO NOT use the JS prefix, numeric range, or all of ecg-arrhythmia as Chapman membership; that source also contains Ningbo.
- Georgia: use uppercase basename such as E00001, and require exact membership in `Ga_record_ids.txt`. In a complete Challenge 2021 download, restrict the source directory to georgia; do not count PTB-XL or Chapman copies again.
- Match recording basenames once; .hea and .mat/.dat are components of one recording, not two samples. Require the waveform and header, then check 12 standard leads, 500 Hz / specified resampling, at least 2500 samples, and numerical validity separately.

## Splits and limitations

All three source CSVs have only train / val; they do not supply this project's required PTB folds 1-8 / 9 / 10. Join official PTB `patient_id` and `strat_fold` from the correct native metadata. For external tests, the existing BenchMD `val` subset and all matched mapped records are different cohorts; report which one is being counted, and do not silently mix them.

No duplicate record IDs or invalid label integers occur in any reference CSV. Georgia has 107 rows whose seven class indicators are all zero even though a label integer was saved. Their details are in Ga_zero_positive_indicator_rows.csv; 58 have a retained four-class label (13 in the val split). Keep the saved label unchanged for a faithful reference-label count and flag this limitation; any exclusion or remapping requires a separately documented decision. PTB-XL and Chapman contain no zero-indicator rows.

Derived *_lookup.csv files carry each original record ID, single label, split, and mapping-quality flags. They do not alter the labels. Reference-label distributions in the manifest are not the user's actual sample counts and must not be reported as such.
