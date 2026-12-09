# Artifact provenance and migration

## Manuscript numbering revision (2026-12-08)

The user requested step 1 only: assign figure/table numbers and repair paragraph
references for `Transformer model.md`, using the supplied 27-page PDF and 31 PNGs.
The two supplied Markdown files initially matched; the Obsidian file changed
slightly during inspection, so a frozen Vault snapshot is retained in
[`output/manuscript/audit/Transformer model.source.md`](../output/manuscript/audit/Transformer%20model.source.md).
Source files were not overwritten. No model computation or data split was changed.

[`revise_manuscript_numbering.py`](revise_manuscript_numbering.py) is the single
revision program; reproduce with `bash provenance/revise_manuscript_numbering.sh`.
It uses one local CPU process and Python's standard library. The wrapper records
the command, environment, source/code checksums, timestamps and exit status in
`logs/manuscript_numbering_*.log`; the first launcher failure is retained separately.

Deliverables: [numbering map](../output/manuscript/图表编号对照表.md),
[revised Obsidian Markdown](../output/manuscript/Transformer%20model.numbered.md),
and [self-contained ZIP with unchanged image bytes](../output/manuscript/manuscript_numbering_bundle.zip).
Numbering preserves current display order: Figures 1–11, Tables 1–10, and Tables
S1–S8. Tables 5 and 10 are transcribed into Markdown to remove their baked-in
`Table X`/`Table 1` conflicts; Table 1/Table 5 redundancy is retained for a later
structural revision. Draft-only supplementary table placeholders do not consume
numbers. All 25 PDF image objects matched their source PNG RGB pixels exactly;
six unused attachments were excluded. The revised manuscript embeds 23 unchanged
PNGs because two table images are now editable Markdown.

Validation checks 29 unique/cited float anchors, ordered first citations,
resolvable assets, unchanged original Markdown table bodies and displayed
equations, and unchanged conclusion/author-contribution sections. Full evidence,
diff, reference edits and PDF-image page mapping are in `output/manuscript/audit/`.
Sample-count, search-count, early-stopping and interpretation discrepancies are
listed in the numbering map for the next scientific revision, without silently
changing the source values or claims.

`migration_map.csv` maps original project-relative paths to canonical paths and SHA256. `artifact_manifest.json` lists verified local artifacts and recorded remote-only checkpoints. Original machine paths inside frozen config, selection and logs are intentionally not rewritten.

The original remote project is `/work/11260/jiafeng24/ML.course/transformer.EEG`. Access requires the project owner's TACC credentials and permissions; this is not a public download location. Data/checkpoints excluded from GitHub must be obtained through the documented artifact location and verified against their manifest SHA256. A missing/null SHA is not a verification pass.

`legacy_sources/` contains byte-preserved source and README versions; `legacy_experiments/` contains shared source snapshots/logs; `legacy_logs/` contains original audit/execution logs. Root task execution logs are separately stored in `logs/`. Logs and sources that changed outside frozen runs are preserved as distinct SHA256 versions, rather than overwritten.

`import_history.py` is the single administrative import program and `import_history.sh` its reproducible local CPU entry. The script requires original input directories and, for remote-recovered histories, `tmp/benchmark_remote_recovery/{models,3_benchmarking}/`. Its outputs do not depend on that temporary directory after import. Recovered files retain their original project-relative provenance, not a fictitious remote `tmp/` location.

The importer hardlinks unchanged historical payloads when possible, falls back to copying across filesystems, and verifies source/destination SHA256. Source snapshots are independent copies. Existing frozen artifacts with differing bytes are rejected. Original directories are retained. Do not modify a frozen payload through either hardlink.

Use `model/runs/index.csv` and each run's manifest to resolve model → configuration → checkpoint → predictions → metrics → logs. Historical imports are not new training runs. Hypersearch trial log intervals are indexed under `hypersearch_bench/campaigns/log_index.json`; failed starts are preserved and not counted as independent completed training.

After mirroring new canonical runs, refresh their index/artifact entries without the original directories or temporary recovery archive:

```bash
bash provenance/import_history.sh --refresh-live-index
```

This mode reads `model/runs/<model_id>/<run_id>/manifest.json` for nonhistorical runs and their checkpoints, predictions, resolved configs, environment, source snapshots and attempt logs. It does not modify any run file or the historical migration map. Index identity is the **pair of model_id and run_id**, so BiLSTM and ResNet may both use `matched_main_v1_seed42`. Existing historical rows and artifact entries remain preserved; a normal historical re-import also retains these new-run rows.

Run status, job/step and exit code are copied from the run manifest. Missing exit codes stay missing. Pending runs may be indexed; changing files are explicitly unverified observations. Completed runs must have their recorded selection/checkpoint, config, source snapshots and completed-evaluation prediction hashes available and consistent; an incomplete mirror or checksum mismatch aborts without changing either index. Previous observed hashes of evolving live artifacts are retained in the artifact entry. A refresh reports locally observed state, not a new Slurm status check or training-completion certification.

## GitHub connection check (2026-12-08)

Historical connection attempts below precede the later TACC Git setup. Current
branch, remote and handoff status are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md#git-handoff).

GitHub connection could not be initiated: plugin discovery returned `DISABLED_BY_ADMIN` and `NOT_AVAILABLE`. The local `gh` executable is absent, and `git remote -v` returned no remotes. No account authorization or repository upload occurred. An administrator must enable the GitHub plugin before retrying the connection. Verification commands, environment, repository revision and results are recorded in [the connection log](logs/github_connection_20261208.jsonl).

The user subsequently identified the account as `https://github.com/Gina123e`. A Chrome tab for that profile exists, but browser attachment failed with “Browser attachment requires a network policy. Update the Codex desktop app to the latest version and retry.” The public web reader also could not open the profile. Login status remains unverified; no browser connection or account authorization was established. These separate browser and web-reader failures are preserved in the same connection log.

Online Markdown editing target: `Gina123e/ECG_transformer`, branch `main`, file `Transformer model.md` (2026-12-08). Web-reader access failed; a public unauthenticated raw-file GET initially failed DNS resolution in the sandbox, then returned HTTP 404 with approved network access. The file has not been read or changed, and no local copy was found. HTTP 404 does not distinguish a private repository from an absent path. Editing awaits the requested changes and usable document access; all attempts are in the connection log.

## GitHub and reproducibility handoff (2026-12-08)

[Repository organization and per-task reproducibility](REPRODUCIBILITY.md) records
the scope, completed checks, failures/retries and remaining artifact requirements.
[Environment dependencies](ENVIRONMENT.md) explains the new root requirements and
the unchanged reference CUDA lock. `audit_repository.py` is the single
administrative inspection entry; use its logged one-CPU Bash wrapper
`bash provenance/audit_repository.sh --checks`. It inventories only Git publish
candidates and does not train, delete or rewrite scientific artifacts. Detailed
run outputs are retained in `reproducibility_audit/` and `logs/`.
