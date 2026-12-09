# GitHub publication scope

**Published and verified on main; complete V2 archive uploaded to the Release.** See [publication_receipt.json](publication_receipt.json) for the exact code commit, asset digests and CI results.

The user authorized publication to `Gina123e/ECG_transformer` on `main`, including the current V2 collection of 43 training checkpoints. The repository remains private. The existing `main` history and `Transformer model.md` are retained; the earlier broad `codex/github-reproducibility` branch is not merged into `main`.

## Ordinary Git contents

- Data preparation and normalization source, model implementations, current configurations, search and comparison tools, ablation/attribution code, subgroup analysis, tests, dependencies, and task documentation.
- Six unique final checkpoints with their original configuration, selection, environment, history, and run manifests. Five compatibility paths hold byte-identical regular files; Git stores identical content as the same blob. These paths alone do not restore the complete historical ablation bundle.
- Current V2 search review metadata: all 43 configurations and training histories, selection/run/environment identities, run index, protocol, frozen archive manifest, and leaderboard. The full archive is a separate downloadable release asset.
- Selected aggregate comparison/subgroup results and final narrative reports. New CD waveform analysis source is included; raw traces, generated figures, and its owner-held input audits are not part of this Git release.
- Three small historical source fixtures needed by existing synthetic compatibility tests. Their original bytes and hashes are preserved in `tests/fixtures/`.

The exact list is [publish_allowlist.txt](publish_allowlist.txt). Files were selected individually; the original TACC project was not broadly staged. Main was built in an isolated checkout from its existing parent `dd15eee30d706f57182971867c557ccf932e5dc1`.

## Current V2 training archive

Release: [v2-artifacts-20261208](https://github.com/Gina123e/ECG_transformer/releases/tag/v2-artifacts-20261208).

| Asset | Contents |
|---|---|
| `main_v2_valf1_43_runs.tar.gz` | 1,201 files; 42 fresh HPO trials plus one compatible prior training |
| `SHA256SUMS` | SHA256 of the archive |

The archive is 518,518,695 compressed bytes and 569,255,356 expanded bytes. Its SHA256 is:

```text
cfba38c42cd6740247d356c7f462e53e1632d8dae759c1c927adc239903608ce
```

All 43 training weights are distinct. The archive additionally contains the byte-identical `best/hyper_best_checkpoint.pt` alias, for 44 physical checkpoint paths. The `run_043` checkpoint equals the final Main V2 checkpoint already in Git. Across both distributions there are **48 unique checkpoint hashes**.

The package includes every file bound by the unchanged original archive manifest: 1,153 metadata files and 44 weight paths, plus the manifest itself and three leaderboard/report files. Required frozen logs, source snapshots, and environments are retained. The verifier refuses symlinks inside the archive, so its files remain ordinary files. All 1,201 compressed-package members were read back and checked against their expected sizes and SHA256 values (Slurm `3649318.33`).

Read access to this private repository is required to download the assets. Follow [REPRODUCIBILITY.md](REPRODUCIBILITY.md) to download, check, extract at the repository root, and run the original full archive verifier. The checkpoint/path inventory is [checkpoint_release_manifest.json](checkpoint_release_manifest.json).

## Retained outside this publication

Raw waveform arrays and dataset mirrors, per-record labels and prediction caches, unrelated generated outputs, earlier historical search campaigns, and legacy `models/`, `2_transformer_implementation/`, and `3_benchmarking/` trees remain intact on TACC. Local-only `IG/`, `hypo1_ablation/attention/`, and `transformer_eeg_normalization/` are outside the specified TACC project. These exclusions do not remove the current V2 search weights from publication.

The complete historical ablation bundle and external subgroup inputs are not supplied by the V2 search archive. Their restoration requirements are documented in the corresponding task READMEs. No frozen manifest was pruned to make missing inputs appear verified.

## Validation and publication records

Six final checkpoints were SHA256-verified against original selections in Slurm `3649318.31`. The original complete V2 archive passed all 1,153 metadata checks, 44 weight-path checks, and 43 history audits in `3649318.32`. Package creation and readback passed in `3649318.33`. Candidate checkout test results are recorded in `PUBLICATION_VALIDATION.json`; all checks passed with explicitly documented archival skips.

Publication status, exact code commit, uploaded asset URLs, and GitHub's server-side asset digests are recorded in `publication_receipt.json` after the remote publication is verified. A manifest URL identifies its intended destination; it is not by itself proof of upload. Tests and integrity checks are not a claim that all training or data-dependent analyses have been rerun.

The operational logs, failed attempts, exact commands, environments, and source hashes remain under the original project's `provenance/reproducibility_audit/publish_scope/` and the isolated checkout's audit log directory. Original project data and concurrent work were preserved.
