# Frozen source references for synthetic regression tests

These three files are byte-identical copies from the original project, used only
as regression references. No old run outputs, checkpoints or datasets are copied.
Do not run these historical search entry points. Training tests extract only the
required function AST; scheduler compatibility tests operate on temporary
synthetic campaigns. `test_repository.py` checks each recorded SHA256.

| Fixture | Original repository path | SHA256 |
|---|---|---|
| `patch25_search.py` | `hypersearch_bench/campaigns/patch25_v10_w2_weighted_search/frozen/source_snapshot/search_patch25_v10_w2_weighted.py` | `ccdf8bbabb35a392c19c3962f91d005a4f181fc23d1e42dba631753bd0c04185` |
| `sequential_search_frozen.py` | `hypersearch_bench/campaigns/main_v2_loss_earlystop_search/source_snapshot/hypersearch_bench/sequential_search.py` | `ab58953cfe3633ad17f40c80d0c6611e5e0a93be0cadcbd5a3ba39c551b3ccf7` |
| `sequential_search_worker2.py` | `hypersearch_bench/campaigns/main_v2_loss_earlystop_search/runtime_extensions/worker2_v1/sequential_search.py` | `40929f9da8aacbf68b8cc6ccd5bf9189a230f5fc9c911c150583115084742a04` |
