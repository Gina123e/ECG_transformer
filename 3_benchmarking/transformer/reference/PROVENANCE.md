# Transformer reference provenance

Verified on 2026-12-03. This document defines the reference architecture and source evidence. The completed course run, its actual hyperparameters and measured performance are recorded in the root README.

## Course architecture requirement clarification

The preserved architecture below describes completed reference-baseline job 3639381. It is not the final Part 5 course architecture: the course explicitly requires fixed-length non-overlapping temporal patches and an independent linear projection of each multi-lead patch, positional encoding, and 2–4 encoder blocks. The reference overlapping Conv/BN/GELU/SE tokenizer does not implement that specified input representation. A two-layer course model should use the specified patch-and-projection scheme. The original baseline source, weights and measured results remain unchanged; no new model has been run for this clarification.

## Pinned source

- Author/repository: Nicholas Kanos, `NicholasKanos/PTBXL-Dataset-Thesiswork`.
- Commit: `ee7a3998d145ef1dea868a408517bb30ec6638d5`.
- Model source: [src/models/torch_models/transformer.py](https://github.com/NicholasKanos/PTBXL-Dataset-Thesiswork/blob/ee7a3998d145ef1dea868a408517bb30ec6638d5/src/models/torch_models/transformer.py).
- Source SHA-256: `c440ab57d8dc905232d72a12c7021f83194871dbec75a0b25e82a9c3c1ce58c9` (recomputed from the previously downloaded source).
- Factory routing: [src/models/torch_models/model_selector.py](https://github.com/NicholasKanos/PTBXL-Dataset-Thesiswork/blob/ee7a3998d145ef1dea868a408517bb30ec6638d5/src/models/torch_models/model_selector.py).

The separate root-level `models/torch_models/transformer.py` is an older architecture with width 32, two heads and two layers. It is not the reference used here. The relevant defaults are those of `build_model`, not the larger defaults of the model class constructor.

## Architecture to preserve

- Input: float32 ECG, `[batch, 12, 2500]` for five seconds at 500 Hz.
- Convolutional patch stem: `Conv1d(12,80,kernel=32,stride=16,padding=16,bias=False)`, batch normalization and GELU, followed by `Conv1d(80,160,kernel=7,padding=3,bias=False)`, batch normalization and GELU.
- Squeeze-excitation: global mean pooling and `160 -> 20 -> 160` linear layers with GELU and sigmoid.
- 157 patch tokens plus one learned CLS token; sinusoidal positions with a learnable scalar and an 8192-position buffer.
- Four Transformer encoder layers: width 160, five attention heads, GELU, pre-normalization, batch-first layout and dropout 0.30.
- Feed-forward width is **2560 (16 times the model width)**. The source computes `d_model * max(1, 4 * mlp_ratio)` with `mlp_ratio=4`; replacing this with the usual fourfold expansion changes the reference architecture.
- Concatenate the CLS representation and mean of the patch representations. Head: `LayerNorm(320) -> Linear(320,160) -> GELU -> Dropout(0.30) -> Linear(160,4)`.

This Transformer includes a convolutional patch stem. It should not be described as having no convolutional layers.

Preserve reference initialization: PyTorch `TransformerEncoder` clones one initialized layer into independent layers with equal initial parameter values. The layers do not share parameters. Do not independently reinitialize each clone without documenting that change. Preserve the source's CLS truncated-normal initialization, standard module defaults and initial positional scale of 1.0.

## Course protocol and evaluation

Use the existing normalized five-second NPZ files and their recorded class order: `Normal, CD, STTC, HYP`. Do not apply the reference loader's additional per-record z-score normalization to these inputs. Use official PTB-XL folds 1-8 for training, fold 9 for validation and fold 10 for testing, with seed 42 and cross-entropy for the four mutually exclusive classes. Select the checkpoint using validation macro-F1; evaluate the held-out test set after selection. Save class order, split identifiers, full configuration, logs and checkpoint state, and load the selected checkpoint strictly.

These are explicit adaptations. [The source training entry point](https://github.com/NicholasKanos/PTBXL-Dataset-Thesiswork/blob/ee7a3998d145ef1dea868a408517bb30ec6638d5/src/train_lightning.py) instead uses ten-second signals, eight SCP labels, multilabel BCE and an 80/20 patient-group split. Report this work as a reference-architecture reproduction under the course protocol, not a direct reproduction of the repository's eight-label performance numbers.

Do not reuse [src/eval.py](https://github.com/NicholasKanos/PTBXL-Dataset-Thesiswork/blob/ee7a3998d145ef1dea868a408517bb30ec6638d5/src/eval.py) for partitioning: it creates a new record-wise random split instead of reusing the patient-group split used during training. Its evaluation partition can therefore contain training records. Use and verify the saved official-fold partitions throughout.

## Source licensing status

The pinned [README](https://github.com/NicholasKanos/PTBXL-Dataset-Thesiswork/blob/ee7a3998d145ef1dea868a408517bb30ec6638d5/README.md) states that the repository is MIT licensed. However, the complete cached [repository tree](https://api.github.com/repos/NicholasKanos/PTBXL-Dataset-Thesiswork/git/trees/ee7a3998d145ef1dea868a408517bb30ec6638d5?recursive=1), whose `sha` matches the pinned commit and whose `truncated` flag is false, contains no standalone LICENSE, LICENCE or COPYING file. A full license text and copyright notice were not verified. Retain author and source attribution and describe the status accurately as a README license statement without a verified standalone license file.

## Publication and reported-score provenance

The primary published source checked is Nicholas Kanos, *A Comparative Study of Deep Learning Architectures for Multi-Label Electrocardiogram Classification*, Youngstown State University master's thesis, December 2025: [official OhioLINK PDF](https://etd.ohiolink.edu/acprod/odb_etd/ws/send_file/send?accession=ysu176478230319366&disposition=inline). Its section 3.6 links this repository. The same-titled conference work has [DOI 10.32473/flairs.39.1.141824](https://doi.org/10.32473/flairs.39.1.141824). The numerical citations in this record use the official thesis, printed pages 26–27 (PDF pages 32–33).

The thesis Table 1 reports Transformer accuracy .971, micro-F1 .91, macro-F1 .89, precision .91 and recall .95; section 5.5 reports macro-AUC .984. These are author-reported eight-label scores, not measurements of our four-class model. The thesis does not clearly define the averaging convention for accuracy/precision/recall or give official fold IDs; do not substitute our definitions. The README separates the thesis training settings from the current course run.

A read-only inspection of the pinned complete repository tree and all 18 notebooks found no committed metrics/checkpoint/log that establishes a measured result for the exact D160/5-head/4-layer/FFN2560 factory configuration. This does not show that the author's run did not exist; it limits what the public repository independently establishes.

The saved output in [Transformer_OSC2.ipynb](https://github.com/NicholasKanos/PTBXL-Dataset-Thesiswork/blob/ee7a3998d145ef1dea868a408517bb30ec6638d5/notebooks/individual_notebooks/Transformer_OSC2.ipynb), cell index 12 / execution count 13, reports macro ROC-AUC 0.9325960384436158 and rounded macro/micro F1 .65/.72. Cell 8 instead defines a D32, two-head, two-layer model with a linear input projection and mean pooling. It is not the pinned modern factory architecture used here. Its prior-cell training accuracy .9347 is not a test accuracy. Do not attribute these notebook values, the CNN–Transformer notebook's AUC, or the Universal notebook's XResNet result to the present reference configuration.
