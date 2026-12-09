#!/usr/bin/env python3
"""Compact ECG Transformer: train on PTB-XL 1–8, select on 9, test separately.

Consumes the existing normalized 500 Hz data without normalizing again. Three
independent, single-block local branches feed a shared, token-wise scale gate.
Patch tokens already receive fixed sinusoidal positions; --readout cls replaces
mean pooling with one learned CLS query attending over all 500 fused tokens.
No test/external waveform is loaded by train. Run `--help` for entry points.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import platform
import random
import shlex
import sys
import time

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

CLASSES = ("Normal", "CD", "STTC", "HYP")
COUNTS = {"train": 14204, "validation": 1787, "test": 1798}
FOLDS = {"train": set(range(1, 9)), "validation": {9}, "test": {10}}
STATS_ID = "3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5"
EXTERNAL = {"chapman_shaoxing": ("external1_ecg_arrhythmia", 8795),
            "georgia": ("external2_georgia", 8486)}
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
ARCHITECTURE = {"input": [12, 2500], "sampling_rate": 500, "patch_samples": 5,
                "tokens": 500, "embedding": 128, "windows": [5, 10, 20],
                "blocks_per_branch": 1, "heads": 4, "feedforward": 256,
                "pre_norm": True, "branch_final_norm": True, "dropout": 0.1,
                "position": "fixed_sinusoidal", "gate": [384, 32, 3],
                "readout": "mean", "pooling": "time_mean_after_scale_fusion", "classes": list(CLASSES)}
LOG = logging.getLogger("token_scale_transformer")


def architecture_for(readout):
    """Record the selected readout in the frozen architecture fingerprint."""
    require(readout in ("mean", "cls"), "Unknown readout")
    architecture = {key: value for key, value in ARCHITECTURE.items()
                    if key != "cls_readout"}
    architecture["readout"] = readout
    architecture["pooling"] = ("time_mean_after_scale_fusion" if readout == "mean"
                                else "cls_attention_pooling_after_scale_fusion")
    if readout == "cls":
        architecture["cls_readout"] = {
            "learned_tokens": 1, "embedding": 128, "heads": 4, "dropout": 0.1,
            "query": "learned_cls", "key_value": "all_500_fused_patch_tokens",
            "residual": "cls_plus_attention", "layer_norm": "after_residual",
            "feedforward": False, "extra_encoder_blocks": 0,
            "cls_initialization": "normal_std_0.02",
            "patch_positions": "existing_fixed_sinusoidal_added_before_local_branches"}
    return architecture


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write(path, writer):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_json(path, value):
    atomic_write(path, lambda stream: stream.write((json.dumps(value, indent=2, sort_keys=True,
                                                               allow_nan=False) + "\n").encode()))


def save_checkpoint(path, value):
    atomic_write(path, lambda stream: torch.save(value, stream))


def load_checkpoint(path):
    # Only load this program's trusted checkpoints; RNG state includes Python/NumPy objects.
    return torch.load(path, map_location="cpu", weights_only=False)


def file_identity(path):
    stat = Path(path).stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def rng_state(generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "loader": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    if state["cuda"] is not None:
        require(torch.cuda.is_available(), "CUDA checkpoint requires CUDA to resume")
        torch.cuda.set_rng_state_all(state["cuda"])


class WindowBranch(nn.Module):
    """Exactly one encoder block; windows share parameters within this branch."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.encoder = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(128)

    def forward(self, tokens):
        batch, length, channels = tokens.shape
        windows = tokens.reshape(batch * (length // self.window), self.window, channels)
        return self.norm(self.encoder(windows)).reshape(batch, length, channels)


class TokenScaleTransformer(nn.Module):
    """Output logits[B,4]; return_gate=True also returns weights[B,3,500]."""

    def __init__(self, readout=None):
        super().__init__()
        self.readout = ARCHITECTURE["readout"] if readout is None else readout
        require(self.readout in ("mean", "cls"), "Unknown readout")
        self.patch = nn.Conv1d(12, 128, kernel_size=5, stride=5)
        position = torch.arange(500, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, 128, 2, dtype=torch.float32)
                                * (-math.log(10000.0) / 128))
        encoding = torch.zeros(500, 128)
        encoding[:, 0::2] = torch.sin(position * frequencies)
        encoding[:, 1::2] = torch.cos(position * frequencies)
        self.register_buffer("position", encoding.unsqueeze(0))
        self.branches = nn.ModuleList(WindowBranch(window) for window in (5, 10, 20))
        self.gate = nn.Sequential(nn.Linear(384, 32), nn.GELU(), nn.Linear(32, 3))
        if self.readout == "cls":
            # One global query reads the fused sequence without changing local windows.
            self.cls_token = nn.Parameter(torch.empty(1, 1, 128))
            nn.init.normal_(self.cls_token, std=0.02)
            self.cls_attention = nn.MultiheadAttention(128, 4, dropout=0.1, batch_first=True)
            self.cls_dropout = nn.Dropout(0.1)
            self.cls_norm = nn.LayerNorm(128)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(128, 4))

    def pool(self, fused):
        if self.readout == "mean":
            return fused.mean(dim=1)
        query = self.cls_token.expand(fused.shape[0], -1, -1)
        attended, _ = self.cls_attention(query, fused, fused, need_weights=False)
        return self.cls_norm(query + self.cls_dropout(attended)).squeeze(1)

    def forward(self, waveform, return_gate=False):
        require(waveform.ndim == 3 and tuple(waveform.shape[1:]) == (12, 2500),
                "Expected waveform[B,12,2500]")
        tokens = self.patch(waveform).transpose(1, 2) + self.position
        features = [branch(tokens) for branch in self.branches]
        weights = self.gate(torch.cat(features, dim=-1)).softmax(dim=-1)
        fused = (torch.stack(features, dim=2) * weights.unsqueeze(-1)).sum(dim=2)
        logits = self.head(self.pool(fused))
        return (logits, weights.transpose(1, 2)) if return_gate else logits


def inspect_internal(directory, include_test=True):
    """Read IDs/folds/provenance only, including optional test leakage audit; never X/y."""
    manifest_path = directory / "training_npz_manifest.json"
    manifest = read_json(manifest_path)
    require(manifest.get("complete") is True and manifest.get("stats_id") == STATS_ID,
            "Incomplete export or unexpected training normalization statistics")
    entries = {item["split"]: item for item in manifest["splits"]}
    require(set(entries) == set(COUNTS), "Unexpected manifest splits")
    metadata, identities = {}, {}
    for split in (COUNTS if include_test else ("train", "validation")):
        count, entry = COUNTS[split], entries[split]
        require(entry.get("complete") is True and entry["n_records"] == count
                and entry["shape"] == [count, 12, 2500] and entry["dtype"] == "float32"
                and len(entry.get("npz_sha256", "")) == 64, "Invalid export entry: " + split)
        path = directory / (split + ".npz")
        identity = file_identity(path)
        require(identity["bytes"] == entry["bytes"], "NPZ byte count changed: " + split)
        with np.load(path, allow_pickle=False) as archive:
            meta = {key: archive[key] for key in ("record_id", "patient_id", "strat_fold",
                    "class_names", "stats_id", "sampling_rate", "normalization_applied", "split")}
        require(meta["class_names"].tolist() == list(CLASSES) and meta["split"].item() == split,
                "Class order/split mismatch")
        require(meta["stats_id"].item() == STATS_ID and meta["sampling_rate"].item() == 500
                and bool(meta["normalization_applied"].item()), "Normalization provenance mismatch")
        require(all(meta[key].shape == (count,) for key in ("record_id", "patient_id", "strat_fold")),
                "Metadata length mismatch")
        require(set(meta["strat_fold"].tolist()) == FOLDS[split], "Official folds changed: " + split)
        require(len(set(map(str, meta["record_id"]))) == count
                and all(str(value).strip() not in ("", "nan", "None") for value in meta["patient_id"]),
                "Missing/duplicate identifiers")
        metadata[split] = meta
        identities[split] = dict(identity, manifest_npz_sha256=entry["npz_sha256"],
                                 metadata_sha256=fingerprint({key: value.tolist() for key, value in meta.items()}))
    names = list(metadata)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            for key in ("record_id", "patient_id"):
                require(not set(map(str, metadata[left][key])) & set(map(str, metadata[right][key])),
                        f"{key} leakage: {left}/{right}")
    return metadata, {"manifest_sha256": sha256(manifest_path), "stats_id": STATS_ID,
                      "splits": identities, "waveform_verification":
                      "existing manifest SHA256 plus file size/mtime; no repeated full waveform hash scan",
                      "test_access_before_selection": "identifiers/folds/provenance only"}


def inspect_external(project, name):
    """Validate the already frozen reference cohort using metadata only."""
    source, count = EXTERNAL[name]
    directory = project / "data_normalized_500hz" / source
    cohort_path = project / "3_benchmarking/resnet/results/seed42" / (name + "_cohort.json")
    cohort, manifest = read_json(cohort_path), read_json(directory / "manifest.json")
    audit = cohort["audit"]
    require(audit["stats_id"] == STATS_ID and audit["class_names"] == list(CLASSES)
            and audit["primary_records"] == count and audit["crop"] == "first_2500_samples",
            "Frozen cohort protocol mismatch: " + name)
    require(manifest.get("complete") is True and manifest["stats_id"] == STATS_ID
            and manifest["sampling_rate"] == 500 and manifest["split"] == source
            and manifest["canonical_leads"] == LEADS, "External source provenance mismatch")
    records_path = directory / "records.jsonl"
    records_hash = sha256(records_path)
    require(records_hash == audit["records_sha256"] == manifest["sha256"]["records.jsonl"],
            "External record metadata changed")
    with records_path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    require(len(records) == manifest["n_records"], "External metadata count changed")
    selected = [row for row in cohort["selected"] if not row["all_indicators_zero"]]
    require(len(selected) == count and len({row["record_id"] for row in selected}) == count,
            "Frozen primary cohort count/IDs changed")
    for row in selected:
        index = row["original_index"]
        require(isinstance(index, int) and 0 <= index < len(records), "Invalid external source index")
        record = records[index]
        require(row["record_id"] == record["record_id"] and row["n_samples"] == record["n_samples"]
                and row["n_samples"] >= 2500 and row["y"] in range(4), "External record alignment changed")
    identity = {"source": source, "cohort_sha256": sha256(cohort_path),
                "manifest_sha256": sha256(directory / "manifest.json"),
                "records_sha256": records_hash, "primary_records": count,
                "signals": file_identity(directory / "signals.npy"),
                "offsets": file_identity(directory / "offsets.npy"),
                "normalization_reader_sha256": sha256(project / "data_normalized_500hz/load_normalized.py")}
    return selected, identity, audit


def inspect_all(project):
    metadata, internal = inspect_internal(project / "data_normalized_500hz")
    external = {name: inspect_external(project, name)[1] for name in EXTERNAL}
    return metadata, {"internal": internal, "external": external}


def load_split(directory, split):
    LOG.info("Loading existing normalized %s.npz; no normalization or waveform prescan", split)
    with np.load(directory / (split + ".npz"), allow_pickle=False) as archive:
        x, y = archive["X"], archive["y"]
    require(x.shape == (COUNTS[split], 12, 2500) and x.dtype == np.float32,
            "Expected float32 X[N,12,2500]")
    require(y.shape == (COUNTS[split],) and y.dtype == np.int64 and np.isin(y, np.arange(4)).all(),
            "Expected four-class int64 y[N]")
    LOG.info("Loaded split=%s records=%d class_counts=%s", split, len(y), np.bincount(y, minlength=4).tolist())
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))


class ExternalDataset(Dataset):
    """Read-only mmap and copied first-five-second crops; safe with loader workers."""

    def __init__(self, directory, selected):
        self.directory, self.selected = Path(directory), selected
        self.signals = self.offsets = self.pid = None

    def __len__(self):
        return len(self.selected)

    def __getitem__(self, index):
        if self.pid != os.getpid():
            manifest = read_json(self.directory / "manifest.json")
            self.signals = np.load(self.directory / "signals.npy", mmap_mode="r", allow_pickle=False)
            self.offsets = np.load(self.directory / "offsets.npy", mmap_mode="r", allow_pickle=False)
            require(self.signals.dtype == np.float32 and self.signals.shape == tuple(manifest["shape"])
                    and self.signals.ndim == 2 and self.signals.shape[1] == 12, "Invalid signals.npy")
            require(self.offsets.dtype == np.int64 and self.offsets.shape == (manifest["n_records"] + 1,)
                    and self.offsets[0] == 0 and self.offsets[-1] == len(self.signals)
                    and np.all(np.diff(self.offsets) > 0), "Invalid offsets.npy")
            self.pid = os.getpid()
        row = self.selected[index]
        start, stop = map(int, self.offsets[row["original_index"]:row["original_index"] + 2])
        require(stop - start == row["n_samples"] and stop - start >= 2500, "External crop length changed")
        crop = np.array(self.signals[start:start + 2500].T, dtype=np.float32, order="C", copy=True)
        return torch.from_numpy(crop), torch.tensor(row["y"], dtype=torch.long)

    def __getstate__(self):
        return dict(self.__dict__, signals=None, offsets=None, pid=None)


def metrics_from_cm(cm):
    support, predicted = cm.sum(1), cm.sum(0)
    diagonal = cm.diagonal().astype(float)
    recall = np.divide(diagonal, support, out=np.zeros(4), where=support > 0)
    f1 = np.divide(2 * diagonal, support + predicted, out=np.zeros(4), where=support + predicted > 0)
    accuracy = float(diagonal.sum() / cm.sum())
    return {"macro_f1": float(f1.mean()), "micro_f1": accuracy, "accuracy": accuracy,
            "balanced_accuracy": float(recall[support > 0].mean())}


def confusion(y, prediction):
    return np.bincount(4 * y + prediction, minlength=16).reshape(4, 4)


def full_metrics(y, probabilities):
    require(probabilities.shape == (len(y), 4) and np.isfinite(probabilities).all()
            and np.allclose(probabilities.sum(1), 1, atol=1e-5), "Invalid softmax predictions")
    cm = confusion(y, probabilities.argmax(1))
    result, per_class, aucs = metrics_from_cm(cm), {}, []
    for index, name in enumerate(CLASSES):
        tp, support, predicted = int(cm[index, index]), int(cm[index].sum()), int(cm[:, index].sum())
        auc = float(roc_auc_score(y == index, probabilities[:, index])) if 0 < support < len(y) else None
        aucs.append(auc)
        per_class[name] = {"precision": tp / predicted if predicted else 0.0,
                           "recall": tp / support if support else 0.0,
                           "f1": 2 * tp / (support + predicted) if support + predicted else 0.0,
                           "support": support, "auroc_ovr": auc}
    return dict(result, n_records=len(y), confusion_matrix=cm.tolist(), per_class=per_class,
                macro_auroc_ovr=float(np.mean(aucs)) if all(auc is not None for auc in aucs) else None)


def bootstrap_macro_f1(y, prediction, groups, repetitions, seed, unit):
    unique, inverse = np.unique(groups, return_inverse=True)
    grouped = np.zeros((len(unique), 4, 4), dtype=np.int64)
    np.add.at(grouped, (inverse, y, prediction), 1)
    rng = np.random.default_rng(seed)
    estimates = [metrics_from_cm(grouped[rng.integers(0, len(unique), size=len(unique))].sum(0))["macro_f1"]
                 for _ in range(repetitions)]
    return {"metric": "macro_f1", "confidence": 0.95, "repetitions": repetitions, "seed": seed,
            "unit": unit, "groups": len(unique), "method": "cluster percentile bootstrap",
            "all_records_of_sampled_group_retained": True,
            "interval": np.percentile(estimates, [2.5, 97.5]).tolist()}


def run_epoch(model, loader, device, optimizer=None, class_weights=None, save_gates=0, label="epoch"):
    training = optimizer is not None
    model.train(training)
    truth, probabilities, gates = [], [], []
    loss_sum = denominator_sum = 0.0
    started = time.monotonic()
    with torch.set_grad_enabled(training):
        for batch_index, (x, y) in enumerate(loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            require(bool(torch.isfinite(x).all()), "Non-finite input encountered in " + label)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, weights = model(x, return_gate=True)
            losses = nn.functional.cross_entropy(logits, y, weight=class_weights, reduction="none")
            denominator = class_weights[y].sum() if class_weights is not None else len(y)
            loss = losses.sum() / denominator
            require(bool(torch.isfinite(loss)), "Non-finite loss in " + label)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            loss_sum += float(losses.detach().sum())
            denominator_sum += float(denominator)
            truth.append(y.detach().cpu().numpy())
            probabilities.append(logits.detach().softmax(1).cpu().numpy())
            remaining = save_gates - sum(len(gate) for gate in gates)
            if remaining > 0:
                gates.append(weights[:remaining].detach().cpu().numpy())
            if batch_index == 0 or (batch_index + 1) % 25 == 0 or batch_index + 1 == len(loader):
                LOG.info("PROGRESS %s batches=%d/%d seconds=%.1f", label, batch_index + 1,
                         len(loader), time.monotonic() - started)
    y, prob = np.concatenate(truth), np.concatenate(probabilities)
    metrics = dict(metrics_from_cm(confusion(y, prob.argmax(1))), loss=loss_sum / denominator_sum,
                   seconds=time.monotonic() - started)
    return metrics, y, prob, np.concatenate(gates) if gates else None


def make_loader(dataset, args, shuffle=False, generator=None):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, generator=generator,
                      num_workers=args.workers, pin_memory=args.device == "cuda", drop_last=False)


def write_history(path, history):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(history[0]))
    writer.writeheader()
    writer.writerows(history)
    atomic_write(path, lambda stream: stream.write(buffer.getvalue().encode()))


def train(args):
    output, project = args.output_dir, args.project_root
    require(not (output / "selection.json").exists(), "Run is already frozen; use a new output directory")
    _, data = inspect_all(project)
    optimization = {key: getattr(args, key) for key in ("lr", "weight_decay", "batch_size", "epochs",
                    "patience", "min_delta", "class_weights", "seed", "workers", "threads", "device")}
    config = {"schema": 1, "architecture": ARCHITECTURE, "optimization": optimization,
              "training_details": {"precision": "float32", "optimizer": "AdamW", "betas": [0.9, 0.999],
                                   "eps": 1e-8, "gradient_clip_norm": 1.0, "scheduler": None,
                                   "drop_last": False, "sampling": "uniform shuffled training records"},
              "source_sha256": sha256(__file__), "data": data,
              "selection": "maximum fold-9 macro-F1; earliest epoch wins exact ties",
              "early_stopping": "patience since improvement greater than min_delta over stopping anchor",
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "numpy": np.__version__, "sklearn": sklearn.__version__}}
    config_hash = fingerprint(config)
    if args.resume:
        require((output / "last.pt").exists() and read_json(output / "config.json") == config,
                "Resume requires last.pt and identical source/config/environment/data")
    else:
        require(not (output / "config.json").exists(), "Output contains a run; use --resume or a new directory")
        write_json(output / "config.json", config)
        atomic_write(output / "source_snapshot.py", lambda stream: stream.write(Path(__file__).read_bytes()))
    datasets = {split: load_split(project / "data_normalized_500hz", split) for split in ("train", "validation")}
    counts = torch.bincount(datasets["train"].tensors[1], minlength=4)
    require(bool((counts > 0).all()), "Training must contain all four classes")
    weights = (len(datasets["train"]) / (4 * counts.float())).to(args.device) if args.class_weights == "balanced" else None
    write_json(output / "training_labels.json", {"class_names": list(CLASSES), "counts": counts.tolist(),
               "class_weights": weights.cpu().tolist() if weights is not None else None,
               "weight_source": "training folds 1–8 only"})
    model = TokenScaleTransformer().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = make_loader(datasets["train"], args, True, generator)
    val_loader = make_loader(datasets["validation"], args)
    history, best_score, best_epoch, anchor, stale, start = [], -1.0, 0, -1.0, 0, 1
    best_state = None
    if args.resume:
        state = load_checkpoint(output / "last.pt")
        require(state["config_fingerprint"] == config_hash, "Checkpoint configuration changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best_score, best_epoch = state["history"], state["best_score"], state["best_epoch"]
        anchor, stale, start = state["anchor"], state["stale"], state["epoch"] + 1
        # last.pt is the single committed transaction. A crash between checkpoint
        # exports is repaired from its embedded best-model payload.
        best_state = state["best_checkpoint"]
        require(best_state["config_fingerprint"] == config_hash and best_state["epoch"] == best_epoch
                and best_state["score"] == best_score, "best.pt and last.pt disagree")
        save_checkpoint(output / "best.pt", best_state)
        restore_rng(state["rng"], generator)
        LOG.info("RESUME start_epoch=%d best_epoch=%d best_macro_f1=%.6f", start, best_epoch, best_score)
    for epoch in range(start, args.epochs + 1):
        if stale >= args.patience:
            break
        train_metrics, _, _, _ = run_epoch(model, train_loader, args.device, optimizer, weights,
                                          label=f"train epoch={epoch}")
        val_metrics, _, _, _ = run_epoch(model, val_loader, args.device, class_weights=weights,
                                        label=f"validation epoch={epoch}")
        score = val_metrics["macro_f1"]
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {"model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                          "epoch": epoch, "score": score, "config_fingerprint": config_hash}
        if score > anchor + args.min_delta:
            anchor, stale = score, 0
        else:
            stale += 1
        history.append(dict(epoch=epoch, **{"train_" + key: value for key, value in train_metrics.items()},
                            **{"validation_" + key: value for key, value in val_metrics.items()},
                            best_epoch=best_epoch, patience_used=stale))
        save_checkpoint(output / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "epoch": epoch, "history": history, "best_score": best_score,
                        "best_epoch": best_epoch, "anchor": anchor, "stale": stale,
                        "rng": rng_state(generator), "config_fingerprint": config_hash,
                        "best_checkpoint": best_state})
        save_checkpoint(output / "best.pt", best_state)
        write_history(output / "history.csv", history)
        LOG.info("EPOCH %d train_loss=%.6f validation_macro_f1=%.6f best_epoch=%d patience=%d/%d",
                 epoch, train_metrics["loss"], score, best_epoch, stale, args.patience)
    require(best_epoch > 0, "No completed training epoch")
    write_history(output / "history.csv", history)
    write_json(output / "selection.json", {"frozen": True, "frozen_at": utcnow(),
               "best_epoch": best_epoch, "best_validation_macro_f1": best_score,
               "checkpoint": "best.pt", "checkpoint_sha256": sha256(output / "best.pt"),
               "config_fingerprint": config_hash, "source_sha256": config["source_sha256"],
               "data_fingerprint": fingerprint(data), "completed_epochs": len(history),
               "reason": "early_stopping" if stale >= args.patience else "maximum_epochs",
               "test_and_external_evaluated": False})
    LOG.info("Selection frozen. No test/external waveform was loaded. Invoke test separately.")


def test(args):
    output = args.output_dir
    config, selection = read_json(output / "config.json"), read_json(output / "selection.json")
    require(selection["frozen"] is True and fingerprint(config) == selection["config_fingerprint"],
            "Missing or modified frozen model selection")
    require(sha256(__file__) == config["source_sha256"] == selection["source_sha256"],
            "Program differs from frozen training source")
    require(config["architecture"] == ARCHITECTURE, "Frozen architecture mismatch")
    checkpoint = output / selection["checkpoint"]
    require(checkpoint.name == "best.pt" and checkpoint.parent == output
            and sha256(checkpoint) == selection["checkpoint_sha256"], "Frozen checkpoint changed")
    metadata, data = inspect_all(args.project_root)
    require(data == config["data"] and fingerprint(data) == selection["data_fingerprint"],
            "Normalized data or frozen cohort fingerprint changed")
    state = load_checkpoint(checkpoint)
    require(state["config_fingerprint"] == selection["config_fingerprint"]
            and state["epoch"] == selection["best_epoch"], "Checkpoint selection mismatch")
    model = TokenScaleTransformer().to(args.device)
    model.load_state_dict(state["model"])
    # Evaluation settings are recorded separately and cannot alter the frozen model.
    evaluation = output / "evaluations" / (dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                                            + "_" + str(os.getpid()))
    evaluation.mkdir(parents=True, exist_ok=False)
    write_json(evaluation / "evaluation.json", {"started_at": utcnow(), "selection": selection,
               "cohorts": args.cohorts, "batch_size": args.batch_size, "device": args.device,
               "workers": args.workers, "bootstrap": args.bootstrap, "save_gates": args.save_gates,
               "readout": args.readout, "architecture": ARCHITECTURE})
    results = {}
    for name in args.cohorts:
        if name == "test":
            dataset = load_split(args.project_root / "data_normalized_500hz", "test")
            record_ids, groups = metadata["test"]["record_id"], metadata["test"]["patient_id"]
            unit, cohort_audit = "patient (official PTB-XL patient_id)", {"folds": [10]}
        else:
            selected, _, cohort_audit = inspect_external(args.project_root, name)
            dataset = ExternalDataset(args.project_root / "data_normalized_500hz" / EXTERNAL[name][0], selected)
            record_ids = np.array([row["record_id"] for row in selected])
            groups = record_ids.copy()
            unit = ("patient (one record per subject in Chapman-Shaoxing source)" if name == "chapman_shaoxing"
                    else "record; patient identities unavailable, NOT a patient-level confidence interval")
        _, y, prob, gates = run_epoch(model, make_loader(dataset, args), args.device,
                                      save_gates=args.save_gates, label="test " + name)
        metrics = full_metrics(y, prob)
        cohort_seed_offset = {"test": 0, "chapman_shaoxing": 1, "georgia": 2}[name]
        metrics["bootstrap_95ci"] = bootstrap_macro_f1(y, prob.argmax(1), groups, args.bootstrap,
                                                      config["optimization"]["seed"] + 10000 + cohort_seed_offset, unit)
        metrics["cohort"] = cohort_audit
        write_json(evaluation / (name + "_metrics.json"), metrics)
        atomic_write(evaluation / (name + "_predictions.npz"), lambda stream: np.savez_compressed(
            stream, record_id=record_ids.astype(str), groups=groups.astype(str), y=y,
            prediction=prob.argmax(1), probabilities=prob, class_names=np.array(CLASSES)))
        if gates is not None:
            atomic_write(evaluation / (name + "_gates.npz"), lambda stream: np.savez_compressed(
                stream, record_id=record_ids[:len(gates)].astype(str), weights=gates,
                scales=np.array([5, 10, 20]), sampling_rate=np.array(500), patch_samples=np.array(5)))
        results[name] = metrics
        LOG.info("TEST %s n=%d macro_f1=%.6f accuracy=%.6f", name, len(y), metrics["macro_f1"], metrics["accuracy"])
        del dataset
    write_json(evaluation / "metrics.json", {"complete": True, "finished_at": utcnow(), "cohorts": results})
    LOG.info("Evaluation complete: %s", evaluation)


def check(args):
    """Synthetic functional/gradient/checkpoint checks; optional train-only real sample."""
    model = TokenScaleTransformer().to(args.device)
    parameters = sum(value.numel() for value in model.parameters())
    expected_parameters = {"mean": 418951, "cls": 485383}[args.readout]
    require(parameters == expected_parameters, f"Unexpected model size: {parameters}")
    require(len(model.branches) == 3 and len({id(branch.encoder) for branch in model.branches}) == 3,
            "Branches must have separate single encoder blocks")
    require(model.position.shape == (1, 500, 128) and not model.position.requires_grad
            and bool(torch.isfinite(model.position).all())
            and bool((model.position[:, 1:] != model.position[:, :-1]).any(dim=-1).all()),
            "Expected finite, fixed, distinct positional encodings for successive patches")
    x = torch.randn(4, 12, 2500, device=args.device)
    y = torch.arange(4, device=args.device)
    logits, gates = model(x, return_gate=True)
    require(logits.shape == (4, 4) and gates.shape == (4, 3, 500)
            and torch.allclose(gates.sum(1), torch.ones(4, 500, device=args.device), atol=1e-6),
            "Logit/gate dimensions or scale normalization failed")
    nn.functional.cross_entropy(logits, y).backward()
    gradient_groups = {"patch": model.patch, "gate": model.gate,
                       **{f"branch_{index}": branch for index, branch in enumerate(model.branches)}}
    cls_checks = None
    if args.readout == "cls":
        gradient_groups.update(cls_attention=model.cls_attention, cls_norm=model.cls_norm)
        require(model.cls_token.shape == (1, 1, 128) and model.cls_token.grad is not None
                and bool(torch.isfinite(model.cls_token.grad).all())
                and float(model.cls_token.grad.abs().sum()) > 0, "Missing/non-finite CLS token gradient")
    for name, module in gradient_groups.items():
        require(all(value.grad is not None and bool(torch.isfinite(value.grad).all()) for value in module.parameters())
                and sum(float(value.grad.abs().sum()) for value in module.parameters()) > 0,
                "Missing/non-finite gradient: " + name)
    model.eval()
    with torch.no_grad():
        reference_logits, reference_gates = model(x, return_gate=True)
        changed = x.clone()
        changed[0] += 0.25
        require(torch.equal(reference_logits[1:], model(changed)[1:]), "Samples mix across the batch")
        tokens = model.patch(x).transpose(1, 2) + model.position
        features = [branch(tokens) for branch in model.branches]
        manual_weights = model.gate(torch.cat(features, dim=-1)).softmax(-1)
        manual_fused = sum(feature * manual_weights[:, :, index:index + 1]
                           for index, feature in enumerate(features))
        if args.readout == "mean":
            manual_pooled = manual_fused.mean(1)
        else:
            query = model.cls_token.expand(len(x), -1, -1)
            attended, attention = model.cls_attention(
                query, manual_fused, manual_fused, need_weights=True, average_attn_weights=False)
            require(attention.shape == (4, 4, 1, 500) and bool(torch.isfinite(attention).all())
                    and torch.allclose(attention.sum(-1), torch.ones(4, 4, 1, device=args.device), atol=1e-6),
                    "CLS must attend across all 500 positions independently in every head")
            manual_pooled = model.cls_norm(query + model.cls_dropout(attended)).squeeze(1)
            pooled = model.pool(manual_fused)
            # Both ends of the sequence must influence CLS; this catches accidental
            # first-window-only pooling while preserving each branch's local isolation.
            for token_index in (0, 499):
                perturbed = manual_fused.clone()
                perturbed[0, token_index] += 10 * torch.linspace(-1, 1, 128, device=args.device)
                perturbed_pooled = model.pool(perturbed)
                require(not torch.allclose(perturbed_pooled[0], pooled[0], atol=1e-7, rtol=1e-7)
                        and torch.equal(perturbed_pooled[1:], pooled[1:]),
                        "CLS must read both early and late patches without mixing samples")
            cls_checks = {"learned_token_gradient": True, "attention_shape": list(attention.shape),
                          "attention_normalized": True, "first_and_last_token_influence": True,
                          "global_readout": True, "manual_readout": True}
        require(torch.allclose(model.head(manual_pooled), reference_logits, atol=1e-6, rtol=1e-5)
                and torch.equal(manual_weights.transpose(1, 2), reference_gates),
                "Scale fusion/readout differs from the explicit weighted sum and pooling")
        changed_tokens = tokens.clone()
        changed_tokens[0, 0] += torch.linspace(-1, 1, 128, device=args.device)
        for branch, reference in zip(model.branches, features):
            actual = branch(changed_tokens)
            require(torch.equal(actual[0, branch.window:], reference[0, branch.window:])
                    and torch.equal(actual[1:], reference[1:]), "Local windows or batches mix")
    # Unequal synthetic class counts exercise the training-derived balanced-weight path.
    synthetic_x = torch.cat((x.detach().cpu(), x[:2].detach().cpu()))
    synthetic_y = torch.tensor([0, 1, 2, 3, 0, 0])
    dataset = TensorDataset(synthetic_x, synthetic_y)
    loader = make_loader(dataset, args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    synthetic_weights = (len(dataset) / (4 * torch.bincount(synthetic_y, minlength=4).float())).to(args.device)
    training, _, _, _ = run_epoch(model, loader, args.device, optimizer, synthetic_weights,
                                  label="check synthetic weighted training")
    validation, _, _, _ = run_epoch(model, loader, args.device, class_weights=synthetic_weights,
                                    label="check synthetic weighted validation")
    perfect = full_metrics(np.arange(4), np.eye(4))
    require(perfect["macro_f1"] == perfect["micro_f1"] == perfect["accuracy"] == 1.0
            and perfect["macro_auroc_ovr"] == 1.0, "Perfect-prediction metrics sanity check failed")
    model.eval()
    expected = model(x).detach()
    checkpoint = args.output_dir / "synthetic_check.pt"
    save_checkpoint(checkpoint, {"model": model.state_dict()})
    reloaded = TokenScaleTransformer().to(args.device)
    reloaded.load_state_dict(load_checkpoint(checkpoint)["model"])
    reloaded.eval()
    require(torch.equal(expected, reloaded(x).detach()), "Checkpoint round-trip changed logits")
    seed_all(args.seed)
    first = TokenScaleTransformer()
    seed_all(args.seed)
    second = TokenScaleTransformer()
    require(all(torch.equal(first.state_dict()[key], value) for key, value in second.state_dict().items()),
            "Seeded initialization is not reproducible")
    real_data = None
    if args.check_data:
        metadata, provenance = inspect_internal(args.project_root / "data_normalized_500hz", include_test=False)
        # NPZ compression requires loading the train X member, but only the first record is forwarded.
        dataset = load_split(args.project_root / "data_normalized_500hz", "train")
        sample = dataset[0][0].unsqueeze(0).to(args.device)
        with torch.no_grad():
            real_logits, real_gate = model(sample, return_gate=True)
        require(bool(torch.isfinite(real_logits).all()), "Non-finite real-training-sample logits")
        real_data = {"provenance": provenance, "record_id": str(metadata["train"]["record_id"][0]),
                     "sample_logits_shape": list(real_logits.shape), "sample_gate_shape": list(real_gate.shape),
                     "fit_real_data": False, "test_or_external_access": False}
    write_json(args.output_dir / "check.json", {"passed": True, "parameters": parameters,
               "architecture": ARCHITECTURE, "logits_shape": list(logits.shape), "gate_shape": list(gates.shape),
               "gradient_groups": list(gradient_groups), "checkpoint_roundtrip": True,
               "seeded_initialization": True, "local_window_isolation": True,
               "batch_isolation": True, "manual_scale_fusion": True,
               "patch_positions_distinct": True, "position_shape": list(model.position.shape),
               "cls_readout_checks": cls_checks,
               "balanced_loss_path": True, "perfect_prediction_metrics": True, "synthetic_train": training,
               "synthetic_validation": validation, "real_training_sample": real_data})
    LOG.info("CHECK PASSED parameters=%d gate_shape=%s", parameters, tuple(gates.shape))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("mode", choices=("train", "test", "check"))
    parser.add_argument("--project-root", type=Path, default=Path("/work/11260/jiafeng24/ML.course/transformer.EEG"))
    parser.add_argument("--output-dir", type=Path, required=True, help="Training run directory; check uses a fresh directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--readout", choices=("mean", "cls"), default="mean",
                        help="Mean pooling or global learned CLS attention pooling; frozen with the model")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weights", choices=("none", "balanced"), default="none")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted train with identical configuration")
    parser.add_argument("--cohorts", nargs="+", choices=("test", *EXTERNAL), default=["test", *EXTERNAL])
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--save-gates", type=int, default=8, help="Save first N records' [3,500] gates per test cohort")
    parser.add_argument("--check-data", action="store_true", help="Check train/validation metadata and forward one train record")
    args = parser.parse_args()
    args.project_root, args.output_dir = args.project_root.expanduser().resolve(), args.output_dir.expanduser().resolve()
    require(args.threads > 0 and args.workers >= 0 and args.batch_size > 0 and args.epochs > 0
            and args.patience > 0 and args.lr > 0 and args.weight_decay >= 0 and args.min_delta >= 0
            and args.bootstrap > 0 and args.save_gates >= 0 and 0 <= args.seed < 2**32,
            "Invalid numerical argument")
    require(not args.resume or args.mode == "train", "--resume is train-only")
    require(not args.check_data or args.mode == "check", "--check-data is check-only")
    require(len(set(args.cohorts)) == len(args.cohorts), "Repeated evaluation cohort")
    return args


def main():
    global ARCHITECTURE
    args = parse_args()
    ARCHITECTURE = architecture_for(args.readout)
    if args.mode == "test":
        require(args.output_dir.is_dir(), "Test requires an existing frozen training run directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.output_dir / "execution.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    started = time.monotonic()
    LOG.info("START utc=%s mode=%s command=%s", utcnow(), args.mode, shlex.join(sys.argv))
    LOG.info("PROVENANCE source=%s sha256=%s job_id=%s python=%s torch=%s numpy=%s sklearn=%s cuda=%s",
             Path(__file__).resolve(), sha256(__file__), os.environ.get("SLURM_JOB_ID", "N/A"),
             platform.python_version(), torch.__version__, np.__version__, sklearn.__version__, torch.version.cuda)
    LOG.info("ARGUMENTS %s", vars(args))
    lock = (args.output_dir / ".run.lock").open("a")
    try:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process is already using this output directory") from exc
        if args.mode != "test" and not args.resume:
            # The launcher may create the directory for its submission/provenance logs.
            permitted = {"execution.log", "submission.log", "launch.log", "environment.txt", ".run.lock"}
            require(all(path.name in permitted for path in args.output_dir.iterdir()),
                    "Refusing to overwrite an existing non-resume output directory")
        require(args.device != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable; pass --device cpu")
        torch.set_num_threads(args.threads)
        seed_all(args.seed)
        if args.device == "cuda":
            LOG.info("GPU %s", torch.cuda.get_device_name())
        {"train": train, "test": test, "check": check}[args.mode](args)
    except BaseException:
        LOG.exception("FAILED utc=%s exit_status=1 elapsed_seconds=%.2f", utcnow(), time.monotonic() - started)
        raise
    finally:
        lock.close()
    LOG.info("END utc=%s exit_status=0 elapsed_seconds=%.2f", utcnow(), time.monotonic() - started)


if __name__ == "__main__":
    main()
