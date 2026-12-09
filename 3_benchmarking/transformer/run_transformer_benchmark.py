#!/usr/bin/env python3
"""Four-class PTB-XL course benchmark using the pinned reference Transformer.

One program owns validation, training, resumable checkpoints, and held-out reporting.
Input is the already normalized, patient-disjoint 500 Hz / first-5-second NPZ export.
No normalization, augmentation, resampling, or label remapping is performed here.
The upstream architecture is imported without modification; this training and
evaluation implementation is specific to the course's four-class task.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import platform
import random
import shlex
import sys
import tempfile
import time

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ("Normal", "CD", "STTC", "HYP")
COUNTS = {"train": 14204, "validation": 1787, "test": 1798}
FOLDS = {"train": set(range(1, 9)), "validation": {9}, "test": {10}}
REFERENCE_COMMIT = "ee7a3998d145ef1dea868a408517bb30ec6638d5"
REFERENCE_SHA256 = "c440ab57d8dc905232d72a12c7021f83194871dbec75a0b25e82a9c3c1ce58c9"
REFERENCE_URL = "https://github.com/NicholasKanos/PTBXL-Dataset-Thesiswork"
LOG = logging.getLogger("ptbxl_transformer")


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


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_write(path, writer):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_json(path, obj):
    atomic_write(path, lambda stream: stream.write((json.dumps(obj, indent=2, sort_keys=True,
                                                               allow_nan=False) + "\n").encode()))


def save_checkpoint(path, payload):
    atomic_write(path, lambda stream: torch.save(payload, stream))


def load_checkpoint(path, device):
    # These are this program's trusted checkpoints, including Python/NumPy RNG state.
    return torch.load(path, map_location=device, weights_only=False)


def rng_state(generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "loader": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    generator.set_state(state["loader"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Warn for unavailable deterministic kernels; exact results across GPU/software
    # versions are not promised, and these versions are recorded in config.json.
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_model(reference):
    require(sha256(reference) == REFERENCE_SHA256, "Pinned reference source SHA256 mismatch")
    spec = importlib.util.spec_from_file_location("pinned_ecg_transformer", reference)
    require(spec is not None and spec.loader is not None, "Cannot import reference")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.build_model((12, 2500), 4)
    require(model.d_model == 160 and len(model.transformer_encoder.layers) == 4,
            "Reference architecture differs from pinned factory defaults")
    require(model.transformer_encoder.layers[0].self_attn.num_heads == 5 and
            model.transformer_encoder.layers[0].linear1.out_features == 2560,
            "Unexpected attention or feed-forward dimensions")
    return model


def inspect_data(directory):
    manifest_path = directory / "training_npz_manifest.json"
    manifest = read_json(manifest_path)
    require(manifest.get("complete") is True, "Training NPZ export is incomplete")
    entries = {item["split"]: item for item in manifest["splits"]}
    require(set(entries) == set(COUNTS), "Manifest split names are incorrect")
    metadata, patients, records = {}, {}, {}
    for split, count in COUNTS.items():
        entry = entries[split]
        require(entry.get("complete") is True and entry["n_records"] == count and
                entry["shape"] == [count, 12, 2500] and entry["dtype"] == "float32",
                "Unexpected manifest shape/completion for " + split)
        require(len(entry.get("npz_sha256", "")) == 64, "Missing NPZ hash for " + split)
        path = directory / (split + ".npz")
        require(path.stat().st_size == entry["bytes"], "NPZ size mismatch: " + split)
        # NPZ is lazy: read only identifiers and provenance here, never test X/y.
        with np.load(path, allow_pickle=False) as archive:
            meta = {key: archive[key] for key in ("record_id", "patient_id", "strat_fold",
                    "class_names", "stats_id", "sampling_rate", "normalization_applied", "split")}
        require(meta["class_names"].tolist() == list(CLASSES), "Class order mismatch")
        require(meta["split"].item() == split and meta["sampling_rate"].item() == 500 and
                bool(meta["normalization_applied"].item()), "Input provenance mismatch")
        require(meta["stats_id"].item() == manifest["stats_id"], "Normalization statistics mismatch")
        require(all(meta[key].shape == (count,) for key in ("record_id", "patient_id", "strat_fold")),
                "Metadata length mismatch")
        require(set(meta["strat_fold"].tolist()) == FOLDS[split], "Official fold mismatch")
        patients[split] = set(map(str, meta["patient_id"]))
        records[split] = set(map(str, meta["record_id"]))
        require("" not in patients[split] and len(records[split]) == count, "Missing/duplicate identifiers")
        metadata[split] = meta
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        require(not patients[left] & patients[right], "Patient leakage between splits")
        require(not records[left] & records[right], "Record leakage between splits")
    info = {"directory": str(directory), "manifest_sha256": sha256(manifest_path),
            "stats_id": manifest["stats_id"], "split_hashes": {key: item["npz_sha256"] for key, item in entries.items()},
            "counts": COUNTS, "patient_counts": {key: len(value) for key, value in patients.items()},
            "patient_splits_disjoint": True, "test_access_before_selection": "identifiers/provenance only"}
    return metadata, info


def load_split(directory, split, expected_hash):
    path = directory / (split + ".npz")
    LOG.info("Verifying complete NPZ SHA256: %s", path)
    require(sha256(path) == expected_hash, "NPZ checksum mismatch: " + split)
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive["X"], archive["y"]
    require(x.shape == (COUNTS[split], 12, 2500) and x.dtype == np.float32,
            "Expected float32 X[N,12,2500]")
    require(y.shape == (COUNTS[split],) and y.dtype == np.int64 and
            np.isin(y, np.arange(4)).all(), "Expected int64 y[N] in 0..3")
    for offset in range(0, len(x), 256):
        require(np.isfinite(x[offset:offset + 256]).all(), "Non-finite ECG values")
    LOG.info("Loaded %s shape=%s class_counts=%s", split, x.shape, np.bincount(y, minlength=4).tolist())
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))


def quick_metrics(y, prediction):
    cm = confusion_matrix(y, prediction, labels=np.arange(4)).astype(float)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    recall = np.divide(cm.diagonal(), support, out=np.zeros(4), where=support > 0)
    f1 = np.divide(2 * cm.diagonal(), support + predicted, out=np.zeros(4), where=support + predicted > 0)
    return {"accuracy": float(cm.trace() / cm.sum()), "macro_f1": float(f1.mean()),
            "balanced_accuracy": float(recall[support > 0].mean())}


def full_metrics(y, probabilities, loss):
    require(probabilities.shape == (len(y), 4) and np.isfinite(probabilities).all(), "Invalid predictions")
    require(np.allclose(probabilities.sum(axis=1), 1, atol=1e-5), "Probabilities do not sum to one")
    prediction = probabilities.argmax(axis=1)
    result = dict(quick_metrics(y, prediction), loss=float(loss), n_records=len(y))
    precision, recall, f1, support = precision_recall_fscore_support(y, prediction, labels=np.arange(4), zero_division=0)
    aucs = [float(roc_auc_score(y == index, probabilities[:, index]))
            if 0 < (y == index).sum() < len(y) else None for index in range(4)]
    result["macro_auroc"] = float(np.mean(aucs)) if all(value is not None for value in aucs) else None
    result["per_class"] = {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                                 "f1": float(f1[i]), "support": int(support[i]), "auroc": aucs[i]}
                           for i, name in enumerate(CLASSES)}
    result["classification_report"] = classification_report(y, prediction, labels=np.arange(4),
                                                            target_names=CLASSES, output_dict=True, zero_division=0)
    result["confusion_matrix"] = confusion_matrix(y, prediction, labels=np.arange(4)).tolist()
    return result


def autocast_context(device, precision):
    return (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda" and precision == "bf16" else contextlib.nullcontext())


def run_epoch(model, loader, device, precision, optimizer=None, max_batches=None):
    training = optimizer is not None
    model.train(training)
    total_loss, truth, probabilities = 0.0, [], []
    started = time.perf_counter()
    with torch.set_grad_enabled(training):
        for batch_index, (x, y) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            require(x.ndim == 3 and tuple(x.shape[1:]) == (12, 2500), "Input adapter requires B,12,2500")
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                logits = model(x)
                require(logits.shape == (len(x), 4), "Expected four logits")
                loss = torch.nn.functional.cross_entropy(logits, y)
            require(bool(torch.isfinite(loss).item()), "Non-finite loss")
            if training:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach()) * len(x)
            truth.append(y.detach().cpu().numpy())
            probabilities.append(logits.detach().float().softmax(dim=1).cpu().numpy())
    y, prob = np.concatenate(truth), np.concatenate(probabilities)
    metrics = dict(quick_metrics(y, prob.argmax(axis=1)), loss=total_loss / len(y),
                   seconds=time.perf_counter() - started)
    return metrics, y, prob


def patient_bootstrap(y, prediction, patient_ids, repetitions, seed):
    if repetitions == 0:
        return {"repetitions": 0, "method": "disabled"}
    unique, inverse = np.unique(patient_ids, return_inverse=True)
    grouped = np.zeros((len(unique), 4, 4), dtype=np.int64)
    np.add.at(grouped, (inverse, y, prediction), 1)
    rng, scores = np.random.default_rng(seed), []
    for _ in range(repetitions):
        cm = grouped[rng.integers(0, len(unique), size=len(unique))].sum(axis=0)
        support, predicted = cm.sum(axis=1), cm.sum(axis=0)
        f1 = np.divide(2.0 * cm.diagonal(), support + predicted, out=np.zeros(4), where=support + predicted > 0)
        recall = np.divide(cm.diagonal(), support, out=np.zeros(4), where=support > 0)
        scores.append([cm.trace() / cm.sum(), f1.mean(), recall[support > 0].mean()])
    intervals = np.percentile(scores, [2.5, 97.5], axis=0)
    return {"method": "patient-cluster percentile bootstrap; all records of a sampled patient retained",
            "repetitions": repetitions, "seed": seed, "patients": len(unique), "confidence": 0.95,
            "intervals": {name: intervals[:, index].tolist() for index, name in
                          enumerate(("accuracy", "macro_f1", "balanced_accuracy"))}}


def write_reports(output, history, metrics, y, prob, metadata):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (output / "test_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record_id", "patient_id", "true_label", "true_class", "predicted_label",
                         "predicted_class"] + ["prob_" + name for name in CLASSES])
        for i, prediction in enumerate(prob.argmax(axis=1)):
            writer.writerow([metadata["record_id"][i], metadata["patient_id"][i], int(y[i]), CLASSES[y[i]],
                             int(prediction), CLASSES[prediction]] + prob[i].astype(float).tolist())
    cm = np.asarray(metrics["test"]["confusion_matrix"])
    with (output / "confusion_matrix.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted"] + list(CLASSES))
        writer.writerows([[name] + row.tolist() for name, row in zip(CLASSES, cm)])
    (output / "classification_report.txt").write_text(classification_report(
        y, prob.argmax(axis=1), labels=np.arange(4), target_names=CLASSES, digits=5, zero_division=0))
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    picture = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(4), yticks=range(4), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted class", ylabel="True class", title="Held-out PTB-XL test set")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(picture, ax=ax)
    fig.savefig(output / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for ax, field, label in zip(axes, ("loss", "macro_f1", "accuracy"), ("Cross-entropy loss", "Macro F1", "Accuracy")):
        for split, pretty in (("train", "Train (online)"), ("validation", "Validation")):
            ax.plot([row["epoch"] for row in history], [row[split + "_" + field] for row in history], label=pretty)
        ax.axvline(metrics["best_epoch"], color="gray", linestyle="--", label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=label)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.savefig(output / "training_curves.png", dpi=180)
    plt.close(fig)


def environment(device):
    import sklearn
    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "torch": torch.__version__, "sklearn": sklearn.__version__,
            "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "gpu_bytes": torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None,
            "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(),
            "resources": {key: value for key, value in os.environ.items()
                          if key.startswith("SLURM_") or key in ("OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES")}}


def history_append(output, row):
    csv_path = output / "history.csv"
    with csv_path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def rebuild_history(output, rows):
    # Checkpoints are the commit point. A crash may have appended one extra row.
    for name in ("history.csv",):
        path = output / name
        if path.exists():
            os.replace(path, output / (name + ".before_resume." + str(time.time_ns())))
    for row in rows:
        history_append(output, row)


def train(args):
    device = torch.device(args.device)
    require(device.type != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable")
    require(device.type != "cpu" or args.precision == "fp32", "CPU training requires explicit --precision fp32")
    require(device.type != "cuda" or args.precision != "bf16" or
            torch.cuda.is_bf16_supported(including_emulation=False),
            "This GPU does not support BF16; explicitly use --precision fp32 on a compatible allocation")
    metadata, data_info = inspect_data(args.data_dir)
    identity = {"code_sha256": sha256(__file__), "reference_commit": REFERENCE_COMMIT,
                "reference_sha256": REFERENCE_SHA256, "data": data_info,
                "training": {key: getattr(args, key) for key in ("device", "seed", "epochs", "batch_size", "lr", "weight_decay",
                             "patience", "min_delta", "precision", "workers", "threads", "bootstrap")},
                "task": "four-class single-label; first 2500 samples, 12 leads, 500 Hz",
                "loss": "unweighted cross entropy", "optimizer": "AdamW", "scheduler": None,
                "augmentation": None, "normalization_reapplied": False,
                "architecture": {"d_model": 160, "heads": 5, "layers": 4, "feedforward": 2560,
                                 "patch": 32, "stride": 16, "dropout": 0.3, "use_se": True,
                                 "pooling": "CLS plus mean", "tokens_including_cls": 158}}
    fingerprint = hashlib.sha256(canonical(identity).encode()).hexdigest()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists():
        require(args.resume, "Output already exists; use --resume with identical configuration")
        require(read_json(config_path)["run_fingerprint"] == fingerprint, "Refusing to overwrite a different run/configuration")
    else:
        require(not args.resume, "--resume requires an existing config.json")
        require(not any(output.iterdir()), "Output directory is nonempty without a matching config")
        write_json(config_path, {**identity, "run_fingerprint": fingerprint, "reference_url": REFERENCE_URL,
                                "environment": environment(device), "started_at_utc": utcnow(),
                                "command": shlex.join(sys.argv), "reference_path": str(args.reference)})
    # Slurm already persists stdout/stderr in one training log.
    if not os.environ.get("SLURM_JOB_ID"):
        handler = logging.FileHandler(output / "execution.log")
        handler.setFormatter(logging.Formatter("%(asctime)sZ %(levelname)s %(message)s"))
        LOG.addHandler(handler)
    LOG.info("RUN fingerprint=%s command=%s environment=%s", fingerprint, shlex.join(sys.argv), canonical(environment(device)))
    if (output / "metrics.json").exists() and read_json(output / "metrics.json").get("complete"):
        LOG.info("Already complete: matching run resumed without retraining or test reevaluation")
        return
    seed_all(args.seed)
    model = build_model(args.reference).to(device)
    LOG.info("Model parameters=%d", sum(item.numel() for item in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    common = {"batch_size": args.batch_size, "num_workers": args.workers,
              "pin_memory": device.type == "cuda", "persistent_workers": False}
    datasets = {split: load_split(args.data_dir, split, data_info["split_hashes"][split])
                for split in ("train", "validation")}
    train_loader = DataLoader(datasets["train"], shuffle=True, generator=generator, **common)
    val_loader = DataLoader(datasets["validation"], shuffle=False, **common)
    state = {"epoch": 0, "history": [], "best_f1": -1.0, "best_epoch": 0, "patience_reference": -1.0,
             "bad_epochs": 0, "training_finished": False}
    if args.resume and (output / "last.pt").exists():
        saved = load_checkpoint(output / "last.pt", device)
        require(saved["run_fingerprint"] == fingerprint, "Checkpoint identity mismatch")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["training_state"]
        restore_rng(saved["rng"], generator)
        rebuild_history(output, state["history"])
        # A crash after best.pt but before last.pt can leave a newer best. The last
        # checkpoint's own embedded best state restores the committed selection.
        if saved.get("best_model") is not None and not state["training_finished"]:
            save_checkpoint(output / "best.pt", {"model": saved["best_model"], "epoch": state["best_epoch"],
                            "validation_macro_f1": state["best_f1"], "run_fingerprint": fingerprint})
        LOG.info("RESUME committed epoch=%d training_finished=%s", state["epoch"], state["training_finished"])
    elif args.resume:
        # No epoch committed: rerun epoch 1 from its seed and preserve any partial
        # history in a backup. Never append a duplicate uncommitted epoch row.
        rebuild_history(output, [])
    best_model = (load_checkpoint(output / "best.pt", "cpu")["model"] if state["best_epoch"] else None)
    while state["epoch"] < args.epochs and not state["training_finished"]:
        epoch = state["epoch"] + 1
        tm, _, _ = run_epoch(model, train_loader, device, args.precision, optimizer)
        vm, _, _ = run_epoch(model, val_loader, device, args.precision)
        row = {"epoch": epoch, **{"train_" + key: value for key, value in tm.items()},
               **{"validation_" + key: value for key, value in vm.items()}, "completed_at_utc": utcnow()}
        state["history"].append(row)
        if vm["macro_f1"] > state["best_f1"]:
            state.update(best_f1=vm["macro_f1"], best_epoch=epoch)
            best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            save_checkpoint(output / "best.pt", {"model": best_model, "epoch": epoch,
                            "validation_macro_f1": state["best_f1"], "run_fingerprint": fingerprint})
        if vm["macro_f1"] > state["patience_reference"] + args.min_delta:
            state.update(patience_reference=vm["macro_f1"], bad_epochs=0)
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch
        state["training_finished"] = state["bad_epochs"] >= args.patience or epoch == args.epochs
        history_append(output, row)
        save_checkpoint(output / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "rng": rng_state(generator), "training_state": state, "best_model": best_model,
                        "run_fingerprint": fingerprint})
        LOG.info("epoch=%d train_loss=%.6f train_f1=%.5f val_loss=%.6f val_f1=%.5f val_accuracy=%.5f "
                 "seconds=%.1f best_epoch=%d patience=%d/%d", epoch, tm["loss"], tm["macro_f1"],
                 vm["loss"], vm["macro_f1"], vm["accuracy"], tm["seconds"] + vm["seconds"],
                 state["best_epoch"], state["bad_epochs"], args.patience)
    require(state["training_finished"] and best_model is not None, "Training has no selected checkpoint")
    selection_path = output / "selection.json"
    selection = {"best_epoch": state["best_epoch"], "best_validation_macro_f1": state["best_f1"],
                 "best_checkpoint_sha256": sha256(output / "best.pt"), "run_fingerprint": fingerprint}
    if selection_path.exists():
        require(read_json(selection_path) == selection, "Frozen selection changed")
    else:
        write_json(selection_path, selection)
    selected = load_checkpoint(output / "best.pt", device)
    model.load_state_dict(selected["model"], strict=True)
    metrics = {**selection, "complete": False, "class_names": list(CLASSES),
               "epochs_completed": state["epoch"], "train_metrics_mode": "best-checkpoint evaluation, no dropout",
               "stopping_reason": "patience" if state["bad_epochs"] >= args.patience else "epoch_limit"}
    for split in ("train", "validation"):
        values, y, prob = run_epoch(model, DataLoader(datasets[split], shuffle=False, **common), device, args.precision)
        metrics[split] = full_metrics(y, prob, values["loss"])
    del datasets, train_loader, val_loader
    prediction_cache = output / "heldout_evaluation.npz"
    attempts_path = output / "test_evaluation_started.json"
    if attempts_path.exists():
        evaluation = read_json(attempts_path)
        require(all(evaluation.get(key) == value for key, value in selection.items()),
                "Held-out evaluation belongs to a different frozen checkpoint or configuration")
        # Retain the first attempt when resuming a marker from the initial runner.
        if "attempts" not in evaluation:
            evaluation["attempts"] = [{"attempt": 1, "started_at_utc": evaluation["started_at_utc"],
                                       "status": "started"}]
    else:
        evaluation = {**selection, "attempts": []}
    if prediction_cache.exists():
        with np.load(prediction_cache, allow_pickle=False) as archive:
            require(archive["checkpoint_sha256"].item() == selection["best_checkpoint_sha256"], "Test cache checkpoint mismatch")
            y, prob, test_loss = archive["y"], archive["probabilities"], float(archive["loss"])
        require(bool(evaluation["attempts"]), "Held-out cache is missing its attempt audit")
        if evaluation["attempts"][-1]["status"] != "completed":
            evaluation["attempts"][-1].update(status="completed", cache_recovered_at_utc=utcnow(),
                                               completion_note="Atomic prediction cache recovered after interruption")
            write_json(attempts_path, evaluation)
        LOG.info("Reusing frozen held-out predictions; test inference is not repeated")
    else:
        require(not any(item["status"] == "completed" for item in evaluation["attempts"]),
                "A completed held-out cache is missing; restore it instead of reevaluating")
        if evaluation["attempts"] and evaluation["attempts"][-1]["status"] == "started":
            evaluation["attempts"][-1].update(status="interrupted", interruption_detected_at_utc=utcnow(),
                                               error="Process ended before an atomic prediction cache was committed")
            write_json(attempts_path, evaluation)
            LOG.warning("Prior test inference attempt interrupted; retrying only the identical frozen checkpoint")
        test_data = load_split(args.data_dir, "test", data_info["split_hashes"]["test"])
        attempt = {"attempt": len(evaluation["attempts"]) + 1, "started_at_utc": utcnow(), "status": "started"}
        evaluation["attempts"].append(attempt)
        write_json(attempts_path, evaluation)
        try:
            values, y, prob = run_epoch(model, DataLoader(test_data, shuffle=False, **common), device, args.precision)
            test_loss = values["loss"]
            atomic_write(prediction_cache, lambda stream: np.savez_compressed(stream, y=y, probabilities=prob,
                         loss=np.asarray(test_loss), checkpoint_sha256=np.asarray(selection["best_checkpoint_sha256"])))
        except BaseException as error:
            attempt.update(status="failed", ended_at_utc=utcnow(), error=repr(error))
            write_json(attempts_path, evaluation)
            LOG.exception("Held-out inference attempt %d failed; frozen selection is unchanged", attempt["attempt"])
            raise
        attempt.update(status="completed", ended_at_utc=utcnow())
        write_json(attempts_path, evaluation)
        del test_data
    require(sum(item["status"] == "completed" for item in evaluation["attempts"]) == 1,
            "Held-out evaluation audit must contain exactly one committed prediction pass")
    metrics["test"] = full_metrics(y, prob, test_loss)
    metrics["test"]["patient_bootstrap_95ci"] = patient_bootstrap(y, prob.argmax(axis=1), metadata["test"]["patient_id"],
                                                                args.bootstrap, args.seed + 10000)
    write_reports(output, state["history"], metrics, y, prob, metadata["test"])
    metrics.update(complete=True, completed_at_utc=utcnow(),
                   test_inference_attempts=len(evaluation["attempts"]), test_inference_completed_passes=1,
                   parameter_count=sum(item.numel() for item in model.parameters()))
    write_json(output / "metrics.json", metrics)
    LOG.info("COMPLETE best_epoch=%d test_macro_f1=%.6f test_accuracy=%.6f", state["best_epoch"],
             metrics["test"]["macro_f1"], metrics["test"]["accuracy"])


def smoke_test(args):
    device = torch.device(args.device)
    require(device.type != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable")
    require(device.type != "cpu" or args.precision == "fp32", "CPU smoke tests require explicit --precision fp32")
    require(args.precision != "bf16" or device.type != "cuda" or
            torch.cuda.is_bf16_supported(including_emulation=False), "Native BF16 unavailable")
    seed_all(args.seed)
    model = build_model(args.reference).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Four classes and both B,C,T/B,T,C reference paths; no production data or outputs.
    x, y = torch.randn(4, 12, 2500), torch.arange(4)
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    before = model.head[-1].weight.detach().clone()
    values, _, _ = run_epoch(model, loader, device, args.precision, optimizer, args.max_train_batches or 1)
    require(not torch.equal(before, model.head[-1].weight), "No parameter update in smoke test")
    values, truth, prob = run_epoch(model, loader, device, args.precision)
    full_metrics(truth, prob, values["loss"])
    with tempfile.TemporaryDirectory(prefix="ptbxl-smoke-") as temporary:
        path = Path(temporary) / "checkpoint.pt"
        generator = torch.Generator().manual_seed(args.seed)
        save_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state(generator)})
        restored = load_checkpoint(path, device)
        model.load_state_dict(restored["model"], strict=True)
        optimizer.load_state_dict(restored["optimizer"])
        restore_rng(restored["rng"], generator)
        _, _, after = run_epoch(model, loader, device, args.precision)
        require(np.array_equal(prob, after), "Checkpoint roundtrip changed evaluation predictions")

        def same_state(left, right):
            if isinstance(left, torch.Tensor):
                return isinstance(right, torch.Tensor) and torch.equal(left, right)
            if isinstance(left, np.ndarray):
                return isinstance(right, np.ndarray) and np.array_equal(left, right)
            if isinstance(left, dict):
                return isinstance(right, dict) and left.keys() == right.keys() and all(
                    same_state(value, right[key]) for key, value in left.items())
            if isinstance(left, (tuple, list)):
                return type(left) is type(right) and len(left) == len(right) and all(
                    same_state(a, b) for a, b in zip(left, right))
            return left == right

        replay_loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=True, generator=generator)
        expected = None
        for replay in range(2):
            # Reload from disk on each branch: optimizer.load_state_dict can retain
            # tensor references, so reusing the previous dict would contaminate
            # the restart state with the first branch's optimizer update.
            restored = load_checkpoint(path, device)
            model.load_state_dict(restored["model"], strict=True)
            optimizer.load_state_dict(restored["optimizer"])
            restore_rng(restored["rng"], generator)
            # No evaluation/DataLoader iteration between RNG restore and update.
            run_epoch(model, replay_loader, device, args.precision, optimizer, max_batches=1)
            actual = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "rng": rng_state(generator)}
            if replay == 0:
                expected = copy.deepcopy(actual)
            else:
                for name, value in actual.items():
                    require(same_state(expected[name], value),
                            "Resumed next-step replay differs in " + name + " state")
        LOG.info("SMOKE restart replay PASSED: all model parameters/BN buffers, optimizer, RNG, loader generator")
    if args.benchmark_batch:
        # Synthetic timings are diagnostic only: one full-batch warmup, then one
        # measured training update and one evaluation pass at the real batch size.
        benchmark_x = torch.randn(args.batch_size, 12, 2500)
        benchmark_y = torch.arange(args.batch_size) % len(CLASSES)
        benchmark_loader = DataLoader(TensorDataset(benchmark_x, benchmark_y), batch_size=args.batch_size,
                                      pin_memory=device.type == "cuda")
        run_epoch(model, benchmark_loader, device, args.precision, optimizer, max_batches=1)
        training, _, _ = run_epoch(model, benchmark_loader, device, args.precision, optimizer, max_batches=1)
        evaluation, _, _ = run_epoch(model, benchmark_loader, device, args.precision, max_batches=1)
        train_batches = (COUNTS["train"] + args.batch_size - 1) // args.batch_size
        eval_batches = (COUNTS["validation"] + args.batch_size - 1) // args.batch_size
        estimate = train_batches * training["seconds"] + eval_batches * evaluation["seconds"]
        LOG.info("BENCHMARK_BATCH %s", canonical({
            "device": str(device), "precision": args.precision, "threads": args.threads,
            "batch_size": args.batch_size, "warmup_training_batches": 1,
            "measured_training_batches": 1, "measured_evaluation_batches": 1,
            "train_seconds": training["seconds"], "eval_seconds": evaluation["seconds"],
            "records_per_sec": {"train": args.batch_size / training["seconds"],
                                "evaluation": args.batch_size / evaluation["seconds"]},
            "epoch_train_batches": train_batches, "epoch_validation_batches": eval_batches,
            "epoch_rough_estimate_seconds": estimate,
            "max_epochs_rough_estimate_seconds": args.epochs * estimate,
            "estimate_note": "Single-batch synthetic estimate; excludes data loading, hashes, checkpoints, and final reports",
            "environment": environment(device)}))
    LOG.info("SMOKE PASSED device=%s precision=%s parameters=%d logits=(B,4)", device, args.precision,
             sum(item.numel() for item in model.parameters()))


def self_test():
    truth = np.tile(np.arange(4), 4)
    perfect = np.eye(4)[truth]
    metrics = full_metrics(truth, perfect, 0)
    require(metrics["macro_f1"] == metrics["accuracy"] == metrics["balanced_accuracy"] == metrics["macro_auroc"] == 1,
            "Perfect prediction metric test failed")
    missing = full_metrics(np.zeros(3, dtype=int), np.tile([1., 0., 0., 0.], (3, 1)), 0)
    require(missing["macro_auroc"] is None and missing["macro_f1"] == 0.25, "Missing-class metric test failed")
    ci = patient_bootstrap(truth, truth, np.repeat(np.arange(8), 2), 100, 42)
    require(ci["intervals"]["accuracy"] == [1., 1.], "Patient bootstrap test failed")
    require(quick_metrics(truth, np.roll(truth, 1))["macro_f1"] == f1_score(truth, np.roll(truth, 1), average="macro"),
            "Macro-F1 agrees with sklearn")
    require(quick_metrics(truth, truth)["accuracy"] == accuracy_score(truth, truth), "Accuracy agrees with sklearn")
    LOG.info("SELF TEST PASSED: metrics, missing-class AUROC, and patient-cluster confidence intervals")


def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=here.parents[1] / "data_normalized_500hz")
    parser.add_argument("--reference", type=Path, default=here / "reference" / "transformer.py")
    parser.add_argument("--output-dir", type=Path, default=here / "results" / "seed42")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--benchmark-batch", action="store_true",
                        help="With --smoke-test, time full-size synthetic training/evaluation batches")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--max-train-batches", type=int)
    args = parser.parse_args()
    for name in ("data_dir", "reference", "output_dir"):
        setattr(args, name, getattr(args, name).resolve())
    require(args.epochs > 0 and args.batch_size > 0 and args.patience > 0 and args.threads > 0, "Positive run parameters required")
    require(args.bootstrap >= 0 and args.workers >= 0 and args.min_delta >= 0 and args.lr > 0 and args.weight_decay >= 0,
            "Invalid optimizer/reporting parameters")
    require(args.max_train_batches is None or (args.smoke_test and args.max_train_batches > 0),
            "--max-train-batches is allowed only in smoke tests")
    require(not (args.smoke_test and args.self_test), "Choose one diagnostic mode")
    require(not args.benchmark_batch or args.smoke_test, "--benchmark-batch requires --smoke-test")
    return args


def main():
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s", stream=sys.stdout)
    args = parse_args()
    torch.set_num_threads(args.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    LOG.info("START time=%s command=%s code_sha256=%s", utcnow(), shlex.join(sys.argv), sha256(__file__))
    try:
        if args.self_test:
            self_test()
        elif args.smoke_test:
            smoke_test(args)
        else:
            train(args)
    except BaseException:
        LOG.exception("FAILED time=%s exit_status=1", utcnow())
        raise
    LOG.info("END time=%s exit_status=0", utcnow())


if __name__ == "__main__":
    main()
