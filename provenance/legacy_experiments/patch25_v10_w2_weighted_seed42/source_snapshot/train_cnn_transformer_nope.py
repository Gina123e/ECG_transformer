#!/usr/bin/env python3
"""CNN-Transformer positional-encoding ablation: real training and three test sets.

The independent model differs from the frozen CNN-Transformer reference only by
removing explicit sinusoidal positional encoding and its learned scale. Training
is copied from the original benchmark, with the same RNG, optimizer, minibatches,
validation selection, early stopping and checkpoint recovery. Frozen BenchMD
cohort and reporting utilities are copied from the existing baseline runner.
No diagnostic or shortened-training modes are provided.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path, PurePosixPath
import platform
import random
import re
import shlex
import sys
import time

import numpy as np
import torch
import cnn_transformer_nope as model_definition
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, average_precision_score)
from torch.utils.data import DataLoader, TensorDataset, Dataset

CLASSES = ("Normal", "CD", "STTC", "HYP")
COUNTS = {"train": 14204, "validation": 1787, "test": 1798}
FOLDS = {"train": set(range(1, 9)), "validation": {9}, "test": {10}}
COHORTS = ("test", "chapman_shaoxing", "georgia")
MODEL_NAME = "cnn_transformer_nope"
REFERENCE_COMMIT = "ee7a3998d145ef1dea868a408517bb30ec6638d5"
REFERENCE_SHA256 = "c440ab57d8dc905232d72a12c7021f83194871dbec75a0b25e82a9c3c1ce58c9"
REFERENCE_URL = "https://github.com/NicholasKanos/PTBXL-Dataset-Thesiswork"
TRAINING_SOURCE_SHA256 = "ff822b0c4ad812e62d615c42bd32c00c506697b73c7fec50ced6c2bfe46980bb"
# Historical source from which the external evaluation protocol was adapted;
# this is not a claim about the current file's SHA, recorded separately below.
EXTERNAL_EVALUATION_SOURCE_SHA256 = "00f681612ef641c8f360e160e0358fa06654328522788ea0641809391f5d0810"
ORIGINAL_CHECKPOINT_SHA256 = "80e40325685ca0fe50e8f7880fd9860f5a2111490bc5e08b6e7791dd169bd146"
ORIGINAL_RUN_FINGERPRINT = "16148d5d2e0f04b5ecf29c9f6d175bcdcaff196c18baa476ce82dc3068cce706"
LOG = logging.getLogger("cnn_transformer_nope")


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


def build_model():
    # No original benchmark code is imported or modified.
    return model_definition.build_model((12, 2500), 4)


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
            "waveform_provenance": "reuse existing normalization manifest; no full waveform hashing or prescan",
            "counts": COUNTS, "patient_counts": {key: len(value) for key, value in patients.items()},
            "patient_splits_disjoint": True, "test_access_before_selection": "identifiers/provenance only"}
    return metadata, info


def load_split(directory, split, expected_hash):
    path = directory / (split + ".npz")
    LOG.info("Opening normalized NPZ for model input: %s recorded_manifest_sha256=%s; no waveform scan",
             path, expected_hash)
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive["X"], archive["y"]
    require(x.shape == (COUNTS[split], 12, 2500) and x.dtype == np.float32,
            "Expected float32 X[N,12,2500]")
    require(y.shape == (COUNTS[split],) and y.dtype == np.int64 and
            np.isin(y, np.arange(4)).all(), "Expected int64 y[N] in 0..3")
    LOG.info("Loaded %s shape=%s class_counts=%s", split, x.shape, np.bincount(y, minlength=4).tolist())
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))


def quick_metrics(y, prediction):
    cm = confusion_matrix(y, prediction, labels=np.arange(4)).astype(float)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    recall = np.divide(cm.diagonal(), support, out=np.zeros(4), where=support > 0)
    f1 = np.divide(2 * cm.diagonal(), support + predicted, out=np.zeros(4), where=support + predicted > 0)
    return {"accuracy": float(cm.trace() / cm.sum()), "macro_f1": float(f1.mean()),
            "balanced_accuracy": float(recall[support > 0].mean())}


def autocast_context(device, precision):
    return (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda" and precision == "bf16" else contextlib.nullcontext())


def run_epoch(model, loader, device, precision, optimizer=None, progress_label=None):
    training = optimizer is not None
    model.train(training)
    total_loss, truth, probabilities = 0.0, [], []
    started = time.perf_counter()
    with torch.set_grad_enabled(training):
        for batch_index, (x, y) in enumerate(loader):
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
            if progress_label and (batch_index == 0 or (batch_index + 1) % 10 == 0 or batch_index + 1 == len(loader)):
                LOG.info("EVALUATION_PROGRESS cohort=%s batches=%d/%d records=%d/%d elapsed_seconds=%.1f",
                         progress_label, batch_index + 1, len(loader),
                         sum(len(item) for item in truth), len(loader.dataset), time.perf_counter() - started)
    y, prob = np.concatenate(truth), np.concatenate(probabilities)
    metrics = dict(quick_metrics(y, prob.argmax(axis=1)), loss=total_loss / len(y),
                   seconds=time.perf_counter() - started)
    return metrics, y, prob


CLASS_NAMES = ("Normal", "CD", "STTC", "HYP")
CLASS_MAP = {0: 0, 1: 1, 3: 2, 6: 3}
BENCHMD_COMMIT = "2d1fe92290c65b685ad524b2f3c42306c704e212"
INDICATORS = ("normal", "cd", "mi", "sttc", "other", "afib", "hyp")
EXPECTED_STATS_ID = "3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5"
EXTERNAL_LABEL_CONFIG = {
    "external1_ecg_arrhythmia": {
        "csv": "ChapmanShaoxing_splits.csv", "source": "ecg-arrhythmia",
        "role": "external_test_1", "id_pattern": r"JS\d{5}",
        "csv_sha256": "b3ec97578d4f780c7f01c61383194a8780734b286523c8411e2c685795406be9",
        "records_sha256": "cabcf1b68d23cdc2b0f76341cfa5bd10a21fc025708703a8c807308e9fd5c116",
        "n_records": 45055, "n_reference": 10247,
    },
    "external2_georgia": {
        "csv": "Ga_splits.csv", "source": "georgia",
        "role": "external_test_2", "id_pattern": r"E\d{5}",
        "csv_sha256": "6e47ca14de188d0a5086e2759f8019d5560a529516c39f1ad3183722c3ec306a",
        "records_sha256": "6f8ae04bd3559338cbe522d1ac2b517945581fe67289ed388f3e8913c572fc01",
        "n_records": 10338, "n_reference": 10344,
    },
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_external_records(data_root, split, benchmd_ecg_directory, reference_partition="all"):
    """Return selected, excluded, aggregate audit; preserve source record order.

    Every usable record has exactly one disposition. Unmapped ECG-arrhythmia
    records receive no inferred label. Exclusions should be saved as an audit
    manifest; they must not disappear silently from a reported denominator.
    """
    _require(reference_partition in ("val", "all"), "External protocol must be val or all")
    config = EXTERNAL_LABEL_CONFIG[split]
    directory = Path(data_root) / split
    csv_path = Path(benchmd_ecg_directory) / config["csv"]
    records_path = directory / "records.jsonl"
    manifest = json.loads((directory / "manifest.json").read_text())
    _require(manifest.get("complete") is True, "Incomplete normalized dataset")
    _require(manifest.get("stats_id") == EXPECTED_STATS_ID, "Normalization statistics differ")
    _require(manifest.get("sampling_rate") == 500 and manifest.get("n_records") == config["n_records"],
             "Unexpected sampling rate or record count")
    _require(manifest.get("role") == config["role"] and manifest.get("split") == split,
             "External split/role mismatch")
    _require(_sha256(csv_path) == config["csv_sha256"], "Frozen BenchMD CSV SHA256 mismatch")
    _require(_sha256(records_path) == manifest["sha256"]["records.jsonl"] == config["records_sha256"],
             "External metadata SHA256 mismatch")
    references = {}
    with csv_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["patient"]  # Upstream column name denotes record ID here.
            _require(re.fullmatch(config["id_pattern"], key) is not None, "Invalid reference record ID")
            _require(key not in references, "Duplicate reference record ID")
            _require(PurePosixPath(row["file_name"]).name == key + ".hea", "Reference filename/ID mismatch")
            label = int(row["label"])
            _require(str(label) == row["label"] and label in range(7), "Invalid stored source label")
            indicators = tuple(int(row[name]) for name in INDICATORS)
            _require(all(value in (0, 1) for value in indicators), "Invalid indicator values")
            _require(sum(indicators) == 0 or indicators[label] == 1, "Stored label/positive indicator mismatch")
            _require(row["split"] in ("train", "val"), "Unexpected frozen CSV partition")
            references[key] = (label, indicators, row["split"])
    _require(len(references) == config["n_reference"], "Unexpected reference row count")

    selected, excluded, seen, matched = [], [], set(), set()
    with records_path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            record = json.loads(line)
            record_id = record["record_id"]
            key = PurePosixPath(record_id).name
            _require(record_id.startswith(config["source"] + "/")
                     and re.fullmatch(config["id_pattern"], key) is not None,
                     "Invalid normalized record ID")
            _require(key not in seen, "Duplicate normalized record ID")
            seen.add(key)
            _require(record["source"] == config["source"] and record["role"] == config["role"],
                     "Source/role mismatch")
            _require(PurePosixPath(record["source_header"]).stem == key
                     and PurePosixPath(record["source_signal"]).stem == key, "Source filename/ID mismatch")
            _require(record["sampling_rate"] == 500, "Record sampling rate mismatch")
            item = {"record_id": record_id, "original_index": index, "n_samples": record["n_samples"]}
            if key not in references:
                excluded.append(dict(item, exclusion_reason="no_frozen_benchmd_reference"))
                continue
            matched.add(key)
            label, indicators, partition = references[key]
            item.update(source_label=label, indicator_count=sum(indicators),
                        reference_partition=partition,
                        all_indicators_zero=not any(indicators),
                        multiple_target_indicators=sum(indicators[c] for c in CLASS_MAP) > 1,
                        target_and_outside_indicators=any(indicators[c] for c in CLASS_MAP)
                        and any(indicators[c] for c in (2, 4, 5)))
            if label not in CLASS_MAP:
                excluded.append(dict(item, exclusion_reason="source_label_outside_0_1_3_6"))
            elif record["n_samples"] < 2500:
                excluded.append(dict(item, exclusion_reason="shorter_than_2500_samples"))
            elif reference_partition != "all" and partition != reference_partition:
                excluded.append(dict(item, exclusion_reason="outside_frozen_reference_partition"))
            else:
                selected.append(dict(item, y=CLASS_MAP[label]))
    _require(len(seen) == config["n_records"], "Metadata row count mismatch")
    audit = {
        "split": split, "benchmd_commit": BENCHMD_COMMIT,
        "csv_sha256": config["csv_sha256"], "records_sha256": config["records_sha256"],
        "stats_id": EXPECTED_STATS_ID, "class_names": CLASS_NAMES, "crop": "first_2500_samples",
        "reference_partition": reference_partition,
        "usable_records": len(seen), "matched_reference_records": len(matched),
        "reference_without_usable_record": len(references.keys() - seen),
        "selected_records": len(selected), "excluded_records": len(excluded),
        "exclusion_counts": dict(collections.Counter(r["exclusion_reason"] for r in excluded)),
        "class_counts": dict(collections.Counter(r["y"] for r in selected)),
        "selected_all_indicators_zero": sum(r["all_indicators_zero"] for r in selected),
        "selected_multilabel": sum(r["indicator_count"] > 1 for r in selected),
        "selected_multiple_target_indicators": sum(r["multiple_target_indicators"] for r in selected),
        "selected_target_and_outside_indicators": sum(r["target_and_outside_indicators"] for r in selected),
        "selected_length_counts": dict(collections.Counter(r["n_samples"] for r in selected)),
    }
    _require(audit["selected_records"] + audit["excluded_records"] == audit["usable_records"],
             "Disposition counts do not reconcile")
    return selected, excluded, audit


def open_external_waveforms(data_root, split):
    """Open existing normalized NPYs read-only, without rescanning waveforms.

    Normalization provenance is reused from its manifest. Only the selected
    model-input crops are read, as requested by the evaluation DataLoader.
    """
    import numpy as np
    directory = Path(data_root) / split
    manifest = json.loads((directory / "manifest.json").read_text())
    _require(manifest.get("complete") is True and manifest.get("stats_id") == EXPECTED_STATS_ID,
             "Unverified normalized source manifest")
    LOG.info("Opening normalized external input source=%s directory=%s; no waveform scan", split, directory)
    signals = np.load(directory / "signals.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(directory / "offsets.npy", mmap_mode="r", allow_pickle=False)
    _require(signals.dtype == np.float32 and signals.shape == tuple(manifest["shape"])
             and signals.ndim == 2 and signals.shape[1] == 12, "Signal array layout mismatch")
    _require(offsets.dtype == np.int64 and offsets.shape == (manifest["n_records"] + 1,),
             "Offsets shape/dtype mismatch")
    _require(offsets[0] == 0 and offsets[-1] == len(signals) and np.all(np.diff(offsets) > 0),
             "Offsets boundaries invalid")
    LOG.info("Normalized external input ready source=%s shape=%s; reading selected crops during inference",
             split, signals.shape)
    return signals, offsets


def read_external_crop(signals, offsets, selected_record):
    """Copy one normalized [12,2500] float32 crop for torch.from_numpy.

    Copying prevents a training framework from writing through the read-only
    mmap view. Check every crop's finite values without re-normalizing it.
    """
    import numpy as np
    index = selected_record["original_index"]
    start, end = int(offsets[index]), int(offsets[index + 1])
    _require(end - start == selected_record["n_samples"] and end - start >= 2500,
             "Record length/offset mismatch")
    crop = np.array(signals[start:start + 2500].T, dtype=np.float32, order="C", copy=True)
    _require(crop.shape == (12, 2500) and np.isfinite(crop).all(), "Invalid waveform crop")
    return crop, selected_record["y"], selected_record["record_id"]


class ExternalDataset(Dataset):
    def __init__(self, root, source, selected):
        self.signals, self.offsets = open_external_waveforms(root, source)
        self.selected = selected
    def __len__(self):
        return len(self.selected)
    def __getitem__(self, index):
        x, y, _ = read_external_crop(self.signals, self.offsets, self.selected[index])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def report_quick_metrics(y, prediction):
    cm = confusion_matrix(y, prediction, labels=np.arange(4)).astype(float)
    support, predicted = cm.sum(1), cm.sum(0)
    recall = np.divide(cm.diagonal(), support, out=np.zeros(4), where=support > 0)
    precision = np.divide(cm.diagonal(), predicted, out=np.zeros(4), where=predicted > 0)
    f1 = np.divide(2*cm.diagonal(), support+predicted, out=np.zeros(4), where=support+predicted > 0)
    return {'accuracy': float(cm.trace()/cm.sum()), 'micro_f1': float(cm.trace()/cm.sum()),
            'macro_f1': float(f1.mean()), 'balanced_accuracy': float(recall.mean()),
            'macro_precision': float(precision.mean()), 'macro_recall': float(recall.mean())}


def full_metrics(y, prob, bins=15):
    require(len(y)>0 and prob.shape==(len(y),4) and np.isfinite(prob).all(), 'Invalid prediction array')
    require(np.allclose(prob.sum(1),1,atol=1e-5), 'Softmax probabilities required')
    pred=prob.argmax(1)
    result=report_quick_metrics(y,pred)
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=np.arange(4),zero_division=0)
    auc,ap=[],[]
    for i in range(4):
        target=y==i
        valid=0<int(target.sum())<len(y)
        auc.append(float(roc_auc_score(target,prob[:,i])) if valid else None)
        ap.append(float(average_precision_score(target,prob[:,i])) if valid else None)
    confidence=prob.max(1)
    bucket=np.minimum((confidence*bins).astype(int),bins-1)
    calibration=[]
    ece=0.0
    for b in range(bins):
        mask=bucket==b
        n=int(mask.sum())
        acc=float((pred[mask]==y[mask]).mean()) if n else None
        conf=float(confidence[mask].mean()) if n else None
        if n: ece+=n/len(y)*abs(acc-conf)
        calibration.append({'lower':b/bins,'upper':(b+1)/bins,'n':n,'accuracy':acc,'confidence':conf})
    result.update(n_records=len(y), macro_auroc=float(np.mean(auc)) if all(v is not None for v in auc) else None,
                  macro_auprc_ap=float(np.mean(ap)) if all(v is not None for v in ap) else None,
                  ece=float(ece),ece_bins=bins,ece_definition='top-label ECE, 15 equal-width bins; uncalibrated softmax',
                  calibration_bins=calibration,
                  auprc_definition='one-vs-rest non-interpolated average precision (AP); macro arithmetic mean',
                  confusion_matrix=confusion_matrix(y,pred,labels=np.arange(4)).tolist(),
                  per_class={c:{'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i]),
                                'support':int(support[i]),'auroc':auc[i],'auprc_ap':ap[i]} for i,c in enumerate(CLASSES)})
    return result


def bootstrap(y, prediction, groups, repetitions, seed, unit, second_prediction=None):
    unique,inverse=np.unique(groups,return_inverse=True)
    grouped=np.zeros((len(unique),4,4),dtype=np.int64)
    np.add.at(grouped,(inverse,y,prediction),1)
    other=None
    if second_prediction is not None:
        other=np.zeros_like(grouped)
        np.add.at(other,(inverse,y,second_prediction),1)
    rng=np.random.default_rng(seed)
    samples=[]
    keys=('accuracy','macro_f1','balanced_accuracy','macro_precision','macro_recall')
    def from_cm(cm):
        support,predicted=cm.sum(1),cm.sum(0)
        diag=cm.diagonal().astype(float)
        rec=np.divide(diag,support,out=np.zeros(4),where=support>0)
        prec=np.divide(diag,predicted,out=np.zeros(4),where=predicted>0)
        f1=np.divide(2*diag,support+predicted,out=np.zeros(4),where=support+predicted>0)
        return np.array([cm.trace()/cm.sum(),f1.mean(),rec.mean(),prec.mean(),rec.mean()])
    for _ in range(repetitions):
        idx=rng.integers(0,len(unique),size=len(unique))
        values=from_cm(grouped[idx].sum(0))
        if other is not None: values=from_cm(other[idx].sum(0))-values
        samples.append(values)
    limits=np.percentile(samples,[2.5,97.5],axis=0)
    return {'confidence':.95,'repetitions':repetitions,'seed':seed,'unit':unit,'groups':len(unique),
            'method':'paired cluster percentile bootstrap; second minus first' if other is not None else 'cluster percentile bootstrap',
            'all_records_of_sampled_group_retained':True,
            'intervals':{name:limits[:,i].tolist() for i,name in enumerate(keys)}}


def prepare_external(args, stats_id):
    require(stats_id==EXPECTED_STATS_ID,'Internal and external normalization statistics differ')
    cohorts={}
    # Only identifiers/labels/provenance here; waveform access follows frozen model selection.
    for source,name in [('external1_ecg_arrhythmia','chapman_shaoxing'),('external2_georgia','georgia')]:
        selected,excluded,audit=select_external_records(args.data_dir,source,args.label_dir,'all')
        primary=np.array([not r['all_indicators_zero'] for r in selected],dtype=bool)
        ids=np.array([r['record_id'] for r in selected])
        unit='patient (one-record-per-subject per PhysioNet ecg-arrhythmia documentation)'
        groups=ids.copy()
        if name=='georgia':
            unit='record; patient identity unavailable, NOT patient-level CI'
            if args.georgia_patient_map:
                mapping={}
                with args.georgia_patient_map.open(newline='') as f:
                    for row in csv.DictReader(f):
                        key=PurePosixPath(row['record_id']).stem.upper()
                        require(key not in mapping and row['patient_id'].strip(),'Duplicate/missing Georgia patient mapping')
                        require(key.lower() not in ('nan','none','null') and row['patient_id'].strip().lower() not in ('nan','none','null'),'Missing-value Georgia patient mapping')
                        mapping[key]=row['patient_id'].strip()
                require(all(PurePosixPath(x).name in mapping for x in ids),'Incomplete Georgia patient mapping')
                groups=np.array([mapping[PurePosixPath(x).name] for x in ids])
                unit='patient (user-supplied record-to-patient mapping)'
        audit.update(primary_policy='exclude all-zero seven-class indicators; never regenerate labels',
                     waveform_provenance='reuse existing normalization manifest; no full waveform hashing or prescan',
                     primary_records=int(primary.sum()), frozen_label_sensitivity_records=len(selected),
                     primary_class_counts={c:int(sum(r['y']==i and primary[j] for j,r in enumerate(selected))) for i,c in enumerate(CLASSES)},
                     bootstrap_unit=unit,
                     patient_basis_url='https://physionet.org/content/ecg-arrhythmia/1.0.0/' if name=='chapman_shaoxing' else None)
        cohorts[name]={'source':source,'selected':selected,'excluded':excluded,'audit':audit,'primary':primary,
                       'record_id':ids,'groups':groups,'unit':unit,
                       'metadata':{n:sha256(args.data_dir/source/n) for n in ('manifest.json','records.jsonl')},
                       'csv_sha256':sha256(args.label_dir/EXTERNAL_LABEL_CONFIG[source]['csv'])}
    return cohorts


def cache_evaluation(model,loader_factory,output,name,selection,record_ids,groups,primary,device,precision):
    cache=output/(name+'_predictions.npz')
    audit_path=output/'evaluation.json'
    audit=read_json(audit_path) if audit_path.exists() else {}
    fingerprint=selection['run_fingerprint']; checkpoint=selection['best_checkpoint_sha256']
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            require(z['checkpoint_sha256'].item()==checkpoint and z['run_fingerprint'].item()==fingerprint,'Cache identity changed')
            require(np.array_equal(z['record_id'],record_ids) and np.array_equal(z['groups'],groups) and np.array_equal(z['primary'],primary),'Cached cohort changed')
            y,prob=z['y'],z['probabilities']
        require(name in audit and audit[name].get('checkpoint_sha256')==checkpoint,'Prediction cache has no matching evaluation attempt record')
        if audit[name]['attempts'] and audit[name]['attempts'][-1]['status']!='completed':
            audit[name]['attempts'][-1].update(status='completed',cache_recovered_at_utc=utcnow(),
                completion_note='Atomic prediction cache recovered after interruption')
        audit[name].update(status='completed',cache_reused_at_utc=utcnow())
        write_json(audit_path,audit)
        LOG.info('Reusing %s committed predictions, no new inference',name)
        return y,prob
    require(name not in audit or audit[name].get('checkpoint_sha256')==checkpoint,'Evaluation attempt checkpoint changed')
    require(audit.get(name,{}).get('status')!='completed','Completed prediction cache missing; restore it instead of rerunning')
    attempts=audit.get(name,{}).get('attempts',[])
    if attempts and attempts[-1]['status']=='started': attempts[-1].update(status='interrupted',detected_at_utc=utcnow())
    attempt={'started_at_utc':utcnow(),'status':'started'}
    attempts.append(attempt)
    audit[name]={'checkpoint_sha256':checkpoint,'attempts':attempts,'status':'started'}
    write_json(audit_path,audit)
    try:
        LOG.info('EVALUATION_START cohort=%s records=%d; opening existing normalized inputs',name,len(record_ids))
        values,y,prob=run_epoch(model,loader_factory(),device,precision,progress_label=name)
        require(len(y)==len(record_ids),'Prediction/cohort count mismatch')
        atomic_write(cache,lambda f:np.savez_compressed(f,y=y,probabilities=prob,record_id=record_ids,groups=groups,primary=primary,
                     checkpoint_sha256=np.array(checkpoint),run_fingerprint=np.array(fingerprint),loss=np.asarray(values['loss'])))
    except BaseException as error:
        attempt.update(status='failed',error=repr(error),ended_at_utc=utcnow()); audit[name]['status']='failed'
        write_json(audit_path,audit); raise
    attempt.update(status='completed',ended_at_utc=utcnow()); audit[name]['status']='completed'
    write_json(audit_path,audit)
    return y,prob


def reports(output,history,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,field in zip(axes,['loss','macro_f1']):
        for split in ('train','validation'):
            ax.plot([r['epoch'] for r in history],[r[split+'_'+field] for r in history],label=split)
        ax.axvline(metrics['best_epoch'],ls='--',color='gray',label='Selected checkpoint')
        if metrics.get('stopping_reason')=='patience':
            ax.axvline(metrics['epochs_completed'],ls=':',color='black',label='Early stopping')
        ax.set(xlabel='Epoch',ylabel=field); ax.legend(); ax.grid(alpha=.2)
    fig.savefig(output/'training_curves.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    for col,name in enumerate(COHORTS):
        entry=metrics[name]; cm=np.asarray(entry['confusion_matrix']); ax=axes[0,col]
        ax.imshow(cm,cmap='Blues'); ax.set(xticks=range(4),yticks=range(4),xticklabels=CLASSES,yticklabels=CLASSES,
             xlabel='Predicted',ylabel='True',title=name+' | Macro-F1 %.4f'%entry['macro_f1'])
        for i in range(4):
            for j in range(4): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>.5*cm.max() else 'black')
        ax=axes[1,col]; bins=[r for r in entry['calibration_bins'] if r['n']]
        ax.plot([r['confidence'] for r in bins],[r['accuracy'] for r in bins],'o-')
        ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlim=(0,1),ylim=(0,1),xlabel='Confidence',ylabel='Accuracy',title='ECE %.4f'%entry['ece']); ax.grid(alpha=.2)
    fig.savefig(output/'evaluation.png',dpi=160); plt.close(fig)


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
    require(device.type == "cuda" and torch.cuda.is_available(), "CUDA required; no CPU fallback")
    require(device.type != "cuda" or args.precision != "bf16" or
            torch.cuda.is_bf16_supported(including_emulation=False),
            "This GPU does not support BF16; explicitly use --precision fp32 on a compatible allocation")
    metadata, data_info = inspect_data(args.data_dir)
    external = prepare_external(args, data_info["stats_id"])
    identity = {"model": MODEL_NAME, "model_sha256": sha256(model_definition.__file__),
                "source_training_sha256": TRAINING_SOURCE_SHA256,
                "source_external_evaluation_sha256": EXTERNAL_EVALUATION_SOURCE_SHA256,
                "ablation": "remove explicit positional encoding only; all original training settings retained",
                "external": {name: {"metadata": entry["metadata"], "csv_sha256": entry["csv_sha256"], "audit": entry["audit"]}
                             for name, entry in external.items()},
                "georgia_patient_map_sha256": sha256(args.georgia_patient_map) if args.georgia_patient_map else None,
                "code_sha256": sha256(__file__), "reference_commit": REFERENCE_COMMIT,
                "reference_sha256": REFERENCE_SHA256, "data": data_info,
                "training": {key: getattr(args, key) for key in ("device", "seed", "epochs", "batch_size", "lr", "weight_decay",
                             "patience", "min_delta", "precision", "workers", "threads", "bootstrap")},
                "task": "four-class single-label; first 2500 samples, 12 leads, 500 Hz",
                "loss": "unweighted cross entropy", "optimizer": "AdamW", "scheduler": None,
                "augmentation": None, "normalization_reapplied": False,
                "architecture": {"d_model": 160, "heads": 5, "layers": 4, "feedforward": 2560,
                                 "patch": 32, "stride": 16, "dropout": 0.3, "use_se": True,
                                 "pooling": "CLS plus mean", "tokens_including_cls": 158,
                                 "positional_encoding": "none", "learned_positional_scale": False}}
    identity["training"].update(selection="highest validation Macro-F1, earlier on ties",
                                shuffle=True, drop_last=False, optimizer="AdamW",
                                betas=[0.9, 0.999], scheduler=None, loss="unweighted cross entropy",
                                early_stopping=True, grad_clip=None)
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
                                "command": shlex.join(sys.argv), "model_path": str(Path(model_definition.__file__).resolve())})
    # The Bash entry point persists stdout/stderr in the single formal job log.
    LOG.info("RUN fingerprint=%s command=%s environment=%s", fingerprint, shlex.join(sys.argv), canonical(environment(device)))
    if (output / "metrics.json").exists() and read_json(output / "metrics.json").get("complete"):
        LOG.info("Already complete: matching run resumed without retraining or test reevaluation")
        return
    seed_all(args.seed)
    model = build_model().to(device)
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
    metrics = {**selection, "model": MODEL_NAME, "complete": False, "class_names": list(CLASSES),
               "parameter_count": sum(item.numel() for item in model.parameters()),
               "epochs_completed": state["epoch"], "train_metrics_mode": "best-checkpoint evaluation, no dropout",
               "stopping_reason": "patience" if state["bad_epochs"] >= args.patience else "epoch_limit"}
    for split in ("train", "validation"):
        values, y, prob = run_epoch(model, DataLoader(datasets[split], shuffle=False, **common), device, args.precision)
        metrics[split] = dict(full_metrics(y, prob), loss=values["loss"])
    del datasets, train_loader, val_loader
    primary = np.ones(COUNTS["test"], dtype=bool)
    test_meta = metadata["test"]
    y, prob = cache_evaluation(model,
        lambda: DataLoader(load_split(args.data_dir, "test", data_info["split_hashes"]["test"]), shuffle=False, **common),
        output, "test", selection, test_meta["record_id"], test_meta["patient_id"], primary, device, args.precision)
    metrics["test"] = full_metrics(y, prob)
    metrics["test"]["bootstrap_95ci"] = bootstrap(y, prob.argmax(1), test_meta["patient_id"], args.bootstrap,
        args.seed + 10000, "patient (official PTB-XL patient_id)")
    for index, (cohort, entry) in enumerate(external.items()):
        LOG.info("Frozen validation-selected checkpoint external evaluation: %s", cohort)
        write_json(output / (cohort + "_cohort.json"),
                   {"audit": entry["audit"], "selected": entry["selected"], "excluded": entry["excluded"]})
        y, prob = cache_evaluation(model,
            lambda entry=entry: DataLoader(ExternalDataset(args.data_dir, entry["source"], entry["selected"]), shuffle=False, **common),
            output, cohort, selection, entry["record_id"], entry["groups"], entry["primary"], device, args.precision)
        mask = entry["primary"]
        metrics[cohort] = full_metrics(y[mask], prob[mask])
        metrics[cohort]["cohort"] = entry["audit"]
        metrics[cohort]["bootstrap_95ci"] = bootstrap(y[mask], prob[mask].argmax(1), entry["groups"][mask],
            args.bootstrap, args.seed + 10001 + index, entry["unit"])
        if not mask.all():
            metrics[cohort]["frozen_csv_labels_sensitivity_including_zero_indicators"] = full_metrics(y, prob)
    reports(output, state["history"], metrics)
    metrics.update(complete=True, completed_at_utc=utcnow(),
                   patient_level_ci_requirement_complete=external["georgia"]["unit"].startswith("patient ("))
    write_json(output / "metrics.json", metrics)
    LOG.info("COMPLETE %s best_epoch=%d PTBXL_macro_f1=%.6f Shaoxing_macro_f1=%.6f Georgia_macro_f1=%.6f",
             MODEL_NAME, state["best_epoch"], metrics["test"]["macro_f1"],
             metrics["chapman_shaoxing"]["macro_f1"], metrics["georgia"]["macro_f1"])


def evaluate_pe_control(args):
    """Evaluate the frozen original PE checkpoint without changing its directory.

    Reuse its existing internal test forward exactly. New external predictions
    and report artifacts belong only to this experiment's pe_control directory.
    """
    source = args.original_results
    reference = source.parents[1] / "reference/transformer.py"
    checkpoint = source / "best.pt"
    original_config = read_json(source / "config.json")
    original_selection = read_json(source / "selection.json")
    original_metrics = read_json(source / "metrics.json")
    require(sha256(reference) == REFERENCE_SHA256, "Original PE source SHA changed")
    require(sha256(checkpoint) == ORIGINAL_CHECKPOINT_SHA256, "Original PE checkpoint SHA changed")
    require(original_metrics.get("complete") is True, "Original PE experiment is incomplete")
    require(original_config["run_fingerprint"] == original_selection["run_fingerprint"] ==
            original_metrics["run_fingerprint"] == ORIGINAL_RUN_FINGERPRINT, "Original PE run identity changed")
    require(original_selection["best_checkpoint_sha256"] == ORIGINAL_CHECKPOINT_SHA256 and
            original_selection["best_epoch"] == 20, "Original validation-selected checkpoint changed")
    for key in ("device", "seed", "epochs", "batch_size", "lr", "weight_decay", "patience", "min_delta",
                "precision", "workers", "threads", "bootstrap"):
        require(original_config["training"][key] == getattr(args, key), "Ablation changed original training setting: " + key)
    metadata, data_info = inspect_data(args.data_dir)
    require(original_config["data"]["stats_id"] == data_info["stats_id"] and
            original_config["data"]["split_hashes"] == data_info["split_hashes"], "Ablation data differ from original PE training")
    external = prepare_external(args, data_info["stats_id"])
    source_cache = source / "heldout_evaluation.npz"
    source_predictions = source / "test_predictions.csv"
    source_history = source / "history.csv"
    identity = {"model": "cnn_transformer_pe_control", "code_sha256": sha256(__file__),
                "reference_sha256": REFERENCE_SHA256, "reference_commit": REFERENCE_COMMIT,
                "source_training_run_fingerprint": ORIGINAL_RUN_FINGERPRINT,
                "source_checkpoint_path": str(checkpoint), "source_checkpoint_sha256": ORIGINAL_CHECKPOINT_SHA256,
                "source_config_sha256": sha256(source / "config.json"),
                "source_selection_sha256": sha256(source / "selection.json"),
                "source_test_cache_sha256": sha256(source_cache),
                "source_test_predictions_sha256": sha256(source_predictions),
                "source_history_sha256": sha256(source_history),
                "training": dict(original_config["training"], selection="highest validation Macro-F1, earlier on ties"),
                "architecture": original_config["architecture"], "data": data_info,
                "external": {name: {"metadata": entry["metadata"], "csv_sha256": entry["csv_sha256"], "audit": entry["audit"]}
                             for name, entry in external.items()},
                "georgia_patient_map_sha256": sha256(args.georgia_patient_map) if args.georgia_patient_map else None,
                "evaluation_only": True, "original_files_read_only": True,
                "internal_test_policy": "reuse original committed prediction cache; zero new internal forward passes",
                "external_precision": args.precision}
    fingerprint = hashlib.sha256(canonical(identity).encode()).hexdigest()
    output = args.output_dir / "pe_control"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "config.json").exists():
        require(args.resume, "PE control output exists; use --resume")
        require(read_json(output / "config.json")["run_fingerprint"] == fingerprint, "PE evaluation identity changed")
    else:
        require(not any(output.iterdir()), "PE control output is nonempty without config")
        write_json(output / "config.json", {**identity, "run_fingerprint": fingerprint,
            "started_at_utc": utcnow(), "command": shlex.join(sys.argv), "environment": environment(torch.device(args.device))})
    if (output / "metrics.json").exists() and read_json(output / "metrics.json").get("complete"):
        LOG.info("Original PE control already complete; no training or inference repeated")
        return
    selection = {"best_epoch": original_selection["best_epoch"],
                 "best_validation_macro_f1": original_selection["best_validation_macro_f1"],
                 "best_checkpoint_sha256": ORIGINAL_CHECKPOINT_SHA256, "run_fingerprint": fingerprint}
    if (output / "selection.json").exists():
        require(read_json(output / "selection.json") == selection, "PE control frozen selection changed")
    else:
        write_json(output / "selection.json", selection)
    with np.load(source_cache, allow_pickle=False) as z:
        require(z["checkpoint_sha256"].item() == ORIGINAL_CHECKPOINT_SHA256, "Original internal cache checkpoint changed")
        y, prob, loss = z["y"], z["probabilities"], float(z["loss"])
    with source_predictions.open(newline="") as stream:
        prediction_rows = list(csv.DictReader(stream))
    require(len(prediction_rows) == COUNTS["test"] == len(y), "Original prediction row count changed")
    source_record_ids = np.array([row["record_id"] for row in prediction_rows])
    source_patient_ids = np.array([row["patient_id"] for row in prediction_rows])
    source_y = np.array([int(row["true_label"]) for row in prediction_rows], dtype=np.int64)
    test_meta = metadata["test"]
    require(np.array_equal(source_y, y), "Original CSV and committed cache labels differ")
    require(np.array_equal(source_record_ids, test_meta["record_id"].astype(str)) and
            np.array_equal(source_patient_ids, test_meta["patient_id"].astype(str)), "Original and new test identifiers differ")
    primary = np.ones(len(y), dtype=bool)
    cache = output / "test_predictions.npz"
    audit_path = output / "evaluation.json"
    audit = read_json(audit_path) if audit_path.exists() else {}
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            require(z["checkpoint_sha256"].item() == ORIGINAL_CHECKPOINT_SHA256 and
                    z["run_fingerprint"].item() == fingerprint and
                    np.array_equal(z["y"], y) and np.array_equal(z["probabilities"], prob) and
                    np.array_equal(z["record_id"], test_meta["record_id"]) and
                    np.array_equal(z["groups"], test_meta["patient_id"]) and np.array_equal(z["primary"], primary),
                    "Imported PE cache differs from the original frozen internal predictions")
    else:
        require(audit.get("test", {}).get("status") != "completed", "Completed imported PE cache is missing; restore it")
        atomic_write(cache, lambda stream: np.savez_compressed(stream, y=y, probabilities=prob, loss=np.asarray(loss),
            record_id=test_meta["record_id"], groups=test_meta["patient_id"], primary=primary,
            checkpoint_sha256=np.asarray(ORIGINAL_CHECKPOINT_SHA256), run_fingerprint=np.asarray(fingerprint),
            source_cache_sha256=np.asarray(identity["source_test_cache_sha256"])))
    audit["test"] = {"status": "completed", "checkpoint_sha256": ORIGINAL_CHECKPOINT_SHA256,
        "source_run_fingerprint": ORIGINAL_RUN_FINGERPRINT, "source_cache_path": str(source_cache),
        "source_cache_sha256": identity["source_test_cache_sha256"],
        "policy": "reuse existing frozen internal predictions; no new model forward",
        "new_forward_passes": 0, "imported_at_utc": utcnow(), "attempts": []}
    write_json(audit_path, audit)
    if (output / "history.csv").exists():
        require(sha256(output / "history.csv") == identity["source_history_sha256"], "Copied original training history changed")
    else:
        atomic_write(output / "history.csv", lambda stream: stream.write(source_history.read_bytes()))
    with source_history.open(newline="") as stream:
        history = [{key: value if key == "completed_at_utc" else float(value) for key, value in row.items()}
                   for row in csv.DictReader(stream)]
    metrics = {**selection, "model": "cnn_transformer_pe_control", "complete": False,
               "class_names": list(CLASSES), "parameter_count": original_metrics["parameter_count"],
               "epochs_completed": original_metrics["epochs_completed"],
               "stopping_reason": original_metrics["stopping_reason"],
               "source_training_run_fingerprint": ORIGINAL_RUN_FINGERPRINT,
               "evaluation_only": True, "new_internal_forward_passes": 0,
               "train": original_metrics["train"], "validation": original_metrics["validation"]}
    metrics["test"] = dict(full_metrics(y, prob), loss=loss)
    metrics["test"]["bootstrap_95ci"] = bootstrap(y, prob.argmax(1), test_meta["patient_id"], args.bootstrap,
        args.seed + 10000, "patient (official PTB-XL patient_id)")
    # Load only the pinned source and validation-selected original weights.
    # Explicitly suppress bytecode writes to keep the entire original directory read-only.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("original_cnn_transformer_pe_control", reference)
    require(spec is not None and spec.loader is not None, "Cannot read pinned original model")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    device = torch.device(args.device)
    model = module.build_model((12, 2500), 4).to(device)
    saved = load_checkpoint(checkpoint, device)
    require(saved["run_fingerprint"] == ORIGINAL_RUN_FINGERPRINT, "Original checkpoint embedded fingerprint changed")
    model.load_state_dict(saved["model"], strict=True)
    common = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": True, "persistent_workers": False}
    for index, (cohort, entry) in enumerate(external.items()):
        LOG.info("Original frozen PE control external evaluation: %s", cohort)
        write_json(output / (cohort + "_cohort.json"),
                   {"audit": entry["audit"], "selected": entry["selected"], "excluded": entry["excluded"]})
        y, prob = cache_evaluation(model,
            lambda entry=entry: DataLoader(ExternalDataset(args.data_dir, entry["source"], entry["selected"]), shuffle=False, **common),
            output, cohort, selection, entry["record_id"], entry["groups"], entry["primary"], device, args.precision)
        mask = entry["primary"]
        metrics[cohort] = full_metrics(y[mask], prob[mask])
        metrics[cohort]["cohort"] = entry["audit"]
        metrics[cohort]["bootstrap_95ci"] = bootstrap(y[mask], prob[mask].argmax(1), entry["groups"][mask],
            args.bootstrap, args.seed + 10001 + index, entry["unit"])
        if not mask.all():
            metrics[cohort]["frozen_csv_labels_sensitivity_including_zero_indicators"] = full_metrics(y, prob)
    reports(output, history, metrics)
    metrics.update(complete=True, completed_at_utc=utcnow(),
                   patient_level_ci_requirement_complete=external["georgia"]["unit"].startswith("patient ("))
    write_json(output / "metrics.json", metrics)
    LOG.info("COMPLETE original_PE_control test_cache_reused=True Shaoxing_macro_f1=%.6f Georgia_macro_f1=%.6f",
             metrics["chapman_shaoxing"]["macro_f1"], metrics["georgia"]["macro_f1"])


# BEGIN FORMAL_COMPARISON
def formal_comparison(args):
    """Commit paired PE/no-PE statistics from the three frozen prediction caches.

    This is the experiment's requested final report, with no further inference.
    The established statistics implementation is reused without editing it.
    """
    import importlib.util
    import io

    statistical_source = args.protocol_dir / "finalize_benchmark.py"
    statistical_sha = "ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690"
    require(sha256(statistical_source) == statistical_sha, "Frozen statistical implementation SHA256 mismatch")
    spec = importlib.util.spec_from_file_location("cnn_pe_frozen_statistics", statistical_source)
    require(spec is not None and spec.loader is not None, "Cannot load the frozen statistics module")
    stats = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stats)
    cohorts = ("test", "chapman_shaoxing", "georgia")
    cohort_names = {"test": "PTB-XL test", "chapman_shaoxing": "Chapman-Shaoxing", "georgia": "Georgia"}
    directories = {"with_pe": args.output_dir / "pe_control", "without_pe": args.output_dir}
    names = {"with_pe": "CNN Transformer with PE", "without_pe": "CNN Transformer without PE"}
    figures = ("macro_f1_comparison.png", "external_confusion_matrices.png", "calibration.png")
    require(args.bootstrap >= 2, "At least two bootstrap repetitions are required for final intervals")
    bundles, hashes = {}, {}
    for model, output in directories.items():
        config = read_json(output / "config.json")
        selection = read_json(output / "selection.json")
        metrics = read_json(output / "metrics.json")
        audit = read_json(output / "evaluation.json")
        require(metrics.get("complete") is True and tuple(metrics.get("class_names", ())) == CLASSES,
                "Final PE comparison requires complete four-class model results")
        checkpoint_path = output / "best.pt"
        if model == "with_pe":
            checkpoint_path = Path(config["source_checkpoint_path"])
            require(checkpoint_path.resolve() == (args.original_results / "best.pt").resolve(),
                    "PE control must reference the original selected checkpoint, never a replacement")
        checkpoint_sha = sha256(checkpoint_path)
        fingerprint = selection["run_fingerprint"]
        require(config.get("run_fingerprint") == metrics.get("run_fingerprint") == fingerprint,
                "Model configuration/selection/result fingerprints disagree")
        require(selection["best_checkpoint_sha256"] == metrics.get("best_checkpoint_sha256") == checkpoint_sha,
                "Frozen selected model checksum changed")
        require(metrics.get("best_epoch") == selection["best_epoch"], "Selected checkpoint epoch changed")
        for filename in ("config.json", "selection.json"):
            hashes[model + "/" + filename] = sha256(output / filename)
        hashes[model + "/selected_checkpoint:" + str(checkpoint_path)] = checkpoint_sha
        # Completion timestamps may change when a committed cache is resumed.
        # Log the complete audit/result hashes, but fingerprint stable selections
        # and cache bytes so an otherwise identical resume reuses its report.
        for filename in ("metrics.json", "evaluation.json"):
            LOG.info("REPORT_COMPLETION_SOURCE model=%s path=%s sha256=%s", model, output / filename, sha256(output / filename))
        bundles[model] = {}
        for cohort in cohorts:
            path = output / (cohort + "_predictions.npz")
            hashes[model + "/" + path.name] = sha256(path)
            with np.load(path, allow_pickle=False) as cache:
                require(str(cache["checkpoint_sha256"].item()) == checkpoint_sha and
                        str(cache["run_fingerprint"].item()) == fingerprint, "Prediction source identity mismatch")
                item = {key: cache[key].copy() for key in ("y", "probabilities", "record_id", "groups", "primary")}
            require(audit.get(cohort, {}).get("status") == "completed" and
                    audit[cohort].get("checkpoint_sha256") == checkpoint_sha, "Prediction cache is not a committed evaluation")
            y, prob, ids, groups, mask = (item[key] for key in ("y", "probabilities", "record_id", "groups", "primary"))
            n = len(y)
            require(n > 0 and y.shape == (n,) and np.issubdtype(y.dtype, np.integer) and np.isin(y, np.arange(4)).all(),
                    "Invalid final cached labels")
            require(prob.shape == (n, 4) and np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1)) and
                    np.allclose(prob.sum(1), 1, atol=1e-5), "Invalid final softmax predictions")
            require(ids.shape == groups.shape == mask.shape == (n,) and mask.dtype == np.bool_ and mask.any(),
                    "Invalid final cohort metadata")
            require(len(np.unique(ids)) == n and all(str(value).strip() for value in ids), "Missing/duplicate cached record IDs")
            require(all(str(value).strip().lower() not in ("", "nan", "none", "null") for value in groups),
                    "Missing bootstrap group identifiers")
            require(metrics[cohort]["n_records"] == int(mask.sum()), "Final primary cohort size changed")
            unit = metrics[cohort]["bootstrap_95ci"]["unit"]
            if cohort == "test":
                require(n == 1798 and mask.all() and unit.startswith("patient ("), "PTB-XL patient/cohort provenance changed")
            elif cohort == "chapman_shaoxing":
                require(unit.startswith("patient (") and len(np.unique(groups)) == n,
                        "Shaoxing one-record-per-patient provenance changed")
            elif not unit.startswith("patient ("):
                require(np.array_equal(ids.astype(str), groups.astype(str)),
                        "Georgia record-level intervals require record IDs as groups")
            item["unit"] = unit
            bundles[model][cohort] = item
    for cohort in cohorts:
        first, second = bundles["with_pe"][cohort], bundles["without_pe"][cohort]
        for field in ("record_id", "groups", "primary", "y"):
            left, right = first[field], second[field]
            if field in ("record_id", "groups"):
                left, right = left.astype(str), right.astype(str)
            require(np.array_equal(left, right), "PE ablation requires identical paired " + field + " for " + cohort)
        require(first["unit"] == second["unit"], "PE/no-PE bootstrap units differ")
    wrapper = Path(__file__).with_suffix(".slurm")
    require(wrapper.is_file(), "The experiment's reproducible Bash launcher is absent")
    provenance = {"trainer_sha256": sha256(__file__), "launcher_sha256": sha256(wrapper),
                  "statistical_source": str(statistical_source), "statistical_sha256": statistical_sha,
                  "inputs": hashes, "arguments": {"bootstrap": args.bootstrap, "seed": args.seed,
                  "classes": list(CLASSES), "models": list(directories), "cohorts": list(cohorts),
                  "ci_quantiles": [.025, .975], "primary_policy": "identical committed primary masks",
                  "ece_bins": 15, "auprc": "non-interpolated AP", "paired_difference": "without_pe minus with_pe"}}
    report_fingerprint = hashlib.sha256(canonical(provenance).encode()).hexdigest()
    LOG.info("PE_REPORT_FINGERPRINT=%s PROVENANCE=%s", report_fingerprint, canonical(provenance))
    if stats.reusable_report(args.output_dir, report_fingerprint):
        LOG.info("COMPLETE_NOPE_COMPARISON identical committed sources; no statistics or figures repeated")
        return {"report_fingerprint": report_fingerprint, "reused": True}

    def summarize(cohort, analysis, mask, seed):
        first = bundles["with_pe"][cohort]
        y, groups = first["y"][mask], first["groups"][mask]
        unique, inverse = np.unique(groups, return_inverse=True)
        n_units = len(unique)
        require(n_units >= 2, "At least two independent bootstrap units required")
        engines = {model: stats.MetricEngine(y, bundles[model][cohort]["probabilities"][mask]) for model in directories}
        estimates, matrices, samples = {}, {}, {}
        for model, engine in engines.items():
            estimates[model], matrices[model] = engine.evaluate(np.ones(len(y)))
            samples[model] = np.empty((args.bootstrap, len(stats.METRIC_KEYS)))
        rng = np.random.default_rng(seed)
        started = time.monotonic()
        LOG.info("PE_BOOTSTRAP_START dataset=%s analysis=%s records=%d units=%d unit=%s repetitions=%d seed=%d",
                 cohort, analysis, len(y), n_units, first["unit"], args.bootstrap, seed)
        for draw in range(args.bootstrap):
            multiplicity = np.bincount(rng.integers(0, n_units, size=n_units), minlength=n_units)
            weights = multiplicity[inverse]
            for model, engine in engines.items():
                samples[model][draw], _ = engine.evaluate(weights)
            if (draw + 1) % 100 == 0 or draw + 1 == args.bootstrap:
                LOG.info("PE_BOOTSTRAP_PROGRESS dataset=%s analysis=%s draw=%d/%d seconds=%.1f",
                         cohort, analysis, draw + 1, args.bootstrap, time.monotonic() - started)
        patient_level = first["unit"].startswith("patient (")
        common = {"dataset": cohort, "analysis": analysis, "subgroup": "all", "bootstrap_unit": first["unit"],
                  "n_records": len(y), "n_patients": n_units if patient_level else "", "n_bootstrap_units": n_units,
                  "patient_level_ci_requirement_complete": patient_level, "bootstrap_seed": seed,
                  "bootstrap_repetitions": args.bootstrap, "ci_level": .95,
                  "ci_method": "cluster percentile; 2.5/97.5; shared draws across PE/no-PE models",
                  "metric_definition": "four fixed classes; zero-division P/R/F1=0; OVR AUROC/AP undefined without both classes; non-interpolated AP; ECE 15 equal-width top-label bins"}
        rows, plot_data = [], {}
        f1_index = stats.METRIC_KEYS.index(("all", "macro_f1"))
        for model in directories:
            intervals = []
            for index, (class_name, metric) in enumerate(stats.METRIC_KEYS):
                low, high, valid = stats.interval(samples[model][:, index])
                intervals.append((low, high))
                rows.append({**common, "model": model, "class": class_name, "metric": metric,
                             "estimate": stats.value_or_blank(estimates[model][index]), "ci_low": low, "ci_high": high,
                             "n_valid_bootstrap": valid})
                if valid < args.bootstrap:
                    LOG.warning("PE_UNDEFINED_REPLICATES model=%s dataset=%s analysis=%s class=%s metric=%s valid=%d/%d",
                                model, cohort, analysis, class_name, metric, valid, args.bootstrap)
            for index, class_name in enumerate(CLASSES):
                rows.append({**common, "model": model, "class": class_name, "metric": "support",
                             "estimate": int(matrices[model][index].sum()), "ci_low": "", "ci_high": "", "n_valid_bootstrap": "",
                             "ci_method": "not applicable: descriptive count"})
            plot_data[model] = {"engine": engines[model], "cm": matrices[model], "estimate": estimates[model],
                                "intervals": intervals, "unit": first["unit"]}
        differences = samples["without_pe"][:, f1_index] - samples["with_pe"][:, f1_index]
        low, high, valid = stats.interval(differences)
        rows.append({**common, "model": "without_pe_minus_with_pe", "class": "all", "metric": "delta_macro_f1",
                     "estimate": float(estimates["without_pe"][f1_index] - estimates["with_pe"][f1_index]),
                     "ci_low": low, "ci_high": high, "n_valid_bootstrap": valid,
                     "ci_method": "paired cluster percentile; identical unit draws; without PE minus with PE"})
        return rows, plot_data

    rows, plot_data = [], {}
    for index, cohort in enumerate(cohorts):
        mask = bundles["with_pe"][cohort]["primary"]
        current, plot_data[cohort] = summarize(cohort, "primary", mask, args.seed + 10000 + index)
        rows.extend(current)
        if not mask.all():
            sensitivity, _ = summarize(cohort, "frozen_csv_sensitivity_including_zero_indicators",
                                       np.ones(len(mask), dtype=bool), args.seed + 20000 + index)
            rows.extend(sensitivity)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"with_pe": "#0072B2", "without_pe": "#D55E00"}
    f1_index = stats.METRIC_KEYS.index(("all", "macro_f1"))
    ece_index = stats.METRIC_KEYS.index(("all", "ece"))
    georgia_patient = bundles["with_pe"]["georgia"]["unit"].startswith("patient (")
    note = "95% patient-cluster bootstrap intervals; fixed trained models, one training seed."
    if not georgia_patient:
        note = "95% bootstrap: PTB-XL/Shaoxing patient-level; Georgia RECORD-level (patient mapping unavailable)."
    LOG.info("PE_FINAL_PLOTS matplotlib=%s", matplotlib.__version__)
    figure, ax = plt.subplots(figsize=(11.5, 5.7))
    x, width = np.arange(len(cohorts)), .32
    for offset, model in zip((-.5, .5), directories):
        centers = x + offset * width
        values = [plot_data[cohort][model]["estimate"][f1_index] for cohort in cohorts]
        ax.bar(centers, values, width, color=colors[model], label=names[model])
        for center, cohort, value in zip(centers, cohorts, values):
            low, high = plot_data[cohort][model]["intervals"][f1_index]
            if low != "" and high != "":
                ax.vlines(center, low, high, color="black", linewidth=1.2)
                ax.hlines([low, high], center - .04, center + .04, color="black", linewidth=1.2)
            ax.text(center, max(value, high if high != "" else value) + .025, "%.3f" % value, ha="center", fontsize=10)
    ax.set(xticks=x, xticklabels=[cohort_names[c] for c in cohorts], ylim=(0, 1.07), ylabel="Macro-F1",
           title="CNN Transformer: explicit positional encoding ablation")
    ax.legend(); ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
    figure.text(.5, .025, note, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .07, 1, 1))
    stats.atomic_figure(figure, args.output_dir / figures[0], report_fingerprint); plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for row, model in enumerate(directories):
        for column, cohort in enumerate(cohorts[1:]):
            ax, cm = axes[row, column], plot_data[cohort][model]["cm"]
            supports = cm.sum(1)
            normalized = np.divide(cm, supports[:, None], out=np.zeros_like(cm), where=supports[:, None] > 0)
            view = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
            ax.set(xticks=range(4), yticks=range(4), xticklabels=CLASSES,
                   yticklabels=["%s (n=%d)" % (label, support) for label, support in zip(CLASSES, supports)],
                   xlabel="Predicted class", ylabel="True class", title=names[model] + "\n" + cohort_names[cohort])
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, "%.1f%%\n(n=%d)" % (100 * normalized[i, j], cm[i, j]), ha="center", va="center", fontsize=9,
                            color="white" if normalized[i, j] > .55 else "black")
    figure.colorbar(view, ax=axes, label="Fraction within true class", shrink=.75)
    figure.suptitle("External confusion matrices: PE ablation; row normalized; primary cohorts")
    stats.atomic_figure(figure, args.output_dir / figures[1], report_fingerprint); plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for row, model in enumerate(directories):
        for column, cohort in enumerate(cohorts):
            entry, ax = plot_data[cohort][model], axes[row, column]
            confidence, accuracy, count = entry["engine"].calibration()
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.plot(confidence, accuracy, color=colors[model], alpha=.7)
            ax.scatter(confidence, accuracy, s=20 + 80 * count / count.max(), color=colors[model])
            low, high = entry["intervals"][ece_index]
            ci = "[%.3f, %.3f]" % (low, high) if low != "" and high != "" else "undefined"
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence", ylabel="Observed accuracy",
                   title="%s\n%s | ECE %.3f; 95%% CI %s" % (names[model], cohort_names[cohort], entry["estimate"][ece_index], ci))
            ax.grid(alpha=.2)
    figure.suptitle("Calibration: uncalibrated softmax, 15 equal-width bins; marker size shows bin count")
    figure.text(.5, .025, note, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .07, 1, .95))
    stats.atomic_figure(figure, args.output_dir / figures[2], report_fingerprint); plt.close(figure)
    figure_hashes = {filename: sha256(args.output_dir / filename) for filename in figures}
    metadata = {"report_fingerprint": report_fingerprint, "report_status": "complete", "report_row_count": len(rows),
                "figure_sha256": canonical(figure_hashes),
                "report_scope": "CNN Transformer explicit PE ablation only; paired frozen models; no multi-seed/IG/subgroup completion claim"}
    columns = ("model", "dataset", "analysis", "subgroup", "class", "metric", "estimate", "ci_low", "ci_high",
               "bootstrap_unit", "n_records", "n_patients", "n_bootstrap_units", "n_valid_bootstrap",
               "patient_level_ci_requirement_complete", "bootstrap_seed", "bootstrap_repetitions", "ci_level",
               "ci_method", "metric_definition") + tuple(metadata)
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({**row, **metadata})
    atomic_write(args.output_dir / "performance_table.csv", lambda stream: stream.write(table.getvalue().encode()))
    LOG.info("PE_FINAL_TABLE rows=%d path=%s sha256=%s", len(rows), args.output_dir / "performance_table.csv",
             sha256(args.output_dir / "performance_table.csv"))
    for filename, digest in figure_hashes.items():
        LOG.info("PE_FINAL_PNG path=%s sha256=%s", args.output_dir / filename, digest)
    LOG.info("COMPLETE_NOPE_COMPARISON models=with_pe,without_pe patient_level_ci_requirement_complete=%s Georgia_unit=%s",
             str(georgia_patient).lower(), bundles["with_pe"]["georgia"]["unit"])
    return {"report_fingerprint": report_fingerprint, "reused": False, "rows": len(rows),
            "patient_level_ci_requirement_complete": georgia_patient}
# END FORMAL_COMPARISON


def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=here.parent / "data_normalized_500hz")
    parser.add_argument("--label-dir", type=Path, default=here.parent / "1_data_check/normalization_input_audit/benchmd_labels")
    parser.add_argument("--output-dir", type=Path, default=here / "results/cnn_transformer_nope_seed42")
    parser.add_argument("--original-results", type=Path, default=here.parent / "3_benchmarking/transformer/results/seed42")
    parser.add_argument("--protocol-dir", type=Path, default=here.parent / "3_benchmarking")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--georgia-patient-map", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for name in ("data_dir", "label_dir", "output_dir", "original_results", "protocol_dir"):
        setattr(args, name, getattr(args, name).resolve())
    if args.georgia_patient_map:
        args.georgia_patient_map = args.georgia_patient_map.resolve()
    require(args.epochs > 0 and args.batch_size > 0 and args.patience > 0 and args.threads > 0,
            "Positive run parameters required")
    require(args.bootstrap > 0 and args.workers >= 0 and args.min_delta >= 0 and args.lr > 0 and args.weight_decay >= 0,
            "Invalid optimizer/reporting parameters")
    require(os.environ.get("SLURM_JOB_ID"), "A real Slurm GPU allocation is required")
    return args


def main():
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s", stream=sys.stdout)
    args = parse_args()
    torch.set_num_threads(args.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    LOG.info("START time=%s command=%s trainer_sha256=%s model_sha256=%s", utcnow(), shlex.join(sys.argv),
             sha256(__file__), sha256(model_definition.__file__))
    try:
        train(args)
        evaluate_pe_control(args)
        formal_comparison(args)
    except BaseException:
        LOG.exception("FAILED time=%s exit_status=1", utcnow())
        raise
    LOG.info("END time=%s exit_status=0", utcnow())


if __name__ == "__main__":
    main()
