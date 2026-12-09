"""Shared frozen data/evaluation utilities extracted from train_cnn_transformer_nope.py.
Original SHA256: 782d5883e97b508610cead7995b5464e5eb6900a1f8aec757cf4b100bc975441
Training semantics preserved; no historical script imports.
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


def weighted_training_epoch(model, loader, device, precision, optimizer, weights):
    """Frozen V7/V10 epoch behavior with only weighted training CE substituted."""
    model.train(True)
    total_weighted_loss, total_target_weight, total_unweighted_loss = 0., 0., 0.
    truth, probabilities = [], []
    started = time.perf_counter()
    with torch.set_grad_enabled(True):
        for x, y in loader:
            require(x.ndim == 3 and tuple(x.shape[1:]) == (12, 2500), "Input adapter requires B,12,2500")
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                logits = model(x)
                require(logits.shape == (len(x), 4), "Expected four logits")
                loss = torch.nn.functional.cross_entropy(logits, y, weight=weights, reduction="mean")
                unweighted = torch.nn.functional.cross_entropy(logits.detach(), y, reduction="sum")
            require(bool(torch.isfinite(loss).item()), "Non-finite weighted loss")
            loss.backward()
            optimizer.step()
            target_weight_sum = float(weights[y].sum().detach())
            total_weighted_loss += float(loss.detach()) * target_weight_sum
            total_target_weight += target_weight_sum
            total_unweighted_loss += float(unweighted)
            truth.append(y.detach().cpu().numpy())
            probabilities.append(logits.detach().float().softmax(dim=1).cpu().numpy())
    y, prob = np.concatenate(truth), np.concatenate(probabilities)
    metrics = dict(quick_metrics(y, prob.argmax(axis=1)), loss=total_weighted_loss / total_target_weight,
                   unweighted_loss=total_unweighted_loss / len(y), target_weight_sum=total_target_weight,
                   seconds=time.perf_counter() - started)
    return metrics, y, prob
