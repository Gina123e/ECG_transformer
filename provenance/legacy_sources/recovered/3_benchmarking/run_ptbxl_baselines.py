#!/usr/bin/env python3
"""Train ResNet Wang and BiLSTM; freeze validation-selected weights and evaluate
PTB-XL, Chapman-Shaoxing and Georgia. One real-training entry point; no tests.
Existing normalized inputs and all completed Transformer experiments are read-only.
"""
from __future__ import annotations

import argparse
import contextlib
import collections
import math
import re
from pathlib import PurePosixPath
import csv
import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import random
import shlex
import sys
import time

import numpy as np
import torch
import baseline_models as model_definition
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score, average_precision_score)
from torch.utils.data import DataLoader, TensorDataset, Dataset

CLASSES = ("Normal", "CD", "STTC", "HYP")
COUNTS = {"train": 14204, "validation": 1787, "test": 1798}
FOLDS = {"train": set(range(1, 9)), "validation": {9}, "test": {10}}
REFERENCE_COMMIT = "cdbf4e66d7e57d9b6a2657b6024716212b8d0afa"
REFERENCE_URL = "https://github.com/helme/ecg_ptbxl_benchmarking"
MODEL_DIRS = {"resnet": "resnet", "bilstm": "bistm"}
COHORTS = ("test", "chapman_shaoxing", "georgia")
LOG = logging.getLogger("ptbxl_cnn_recurrent")
ORIGINAL_TRAINER_SHA256 = "00f681612ef641c8f360e160e0358fa06654328522788ea0641809391f5d0810"
INPUT_ACCESS_POLICY = "Reuse completed normalization manifest hashes; no waveform or NPZ hash scans, no separate full-waveform finite sweep"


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
            "counts": COUNTS, "patient_counts": {key: len(value) for key, value in patients.items()},
            "patient_splits_disjoint": True, "test_access_before_selection": "identifiers/provenance only"}
    return metadata, info


def load_split(directory, split, expected_hash):
    path = directory / (split + ".npz")
    LOG.info("Opening normalized NPZ directly: %s; recorded_manifest_sha256=%s (not rescanned)", path, expected_hash)
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive["X"], archive["y"]
    require(x.shape == (COUNTS[split], 12, 2500) and x.dtype == np.float32,
            "Expected float32 X[N,12,2500]")
    require(y.shape == (COUNTS[split],) and y.dtype == np.int64 and
            np.isin(y, np.arange(4)).all(), "Expected int64 y[N] in 0..3")
    LOG.info("Loaded %s shape=%s class_counts=%s", split, x.shape, np.bincount(y, minlength=4).tolist())
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))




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
    """Open completed normalized NPYs directly, without rereading them for hashes."""
    import numpy as np
    directory = Path(data_root) / split
    manifest = json.loads((directory / "manifest.json").read_text())
    _require(manifest.get("complete") is True and manifest.get("stats_id") == EXPECTED_STATS_ID,
             "Unverified normalized source manifest")
    LOG.info("Opening normalized external dataset directly: %s; existing manifest hashes retained, no waveform scan", directory)
    signals = np.load(directory / "signals.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(directory / "offsets.npy", mmap_mode="r", allow_pickle=False)
    _require(signals.dtype == np.float32 and signals.shape == tuple(manifest["shape"])
             and signals.ndim == 2 and signals.shape[1] == 12, "Signal array layout mismatch")
    _require(offsets.dtype == np.int64 and offsets.shape == (manifest["n_records"] + 1,),
             "Offsets shape/dtype mismatch")
    _require(offsets[0] == 0 and offsets[-1] == len(signals) and np.all(np.diff(offsets) > 0),
             "Offsets boundaries invalid")
    LOG.info("Opened normalized external dataset %s shape=%s for requested-record inference", split, signals.shape)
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


def quick_metrics(y, prediction):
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
    result=quick_metrics(y,pred)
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


def onecycle(step,total,max_lr):
    rise=int(.3*total); fall=total-rise
    if step<=rise:
        frac=step/rise; lo,hi=max_lr/25,max_lr; m0,m1=.95,.85
    else:
        frac=(step-rise)/fall; lo,hi=max_lr,max_lr/250000; m0,m1=.85,.95
    blend=(1-math.cos(math.pi*frac))/2
    return lo+(hi-lo)*blend,m0+(m1-m0)*blend


def run_epoch(model,loader,device,optimizer=None,schedule=None,clip=None):
    training=optimizer is not None
    model.train(training)
    total_loss,truth,probabilities=0.,[],[]
    started=time.perf_counter()
    with torch.set_grad_enabled(training):
        for batch,(x,y) in enumerate(loader):
            x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True)
            if training:
                lr,mom=onecycle(schedule['step'],schedule['total'],schedule['max_lr'])
                for group in optimizer.param_groups: group.update(lr=lr,betas=(mom,.99))
                optimizer.zero_grad(set_to_none=True)
            logits=model(x)
            require(logits.shape==(len(y),4),'Four output logits required')
            loss=torch.nn.functional.cross_entropy(logits,y)
            require(bool(torch.isfinite(loss).item()),'Nonfinite training/evaluation loss')
            if training:
                loss.backward()
                if clip is not None: torch.nn.utils.clip_grad_norm_(model.parameters(),clip)
                optimizer.step(); schedule['step']+=1
            total_loss+=float(loss.detach())*len(y)
            truth.append(y.detach().cpu().numpy())
            probabilities.append(logits.detach().float().softmax(1).cpu().numpy())
            if (batch+1)%25==0 or (not training and (batch==0 or batch+1==len(loader))):
                LOG.info('%s batch=%d/%d loss=%.6f elapsed_seconds=%.1f',
                         'training' if training else 'evaluation',batch+1,len(loader),
                         float(loss.detach()),time.perf_counter()-started)
    y,prob=np.concatenate(truth),np.concatenate(probabilities)
    return dict(quick_metrics(y,prob.argmax(1)),loss=total_loss/len(y),seconds=time.perf_counter()-started),y,prob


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
                        mapping[key]=row['patient_id'].strip()
                require(all(PurePosixPath(x).name in mapping for x in ids),'Incomplete Georgia patient mapping')
                groups=np.array([mapping[PurePosixPath(x).name] for x in ids])
                unit='patient (user-supplied record-to-patient mapping)'
        audit.update(primary_policy='exclude all-zero seven-class indicators; never regenerate labels',
                     primary_records=int(primary.sum()), frozen_label_sensitivity_records=len(selected),
                     primary_class_counts={c:int(sum(r['y']==i and primary[j] for j,r in enumerate(selected))) for i,c in enumerate(CLASSES)},
                     bootstrap_unit=unit,
                     patient_basis_url='https://physionet.org/content/ecg-arrhythmia/1.0.0/' if name=='chapman_shaoxing' else None)
        cohorts[name]={'source':source,'selected':selected,'excluded':excluded,'audit':audit,'primary':primary,
                       'record_id':ids,'groups':groups,'unit':unit,
                       'metadata':{n:sha256(args.data_dir/source/n) for n in ('manifest.json','records.jsonl')},
                       'csv_sha256':sha256(args.label_dir/EXTERNAL_LABEL_CONFIG[source]['csv'])}
    return cohorts


def cache_evaluation(model,loader_factory,output,name,selection,record_ids,groups,primary,device):
    cache=output/(name+'_predictions.npz')
    audit_path=output/'evaluation.json'
    audit=read_json(audit_path) if audit_path.exists() else {}
    fingerprint=selection['run_fingerprint']; checkpoint=selection['best_checkpoint_sha256']
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            require(z['checkpoint_sha256'].item()==checkpoint and z['run_fingerprint'].item()==fingerprint,'Cache identity changed')
            require(np.array_equal(z['record_id'],record_ids) and np.array_equal(z['groups'],groups) and np.array_equal(z['primary'],primary),'Cached cohort changed')
            y,prob=z['y'],z['probabilities']
        require(name in audit,'Prediction cache has no evaluation attempt record')
        if audit[name]['attempts'] and audit[name]['attempts'][-1]['status']!='completed':
            audit[name]['attempts'][-1].update(status='completed',cache_recovered_at_utc=utcnow(),
                completion_note='Atomic prediction cache recovered after interruption')
        audit[name].update(status='completed',cache_reused_at_utc=utcnow())
        write_json(audit_path,audit)
        LOG.info('Reusing %s committed predictions, no new inference',name)
        return y,prob
    require(audit.get(name,{}).get('status')!='completed','Completed prediction cache missing; restore it instead of rerunning')
    attempts=audit.get(name,{}).get('attempts',[])
    if attempts and attempts[-1]['status']=='started': attempts[-1].update(status='interrupted',detected_at_utc=utcnow())
    attempt={'started_at_utc':utcnow(),'status':'started'}
    attempts.append(attempt)
    audit[name]={'checkpoint_sha256':checkpoint,'attempts':attempts,'status':'started'}
    write_json(audit_path,audit)
    try:
        _,y,prob=run_epoch(model,loader_factory(),device)
        require(len(y)==len(record_ids),'Prediction/cohort count mismatch')
        atomic_write(cache,lambda f:np.savez_compressed(f,y=y,probabilities=prob,record_id=record_ids,groups=groups,primary=primary,
                     checkpoint_sha256=np.array(checkpoint),run_fingerprint=np.array(fingerprint)))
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
        ax.axvline(metrics['best_epoch'],ls='--',color='gray'); ax.set(xlabel='Epoch',ylabel=field); ax.legend(); ax.grid(alpha=.2)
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
    return {'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,
            'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(device),
            'job_id':os.environ.get('SLURM_JOB_ID'),'threads':torch.get_num_threads()}


def write_history(path,rows):
    # Rebuild from the committed checkpoint on recovery; no duplicate partial epoch.
    with path.open('w',newline='') as f:
        if rows:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        f.flush(); os.fsync(f.fileno())


def fit(args,name,metadata,data_info,external):
    device=torch.device('cuda')
    output=args.project_dir/MODEL_DIRS[name]/'results'/'seed42'
    max_lr=.01 if name=='resnet' else .001
    architecture_name='resnet1d_wang' if name=='resnet' else name
    identity={'model':name,'architecture':model_definition.architecture(architecture_name),'code_sha256':sha256(__file__),
              'model_sha256':sha256(model_definition.__file__),'reference_commit':REFERENCE_COMMIT,
              'data':data_info,'external':{n:{'metadata':e['metadata'],'csv_sha256':e['csv_sha256'],'audit':e['audit']} for n,e in external.items()},
              'georgia_patient_map_sha256':sha256(args.georgia_patient_map) if args.georgia_patient_map else None,
              'training':{'seed':args.seed,'epochs':args.epochs,'batch_size':args.batch_size,'max_lr':max_lr,'weight_decay':.01,
                          'optimizer':'AdamW betas scheduled (.95 to .85 to .95, .99)','scheduler':'fastai1 cosine OneCycle phase indexing',
                          'precision':'fp32','loss':'unweighted cross entropy','grad_clip':.25 if name=='bilstm' else None,
                          'drop_last':True,'selection':'highest validation Macro-F1, earlier on ties','early_stopping':False,
                          'crop':'first 2500 samples; no random crop or normalization','workers':0,'threads':args.threads},
              'reporting':{'bootstrap':args.bootstrap,'primary':'macro_f1','confidence':.95,'external_protocol':'all covered four-class; zero-indicator exclusions',
                           'ece_bins':15,'auprc':'average_precision_score'}}
    fingerprint=hashlib.sha256(canonical(identity).encode()).hexdigest()
    output.mkdir(parents=True,exist_ok=True)
    if (output/'config.json').exists():
        require(args.resume,'Output exists; use --resume without altering configuration')
        config=read_json(output/'config.json')
        stored_identity={key:config[key] for key in identity}
        require(config['run_fingerprint']==hashlib.sha256(canonical(stored_identity).encode()).hexdigest(),
                'Stored configuration fingerprint mismatch')
        require(stored_identity['code_sha256'] in (ORIGINAL_TRAINER_SHA256,identity['code_sha256']),
                'Unsupported trainer revision for resume')
        compatible_identity=dict(identity,code_sha256=stored_identity['code_sha256'])
        require(canonical(stored_identity)==canonical(compatible_identity),
                'Scientific/data configuration mismatch; will not overwrite')
        # The original scientific run and committed cache/checkpoint identities stay
        # unchanged. Only this explicitly permitted input-I/O revision is bridged.
        fingerprint=config['run_fingerprint']
        revisions=config.setdefault('execution_revisions',[])
        if not revisions or revisions[-1]['code_sha256']!=identity['code_sha256']:
            revisions.append({'code_sha256':identity['code_sha256'],'recorded_at_utc':utcnow(),
                              'command':shlex.join(sys.argv),'input_access_policy':INPUT_ACCESS_POLICY,
                              'compatibility':'All identity fields except trainer source hash exactly equal; original run fingerprint retained'})
            write_json(output/'config.json',config)
        LOG.info('RESUME source revision original=%s current=%s preserved_run_fingerprint=%s input_policy=%s',
                 stored_identity['code_sha256'],identity['code_sha256'],fingerprint,INPUT_ACCESS_POLICY)
    else:
        require(not any(output.iterdir()),'Nonempty output without config')
        write_json(output/'config.json',{**identity,'run_fingerprint':fingerprint,'environment':environment(device),
                   'started_at_utc':utcnow(),'command':shlex.join(sys.argv),'input_access_policy':INPUT_ACCESS_POLICY})
    if (output/'metrics.json').exists() and read_json(output/'metrics.json').get('complete'):
        LOG.info('%s already complete; no training or inference repeated',name); return output
    seed_all(args.seed)
    model=model_definition.build_model(architecture_name).to(device)
    params=sum(p.numel() for p in model.parameters())
    LOG.info('MODEL %s parameters=%d architecture=%s environment=%s',name,params,canonical(identity['architecture']),canonical(environment(device)))
    optimizer=torch.optim.AdamW(model.parameters(),lr=max_lr/25,betas=(.95,.99),weight_decay=.01)
    generator=torch.Generator().manual_seed(args.seed)
    common={'batch_size':args.batch_size,'num_workers':0,'pin_memory':True}
    datasets=train_loader=val_loader=None
    schedule={'step':0,'total':(COUNTS['train']//args.batch_size)*args.epochs,'max_lr':max_lr}
    state={'epoch':0,'history':[],'best_f1':-1.,'best_epoch':0,'training_finished':False}
    best=None
    if (output/'last.pt').exists():
        require(args.resume,'Checkpoint exists without --resume')
        saved=load_checkpoint(output/'last.pt',device)
        require(saved['run_fingerprint']==fingerprint,'Checkpoint mismatch')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng'],generator); state=saved['training_state']; schedule=saved['schedule']; best=saved['best_model']
        if best is not None:
            # Preserve original best file when training is finished and selection already frozen.
            if not state['training_finished']:
                save_checkpoint(output/'best.pt',{'model':best,'epoch':state['best_epoch'],'validation_macro_f1':state['best_f1'],'run_fingerprint':fingerprint})
        write_history(output/'history.csv',state['history'])
        LOG.info('RESUME %s epoch=%d',name,state['epoch'])
    if state['training_finished']:
        LOG.info('%s training already finished at epoch %d; no train/validation waveform loading or retraining',name,state['epoch'])
    else:
        datasets={s:load_split(args.data_dir,s,data_info['split_hashes'][s]) for s in ('train','validation')}
        train_loader=DataLoader(datasets['train'],shuffle=True,generator=generator,drop_last=True,**common)
        val_loader=DataLoader(datasets['validation'],shuffle=False,**common)
        require(schedule['total']==len(train_loader)*args.epochs,'Training schedule length changed')
    while state['epoch']<args.epochs:
        epoch=state['epoch']+1
        tm,_,_=run_epoch(model,train_loader,device,optimizer,schedule,.25 if name=='bilstm' else None)
        vm,_,_=run_epoch(model,val_loader,device)
        row={'epoch':epoch,**{'train_'+k:v for k,v in tm.items()},**{'validation_'+k:v for k,v in vm.items()},'completed_at_utc':utcnow()}
        state['history'].append(row)
        if vm['macro_f1']>state['best_f1']:
            state.update(best_f1=vm['macro_f1'],best_epoch=epoch)
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            save_checkpoint(output/'best.pt',{'model':best,'epoch':epoch,'validation_macro_f1':vm['macro_f1'],'run_fingerprint':fingerprint})
        state['epoch']=epoch; state['training_finished']=epoch==args.epochs
        save_checkpoint(output/'last.pt',{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':rng_state(generator),
                        'training_state':state,'schedule':schedule,'best_model':best,'run_fingerprint':fingerprint})
        write_history(output/'history.csv',state['history'])
        LOG.info('%s epoch=%d/%d train_loss=%.6f train_f1=%.5f val_f1=%.5f val_accuracy=%.5f seconds=%.1f best_epoch=%d',
                 name,epoch,args.epochs,tm['loss'],tm['macro_f1'],vm['macro_f1'],vm['accuracy'],tm['seconds']+vm['seconds'],state['best_epoch'])
    require(state['training_finished'] and best is not None,'Training incomplete')
    del datasets,train_loader,val_loader,optimizer
    selection={'best_epoch':state['best_epoch'],'best_validation_macro_f1':state['best_f1'],
               'best_checkpoint_sha256':sha256(output/'best.pt'),'run_fingerprint':fingerprint}
    if (output/'selection.json').exists(): require(read_json(output/'selection.json')==selection,'Frozen checkpoint changed')
    else: write_json(output/'selection.json',selection)
    model.load_state_dict(load_checkpoint(output/'best.pt',device)['model'])
    result={**selection,'model':name,'complete':False,'class_names':list(CLASSES),'parameter_count':params,'epochs_completed':state['epoch']}
    test_meta=metadata['test']; primary=np.ones(COUNTS['test'],dtype=bool)
    y,prob=cache_evaluation(model,lambda:DataLoader(load_split(args.data_dir,'test',data_info['split_hashes']['test']),shuffle=False,**common),
                          output,'test',selection,test_meta['record_id'],test_meta['patient_id'],primary,device)
    result['test']=full_metrics(y,prob)
    result['test']['bootstrap_95ci']=bootstrap(y,prob.argmax(1),test_meta['patient_id'],args.bootstrap,args.seed+10000,'patient (official PTB-XL patient_id)')
    for idx,(cohort,e) in enumerate(external.items()):
        LOG.info('Frozen checkpoint external evaluation %s',cohort)
        write_json(output/(cohort+'_cohort.json'),{'audit':e['audit'],'selected':e['selected'],'excluded':e['excluded']})
        y,prob=cache_evaluation(model,lambda e=e:DataLoader(ExternalDataset(args.data_dir,e['source'],e['selected']),shuffle=False,**common),
                              output,cohort,selection,e['record_id'],e['groups'],e['primary'],device)
        mask=e['primary']; result[cohort]=full_metrics(y[mask],prob[mask])
        result[cohort]['cohort']=e['audit']
        result[cohort]['bootstrap_95ci']=bootstrap(y[mask],prob[mask].argmax(1),e['groups'][mask],args.bootstrap,args.seed+10001+idx,e['unit'])
        if not mask.all(): result[cohort]['frozen_csv_labels_sensitivity_including_zero_indicators']=full_metrics(y,prob)
    reports(output,state['history'],result)
    result.update(complete=True,completed_at_utc=utcnow(),patient_level_ci_requirement_complete=external['georgia']['unit'].startswith('patient ('))
    write_json(output/'metrics.json',result)
    LOG.info('COMPLETE %s internal_macro_f1=%.6f Shaoxing_macro_f1=%.6f Georgia_macro_f1=%.6f',name,result['test']['macro_f1'],result['chapman_shaoxing']['macro_f1'],result['georgia']['macro_f1'])
    return output


def compare(args,outputs):
    if set(outputs)!={'resnet','bilstm'}: return
    comparison={'complete':True,'difference':'BiLSTM minus ResNet','seed':args.seed,'cohorts':{}}
    for index,name in enumerate(COHORTS):
        bundles=[]
        for model_name in ('resnet','bilstm'):
            metrics=read_json(outputs[model_name]/'metrics.json')
            require(metrics['complete'],'Incomplete comparison model')
            with np.load(outputs[model_name]/(name+'_predictions.npz'),allow_pickle=False) as z:
                bundles.append({k:z[k] for k in ('record_id','groups','primary','y','probabilities')})
        a,b=bundles
        for field in ('record_id','groups','primary','y'): require(np.array_equal(a[field],b[field]),'Unpaired cohorts '+field)
        mask=a['primary']; y=a['y'][mask]; p=a['probabilities'][mask].argmax(1); q=b['probabilities'][mask].argmax(1)
        unit=read_json(outputs['resnet']/'metrics.json')[name]['bootstrap_95ci']['unit']
        comparison['cohorts'][name]={'resnet_macro_f1':quick_metrics(y,p)['macro_f1'],'bilstm_macro_f1':quick_metrics(y,q)['macro_f1'],
            'delta_macro_f1':quick_metrics(y,q)['macro_f1']-quick_metrics(y,p)['macro_f1'],
            'paired_bootstrap_95ci':bootstrap(y,p,a['groups'][mask],args.bootstrap,args.seed+10000+index,unit,q)}
    write_json(args.project_dir/'baseline_comparison.json',comparison)
    LOG.info('COMPLETE paired primary comparisons saved')


def main():
    logging.Formatter.converter=time.gmtime
    logging.basicConfig(level=logging.INFO,format='%(asctime)sZ %(levelname)s %(message)s',stream=sys.stdout)
    parser=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    parser.add_argument('--project-dir',type=Path,default=here)
    parser.add_argument('--data-dir',type=Path,default=here.parent/'data_normalized_500hz')
    parser.add_argument('--label-dir',type=Path,default=here.parent/'1_data_check/normalization_input_audit/benchmd_labels')
    parser.add_argument('--models',nargs='+',choices=['resnet','bilstm'],default=['resnet','bilstm'])
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--bootstrap',type=int,default=1000)
    parser.add_argument('--georgia-patient-map',type=Path)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    for key in ('project_dir','data_dir','label_dir'):
        setattr(args,key,getattr(args,key).resolve())
    require(args.seed==42 and args.epochs>0 and args.batch_size>1 and args.threads>0 and args.bootstrap>0,'Invalid run parameters')
    require(len(args.models)==len(set(args.models)),'Duplicate models requested')
    require(torch.cuda.is_available(),'CUDA required; no CPU fallback')
    torch.set_num_threads(args.threads)
    LOG.info('START utc=%s command=%s trainer_sha=%s model_sha=%s',utcnow(),shlex.join(sys.argv),sha256(__file__),sha256(model_definition.__file__))
    try:
        metadata,data_info=inspect_data(args.data_dir)
        external=prepare_external(args,data_info['stats_id'])
        outputs={}
        for name in args.models:
            outputs[name]=fit(args,name,metadata,data_info,external)
        compare(args,outputs)
    except BaseException:
        LOG.exception('FAILED utc=%s exit_status=1',utcnow()); raise
    LOG.info('END utc=%s exit_status=0',utcnow())


if __name__=='__main__':
    main()
