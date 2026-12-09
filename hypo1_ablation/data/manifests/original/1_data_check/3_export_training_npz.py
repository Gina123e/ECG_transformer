#!/usr/bin/env python3
"""Export normalized, four-class, first-5-second PTB-XL training NPZ files.

Never recompute normalization or labels. The original normalization manifest is
read-only; training_npz_manifest.json is the completion marker for this export.
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import zipfile

import numpy as np

LABEL_SHA256 = "e48f07e91d6b2616707483bfff3863d4c3bd02866274ccf935d8363269713ba9"
LABEL_COMMIT = "2d1fe92290c65b685ad524b2f3c42306c704e212"
CLASS_NAMES = ("Normal", "CD", "STTC", "HYP")
CLASS_MAP = {0: 0, 1: 1, 3: 2, 6: 3}
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
FOLDS = {"train": tuple(range(1, 9)), "validation": (9,), "test": (10,)}
SOURCE_COUNTS = {"train": 17418, "validation": 2183, "test": 2198}
LOG = logging.getLogger("training_npz")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream)
    require(isinstance(value, dict), "Expected JSON object: {}".format(path))
    return value


def read_reference_labels(path, expected_sha256=LABEL_SHA256):
    """Return {ecg_id: CSV row with integer source_label}; reject hash/ID errors."""
    require(sha256(path) == expected_sha256, "BenchMD label CSV SHA256 mismatch")
    references = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row.get("patient", "")
            require(re.fullmatch(r"HR\d{5}", key), "Invalid BenchMD ECG key: " + key)
            ecg_id = int(key[2:])
            require(ecg_id not in references, "Duplicate BenchMD ECG key: " + key)
            label = int(row["label"])
            require(str(label) == row["label"].strip() and label in range(7), "Invalid BenchMD label")
            require(Path(row["file_name"]).name == key + ".hea", "BenchMD key/filename mismatch")
            references[ecg_id] = dict(row, source_label=label)
    require(bool(references), "Empty BenchMD label CSV")
    return references


def select_records(records, references, folds):
    """Return (selected, excluded) in source order, adding original_index/ecg_id/y.

    Every source row must match BenchMD by its ECG ID (not real patient_id).
    Only source labels 0,1,3,6 are retained. Exclusions retain source metadata.
    """
    selected, excluded, seen = [], [], set()
    for index, record in enumerate(records):
        match = re.fullmatch(r"ptbxl/(\d+)", record.get("record_id", ""))
        require(match is not None, "Invalid PTB-XL record_id")
        ecg_id = int(match.group(1))
        require(ecg_id not in seen and ecg_id in references, "Duplicate/missing reference ECG: {}".format(ecg_id))
        seen.add(ecg_id)
        metadata = record["ptbxl_metadata"]
        fold = int(record["strat_fold"])
        require(fold in folds and fold == int(metadata["strat_fold"]), "Fold mismatch")
        require(int(metadata["ecg_id"]) == ecg_id, "Metadata ECG ID mismatch")
        require(Path(metadata["filename_hr"]).name == "{:05d}_hr".format(ecg_id), "HR filename mismatch")
        require(record["patient_id"] == metadata["patient_id"] and bool(str(record["patient_id"])), "Patient ID mismatch")
        require(record.get("sampling_rate") == 500 and record.get("n_samples") == 5000, "Source must be 500 Hz / 5000 samples")
        label = references[ecg_id]["source_label"]
        item = dict(record, original_index=index, ecg_id=ecg_id, source_label=label)
        if label in CLASS_MAP:
            selected.append(dict(item, y=CLASS_MAP[label]))
        else:
            excluded.append(dict(item, exclusion_reason="source_label_outside_0_1_3_6"))
    return selected, excluded


def metadata_arrays(records, split, stats_id):
    arrays = {name: np.asarray([record[name] for record in records], dtype=np.int64)
              for name in ("y", "source_label", "ecg_id", "strat_fold", "original_index")}
    arrays.update({name: np.asarray([str(record[name]) for record in records], dtype=np.str_)
                   for name in ("record_id", "patient_id", "scp_codes")})
    arrays.update({"class_names": np.asarray(CLASS_NAMES), "lead_names": np.asarray(LEADS),
                   "sampling_rate": np.asarray(500, dtype=np.int64), "normalization_applied": np.asarray(True),
                   "stats_id": np.asarray(stats_id), "split": np.asarray(split),
                   "label_reference_commit": np.asarray(LABEL_COMMIT), "label_reference_sha256": np.asarray(LABEL_SHA256)})
    return arrays


def publish_bytes(path, data):
    """No-clobber, atomic publication; an identical prior artifact is reusable."""
    if path.exists():
        require(path.read_bytes() == data, "Existing incompatible artifact: {}".format(path))
        return
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def load_source(directory, stats_id, expected_count, hashes):
    manifest = read_json(directory / "manifest.json")
    require(manifest.get("complete") is True and manifest.get("stats_id") == stats_id, "Incomplete/inconsistent split")
    require(tuple(manifest.get("canonical_leads", ())) == LEADS, "Incorrect lead order")
    require(manifest.get("sampling_rate") == 500, "Incorrect sampling rate")
    require(set(manifest["sha256"]) == {"signals.npy", "offsets.npy", "records.jsonl"}, "Unexpected source hash entries")
    for filename, expected in manifest["sha256"].items():
        actual = sha256(directory / filename)
        require(actual == expected, "Source checksum mismatch: {}".format(directory / filename))
        hashes[str(directory.name + "/" + filename)] = actual
        LOG.info("SOURCE_SHA256 %s %s", directory / filename, actual)
    hashes[directory.name + "/manifest.json"] = sha256(directory / "manifest.json")
    with (directory / "records.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    require(len(records) == manifest["n_records"] == expected_count, "Unexpected normalized source count")
    signals = np.load(directory / "signals.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(directory / "offsets.npy", mmap_mode="r", allow_pickle=False)
    require(signals.ndim == 2 and signals.shape[1] == 12 and signals.dtype == np.float32, "Invalid signals structure")
    require(offsets.shape == (len(records) + 1,) and offsets.dtype == np.int64, "Invalid offsets structure")
    require(offsets[0] == 0 and offsets[-1] == signals.shape[0] and np.all(np.diff(offsets) == 5000), "Invalid PTB-XL offsets")
    require(signals.shape[0] == manifest["total_timepoints"] and list(signals.shape) == manifest["shape"], "Source manifest shape mismatch")
    return records, signals, offsets


def record_signal(signals, offsets, index):
    start = int(offsets[index])
    return np.ascontiguousarray(signals[start:start + 2500].T, dtype=np.float32)


def validate_npz(path, records, arrays, signals, offsets):
    """Check all metadata and every output float against its source crop, streaming."""
    with np.load(path, allow_pickle=False) as bundle:
        require(set(bundle.files) == set(arrays) | {"X"}, "Unexpected NPZ fields")
        for name, expected in arrays.items():
            actual = bundle[name]
            require(actual.dtype == expected.dtype and np.array_equal(actual, expected), "NPZ metadata differs: " + name)
    require(arrays["y"].shape == (len(records),) and np.all((arrays["y"] >= 0) & (arrays["y"] < 4)), "Invalid y")
    with zipfile.ZipFile(path) as archive, archive.open("X.npy") as stream:
        require(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate ZIP members")
        version = np.lib.format.read_magic(stream)
        require(version in ((1, 0), (2, 0)), "Unsupported NPY header")
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = reader(stream)
        require(shape == (len(records), 12, 2500) and dtype == np.float32 and not fortran, "Invalid X shape/dtype")
        for index, record in enumerate(records):
            data = stream.read(12 * 2500 * 4)
            require(len(data) == 12 * 2500 * 4, "Truncated X")
            actual = np.frombuffer(data, dtype=dtype).reshape(12, 2500)
            require(np.isfinite(actual).all(), "Nonfinite X")
            require(np.array_equal(actual, record_signal(signals, offsets, record["original_index"])), "X differs from normalized source")
            if (index + 1) % 2000 == 0:
                LOG.info("VALIDATE %s %d/%d", path.name, index + 1, len(records))
        require(stream.read(1) == b"", "Trailing X bytes")
    return {"all_values_finite": True, "all_records_exact_source_crop": True, "all_metadata_equal": True}


def export_split(output, split, records, arrays, signals, offsets, common, compression, verify):
    path = output / (split + ".npz")
    manifest_path = output / (split + ".npz.manifest.json")
    expected = dict(common, split=split, n_records=len(records), shape=[len(records), 12, 2500], dtype="float32",
                    class_counts={name: int(np.sum(arrays["y"] == index)) for index, name in enumerate(CLASS_NAMES)})
    if path.exists() or manifest_path.exists() or verify:
        require(path.is_file() and manifest_path.is_file(), "Missing NPZ/manifest pair: " + split)
        manifest = read_json(manifest_path)
        require(all(manifest.get(key) == value for key, value in expected.items()), "Incompatible existing NPZ: " + split)
        require(manifest.get("complete") is True and sha256(path) == manifest.get("npz_sha256"), "NPZ checksum/completion mismatch")
        require(path.stat().st_size == manifest["bytes"], "NPZ length mismatch")
        validate_npz(path, records, arrays, signals, offsets)
        LOG.info("REUSE_VERIFIED %s", path)
        return manifest
    descriptor, temporary_name = tempfile.mkstemp(prefix="." + split + ".", suffix=".npz", dir=output)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        method = zipfile.ZIP_STORED if compression == "stored" else zipfile.ZIP_DEFLATED
        with zipfile.ZipFile(temporary, "w", compression=method, compresslevel=None if method == zipfile.ZIP_STORED else 1, allowZip64=True) as archive:
            with archive.open("X.npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array_header_2_0(stream, {"descr": np.dtype(np.float32).str, "fortran_order": False, "shape": tuple(expected["shape"])})
                for index, record in enumerate(records):
                    values = record_signal(signals, offsets, record["original_index"])
                    require(np.isfinite(values).all(), "Nonfinite normalized source")
                    stream.write(values.tobytes(order="C"))
                    if (index + 1) % 2000 == 0:
                        LOG.info("WRITE %s %d/%d", split, index + 1, len(records))
            for name, array in arrays.items():
                with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, array, allow_pickle=False)
        validation = validate_npz(temporary, records, arrays, signals, offsets)
        manifest = dict(expected, complete=True, npz_sha256=sha256(temporary), bytes=temporary.stat().st_size, validation=validation)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.link(temporary, path)
        publish_bytes(manifest_path, canonical(manifest) + b"\n")
        LOG.info("PUBLISHED %s records=%d bytes=%d sha256=%s", path, len(records), manifest["bytes"], manifest["npz_sha256"])
        return manifest
    finally:
        temporary.unlink()


def run(args):
    project = Path(args.project_root).expanduser().resolve()
    source_argument = getattr(args, "source_root", None) or getattr(args, "normalized_dir", None)
    source = Path(source_argument).expanduser().resolve() if source_argument else project / "data_normalized_500hz"
    output = source
    require(not getattr(args, "output_dir", None) or Path(args.output_dir).expanduser().resolve() == source,
            "Training NPZ output must share the existing normalized data directory")
    label_path = Path(args.label_csv).expanduser().resolve() if args.label_csv else project / "1_data_check/normalization_input_audit/benchmd_labels/ptbxl_splits.csv"
    references = read_reference_labels(label_path, LABEL_SHA256)
    root, stats = read_json(source / "manifest.json"), read_json(source / "normalization_stats.json")
    stats_id = root.get("stats_id")
    require(root.get("complete") is True and root.get("normalization_applied") is True, "Source normalization incomplete")
    require(isinstance(stats_id, str) and bool(stats_id) and stats_id == stats.get("stats_id"), "Normalization stats mismatch")
    require(stats.get("fit_split") == "train" and stats.get("training_folds") == list(FOLDS["train"])
            and stats.get("training_record_count") == SOURCE_COUNTS["train"], "Statistics must come from all original training records only")
    require(root.get("configuration", {}).get("sampling_rate") == 500
            and tuple(root.get("configuration", {}).get("canonical_leads", ())) == LEADS, "Root source configuration mismatch")
    root_splits = {item["name"]: item for item in root["splits"]}
    tracked = [source / name for name in ("manifest.json", "normalization_stats.json")]
    tracked += [source / ("ptbxl_" + split) / name for split in FOLDS for name in ("manifest.json", "signals.npy", "offsets.npy", "records.jsonl")]
    tracked.append(label_path)
    signatures = {path: (path.stat().st_size, path.stat().st_mtime_ns, path.stat().st_ino) for path in tracked}
    source_hashes = {name: sha256(source / name) for name in ("manifest.json", "normalization_stats.json")}
    prepared, patient_sets, all_ids, exclusions = {}, {}, set(), []
    for split, folds in FOLDS.items():
        records, signals, offsets = load_source(source / ("ptbxl_" + split), stats_id, SOURCE_COUNTS[split], source_hashes)
        entry = root_splits["ptbxl_" + split]
        require(entry["n_records"] == len(records) and entry["role"] == split
                and entry["total_timepoints"] == len(records) * 5000, "Root/split source counts differ")
        require(all(record.get("role") == split for record in records), "Source record roles differ from split")
        selected, excluded = select_records(records, references, folds)
        require(bool(selected), "No selected records in " + split)
        ids = {int(record["ptbxl_metadata"]["ecg_id"]) for record in records}
        require(not (ids & all_ids), "ECG IDs overlap across splits")
        all_ids.update(ids)
        patients = {str(record["patient_id"]) for record in records}
        require(all(not (patients & prior) for prior in patient_sets.values()), "Patients overlap across splits")
        patient_sets[split] = patients
        exclusions.extend(dict(record, split=split) for record in excluded)
        prepared[split] = (selected, metadata_arrays(selected, split, stats_id))
        LOG.info("SELECT %s source=%d retained=%d excluded=%d", split, len(records), len(selected), len(excluded))
        del signals, offsets
    configuration = {"compression": args.compression, "crop": "first_2500_samples", "sampling_rate": 500,
                     "class_map": {str(key): value for key, value in CLASS_MAP.items()}, "normalization_reapplied": False}
    identity = {"source_sha256": source_hashes, "label_sha256": LABEL_SHA256, "label_commit": LABEL_COMMIT,
                "configuration": configuration, "program_sha256": sha256(Path(__file__))}
    common = dict(identity, run_id=hashlib.sha256(canonical(identity)).hexdigest(), stats_id=stats_id)
    root_path = output / "training_npz_manifest.json"
    existing = read_json(root_path) if root_path.exists() else None
    require(not args.verify or existing is not None, "Verification requires completed training NPZ manifest")
    if existing is not None:
        require(existing.get("complete") is True and existing.get("run_id") == common["run_id"], "Incompatible training NPZ export")
    manifests = []
    for split in FOLDS:
        signals = np.load(source / ("ptbxl_" + split) / "signals.npy", mmap_mode="r", allow_pickle=False)
        offsets = np.load(source / ("ptbxl_" + split) / "offsets.npy", mmap_mode="r", allow_pickle=False)
        records, arrays = prepared[split]
        manifests.append(export_split(output, split, records, arrays, signals, offsets, common, args.compression, args.verify))
        del signals, offsets
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=("split", "original_index", "record_id", "ecg_id", "patient_id", "strat_fold", "source_label", "exclusion_reason"), extrasaction="ignore")
    writer.writeheader()
    writer.writerows(exclusions)
    exclusion_data = buffer.getvalue().encode("utf-8")
    exclusion_path = output / "training_npz_exclusions.csv"
    if args.verify:
        require(exclusion_path.read_bytes() == exclusion_data, "Exclusion CSV mismatch")
    else:
        publish_bytes(exclusion_path, exclusion_data)
    require(all((path.stat().st_size, path.stat().st_mtime_ns, path.stat().st_ino) == signature
                for path, signature in signatures.items()), "A source changed during export/verification")
    summary = dict(common, complete=True, source_counts=SOURCE_COUNTS, excluded_records=len(exclusions),
                   exclusions_sha256=hashlib.sha256(exclusion_data).hexdigest(), patient_splits_disjoint=True,
                   splits=manifests, label_reference_unmatched_records=len(set(references) - all_ids))
    if existing is not None:
        require(all(existing.get(key) == value for key, value in summary.items()), "Completed summary differs from validated export")
    elif not args.verify:
        summary.update(environment={"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
                       completed_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(), job_id=os.environ.get("SLURM_JOB_ID"))
        publish_bytes(root_path, canonical(summary) + b"\n")
    LOG.info("COMPLETE run_id=%s retained=%d excluded=%d", common["run_id"], sum(item["n_records"] for item in manifests), len(exclusions))
    return existing or summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--source-root", "--normalized-dir", dest="source_root")
    parser.add_argument("--output-dir", help="Must be the existing normalized source directory")
    parser.add_argument("--label-csv")
    parser.add_argument("--compression", choices=("stored", "deflate"), default="stored")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    audit = Path(args.project_root) / "1_data_check/normalization_input_audit"
    audit.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(audit / ("training_npz_program_" + stamp + ".log"))])
    LOG.info("START args=%s python=%s numpy=%s job=%s program_sha256=%s", vars(args), platform.python_version(), np.__version__, os.environ.get("SLURM_JOB_ID"), sha256(__file__))
    try:
        run(args)
    except Exception:
        LOG.exception("FAILED EXIT_STATUS=1")
        return 1
    LOG.info("END EXIT_STATUS=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
