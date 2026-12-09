#!/usr/bin/env python3
"""Extract original PTB-XL 500 Hz ECGs into train/validation/test NPZ files.

The output contains calibrated physical mV values, without normalization,
filtering, resampling, padding, or label recoding. X is float64 [N,12,5000].
NPZ members are streamed into a ZIP64 archive; the default ZIP_STORED mode
avoids compression CPU cost. --compression deflate uses compression level 1.
Full verification loads one split's X at a time (about 8.4 GB for train),
so run this program on the allocated compute node, not a login node.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import uuid
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple


PROGRAM_DIRECTORY = Path(__file__).resolve().parent
DEPENDENCY_DIRECTORY = PROGRAM_DIRECTORY if (PROGRAM_DIRECTORY / "normalize_ecg.py").is_file() else PROGRAM_DIRECTORY.parent / "scripts/normalization"
sys.path.insert(0, str(DEPENDENCY_DIRECTORY))
import normalize_ecg as core
import numpy as np
import scipy


FORMAT_VERSION = 1
DEFAULT_PROJECT = Path("/work/11260/jiafeng24/ML.course/transformer.EEG")
PTB_RELATIVE_ROOT = Path("data/1.data/physionet.org/files/ptb-xl/1.0.3")
SPLIT_FOLDS = {"train": tuple(range(1, 9)), "validation": (9,), "test": (10,)}
SIGNAL_SHAPE = (12, 5000)
SAMPLING_RATE = 500


def publish_json(path: Path, value: Dict[str, Any]) -> None:
    """Publish a complete JSON file atomically, never replacing an existing file."""
    temporary = path.with_name("." + path.name + ".building-" + uuid.uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def discover_ptbxl(project_root: Path, source_manifest_dir: Path) -> Tuple[List[core.Split], Dict[str, Any]]:
    """Inventory PTB-XL only and verify every selected official source checksum."""
    ptb_root = project_root / PTB_RELATIVE_ROOT
    manifest_path = source_manifest_dir / "ptbxl.SHA256SUMS.txt"
    hashes = core.read_source_manifest(manifest_path, ptb_root)
    csv_path = ptb_root / "ptbxl_database.csv"
    if csv_path not in hashes or core.file_sha256(csv_path) != hashes[csv_path]:
        raise ValueError("PTB-XL database CSV is absent from or differs from the official manifest")
    buckets = {name: [] for name in SPLIT_FOLDS}
    seen_ecgs, patient_splits, selected_headers = set(), {}, set()
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"ecg_id", "patient_id", "strat_fold", "filename_hr", "scp_codes"}
        fieldnames = reader.fieldnames or []
        if not required.issubset(fieldnames) or len(fieldnames) != len(set(fieldnames)):
            raise ValueError("PTB-XL CSV has missing or duplicate column names")
        for position, row in enumerate(reader, 1):
            if None in row or any(value is None for value in row.values()):
                raise ValueError("PTB-XL CSV contains an incomplete or overlong row")
            try:
                ecg_id, fold = int(row["ecg_id"]), int(row["strat_fold"])
            except (ValueError, OverflowError):
                raise ValueError("PTB-XL CSV contains an invalid ECG ID or fold") from None
            if ecg_id < 0 or ecg_id > np.iinfo(np.int64).max or ecg_id in seen_ecgs:
                raise ValueError("PTB-XL ECG IDs must be unique nonnegative int64 values")
            if fold not in range(1, 11) or not row["patient_id"].strip():
                raise ValueError("PTB-XL CSV contains an invalid fold or missing patient ID")
            split_name = "train" if fold <= 8 else "validation" if fold == 9 else "test"
            patient = row["patient_id"]
            if patient in patient_splits and patient_splits[patient] != split_name:
                raise ValueError("A PTB-XL patient appears in more than one split")
            patient_splits[patient] = split_name
            seen_ecgs.add(ecg_id)
            relative = Path(row["filename_hr"])
            if relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.parts[0] != "records500":
                raise ValueError("PTB-XL high-resolution filename must be inside records500")
            header_path = ptb_root / relative.with_suffix(".hea")
            if header_path in selected_headers:
                raise ValueError("A PTB-XL header is referenced more than once")
            selected_headers.add(header_path)
            metadata = {"record_id": "ptbxl/" + str(ecg_id), "source": "ptb-xl", "role": split_name,
                        "ecg_id": ecg_id, "patient_id": patient, "strat_fold": fold,
                        "scp_codes": row["scp_codes"], "ptbxl_metadata": dict(row)}
            record = core.make_record(header_path, metadata, project_root, SAMPLING_RATE, hashes)
            if record.header.fs != SAMPLING_RATE or record.header.n_samples != SIGNAL_SHAPE[1] or len(record.header.leads) != SIGNAL_SHAPE[0]:
                raise ValueError("PTB-XL extraction requires exactly 500 Hz, 12 leads, and 5000 timepoints: {}".format(header_path))
            if core.file_sha256(record.header.data_file) != record.signature["expected_signal_sha256"]:
                raise ValueError("PTB-XL waveform differs from the official source checksum: {}".format(record.header.data_file))
            if core.source_signature(record.header, project_root, record.signature["expected_signal_sha256"]) != record.signature:
                raise ValueError("PTB-XL source changed during inventory")
            buckets[split_name].append(record)
            if position % 1000 == 0:
                core.log("Verified PTB-XL source inventory: {} recordings".format(position))
    expected_headers = set(core.expected_headers(ptb_root / "records500", hashes))
    if selected_headers != expected_headers:
        raise ValueError("PTB-XL CSV and official records500 header inventory differ")
    splits = [core.make_split(name, name, records) for name, records in buckets.items()]
    info = {"source_root": str(ptb_root), "source_csv": str(csv_path.relative_to(project_root)),
            "source_csv_sha256": hashes[csv_path], "source_manifest_sha256": core.file_sha256(manifest_path),
            "source_file_checksums_verified": True, "n_records": len(seen_ecgs),
            "n_patients": len(patient_splits), "patient_splits_disjoint": True, "ecg_ids_unique": True}
    return splits, info


def metadata_arrays(split: core.Split) -> Dict[str, np.ndarray]:
    records = split.records
    return {
        "ecg_id": np.asarray([record.metadata["ecg_id"] for record in records], dtype=np.int64),
        "patient_id": np.asarray([record.metadata["patient_id"] for record in records], dtype=np.str_),
        "strat_fold": np.asarray([record.metadata["strat_fold"] for record in records], dtype=np.int8),
        "scp_codes": np.asarray([record.metadata["scp_codes"] for record in records], dtype=np.str_),
        "metadata_json": np.asarray([core.canonical_json(record.metadata["ptbxl_metadata"]).decode("utf-8") for record in records], dtype=np.str_),
        "lead_names": np.asarray(core.CANONICAL_LEADS, dtype=np.str_),
        "sampling_rate": np.asarray(SAMPLING_RATE, dtype=np.int64),
        "physical_unit": np.asarray("mV", dtype=np.str_),
        "normalization_applied": np.asarray(False, dtype=np.bool_),
        "split": np.asarray(split.name, dtype=np.str_),
        "folds": np.asarray(SPLIT_FOLDS[split.name], dtype=np.int8),
    }


def expected_manifest(split: core.Split, source_info: Dict[str, Any], configuration: Dict[str, Any], arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
    fields = {name: {"shape": list(array.shape), "dtype": array.dtype.str} for name, array in arrays.items()}
    fields["X"] = {"shape": [len(split.records), *SIGNAL_SHAPE], "dtype": np.dtype(np.float64).str}
    source_fingerprint = core.content_id({"record_inventory": split.input_id,
                                         "source_csv_sha256": source_info["source_csv_sha256"],
                                         "source_manifest_sha256": source_info["source_manifest_sha256"]})
    return {"format_version": FORMAT_VERSION, "status": "complete", "complete": True,
            "split": split.name, "folds": list(SPLIT_FOLDS[split.name]), "n_records": len(split.records),
            "shape": [len(split.records), *SIGNAL_SHAPE], "fields": fields,
            "source_fingerprint": source_fingerprint, "source_info": source_info,
            "configuration": configuration, "npz_filename": split.name + ".npz",
            "physical_unit": "mV", "sampling_rate": SAMPLING_RATE, "normalization_applied": False,
            "label_encoding_applied": False, "patient_splits_disjoint": True, "ecg_ids_unique": True}


def validate_npz(path: Path, split: core.Split, project_root: Path, expected: Dict[str, Any],
                 arrays: Dict[str, np.ndarray], manifest: Dict[str, Any], check_sha256: bool = True) -> Dict[str, Any]:
    """Check the full split sequentially, including exact metadata and source order."""
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Existing PTB-XL output manifest differs from source inputs or configuration: {}".format(path))
    if check_sha256 and core.file_sha256(path) != manifest.get("npz_sha256"):
        raise ValueError("PTB-XL NPZ checksum mismatch: {}".format(path))
    expected_keys = {"X", *arrays.keys()}
    with zipfile.ZipFile(str(path), "r") as archive:
        members = archive.infolist()
        if len(members) != len(expected_keys) or {member.filename for member in members} != {key + ".npy" for key in expected_keys}:
            raise ValueError("NPZ archive has missing, duplicate, or unexpected members")
    with np.load(str(path), allow_pickle=False) as bundle:
        if set(bundle.files) != expected_keys:
            raise ValueError("NPZ keys differ from the extraction schema")
        for name, expected_array in arrays.items():
            actual = bundle[name]
            if actual.dtype.hasobject or actual.dtype != expected_array.dtype or actual.shape != expected_array.shape or not np.array_equal(actual, expected_array):
                raise ValueError("NPZ metadata, dtype, or record ordering mismatch for field: " + name)
        core.log("Loading {} X for complete shape/dtype/finiteness validation".format(split.name))
        values = bundle["X"]
        if values.dtype != np.dtype(np.float64) or values.shape != (len(split.records), *SIGNAL_SHAPE) or not values.flags.c_contiguous:
            raise ValueError("NPZ X must be C-order float64 with shape (N,12,5000)")
        for start in range(0, len(split.records), 256):
            if not np.isfinite(values[start:start + 256]).all():
                raise ValueError("NPZ X contains non-finite samples")
        indices = sorted({0, len(split.records) // 2, len(split.records) - 1})
        for index in indices:
            raw = core.checked_read(split.records[index], project_root, SAMPLING_RATE)
            if not np.array_equal(values[index], raw.T):
                raise ValueError("NPZ original waveform differs from its calibrated raw source")
        del values
    return {"n_records_checked": len(split.records), "all_samples_finite": True,
            "all_metadata_and_labels_exact": True, "source_record_order_exact": True,
            "raw_exact_match_record_indices": indices, "allow_pickle_required": False}


def write_split(output_dir: Path, split: core.Split, project_root: Path, source_info: Dict[str, Any],
                configuration: Dict[str, Any], verify_only: bool = False) -> Dict[str, Any]:
    arrays = metadata_arrays(split)
    expected = expected_manifest(split, source_info, configuration, arrays)
    path = output_dir / (split.name + ".npz")
    manifest_path = output_dir / (split.name + ".manifest.json")
    if path.exists() or manifest_path.exists():
        if not path.is_file() or not manifest_path.is_file():
            raise ValueError("Incomplete existing PTB-XL output; refusing to overwrite: {}".format(path))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        core.log("Validating existing extraction: " + split.name)
        validate_npz(path, split, project_root, expected, arrays, manifest)
        core.log("Reused verified extraction: " + split.name)
        return manifest
    if verify_only:
        raise ValueError("Verification requires an existing completed NPZ: {}".format(path))
    temporary = output_dir / ("." + split.name + ".building-" + uuid.uuid4().hex + ".npz")
    compression = zipfile.ZIP_STORED if configuration["compression"] == "stored" else zipfile.ZIP_DEFLATED
    options = {"compression": compression, "allowZip64": True}
    if compression == zipfile.ZIP_DEFLATED:
        options["compresslevel"] = 1
    try:
        with zipfile.ZipFile(str(temporary), mode="x", **options) as archive:
            with archive.open("X.npy", mode="w", force_zip64=True) as member:
                np.lib.format.write_array_header_2_0(member, {"descr": np.lib.format.dtype_to_descr(np.dtype(np.float64)),
                    "fortran_order": False, "shape": (len(split.records), *SIGNAL_SHAPE)})
                for index, record in enumerate(split.records, 1):
                    waveform = core.checked_read(record, project_root, SAMPLING_RATE)
                    if waveform.shape != (SIGNAL_SHAPE[1], SIGNAL_SHAPE[0]) or waveform.dtype != np.dtype(np.float64):
                        raise ValueError("Unexpected PTB-XL raw waveform shape or dtype")
                    member.write(np.ascontiguousarray(waveform.T).tobytes(order="C"))
                    if index % 1000 == 0 or index == len(split.records):
                        core.log("Extract {}: {}/{} recordings".format(split.name, index, len(split.records)))
            for name, array in arrays.items():
                with archive.open(name + ".npy", mode="w", force_zip64=True) as member:
                    np.lib.format.write_array(member, array, allow_pickle=False)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        manifest = {**expected, "npz_sha256": core.file_sha256(temporary)}
        manifest["validation"] = validate_npz(temporary, split, project_root, expected, arrays, manifest, check_sha256=False)
        os.link(str(temporary), str(path))
        publish_json(manifest_path, manifest)
        core.log("Published verified original-signal NPZ: " + str(path))
        return manifest
    finally:
        if temporary.exists():
            temporary.unlink()


def run(args: argparse.Namespace) -> Dict[str, Any]:
    project_root = Path(args.project_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else project_root / "1_data_check/ptbxl_splits_500hz"
    manifest_dir = Path(args.source_manifest_dir).expanduser().resolve() if args.source_manifest_dir else project_root / "1_data_check/normalization_input_audit/official_manifests"
    if output_dir == project_root or output_dir == project_root / "data" or project_root / "data" in output_dir.parents:
        raise ValueError("Extraction output must remain separate from the original data tree")
    configuration = {"format_version": FORMAT_VERSION, "sampling_rate": SAMPLING_RATE,
        "canonical_leads": list(core.CANONICAL_LEADS), "signal_shape_per_record": list(SIGNAL_SHAPE),
        "X_dtype": "float64", "X_layout": "record,lead,time", "physical_unit": "mV",
        "normalization_applied": False, "filtering": "none", "resampling": "none", "padding": "none",
        "compression": args.compression, "compression_level": 0 if args.compression == "stored" else 1,
        "program_sha256": core.file_sha256(Path(__file__)),
        "wfdb_reader_sha256": core.file_sha256(Path(core.__file__)),
        "python_version": sys.version.split()[0], "numpy_version": np.__version__, "scipy_version": scipy.__version__}
    core.log("Beginning original PTB-XL extraction; 500 Hz, mV, float64, no normalization")
    splits, source_info = discover_ptbxl(project_root, manifest_dir)
    inventory = [{"split": split.name, "n_records": len(split.records), "folds": list(SPLIT_FOLDS[split.name]),
                  "record_inventory_fingerprint": split.input_id} for split in splits]
    run_id = core.content_id({"configuration": configuration, "source_info": source_info, "inventory": inventory})
    for split in inventory:
        core.log("Inventory {}: {} recordings".format(split["split"], split["n_records"]))
    if args.verify and not (output_dir / "manifest.json").is_file():
        raise ValueError("Verification requires the completed extraction manifest")
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = output_dir / ".extraction.lock"
    try:
        lock_handle = lock.open("x", encoding="utf-8")
    except FileExistsError:
        raise RuntimeError("Extraction output has an active or stale lock; inspect its owning job before removing: {}".format(lock))
    with lock_handle:
        json.dump({"pid": os.getpid(), "hostname": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"), "run_id": run_id}, lock_handle)
        lock_handle.flush()
        try:
            root_manifest_path = output_dir / "manifest.json"
            existing = None
            if root_manifest_path.exists():
                existing = json.loads(root_manifest_path.read_text(encoding="utf-8"))
                if existing.get("complete") is not True or existing.get("run_id") != run_id:
                    raise ValueError("Existing extraction belongs to different source inputs or configuration")
            bytes_needed = 0
            for split in splits:
                if not (output_dir / (split.name + ".npz")).exists():
                    bytes_needed += len(split.records) * math.prod(SIGNAL_SHAPE) * 8
                    bytes_needed += sum(array.nbytes for array in metadata_arrays(split).values())
            if not args.verify and shutil.disk_usage(str(output_dir)).free < bytes_needed * 1.05:
                raise OSError("Insufficient space for PTB-XL NPZ output; need at least {:.1f} GiB".format(bytes_needed * 1.05 / 2**30))
            manifests = [write_split(output_dir, split, project_root, source_info, configuration, args.verify) for split in splits]
            for split in splits:
                for record in split.records:
                    if core.source_signature(record.header, project_root, record.signature["expected_signal_sha256"]) != record.signature:
                        raise RuntimeError("PTB-XL source changed during extraction")
            completed = {"format_version": FORMAT_VERSION, "status": "complete", "complete": True, "run_id": run_id,
                "configuration": configuration, "source_info": source_info, "n_records": source_info["n_records"],
                "normalization_applied": False, "physical_unit": "mV", "patient_splits_disjoint": True,
                "ecg_ids_unique": True, "splits": [{"split": item["split"], "folds": item["folds"],
                    "n_records": item["n_records"], "shape": item["shape"], "npz_filename": item["npz_filename"],
                    "npz_sha256": item["npz_sha256"], "source_fingerprint": item["source_fingerprint"],
                    "manifest_filename": item["split"] + ".manifest.json"} for item in manifests]}
            if existing is not None:
                if existing != completed:
                    raise ValueError("Existing completed extraction summary differs from its validated split manifests")
            elif not args.verify:
                publish_json(root_manifest_path, completed)
            core.log(("Verified existing" if args.verify else "Completed") + " original PTB-XL NPZ extraction: " + str(output_dir))
            return completed
        finally:
            lock.unlink()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", default=str(DEFAULT_PROJECT))
    parser.add_argument("--output-dir", help="Default: PROJECT/1_data_check/ptbxl_splits_500hz")
    parser.add_argument("--source-manifest-dir", help="Default: PROJECT/1_data_check/normalization_input_audit/official_manifests")
    parser.add_argument("--compression", choices=("stored", "deflate"), default="stored", help="stored: no compression (default); deflate: level 1")
    parser.add_argument("--verify", action="store_true", help="Verify existing completed extraction without rewriting artifacts")
    args = parser.parse_args(argv)
    try:
        run(args)
    except Exception as error:
        core.log("Extraction failed with {}: {}".format(type(error).__name__, error))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
