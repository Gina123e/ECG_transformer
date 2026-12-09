#!/usr/bin/env python3
"""Materialize ECG datasets using per-lead PTB-XL training-only statistics.

Only NumPy, SciPy and the Python standard library are required. Signals are
stored without padding as a float32 (total_timepoints, 12) NPY array, indexed
by an int64 offsets array. Raw diagnoses remain in local record metadata.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import uuid
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly


VERSION = 1
CANONICAL_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
EXCLUDED_CHALLENGE_SOURCES = {"ptb-xl", "ptb_xl", "ptbxl", "chapman_shaoxing", "chapman-shaoxing", "ningbo"}
DEFAULT_EPSILON = 1e-8
# Two published headers are malformed. One has an authoritative donor for the
# identical waveform; the other needs a lossless newline. Only pinned bytes qualify.
TRUSTED_HEADER_REPAIRS = {
    "64103cf4725ce4acbc8377cd5fa2173f16f81417ae7067326652185ce4c04f6b": {
        "donor_header_sha256": "cc0aa97e79d9a343f2f2e8620235eb64a1b75065ae69d22789e0816dfc4d5be5",
        "original_signal_sha256": "32e2439df07f87e439f0ae97897e687825b2ab4a5c08f586782bd8a02b316b97",
    },
    "4871cf624b433f42d5cab90c6b0a0a05aa4d451094bec67654b93c005ab03afd": {
        "repair_kind": "split_joined_record_signal_line",
        "original_signal_sha256": "1d3c4032a80c48b2fcb982c6bb8ca6b67039c2f4b395cc23261e65ee4fc100d3",
    },
}


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def content_id(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def log(message: str) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%S") + " " + message, flush=True)


@dataclass(frozen=True)
class Lead:
    name: str
    data_file: str
    format: int
    byte_offset: int
    gain: float
    baseline: float
    unit: str
    to_mv: float


@dataclass(frozen=True)
class WFDBHeader:
    path: Path
    fs: float
    n_samples: int
    leads: Tuple[Lead, ...]
    comments: Tuple[str, ...]
    repair: Optional[Dict[str, Any]] = None
    effective_header_sha256: Optional[str] = None

    @property
    def data_file(self) -> Path:
        return self.path.parent / self.leads[0].data_file


def parse_header(path: Path, repair: Optional[Dict[str, Any]] = None) -> WFDBHeader:
    """Parse single-file, single-segment WFDB format 16 headers strictly."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if repair is not None:
        return parse_repaired_header(path, lines, repair)
    return parse_header_lines(path, lines)


def parse_header_lines(path: Path, lines: Sequence[str]) -> WFDBHeader:
    records = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    comments = tuple(line.lstrip()[1:].strip() for line in lines if line.lstrip().startswith("#"))
    if not records:
        raise ValueError("Empty WFDB header: {}".format(path))
    fields = records[0].split()
    if len(fields) < 4 or "/" in fields[0]:
        raise ValueError("Unsupported record header: {}".format(path))
    try:
        n_leads = int(fields[1])
    except (ValueError, OverflowError):
        raise ValueError("Invalid WFDB record lead-count field: {}".format(path)) from None
    # A counter frequency/base counter can follow the sampling frequency.
    try:
        fs = float(fields[2].split("/")[0])
    except (ValueError, OverflowError):
        raise ValueError("Invalid WFDB record sampling-frequency field: {}".format(path)) from None
    try:
        n_samples = int(fields[3])
    except (ValueError, OverflowError):
        raise ValueError("Invalid WFDB record sample-count field: {}".format(path)) from None
    if not math.isfinite(fs) or fs <= 0 or n_samples <= 0:
        raise ValueError("Invalid sample rate or sample count: {}".format(path))
    if len(records) != n_leads + 1 or n_leads != len(CANONICAL_LEADS):
        raise ValueError("Exactly 12 signal lines required: {}".format(path))
    units = {"mv": 1.0, "uv": 0.001, "μv": 0.001, "µv": 0.001, "v": 1000.0}
    aliases = {lead.lower(): lead for lead in CANONICAL_LEADS}
    leads = []
    for line in records[1:]:
        parts = line.split()
        if len(parts) < 9:
            raise ValueError("Incomplete WFDB signal line: {}".format(path))
        # WFDB permits explicit samples-per-frame and skew before a byte offset.
        # A single sample per frame and zero skew need no additional decoding;
        # multiplexed or skewed signals require different handling and are rejected.
        fmt = re.fullmatch(r"16(?:x1)?(?::0)?(?:\+(\d+))?", parts[1])
        if not fmt:
            raise ValueError("Unsupported WFDB format {!r}: {}".format(parts[1], path))
        calibration = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\(([+-]?(?:\d+(?:\.\d*)?|\.\d+))\))?/([^\s]+)", parts[2])
        if calibration is None:
            raise ValueError("Explicit gain and physical units required: {}".format(path))
        try:
            gain = float(calibration.group(1))
            baseline = float(calibration.group(2)) if calibration.group(2) is not None else float(parts[4])
        except (ValueError, OverflowError):
            raise ValueError("Invalid WFDB signal gain or baseline field: {}".format(path)) from None
        unit = calibration.group(3)
        if not math.isfinite(gain) or gain <= 0 or not math.isfinite(baseline) or unit.lower() not in units:
            raise ValueError("Invalid gain, baseline, or units: {}".format(path))
        name = aliases.get(" ".join(parts[8:]).lower())
        if name is None:
            raise ValueError("Unsupported lead name: {}".format(path))
        relative = Path(parts[0])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Signal path must be local to its header: {}".format(path))
        leads.append(Lead(name, parts[0], 16, int(fmt.group(1) or 0), gain, baseline, unit, units[unit.lower()]))
    if set(lead.name for lead in leads) != set(CANONICAL_LEADS):
        raise ValueError("Missing or duplicate canonical leads: {}".format(path))
    if len({(lead.data_file, lead.byte_offset) for lead in leads}) != 1:
        raise ValueError("Multiple signal files or mixed byte offsets are unsupported: {}".format(path))
    effective_sha = hashlib.sha256(("\n".join(records) + "\n").encode("utf-8")).hexdigest()
    header = WFDBHeader(path, fs, n_samples, tuple(leads), comments, effective_header_sha256=effective_sha)
    if not header.data_file.is_file():
        raise FileNotFoundError("Missing signal file: {}".format(header.data_file))
    if header.data_file.suffix.lower() not in (".mat", ".dat"):
        raise ValueError("Only .mat and .dat signal files are supported: {}".format(header.data_file))
    if header.data_file.suffix.lower() == ".dat":
        expected = leads[0].byte_offset + n_samples * n_leads * 2
        if header.data_file.stat().st_size != expected:
            raise ValueError("DAT size does not match header: {}".format(header.data_file))
    return header


def repair_provenance(repair: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in repair.items() if not key.startswith("_")}


def load_header_repairs(path: Optional[Path], project_root: Path) -> Dict[Path, Dict[str, Any]]:
    if path is None:
        return {}
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("format_version") != 1 or not isinstance(document.get("repairs"), dict):
        raise ValueError("Invalid explicit header repair configuration")
    result = {}
    for source_name, entry in document["repairs"].items():
        required = {"original_header_sha256", "original_signal_sha256"}
        if not isinstance(entry, dict) or not required.issubset(entry):
            raise ValueError("Incomplete explicit header repair entry")
        source_relative = Path(source_name)
        if source_relative.is_absolute() or ".." in source_relative.parts:
            raise ValueError("Header repair paths must remain inside the project")
        prepared = dict(entry)
        prepared["_source_header_path"] = str(project_root / source_relative)
        if entry.get("repair_kind", "authoritative_donor") == "authoritative_donor":
            if not {"donor_header_path", "donor_header_sha256", "donor_url"}.issubset(entry):
                raise ValueError("Incomplete authoritative donor repair entry")
            donor_relative = Path(entry["donor_header_path"])
            if donor_relative.is_absolute() or ".." in donor_relative.parts:
                raise ValueError("Header repair paths must remain inside the project")
            prepared["_donor_header_path"] = str(project_root / donor_relative)
        elif entry.get("repair_kind") != "split_joined_record_signal_line":
            raise ValueError("Unsupported explicit header repair kind")
        result[project_root / source_relative] = prepared
    return result


def parse_repaired_header(path: Path, original_lines: Sequence[str], repair: Dict[str, Any]) -> WFDBHeader:
    """Apply a byte-pinned technical correction; retain original diagnostic comments."""
    trusted = TRUSTED_HEADER_REPAIRS.get(repair.get("original_header_sha256"))
    if trusted is None or any(repair.get(key) != value for key, value in trusted.items()):
        raise ValueError("Header repair is not an explicitly trusted waveform/header pair: {}".format(path))
    if str(path) != repair.get("_source_header_path") or file_sha256(path) != repair["original_header_sha256"]:
        raise ValueError("Original header differs from pinned repair evidence: {}".format(path))
    original_technical = [line.strip() for line in original_lines if line.strip() and not line.lstrip().startswith("#")]
    original_comments = [line for line in original_lines if line.lstrip().startswith("#")]
    if repair.get("repair_kind") == "split_joined_record_signal_line":
        if len(original_technical) != 12 or len(original_technical[0].split()) != 13:
            raise ValueError("Header does not match the documented missing-newline structure: {}".format(path))
        tokens = original_technical[0].split()
        corrected = [" ".join(tokens[:4]), " ".join(tokens[4:])] + original_technical[1:]
        header = parse_header_lines(path, corrected + original_comments)
        if header.data_file.name != path.stem + ".mat" or file_sha256(header.data_file) != repair["original_signal_sha256"]:
            raise ValueError("Waveform differs from the pinned lossless header repair: {}".format(path))
        return WFDBHeader(path, header.fs, header.n_samples, header.leads, header.comments,
                          dict(repair), header.effective_header_sha256)
    donor_path = Path(repair["_donor_header_path"])
    if file_sha256(donor_path) != repair["donor_header_sha256"]:
        raise ValueError("Donor header differs from pinned repair evidence: {}".format(path))
    donor_lines = donor_path.read_text(encoding="utf-8-sig").splitlines()
    donor_technical = [line.strip() for line in donor_lines if line.strip() and not line.lstrip().startswith("#")]
    if len(original_technical) != 12 or len(donor_technical) != 13:
        raise ValueError("Header repair does not match the documented corruption structure: {}".format(path))
    damaged = original_technical[0].split()
    if len(damaged) != 10 or damaged[:3] != donor_technical[0].split()[:3] or damaged[4:] != donor_technical[1].split()[3:]:
        raise ValueError("Header repair would alter uncorrupted record or lead-I fields: {}".format(path))
    donor = parse_header_lines(path, donor_technical + original_comments)
    intact = parse_header_lines(path, donor_technical[:2] + original_technical[1:] + original_comments)
    if donor.leads[1:] != intact.leads[1:]:
        raise ValueError("Header donor disagrees with intact original lead calibration: {}".format(path))
    for original_line, donor_line in zip(original_technical[1:], donor_technical[2:]):
        original_fields, donor_fields = original_line.split(), donor_line.split()
        if original_fields[0] != donor_fields[0] or original_fields[3:] != donor_fields[3:]:
            raise ValueError("Header donor disagrees with intact original technical fields: {}".format(path))
    if donor.data_file.name != path.stem + ".mat":
        raise ValueError("Header donor refers to a different signal filename: {}".format(path))
    if file_sha256(donor.data_file) != repair["original_signal_sha256"]:
        raise ValueError("Original waveform differs from the authoritative donor waveform: {}".format(path))
    return WFDBHeader(path, donor.fs, donor.n_samples, donor.leads, donor.comments, dict(repair), donor.effective_header_sha256)


def resampling_ratio(source_rate: float, target_rate: int) -> Tuple[int, int]:
    ratio = Fraction(str(target_rate)) / Fraction(str(source_rate))
    if ratio.numerator > 100000 or ratio.denominator > 100000:
        raise ValueError("Unsupported impractical resampling ratio: {}".format(ratio))
    return ratio.numerator, ratio.denominator


def output_length(header: WFDBHeader, sampling_rate: int) -> int:
    up, down = resampling_ratio(header.fs, sampling_rate)
    return (header.n_samples * up + down - 1) // down


def read_record(header_path: Path, sampling_rate: int, repair: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Return calibrated, canonical, unpadded float64 ECG of shape (time,12)."""
    header = parse_header(header_path, repair)
    if header.data_file.suffix.lower() == ".mat":
        values = loadmat(str(header.data_file), variable_names=["val"]).get("val")
        if values is None or values.shape != (len(header.leads), header.n_samples):
            raise ValueError("MAT val must have shape (12, header_samples): {}".format(header.data_file))
        values = np.asarray(values).T
    else:
        values = np.fromfile(str(header.data_file), dtype="<i2", offset=header.leads[0].byte_offset)
        if values.size != header.n_samples * len(header.leads):
            raise ValueError("DAT sample count changed during reading: {}".format(header.data_file))
        values = values.reshape(header.n_samples, len(header.leads))
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all() or np.any(values == -32768):
        raise ValueError("Non-numeric, non-finite, or WFDB invalid samples: {}".format(header.data_file))
    order = [next(index for index, lead in enumerate(header.leads) if lead.name == name) for name in CANONICAL_LEADS]
    values = values[:, order].astype(np.float64)
    ordered_leads = [header.leads[index] for index in order]
    values -= np.asarray([lead.baseline for lead in ordered_leads], dtype=np.float64)
    values *= np.asarray([lead.to_mv / lead.gain for lead in ordered_leads], dtype=np.float64)
    up, down = resampling_ratio(header.fs, sampling_rate)
    if up != down:
        values = resample_poly(values, up, down, axis=0)
    if values.shape != (output_length(header, sampling_rate), 12) or not np.isfinite(values).all():
        raise ValueError("Invalid processed waveform: {}".format(header.path))
    return np.ascontiguousarray(values, dtype=np.float64)


class RunningMoments:
    """Stable parallel/streaming moments across equally weighted timepoints."""

    def __init__(self) -> None:
        self.count = 0
        self.mean = np.zeros(12, dtype=np.float64)
        self.m2 = np.zeros(12, dtype=np.float64)

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 12 or values.shape[0] == 0 or not np.isfinite(values).all():
            raise ValueError("Moments require a nonempty finite (time,12) array")
        count = values.shape[0]
        mean = values.mean(axis=0, dtype=np.float64)
        centered = values - mean
        m2 = np.einsum("ij,ij->j", centered, centered)
        delta = mean - self.mean
        total = self.count + count
        self.m2 += m2 + delta * delta * (self.count * count / total)
        self.mean += delta * (count / total)
        self.count = total

    @property
    def std(self) -> np.ndarray:
        if self.count == 0:
            raise ValueError("Cannot calculate statistics of an empty dataset")
        return np.sqrt(np.maximum(self.m2 / self.count, 0.0))

    def as_dict(self) -> Dict[str, Any]:
        return {"timepoints_per_lead": self.count, "mean": self.mean.tolist(), "std": self.std.tolist()}


def normalize_values(values: np.ndarray, mean: Sequence[float], std: Sequence[float], epsilon: float = DEFAULT_EPSILON) -> np.ndarray:
    mean_array, std_array = np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)
    if mean_array.shape != (12,) or std_array.shape != (12,) or not np.isfinite(mean_array).all() or not np.isfinite(std_array).all():
        raise ValueError("Exactly 12 finite means and standard deviations are required")
    if epsilon <= 0 or not np.isfinite(epsilon) or np.any(std_array <= epsilon):
        raise ValueError("Standard deviation is zero/near-zero; inspect training data")
    result = ((np.asarray(values, dtype=np.float64) - mean_array) / np.maximum(std_array, epsilon)).astype(np.float32)
    if result.ndim != 2 or result.shape[1] != 12 or not np.isfinite(result).all():
        raise ValueError("Normalization produced an invalid waveform")
    return result


@dataclass
class Record:
    header: WFDBHeader
    metadata: Dict[str, Any]
    signature: Dict[str, Any]
    n_output: int


@dataclass
class Split:
    name: str
    role: str
    records: List[Record]
    input_id: str
    quarantined: List[Dict[str, Any]] = field(default_factory=list)
    quarantine_plan_id: Optional[str] = None


def source_signature(header: WFDBHeader, project_root: Path, expected_signal_sha256: Optional[str] = None) -> Dict[str, Any]:
    data_stat = header.data_file.stat()
    return {
        "header": str(header.path.relative_to(project_root)),
        "header_sha256": file_sha256(header.path),
        "signal": str(header.data_file.relative_to(project_root)),
        "signal_size": data_stat.st_size,
        "signal_mtime_ns": data_stat.st_mtime_ns,
        "expected_signal_sha256": expected_signal_sha256,
        "effective_header_sha256": header.effective_header_sha256,
        "header_repair_id": content_id(repair_provenance(header.repair)) if header.repair else None,
        "donor_header_sha256": file_sha256(Path(header.repair["_donor_header_path"])) if header.repair and "_donor_header_path" in header.repair else None,
    }


def make_record(path: Path, metadata: Dict[str, Any], project_root: Path, sampling_rate: int,
                expected_hashes: Optional[Dict[Path, str]] = None, repair: Optional[Dict[str, Any]] = None) -> Record:
    header = parse_header(path, repair)
    expected_signal = None
    if expected_hashes is not None:
        if path not in expected_hashes or header.data_file not in expected_hashes:
            raise ValueError("Header or signal is absent from the canonical source manifest: {}".format(path))
        if file_sha256(path) != expected_hashes[path]:
            raise ValueError("Header does not match canonical source checksum: {}".format(path))
        expected_signal = expected_hashes[header.data_file]
    signature = source_signature(header, project_root, expected_signal)
    metadata = dict(metadata)
    metadata.update({
        "source_header": signature["header"], "source_signal": signature["signal"],
        "original_sampling_rate": header.fs, "original_n_samples": header.n_samples,
        "n_samples": output_length(header, sampling_rate), "sampling_rate": sampling_rate,
        "source_leads": [lead.name for lead in header.leads],
        "source_units": [lead.unit for lead in header.leads],
        "header_comments": list(header.comments),
    })
    if header.repair:
        metadata["header_repair"] = repair_provenance(header.repair)
        metadata["effective_header_sha256"] = header.effective_header_sha256
    return Record(header, metadata, signature, output_length(header, sampling_rate))


def make_split(name: str, role: str, records: List[Record]) -> Split:
    if not records:
        raise ValueError("Required dataset split is empty: {}".format(name))
    identifiers = [record.metadata["record_id"] for record in records]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate record IDs in split: {}".format(name))
    input_id = content_id([{"source": record.signature, "metadata": record.metadata} for record in records])
    return Split(name, role, records, input_id)


def apply_quarantine_plan(splits: List[Split], project_root: Path, plan_path: Path) -> Tuple[List[Split], Dict[str, Any]]:
    """Apply only explicitly listed, hash-verified invalid external recordings."""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if plan.get("format_version") != 1 or plan.get("plan_kind") != "quarantine_invalid_external_records":
        raise ValueError("Unsupported explicit quarantine plan")
    exclusions = plan.get("exclusions")
    if not isinstance(exclusions, dict) or not exclusions or plan.get("expected_excluded_records") != len(exclusions):
        raise ValueError("Quarantine plan exclusion count is invalid")
    if not isinstance(plan.get("audit_sha256"), str) or re.fullmatch(r"[0-9a-f]{64}", plan["audit_sha256"]) is None:
        raise ValueError("Quarantine plan must identify its source audit")
    plan_id = file_sha256(Path(plan_path))
    indexed = {record.signature["header"]: (split, record) for split in splits for record in split.records}
    if not set(exclusions).issubset(indexed):
        raise ValueError("Quarantine plan names a record outside the selected source inventory")
    removed = {}
    for relative, entry in exclusions.items():
        split, record = indexed[relative]
        if split.role not in ("external_test_1", "external_test_2"):
            raise ValueError("Quarantine is permitted only for external test recordings")
        if not isinstance(entry, dict) or entry.get("reason") != "wfdb_invalid_sample_-32768":
            raise ValueError("Quarantine plan has an unsupported exclusion reason")
        expected_count = entry.get("invalid_sample_count")
        if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count <= 0:
            raise ValueError("Quarantine requires a positive exact invalid-sample count")
        if entry.get("header_sha256") != file_sha256(record.header.path) or entry.get("signal_sha256") != file_sha256(record.header.data_file):
            raise ValueError("Quarantine source differs from its pinned evidence: {}".format(record.header.path))
        if record.header.data_file.suffix.lower() == ".mat":
            values = loadmat(str(record.header.data_file), variable_names=["val"]).get("val")
            if values is None or values.shape != (12, record.header.n_samples):
                raise ValueError("Quarantine source has an unexpected MAT shape")
        else:
            values = np.fromfile(str(record.header.data_file), dtype="<i2", offset=record.header.leads[0].byte_offset)
            if values.size != record.header.n_samples * 12:
                raise ValueError("Quarantine source has an unexpected DAT shape")
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError("Quarantine source has additional unapproved data errors")
        if int(np.count_nonzero(values == -32768)) != expected_count:
            raise ValueError("Quarantine source invalid-sample count differs from its audit")
        if source_signature(record.header, project_root, record.signature.get("expected_signal_sha256")) != record.signature:
            raise ValueError("Quarantine source changed during evidence verification")
        removed[relative] = {**record.metadata, "quarantine": {"plan_id": plan_id, "reason": entry["reason"],
            "invalid_sample_count": expected_count, "entry": entry, "source_signature": record.signature}}
    result = []
    counts = []
    for split in splits:
        quarantined = [removed[record.signature["header"]] for record in split.records if record.signature["header"] in removed]
        if quarantined:
            kept = [record for record in split.records if record.signature["header"] not in removed]
            updated = make_split(split.name, split.role, kept)
            updated.quarantined = quarantined
            updated.quarantine_plan_id = plan_id
            updated.input_id = content_id({"usable_input_id": updated.input_id, "quarantine_plan_id": plan_id,
                                           "quarantined": quarantined})
        else:
            updated = split
        result.append(updated)
        counts.append({"name": split.name, "role": split.role, "original_count": len(split.records),
                       "excluded_count": len(quarantined), "usable_count": len(updated.records)})
    return result, {"plan_id": plan_id, "plan": plan, "counts": counts,
                    "excluded_count": len(removed), "policy": "explicit_hash_verified_external_quarantine"}


def save_quarantine_metadata(output_dir: Path, splits: List[Split], info: Dict[str, Any], verify_only: bool = False) -> None:
    """Save an auditable exclusion list; original waveform files are never moved."""
    records = [record for split in splits for record in split.quarantined]
    destination = output_dir / "quarantine"
    if destination.exists():
        manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("complete") is not True or manifest.get("plan_id") != info["plan_id"]:
            raise ValueError("Existing quarantine metadata uses a different plan")
        for filename, digest in manifest["sha256"].items():
            if file_sha256(destination / filename) != digest:
                raise ValueError("Existing quarantine metadata checksum mismatch")
        with (destination / "records.jsonl").open(encoding="utf-8") as handle:
            if [json.loads(line) for line in handle] != records:
                raise ValueError("Existing quarantine record metadata differs")
        return
    if verify_only:
        raise ValueError("Verification requires the saved quarantine metadata")
    temporary = output_dir / (".quarantine.building-" + uuid.uuid4().hex)
    temporary.mkdir()
    try:
        with (temporary / "records.jsonl").open("x", encoding="utf-8") as handle:
            for record in records:
                handle.write(canonical_json(record).decode("utf-8") + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        atomic_json(temporary / "plan.json", info["plan"])
        manifest = {"format_version": VERSION, "complete": True, "plan_id": info["plan_id"],
                    "policy": info["policy"], "excluded_count": len(records), "counts": info["counts"],
                    "raw_sources_preserved": True, "excluded_from_usable_outputs": True,
                    "contains_normalized_waveforms": False,
                    "sha256": {name: file_sha256(temporary / name) for name in ("records.jsonl", "plan.json")}}
        atomic_json(temporary / "manifest.json", manifest)
        if destination.exists():
            raise FileExistsError("Refusing to overwrite existing quarantine metadata")
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(str(temporary), ignore_errors=True)
        raise


def read_source_manifest(path: Path, root: Path, challenge: bool = False) -> Dict[Path, str]:
    hashes = {}
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            fields = line.rstrip("\r\n").split(maxsplit=1)
            if len(fields) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", fields[0]):
                raise ValueError("Malformed source checksum manifest: {}".format(path))
            relative = Path(fields[1].lstrip("*").removeprefix("./"))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe path in source checksum manifest")
            if challenge and relative.suffix.lower() in (".hea", ".mat") and relative.parts[0] != "training":
                raise ValueError("Challenge source manifest must use the existing training/<source>/ layout")
            destination = root / relative
            if destination in hashes:
                raise ValueError("Duplicate path in source checksum manifest")
            hashes[destination] = fields[0].lower()
    if not hashes:
        raise ValueError("Empty source checksum manifest: {}".format(path))
    return hashes


def expected_headers(root: Path, hashes: Optional[Dict[Path, str]]) -> List[Path]:
    if hashes is None:
        return sorted(root.rglob("*.hea"))
    return sorted(path for path in hashes if path.suffix == ".hea" and root in path.parents)


def discover_datasets(project_root: Path, sampling_rate: int, challenge_sources: Optional[Sequence[str]],
                      source_manifest_dir: Optional[Path] = None,
                      header_repairs: Optional[Dict[Path, Dict[str, Any]]] = None) -> List[Split]:
    header_repairs = header_repairs or {}
    ptb_root = project_root / "data/1.data/physionet.org/files/ptb-xl/1.0.3"
    csv_path = ptb_root / "ptbxl_database.csv"
    if not csv_path.is_file():
        raise FileNotFoundError("Missing PTB-XL database CSV: {}".format(csv_path))
    ptb_hashes = read_source_manifest(source_manifest_dir / "ptbxl.SHA256SUMS.txt", ptb_root) if source_manifest_dir else None
    if ptb_hashes is not None and (csv_path not in ptb_hashes or file_sha256(csv_path) != ptb_hashes[csv_path]):
        raise ValueError("PTB-XL database CSV does not match canonical checksum manifest")
    buckets = {"train": [], "validation": [], "test": []}
    patient_splits = {}
    record_splits = {}
    selected_filename = "filename_lr" if sampling_rate == 100 else "filename_hr"
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"ecg_id", "patient_id", "strat_fold", selected_filename, "scp_codes"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError("PTB-XL CSV is missing required columns")
        for row in reader:
            fold = int(row["strat_fold"])
            if fold not in range(1, 11):
                raise ValueError("Invalid PTB-XL strat_fold")
            split_name = "train" if fold <= 8 else "validation" if fold == 9 else "test"
            patient = row["patient_id"]
            record_id = row["ecg_id"]
            if not patient or not record_id:
                raise ValueError("PTB-XL patient_id and ecg_id must be present")
            if record_id in record_splits:
                raise ValueError("Duplicate PTB-XL ecg_id")
            if patient in patient_splits and patient_splits[patient] != split_name:
                raise ValueError("Patient overlap across PTB-XL train/validation/test")
            patient_splits[patient] = split_name
            record_splits[record_id] = split_name
            relative = Path(row[selected_filename])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid PTB-XL relative filename")
            metadata = {"record_id": "ptbxl/" + record_id, "source": "ptb-xl", "role": split_name,
                        "patient_id": patient, "strat_fold": fold, "scp_codes": row["scp_codes"], "ptbxl_metadata": row}
            header_path = ptb_root / relative.with_suffix(".hea")
            buckets[split_name].append(make_record(header_path, metadata, project_root, sampling_rate, ptb_hashes, header_repairs.get(header_path)))
    splits = [make_split("ptbxl_" + name, name, records) for name, records in buckets.items()]
    arr_root = project_root / "data/2.data/physionet.org/files/ecg-arrhythmia/1.0.0/WFDBRecords"
    if not arr_root.is_dir():
        raise FileNotFoundError("Missing external test 1 source directory: {}".format(arr_root))
    arr_hashes = read_source_manifest(source_manifest_dir / "ecg_arrhythmia.SHA256SUMS.txt", arr_root.parent) if source_manifest_dir else None
    records = []
    for path in expected_headers(arr_root, arr_hashes):
        metadata = {"record_id": "ecg-arrhythmia/" + str(path.relative_to(arr_root).with_suffix("")), "source": "ecg-arrhythmia", "role": "external_test_1"}
        records.append(make_record(path, metadata, project_root, sampling_rate, arr_hashes, header_repairs.get(path)))
    splits.append(make_split("external1_ecg_arrhythmia", "external_test_1", records))
    challenge_root = project_root / "data/3.data/training"
    if challenge_sources is not None and len(challenge_sources) == 0:
        return splits
    if not challenge_root.is_dir():
        raise FileNotFoundError("Missing external test 2 source directory: {}".format(challenge_root))
    challenge_hashes = read_source_manifest(source_manifest_dir / "challenge2021.SHA256SUMS.txt", challenge_root.parent, challenge=True) if source_manifest_dir else None
    if challenge_hashes is None:
        available = {path.name: path for path in challenge_root.iterdir() if path.is_dir() and any(path.rglob("*.hea"))}
    else:
        available = {path.relative_to(challenge_root).parts[0]: challenge_root / path.relative_to(challenge_root).parts[0]
                     for path in expected_headers(challenge_root, challenge_hashes)}
    if challenge_sources is None:
        selected = sorted(name for name in available if name.lower() not in EXCLUDED_CHALLENGE_SOURCES)
    else:
        selected = list(challenge_sources)
        if not selected or len(selected) != len(set(selected)):
            raise ValueError("Challenge sources must be a nonempty list without duplicates")
        forbidden = [name for name in selected if name.lower() in EXCLUDED_CHALLENGE_SOURCES]
        if forbidden:
            raise ValueError("Challenge sources overlap PTB-XL or external test 1: {}".format(", ".join(forbidden)))
    if not selected:
        raise ValueError("No independent external test 2 sources found")
    for source in selected:
        if source not in available:
            raise FileNotFoundError("Requested challenge source is missing or empty: {}".format(source))
        if not re.fullmatch(r"[A-Za-z0-9_-]+", source):
            raise ValueError("Unsupported challenge source directory name: {}".format(source))
        records = []
        for path in expected_headers(available[source], challenge_hashes):
            metadata = {"record_id": source + "/" + str(path.relative_to(available[source]).with_suffix("")), "source": source, "role": "external_test_2"}
            records.append(make_record(path, metadata, project_root, sampling_rate, challenge_hashes, header_repairs.get(path)))
        splits.append(make_split("external2_" + source, "external_test_2", records))
    return splits


def checked_read(record: Record, project_root: Path, sampling_rate: int) -> np.ndarray:
    expected_sha = record.signature.get("expected_signal_sha256")
    if source_signature(record.header, project_root, expected_sha) != record.signature:
        raise RuntimeError("Source changed after inventory: {}".format(record.header.path))
    if expected_sha is not None and file_sha256(record.header.data_file) != expected_sha:
        raise ValueError("Signal does not match canonical source checksum: {}".format(record.header.data_file))
    values = read_record(record.header.path, sampling_rate, record.header.repair)
    if source_signature(record.header, project_root, expected_sha) != record.signature:
        raise RuntimeError("Source changed during reading: {}".format(record.header.path))
    if values.shape[0] != record.n_output:
        raise RuntimeError("Unexpected processed recording length")
    return values


def validate_stats(stats: Dict[str, Any], train: Split, config: Dict[str, Any]) -> None:
    if stats.get("training_input_id") != train.input_id or stats.get("configuration") != config:
        raise ValueError("Saved statistics do not match this training inventory and configuration")
    fingerprint = dict(stats)
    identifier = fingerprint.pop("stats_id", None)
    if identifier != content_id(fingerprint):
        raise ValueError("Saved statistics fingerprint is invalid")
    if stats.get("fit_split") != "train" or stats.get("ddof") != 0 or stats.get("timepoints_per_lead") != sum(record.n_output for record in train.records):
        raise ValueError("Invalid training-only statistics metadata")
    normalize_values(np.zeros((1, 12)), stats["mean"], stats["std"], config["epsilon"])


def fit_statistics(train: Split, project_root: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    moments = RunningMoments()
    for index, record in enumerate(train.records, 1):
        moments.update(checked_read(record, project_root, config["sampling_rate"]))
        if index % 1000 == 0 or index == len(train.records):
            log("Fit train: {}/{} recordings".format(index, len(train.records)))
    if np.any(moments.std <= config["epsilon"]):
        raise ValueError("A training lead has zero/near-zero standard deviation")
    stats = {"format_version": VERSION, "fit_split": "train", "training_folds": list(range(1, 9)),
             "training_input_id": train.input_id, "training_record_count": len(train.records),
             "configuration": config, "ddof": 0, "physical_unit_before_normalization": "mV", **moments.as_dict()}
    stats["stats_id"] = content_id(stats)
    return stats


def validate_split(path: Path, split: Split, stats: Dict[str, Any], config: Dict[str, Any], check_hashes: bool = True) -> Dict[str, Any]:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Existing split lacks a completed manifest: {}".format(path))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_points = sum(record.n_output for record in split.records)
    if manifest.get("complete") is not True or manifest.get("input_id") != split.input_id or manifest.get("stats_id") != stats["stats_id"] or manifest.get("configuration") != config:
        raise ValueError("Existing split has different inputs or settings: {}".format(path))
    if manifest.get("n_records") != len(split.records) or manifest.get("total_timepoints") != expected_points:
        raise ValueError("Existing split count mismatch: {}".format(path))
    if split.quarantined:
        expected_quarantine = {"plan_id": split.quarantine_plan_id,
                               "original_count": len(split.records) + len(split.quarantined),
                               "excluded_count": len(split.quarantined), "usable_count": len(split.records)}
        if manifest.get("quarantine") != expected_quarantine:
            raise ValueError("Existing split quarantine counts or plan differ: {}".format(path))
    for filename in ("signals.npy", "offsets.npy", "records.jsonl"):
        if not (path / filename).is_file():
            raise ValueError("Incomplete split: {}".format(path))
        if check_hashes and file_sha256(path / filename) != manifest["sha256"][filename]:
            raise ValueError("Output checksum mismatch: {}".format(path / filename))
    signals = np.load(str(path / "signals.npy"), mmap_mode="r", allow_pickle=False)
    offsets = np.load(str(path / "offsets.npy"), allow_pickle=False)
    expected_offsets = np.concatenate(([0], np.cumsum([record.n_output for record in split.records], dtype=np.int64)))
    if signals.shape != (expected_points, 12) or signals.dtype != np.dtype("float32") or offsets.dtype != np.dtype("int64") or not np.array_equal(offsets, expected_offsets):
        raise ValueError("Output array shape, dtype, or offsets mismatch: {}".format(path))
    moments = RunningMoments()
    for start in range(0, expected_points, 1000000):
        moments.update(signals[start:min(start + 1000000, expected_points)])
    with (path / "records.jsonl").open(encoding="utf-8") as handle:
        count = 0
        for count, line in enumerate(handle, 1):
            if count > len(split.records) or json.loads(line) != split.records[count - 1].metadata:
                raise ValueError("Output record metadata mismatch: {}".format(path))
        if count != len(split.records):
            raise ValueError("Output record metadata count mismatch: {}".format(path))
    if split.role == "train":
        if not np.allclose(moments.mean, 0, atol=1e-5, rtol=0) or not np.allclose(moments.std, 1, atol=1e-5, rtol=0):
            raise ValueError("Saved train data does not have mean 0 and population std 1")
    return {"split": split.name, "role": split.role, "n_records": len(split.records), "all_values_finite": True,
            "canonical_leads": list(CANONICAL_LEADS), "stats_id": stats["stats_id"], **moments.as_dict()}


def verify_formula(path: Path, split: Split, stats: Dict[str, Any], project_root: Path, config: Dict[str, Any]) -> int:
    """Independently compare representative saved recordings to the frozen formula."""
    signals = np.load(str(path / "signals.npy"), mmap_mode="r", allow_pickle=False)
    offsets = np.load(str(path / "offsets.npy"), allow_pickle=False)
    indices = sorted({0, len(split.records) // 2, len(split.records) - 1})
    for index in indices:
        values = checked_read(split.records[index], project_root, config["sampling_rate"])
        expected = normalize_values(values, stats["mean"], stats["std"], config["epsilon"])
        if not np.array_equal(signals[offsets[index]:offsets[index + 1]], expected):
            raise ValueError("Saved data differs from frozen normalization formula: {}".format(split.name))
    return len(indices)


def write_split(output_dir: Path, split: Split, stats: Dict[str, Any], project_root: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    destination = output_dir / split.name
    if destination.exists():
        log("Validating existing split: " + split.name)
        quality = validate_split(destination, split, stats, config)
        quality["formula_recordings_verified"] = verify_formula(destination, split, stats, project_root, config)
        return quality
    temporary = output_dir / ("." + split.name + ".building-" + uuid.uuid4().hex)
    temporary.mkdir()
    try:
        offsets = np.concatenate(([0], np.cumsum([record.n_output for record in split.records], dtype=np.int64)))
        total = int(offsets[-1])
        signals = np.lib.format.open_memmap(str(temporary / "signals.npy"), mode="w+", dtype=np.float32, shape=(total, 12))
        np.save(str(temporary / "offsets.npy"), offsets, allow_pickle=False)
        moments = RunningMoments()
        with (temporary / "records.jsonl").open("x", encoding="utf-8") as metadata_handle:
            for index, record in enumerate(split.records):
                raw = checked_read(record, project_root, config["sampling_rate"])
                values = normalize_values(raw, stats["mean"], stats["std"], config["epsilon"])
                signals[offsets[index]:offsets[index + 1]] = values
                moments.update(values)
                metadata_handle.write(canonical_json(record.metadata).decode("utf-8") + "\n")
                if (index + 1) % 1000 == 0 or index + 1 == len(split.records):
                    log("Write {}: {}/{} recordings".format(split.name, index + 1, len(split.records)))
            metadata_handle.flush()
            os.fsync(metadata_handle.fileno())
        signals.flush()
        del signals
        if split.role == "train" and (not np.allclose(moments.mean, 0, atol=1e-5, rtol=0) or not np.allclose(moments.std, 1, atol=1e-5, rtol=0)):
            raise ValueError("Train normalization moments failed validation")
        checksums = {filename: file_sha256(temporary / filename) for filename in ("signals.npy", "offsets.npy", "records.jsonl")}
        manifest = {"format_version": VERSION, "complete": True, "split": split.name, "role": split.role,
                    "input_id": split.input_id, "stats_id": stats["stats_id"], "configuration": config,
                    "canonical_leads": list(CANONICAL_LEADS), "sampling_rate": config["sampling_rate"],
                    "n_records": len(split.records), "total_timepoints": total, "shape": [total, 12],
                    "dtype": "float32", "layout": "time,lead", "offsets_dtype": "int64", "sha256": checksums,
                    "normalized_moments": moments.as_dict()}
        if split.quarantined:
            manifest["quarantine"] = {"plan_id": split.quarantine_plan_id, "original_count": len(split.records) + len(split.quarantined),
                                      "excluded_count": len(split.quarantined), "usable_count": len(split.records)}
        atomic_json(temporary / "manifest.json", manifest)
        quality = validate_split(temporary, split, stats, config, check_hashes=False)
        quality["formula_recordings_verified"] = verify_formula(temporary, split, stats, project_root, config)
        if destination.exists():
            raise FileExistsError("Refusing to overwrite split: {}".format(destination))
        temporary.rename(destination)
        return quality
    except BaseException:
        shutil.rmtree(str(temporary), ignore_errors=True)
        raise


def run(args: argparse.Namespace) -> Dict[str, Any]:
    project_root = Path(args.project_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    verify_only = getattr(args, "verify", False)
    if output_dir == project_root or project_root / "data" == output_dir or project_root / "data" in output_dir.parents:
        raise ValueError("Output must be separate from the original data tree")
    config = {"format_version": VERSION, "sampling_rate": args.sampling_rate, "canonical_leads": list(CANONICAL_LEADS),
              "epsilon": args.epsilon, "unit": "mV", "normalization": "per_lead_zscore",
              "resampling": "scipy.signal.resample_poly_default_zero_padding", "filtering": "none",
              "numpy_version": np.__version__, "scipy_version": __import__("scipy").__version__,
              "statistical_weighting": "all_valid_training_timepoints_equal", "padding": "none"}
    if not math.isfinite(args.epsilon) or args.epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    sources = None if args.challenge_sources is None else [item.strip() for item in args.challenge_sources.split(",") if item.strip()]
    log("Inventorying required sources and checking PTB-XL patient separation")
    source_manifest_dir = getattr(args, "source_manifest_dir", None)
    source_manifest_dir = Path(source_manifest_dir).expanduser().resolve() if source_manifest_dir else None
    header_repairs_path = getattr(args, "header_repairs", None)
    header_repairs = load_header_repairs(Path(header_repairs_path).expanduser().resolve() if header_repairs_path else None, project_root)
    splits = discover_datasets(project_root, args.sampling_rate, sources, source_manifest_dir, header_repairs)
    quarantine_path = getattr(args, "quarantine_plan", None)
    quarantine_info = None
    if quarantine_path:
        splits, quarantine_info = apply_quarantine_plan(splits, project_root, Path(quarantine_path).expanduser().resolve())
        log("Explicit external quarantine: {} recordings; original source files retained".format(quarantine_info["excluded_count"]))
    inventory = [{"name": split.name, "role": split.role, "n_records": len(split.records),
                  "total_timepoints": sum(record.n_output for record in split.records), "input_id": split.input_id} for split in splits]
    for split in inventory:
        log("Inventory {}: {} recordings, {} timepoints".format(split["name"], split["n_records"], split["total_timepoints"]))
    run_id = content_id({"inventory": inventory, "configuration": config})
    if verify_only and not (output_dir / "manifest.json").is_file():
        raise ValueError("Verification requires an existing completed output manifest")
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = output_dir / ".normalization.lock"
    try:
        lock_handle = lock.open("x")
    except FileExistsError:
        raise RuntimeError("Output has an active or stale lock; inspect the owning job before removing: {}".format(lock))
    with lock_handle:
        lock_handle.write(json.dumps({"pid": os.getpid(), "hostname": __import__("socket").gethostname(), "run_id": run_id}))
        lock_handle.flush()
        try:
            existing_manifest = output_dir / "manifest.json"
            if existing_manifest.exists():
                existing = json.loads(existing_manifest.read_text(encoding="utf-8"))
                if verify_only and (existing.get("complete") is not True or existing.get("run_id") != run_id):
                    raise ValueError("Verification requires the exact completed source selection and configuration")
                if existing.get("run_id") != run_id:
                    old_splits = {item["name"]: item for item in existing.get("splits", [])}
                    new_splits = {item["name"]: item for item in inventory}
                    if existing.get("configuration") != config or not old_splits or any(new_splits.get(name) != item for name, item in old_splits.items()):
                        raise ValueError("Output directory belongs to different inputs or configuration")
                    # Appending independent external sources is safe; the old requested set
                    # is no longer a complete description of the current requested run.
                    atomic_json(existing_manifest, {**existing, "complete": False, "run_id": run_id, "splits": inventory})
            bytes_needed = sum(split["total_timepoints"] * 12 * 4 for split in inventory if not (output_dir / split["name"]).exists())
            if shutil.disk_usage(str(output_dir)).free < bytes_needed * 1.05:
                raise OSError("Insufficient free space for normalized arrays (requires at least {:.1f} GiB)".format(bytes_needed * 1.05 / 2**30))
            stats_path = output_dir / "normalization_stats.json"
            source_stats = Path(args.stats_file).expanduser().resolve() if args.stats_file else stats_path
            if verify_only and not stats_path.exists():
                raise ValueError("Verification requires existing frozen statistics")
            if source_stats.exists():
                stats = json.loads(source_stats.read_text(encoding="utf-8"))
                validate_stats(stats, splits[0], config)
                log("Reusing frozen PTB-XL train statistics: " + stats["stats_id"][:16])
            elif args.stats_file:
                raise FileNotFoundError("Requested frozen statistics file does not exist: {}".format(source_stats))
            else:
                stats = fit_statistics(splits[0], project_root, config)
            if stats_path.exists():
                if json.loads(stats_path.read_text(encoding="utf-8")) != stats:
                    raise ValueError("Existing output statistics differ; refusing to overwrite")
            else:
                atomic_json(stats_path, stats)
            if quarantine_info is not None:
                save_quarantine_metadata(output_dir, splits, quarantine_info, verify_only=verify_only)
            quality = []
            for split in splits:
                if verify_only:
                    result = validate_split(output_dir / split.name, split, stats, config)
                    result["formula_recordings_verified"] = verify_formula(output_dir / split.name, split, stats, project_root, config)
                    quality.append(result)
                    log("Verified existing output: " + split.name)
                else:
                    quality.append(write_split(output_dir, split, stats, project_root, config))
            # Ensure a successful run cannot hide a source modified while another split was written.
            for split in splits:
                for record in split.records:
                    if source_signature(record.header, project_root, record.signature.get("expected_signal_sha256")) != record.signature:
                        raise RuntimeError("Source inventory changed during normalization")
                for excluded in split.quarantined:
                    entry = excluded["quarantine"]["entry"]
                    if file_sha256(project_root / excluded["source_header"]) != entry["header_sha256"] or file_sha256(project_root / excluded["source_signal"]) != entry["signal_sha256"]:
                        raise RuntimeError("Quarantined source changed during normalization")
            report = {"format_version": VERSION, "complete": True, "stats_id": stats["stats_id"], "splits": quality,
                      "training_mean_tolerance": 1e-5, "training_std_tolerance": 1e-5,
                      "validation_and_test_zero_mean_unit_std_required": False}
            if quarantine_info is not None:
                report["quarantine"] = {key: value for key, value in quarantine_info.items() if key != "plan"}
            if not verify_only:
                atomic_json(output_dir / "quality_report.json", report)
            manifest = {"format_version": VERSION, "complete": True, "run_id": run_id, "stats_id": stats["stats_id"],
                        "configuration": config, "source_root": str(project_root), "splits": inventory,
                        "statistics": "normalization_stats.json", "quality_report": "quality_report.json",
                        "source_fingerprint_method": "SHA256 of metadata, header contents, signal path/size/mtime_ns, and canonical signal SHA256 when supplied",
                        "canonical_source_manifests_used": source_manifest_dir is not None,
                        "header_repairs_applied": [{"source_header": record.signature["header"],
                            "repair_id": record.signature["header_repair_id"],
                            "effective_header_sha256": record.header.effective_header_sha256,
                            "provenance": repair_provenance(record.header.repair)}
                            for split in splits for record in split.records if record.header.repair],
                        "requested_challenge_sources": [split.name[len("external2_"):] for split in splits if split.role == "external_test_2"],
                        "ptbxl_folds": {"train": list(range(1, 9)), "validation": [9], "test": [10]},
                        "excluded_challenge_sources": sorted(EXCLUDED_CHALLENGE_SOURCES),
                        "normalization_applied": True, "apply_normalization_again": False,
                        "raw_labels_preserved": True, "label_harmonization_applied": False}
            if quarantine_info is not None:
                manifest["quarantine"] = {key: value for key, value in quarantine_info.items() if key != "plan"}
                manifest["quarantine"]["metadata_directory"] = "quarantine"
                manifest["complete_scope"] = "all_original_records_accounted_for; usable_records_normalized; explicitly_quarantined_records_preserved_in_source"
            if not verify_only:
                atomic_json(output_dir / "manifest.json", manifest)
            log(("Verified: " if verify_only else "Complete: normalized datasets and aggregate validation saved in ") + str(output_dir))
            return manifest
        finally:
            lock.unlink()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, help="Project containing data/1.data, data/2.data and data/3.data")
    parser.add_argument("--output-dir", required=True, help="Dedicated normalized output folder, outside original data/")
    parser.add_argument("--sampling-rate", type=int, choices=(100, 500), default=500)
    parser.add_argument("--challenge-sources", help="Comma-separated independent source folder names; default all except PTB-XL/Chapman/Ningbo")
    parser.add_argument("--stats-file", help="Reuse compatible frozen training statistics instead of fitting")
    parser.add_argument("--source-manifest-dir", help="Canonical manifest directory with ptbxl/ecg_arrhythmia/challenge2021.SHA256SUMS.txt")
    parser.add_argument("--header-repairs", help="Explicit byte-pinned authoritative technical header corrections; original labels remain unchanged")
    parser.add_argument("--quarantine-plan", help="Explicit opt-in plan for hash-verified invalid external records; never excludes PTB-XL records")
    parser.add_argument("--verify", action="store_true", help="Validate existing outputs, all checksums and moments, and sampled raw-to-normalized formulas")
    parser.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON)
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        # Filenames identify corrupt inputs; raw diagnosis/patient metadata is never logged.
        print("Normalization failed: {}".format(error), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
