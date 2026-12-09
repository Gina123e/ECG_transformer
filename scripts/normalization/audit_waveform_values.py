#!/usr/bin/env python3
"""Read-only audit of all canonical arrhythmia and Georgia MAT waveforms.

Requires NumPy and SciPy. Exit 0: clean complete audit; 1: complete audit with
affected records; 2: incomplete audit. No source files are changed or rehashed.
Only aggregate counters are printed; affected paths stay in the JSON report.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import stat
import time
import uuid

import numpy as np
from scipy.io import loadmat


DATASETS = (
    ("ecg_arrhythmia", "data/2.data/physionet.org/files/ecg-arrhythmia/1.0.0", ""),
    ("challenge2021_georgia", "data/3.data", "training/georgia/"),
)
VALUE_KEYS = ("nan_count", "positive_inf_count", "negative_inf_count", "sentinel_count")


class AuditError(Exception):
    pass


@lru_cache(maxsize=None)
def _safe_parent(root, parts):
    current = Path(root)
    if current.is_symlink():
        raise AuditError("SYMLINK_ROOT")
    for part in parts:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            raise AuditError("MISSING_FILE")
        if stat.S_ISLNK(mode):
            raise AuditError("SYMLINK_REJECTED")
        if not stat.S_ISDIR(mode):
            raise AuditError("NON_DIRECTORY_PARENT")
    return current


def safe_path(root, relative):
    parts = relative.split("/")
    if not relative or "\\" in relative or any(p in ("", ".", "..") for p in parts):
        raise AuditError("UNSAFE_PATH")
    current = _safe_parent(str(root), tuple(parts[:-1])) / parts[-1]
    try:
        mode = current.lstat().st_mode
    except FileNotFoundError:
        raise AuditError("MISSING_FILE")
    if stat.S_ISLNK(mode):
        raise AuditError("SYMLINK_REJECTED")
    if not stat.S_ISREG(mode):
        raise AuditError("NOT_REGULAR_FILE")
    return current


def expected_files(manifest_path, prefix):
    paths = set()
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"[0-9a-fA-F]{64}[ \t]+\*?(.+)", line)
        if not match:
            raise AuditError("INVALID_MANIFEST")
        relative = match.group(1)
        while relative.startswith("./"):
            relative = relative[2:]
        if "\\" in relative or any(p in ("", ".", "..") for p in relative.split("/")):
            raise AuditError("UNSAFE_MANIFEST_PATH")
        if relative.startswith(prefix):
            paths.add(relative)
    headers = {p[:-4] for p in paths if p.endswith(".hea")}
    matrices = {p[:-4] for p in paths if p.endswith(".mat")}
    if not matrices or matrices != headers:
        raise AuditError("CANONICAL_PAIR_COUNT_MISMATCH")
    return sorted(p + ".mat" for p in matrices)


def maximum_run(mask):
    if not np.any(mask):
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(np.int8)))
    return int(np.max(edges[1::2] - edges[::2]))


def inspect_waveform(project_root, relative):
    result = {"path": relative, "valid": False, "structural_error": None}
    try:
        path = safe_path(project_root, relative)
        values = loadmat(str(path), variable_names=["val"]).get("val")
        if values is None:
            raise AuditError("VAL_VARIABLE_MISSING")
        if not isinstance(values, np.ndarray) or values.dtype.kind not in "iuf":
            raise AuditError("NON_REAL_NUMERIC_VAL")
        result["shape"] = [int(n) for n in values.shape]
        result["dtype"] = str(values.dtype)
        if values.ndim != 2 or values.shape[0] != 12 or values.shape[1] == 0:
            raise AuditError("INVALID_VAL_DIMENSIONS")
        masks = (np.isnan(values), np.isposinf(values), np.isneginf(values), values == -32768)
        result["per_lead_index"] = []
        for lead in range(12):
            row = {
                "lead_index": lead,
                **{key: int(np.count_nonzero(mask[lead])) for key, mask in zip(VALUE_KEYS, masks)},
            }
            row["maximum_consecutive_sentinel_run"] = maximum_run(masks[3][lead])
            row["missing_or_nonfinite_fraction"] = sum(row[key] for key in VALUE_KEYS) / values.shape[1]
            result["per_lead_index"].append(row)
        result.update({key: sum(row[key] for row in result["per_lead_index"]) for key in VALUE_KEYS})
        result["missing_or_nonfinite_count"] = sum(result[key] for key in VALUE_KEYS)
        result["missing_or_nonfinite_fraction"] = result["missing_or_nonfinite_count"] / values.size
        result["maximum_consecutive_sentinel_run"] = max(
            row["maximum_consecutive_sentinel_run"] for row in result["per_lead_index"])
        result["affected_lead_indices"] = [
            row["lead_index"] for row in result["per_lead_index"] if any(row[key] for key in VALUE_KEYS)
        ]
        result["valid"] = result["missing_or_nonfinite_count"] == 0
    except Exception as exc:
        if isinstance(exc, AuditError):
            result["structural_error"] = str(exc)
        elif isinstance(exc, OSError):
            result["structural_error"] = "FILE_READ_ERROR"
        else:
            result["structural_error"] = "MAT_DECODE_ERROR"
    return result


def audit_dataset(name, relative_root, expected, project_root, workers):
    report = {
        "dataset": name, "expected_records": len(expected), "scanned_records": 0,
        "valid_records": 0, "affected_records": 0, "structural_error_records": 0,
        "nan_records": 0, "inf_records": 0, "sentinel_records": 0,
        "nonfinite_records": 0, "sentinel_only_records": 0,
        "nonfinite_and_sentinel_records": 0,
        "maximum_consecutive_sentinel_run": 0,
        **{key: 0 for key in VALUE_KEYS},
        "per_lead_index": [{"lead_index": i, **{key: 0 for key in VALUE_KEYS}}
                           for i in range(12)],
        "error_counts": {}, "affected_files": [], "complete": False,
    }
    last_progress = time.monotonic()
    def inspect(relative):
        return inspect_waveform(project_root, relative_root + "/" + relative)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(inspect, expected):
            report["scanned_records"] += 1
            report["valid_records"] += result["valid"]
            report["affected_records"] += not result["valid"]
            error = result["structural_error"]
            if error:
                report["structural_error_records"] += 1
                report["error_counts"][error] = report["error_counts"].get(error, 0) + 1
            else:
                nan = result["nan_count"] > 0
                inf = result["positive_inf_count"] + result["negative_inf_count"] > 0
                sentinel = result["sentinel_count"] > 0
                report["nan_records"] += nan
                report["inf_records"] += inf
                report["nonfinite_records"] += nan or inf
                report["sentinel_records"] += sentinel
                report["sentinel_only_records"] += sentinel and not (nan or inf)
                report["nonfinite_and_sentinel_records"] += sentinel and (nan or inf)
                report["maximum_consecutive_sentinel_run"] = max(
                    report["maximum_consecutive_sentinel_run"], result["maximum_consecutive_sentinel_run"])
                for key in VALUE_KEYS:
                    report[key] += result[key]
                for aggregate, row in zip(report["per_lead_index"], result["per_lead_index"]):
                    for key in VALUE_KEYS:
                        aggregate[key] += row[key]
            if not result["valid"]:
                report["affected_files"].append(result)
            if report["scanned_records"] % 5000 == 0 or time.monotonic() - last_progress >= 30:
                print(json.dumps({"event": "progress", "dataset": name,
                                  "scanned_records": report["scanned_records"],
                                  "expected_records": len(expected),
                                  "affected_records": report["affected_records"]}), flush=True)
                last_progress = time.monotonic()
    report["complete"] = report["scanned_records"] == len(expected)
    report["affected_record_fraction"] = report["affected_records"] / len(expected)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("affected_files", "per_lead_index")}, sort_keys=True), flush=True)
    return report


def write_report(audit_dir, report):
    target = audit_dir / "waveform_quality_audit.json"
    if target.is_symlink():
        raise AuditError("SYMLINK_REPORT_PATH")
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".part")
    try:
        with open(temporary, "x", encoding="utf-8") as stream:
            json.dump(report, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--source-manifest-dir", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args(argv)
    report = {"format_version": 1, "started_utc": datetime.now(timezone.utc).isoformat(),
              "scope": [item[0] for item in DATASETS], "complete": False,
              "all_values_valid": False, "source_files_modified": False,
              "source_checksums_recomputed": False, "missing_sentinel": -32768,
              "lead_index_convention": "Zero-based original MAT val row index; no lead reorder.",
              "datasets": []}
    try:
        if args.project_root.is_symlink() or not args.project_root.is_dir():
            raise AuditError("INVALID_PROJECT_ROOT")
        project_root = args.project_root.resolve()
        if args.audit_dir.is_symlink():
            raise AuditError("SYMLINK_AUDIT_DIR")
        args.audit_dir.mkdir(parents=True, exist_ok=True)
        audit_dir = args.audit_dir.resolve()
        manifest_dir = args.source_manifest_dir or audit_dir / "official_manifests"
        for name, relative_root, prefix in DATASETS:
            manifest_name = "ecg_arrhythmia" if name == "ecg_arrhythmia" else "challenge2021"
            manifest = safe_path(manifest_dir, manifest_name + ".SHA256SUMS.txt")
            expected = expected_files(manifest, prefix)
            result = audit_dataset(name, relative_root, expected, project_root, args.workers)
            report["datasets"].append(result)
            write_report(audit_dir, report)
        report["complete"] = all(result["complete"] for result in report["datasets"])
        report["total_expected_records"] = sum(r["expected_records"] for r in report["datasets"])
        report["total_scanned_records"] = sum(r["scanned_records"] for r in report["datasets"])
        report["total_affected_records"] = sum(r["affected_records"] for r in report["datasets"])
        report["all_values_valid"] = report["complete"] and report["total_affected_records"] == 0
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_report(audit_dir, report)
    except Exception as exc:
        code = str(exc) if isinstance(exc, AuditError) else type(exc).__name__
        report["fatal_error"] = code
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            if args.audit_dir.is_dir() and not args.audit_dir.is_symlink():
                write_report(args.audit_dir, report)
        except Exception:
            pass
        print(json.dumps({"complete": False, "error": code}), flush=True)
        return 2
    print(json.dumps({key: report[key] for key in
                      ("complete", "all_values_valid", "total_expected_records",
                       "total_scanned_records", "total_affected_records")}), flush=True)
    return 0 if report["all_values_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
