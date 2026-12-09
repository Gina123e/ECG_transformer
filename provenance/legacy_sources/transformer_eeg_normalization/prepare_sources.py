#!/usr/bin/env python3
"""Audit and optionally repair official ECG source files before normalization.

Python 3.9+, standard library only. Clinical file contents are never logged.
The original source SHA256SUMS.txt files are never changed.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import stat
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


DEFAULT_CHALLENGE_SOURCES = (
    "cpsc_2018", "cpsc_2018_extra", "georgia", "ptb", "st_petersburg_incart"
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    relative_root: str
    base_url: str
    kind: str


DATASETS = {
    "ptbxl": DatasetSpec(
        "ptbxl", "data/1.data/physionet.org/files/ptb-xl/1.0.3",
        "https://physionet.org/files/ptb-xl/1.0.3/", "ptbxl"),
    "ecg_arrhythmia": DatasetSpec(
        "ecg_arrhythmia", "data/2.data/physionet.org/files/ecg-arrhythmia/1.0.0",
        "https://physionet.org/files/ecg-arrhythmia/1.0.0/", "arrhythmia"),
    "challenge2021": DatasetSpec(
        "challenge2021", "data/3.data",
        "https://physionet.org/files/challenge-2021/1.0.3/", "challenge"),
}


class AuditError(Exception):
    def __init__(self, code, path=None):
        self.code = code
        self.path = path
        super().__init__(code)


def _relative(path):
    if not isinstance(path, str) or not path or "\\" in path or "\x00" in path:
        raise AuditError("UNSAFE_PATH")
    while path.startswith("./"):
        path = path[2:]
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts) or PurePosixPath(path).is_absolute():
        raise AuditError("UNSAFE_PATH")
    if any(ord(c) < 32 for c in path):
        raise AuditError("UNSAFE_PATH")
    return path


def safe_path(root, relative, create_parents=False):
    """Reject traversal, symlinks and non-directory parents within a trusted root."""
    relative = _relative(relative)
    root = Path(root)
    if root.is_symlink():
        raise AuditError("SYMLINK_REJECTED", relative)
    current = root
    parts = relative.split("/")
    for index, part in enumerate(parts):
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if create_parents and index < len(parts) - 1:
                try:
                    current.mkdir()
                except FileExistsError:
                    pass
                info = current.lstat()
            else:
                continue
        if stat.S_ISLNK(info.st_mode):
            raise AuditError("SYMLINK_REJECTED", relative)
        if index < len(parts) - 1 and not stat.S_ISDIR(info.st_mode):
            raise AuditError("NON_DIRECTORY_PARENT", relative)
    return current


def parse_manifest(content):
    """Parse a canonical SHA256SUMS document; reject unsafe or conflicting paths."""
    if isinstance(content, bytes):
        try:
            content = content.decode("utf-8")
        except UnicodeDecodeError:
            raise AuditError("INVALID_MANIFEST_ENCODING")
    result = {}
    for line in content.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})[ \t]+\*?(.+)", line)
        if not match:
            raise AuditError("INVALID_MANIFEST_FORMAT")
        relative = _relative(match.group(2))
        digest = match.group(1).lower()
        if relative in result and result[relative] != digest:
            raise AuditError("CONFLICTING_MANIFEST_ENTRY", relative)
        result[relative] = digest
    if not result:
        raise AuditError("EMPTY_MANIFEST")
    return result


def _is_challenge_path(path, sources):
    return any(path.startswith(source + "/") or
               path.startswith("training/" + source + "/") for source in sources)


def selected_manifest_entries(spec, manifest, sampling_rate=500,
                              challenge_sources=DEFAULT_CHALLENGE_SOURCES):
    """Return exact official paths needed for the requested normalization inputs."""
    selected = {}
    required = []
    if spec.kind == "ptbxl":
        required = ["ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt", "RECORDS"]
        prefix = "records{}/".format(sampling_rate)
        selected = {p: d for p, d in manifest.items()
                    if p.startswith(prefix) and Path(p).suffix.lower() in (".hea", ".dat")}
    elif spec.kind == "arrhythmia":
        required = ["ConditionNames_SNOMED-CT.csv", "LICENSE.txt", "RECORDS"]
        selected = {p: d for p, d in manifest.items()
                    if Path(p).suffix.lower() in (".hea", ".mat")}
    elif spec.kind == "challenge":
        if not challenge_sources:
            return {}
        unsupported = set(challenge_sources) - set(DEFAULT_CHALLENGE_SOURCES)
        if unsupported:
            raise AuditError("UNSUPPORTED_OR_OVERLAPPING_CHALLENGE_SOURCE")
        selected = {p: d for p, d in manifest.items()
                    if _is_challenge_path(p, challenge_sources)
                    and (Path(p).suffix.lower() in (".hea", ".mat")
                         or Path(p).name in ("LICENSE", "LICENSE.txt"))}
        for source in challenge_sources:
            if not any(_is_challenge_path(p, (source,)) and p.endswith(".hea")
                       for p in selected):
                raise AuditError("CHALLENGE_SOURCE_ABSENT", source)
        for license_name in ("LICENSE", "LICENSE.txt"):
            if license_name in manifest:
                selected[license_name] = manifest[license_name]
        if not any(Path(p).name in ("LICENSE", "LICENSE.txt") for p in selected):
            raise AuditError("LICENSE_ABSENT_FROM_MANIFEST")
    else:
        raise AuditError("UNKNOWN_DATASET_KIND")
    for path in required:
        if path not in manifest:
            raise AuditError("REQUIRED_FILE_ABSENT_FROM_MANIFEST", path)
        selected[path] = manifest[path]
    source_counts(spec, selected)
    return dict(sorted(selected.items()))


def source_counts(spec, entries):
    headers = {p[:-4] for p in entries if p.lower().endswith(".hea")}
    extension = ".dat" if spec.kind == "ptbxl" else ".mat"
    digital = {p[:-4] for p in entries if p.lower().endswith(extension)}
    if headers != digital:
        difference = sorted(headers.symmetric_difference(digital))
        raise AuditError("MANIFEST_RECORD_PAIR_MISMATCH", difference[0])
    if not headers and entries:
        raise AuditError("NO_RECORDS_SELECTED")
    result = {
        "selected_file_count": len(entries),
        "expected_headers": len(headers),
        "expected_digital_files": len(digital),
        "expected_pairs": len(headers),
    }
    if spec.kind == "challenge":
        result["expected_by_source"] = {
            source: sum(_is_challenge_path(path, (source,)) for path in headers)
            for source in DEFAULT_CHALLENGE_SOURCES
            if any(_is_challenge_path(path, (source,)) for path in headers)
        }
    return result


def _error_code(exc):
    if isinstance(exc, AuditError):
        return exc.code
    if isinstance(exc, urllib.error.HTTPError):
        return "HTTP_{}".format(exc.code)
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "NETWORK_TIMEOUT"
    if isinstance(exc, urllib.error.URLError):
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            return "NETWORK_TIMEOUT"
        return "NETWORK_ERROR"
    if isinstance(exc, OSError):
        return "IO_ERROR"
    return "INTERNAL_ERROR"


def _open_regular(path):
    descriptor = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise AuditError("NOT_REGULAR_FILE")
    return os.fdopen(descriptor, "rb")


def sha256_file(path):
    digest = hashlib.sha256()
    with _open_regular(path) as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _official_url(spec, relative):
    return spec.base_url.rstrip("/") + "/" + urllib.parse.quote(_relative(relative), safe="/")


def _download(url, target, expected=None, timeout=60, attempts=3, max_bytes=None):
    """Download to an exclusive temporary file, verify, then return its path."""
    last_error = None
    for attempt in range(attempts):
        temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".part")
        try:
            digest = hashlib.sha256()
            count = 0
            request = urllib.request.Request(url, headers={"User-Agent": "ECG-source-integrity/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response, open(temporary, "xb") as out:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    count += len(block)
                    if max_bytes is not None and count > max_bytes:
                        raise AuditError("MANIFEST_TOO_LARGE")
                    digest.update(block)
                    out.write(block)
                out.flush()
                os.fsync(out.fileno())
            if expected is not None and digest.hexdigest() != expected:
                raise AuditError("DOWNLOAD_CHECKSUM_MISMATCH")
            return temporary
        except Exception as exc:
            last_error = exc
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            if attempt + 1 < attempts:
                time.sleep(2 ** attempt)
    raise AuditError(_error_code(last_error))


def load_official_manifest(spec, audit_dir, offline=False):
    relative = "official_manifests/{}.SHA256SUMS.txt".format(spec.name)
    target = safe_path(audit_dir, relative, create_parents=True)
    if offline:
        if not target.exists():
            raise AuditError("OFFLINE_MANIFEST_MISSING", relative)
        with _open_regular(target) as stream:
            return parse_manifest(stream.read())
    temporary = _download(_official_url(spec, "SHA256SUMS.txt"), target,
                          max_bytes=64 * 1024 * 1024)
    try:
        manifest = parse_manifest(temporary.read_bytes())
        safe_path(audit_dir, relative)
        os.replace(temporary, target)
        return manifest
    finally:
        if temporary.exists():
            temporary.unlink()


def _check_one(spec, project_root, audit_dir, relative, digest, repair, existence_only):
    outcome = {"path": relative, "ok": False, "repaired": False,
               "checksum_verified": False}
    temporary = None
    try:
        raw_relative = spec.relative_root + "/" + relative
        target = safe_path(project_root, raw_relative)
        if not target.exists():
            initial = "MISSING"
        elif not stat.S_ISREG(target.lstat().st_mode):
            raise AuditError("NOT_REGULAR_FILE")
        elif existence_only:
            outcome.update(ok=True, initial="PRESENT_UNHASHED")
            return outcome
        elif sha256_file(target) == digest:
            outcome.update(ok=True, initial="VERIFIED", checksum_verified=True)
            return outcome
        else:
            initial = "CHECKSUM_MISMATCH"
        outcome["initial"] = initial
        if not repair:
            outcome["error"] = initial
            return outcome
        target = safe_path(project_root, raw_relative, create_parents=True)
        temporary = _download(_official_url(spec, relative), target, expected=digest)
        # Never move the existing source until the replacement has passed its hash.
        safe_path(project_root, raw_relative)
        if target.exists():
            backup_relative = "replaced_originals/{}/{}".format(spec.name, relative)
            backup = safe_path(audit_dir, backup_relative, create_parents=True)
            if backup.exists():
                backup_relative += "." + uuid.uuid4().hex
                backup = safe_path(audit_dir, backup_relative)
            # Copy works even if audit and source directories are on different mounts.
            with _open_regular(target) as source, open(backup, "xb") as out:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    out.write(block)
                out.flush()
                os.fsync(out.fileno())
            outcome["original_backup"] = backup_relative
        safe_path(project_root, raw_relative)
        os.replace(temporary, target)
        temporary = None
        outcome.update(ok=True, repaired=True, checksum_verified=True)
        return outcome
    except Exception as exc:
        outcome["error"] = _error_code(exc)
        return outcome
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def audit_dataset(spec, project_root, audit_dir, entries, repair=False,
                  existence_only=False, workers=4):
    report = {"dataset": spec.name, **source_counts(spec, entries),
              "complete": False, "full_checksum_verified": False,
              "missing_before": 0, "corrupt_before": 0, "repaired": 0,
              "passed": 0, "checksum_verified_count": 0,
              "failed": 0, "errors": {}, "file_reports": []}
    def inspect(item):
        return _check_one(spec, project_root, audit_dir, item[0], item[1],
                          repair, existence_only)
    last_progress = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(4, max(1, workers))) as executor:
        for outcome in executor.map(inspect, entries.items()):
            report["missing_before"] += outcome.get("initial") == "MISSING"
            report["corrupt_before"] += outcome.get("initial") == "CHECKSUM_MISMATCH"
            report["repaired"] += outcome["repaired"]
            report["checksum_verified_count"] += outcome["checksum_verified"]
            report["passed"] += outcome["ok"]
            report["failed"] += not outcome["ok"]
            if "error" in outcome:
                code = outcome["error"]
                report["errors"][code] = report["errors"].get(code, 0) + 1
            if not outcome["ok"] or outcome["repaired"]:
                report["file_reports"].append(outcome)
            processed = report["passed"] + report["failed"]
            if processed % 5000 == 0 or time.monotonic() - last_progress >= 30:
                print(json.dumps({"dataset": spec.name, "event": "progress",
                                  "processed": processed, "total": len(entries),
                                  "repaired": report["repaired"], "failed": report["failed"]}),
                      flush=True)
                last_progress = time.monotonic()
    report["complete"] = report["failed"] == 0
    report["full_checksum_verified"] = (report["complete"] and not existence_only
                                         and report["checksum_verified_count"] == len(entries))
    return report


def _write_json(root, relative, value):
    target = safe_path(root, relative, create_parents=True)
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".part")
    try:
        with open(temporary, "x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        safe_path(root, relative)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--sampling-rate", type=int, choices=(100, 500), default=500)
    parser.add_argument("--challenge-sources", default=",".join(DEFAULT_CHALLENGE_SOURCES))
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--existence-only", action="store_true",
                        help="Preliminary presence audit; existing source files are NOT hashed.")
    parser.add_argument("--offline-manifests", action="store_true",
                        help="Use cached canonical manifests; --repair may still download source files.")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args(argv)
    sources = tuple(dict.fromkeys(s.strip() for s in args.challenge_sources.split(",") if s.strip()))
    started = datetime.now(timezone.utc)
    report = {"started_utc": started.isoformat(), "sampling_rate": args.sampling_rate,
              "challenge_sources": list(sources), "repair_requested": args.repair,
              "existence_only": args.existence_only, "offline_manifests": args.offline_manifests,
              "complete": False, "full_checksum_verified": False, "datasets": []}
    try:
        if set(sources) - set(DEFAULT_CHALLENGE_SOURCES):
            raise AuditError("UNSUPPORTED_OR_OVERLAPPING_CHALLENGE_SOURCE")
        if args.project_root.is_symlink() or not args.project_root.is_dir():
            raise AuditError("INVALID_PROJECT_ROOT")
        project_root = args.project_root.resolve()
        if args.audit_dir.is_symlink():
            raise AuditError("SYMLINK_AUDIT_DIR")
        args.audit_dir.mkdir(parents=True, exist_ok=True)
        audit_dir = args.audit_dir.resolve()
        for spec in DATASETS.values():
            try:
                if spec.kind == "challenge" and not sources:
                    manifest, entries = {}, {}
                else:
                    manifest = load_official_manifest(spec, audit_dir, args.offline_manifests)
                    entries = selected_manifest_entries(spec, manifest, args.sampling_rate, sources)
                result = audit_dataset(spec, project_root, audit_dir, entries,
                                       args.repair, args.existence_only, args.workers)
                result["manifest_entry_count"] = len(manifest)
                result["skipped"] = not entries
            except Exception as exc:
                result = {"dataset": spec.name, "complete": False,
                          "full_checksum_verified": False, "errors": {_error_code(exc): 1}}
                if isinstance(exc, AuditError) and exc.path:
                    result["file_reports"] = [{"path": exc.path, "error": exc.code}]
            report["datasets"].append(result)
            summary = {k: v for k, v in result.items() if k != "file_reports"}
            print(json.dumps(summary, sort_keys=True), flush=True)
        report["complete"] = all(d["complete"] for d in report["datasets"])
        report["full_checksum_verified"] = all(d["full_checksum_verified"] for d in report["datasets"])
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        name = "runs/{}.{}.json".format(started.strftime("%Y%m%dT%H%M%S%fZ"), uuid.uuid4().hex[:8])
        _write_json(audit_dir, name, report)
        _write_json(audit_dir, "report.json", report)
    except Exception as exc:
        print(json.dumps({"complete": False, "error": _error_code(exc)}), flush=True)
        return 2
    print(json.dumps({"complete": report["complete"],
                      "full_checksum_verified": report["full_checksum_verified"]}), flush=True)
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
