#!/usr/bin/env python3
"""Inventory Git publish candidates and run optional metadata/synthetic checks.

Only Git's tracked/nonignored candidates are inventoried. Optional artifact
regressions may verify existing checkpoint bytes without changing originals.
Reports describe this checkout and synthetic checks, not a training replay.
Each invocation keeps a separate output directory and subprocess logs.
"""
from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import re
import shlex
import stat
import subprocess
import sys


MAX_PUBLISH_BYTES = 100_000_000  # Conservative decimal 100 MB publishing limit.
DIRECT_DEPENDENCIES = (
    "numpy", "scipy", "pandas", "scikit-learn", "torch", "matplotlib",
    "Pillow", "reportlab", "PyYAML",
)
# Deliberately narrow signatures; never include matched bytes in a report.
SECRET_PATTERNS = {
    "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"),
    "github_token": re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{36,255}\b"),
    "github_fine_grained_token": re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{70,255}\b"),
    "aws_access_key": re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "openai_project_key": re.compile(rb"\bsk-proj-[A-Za-z0-9_-]{40,255}\b"),
    "slack_token": re.compile(rb"\bxox[baprs]-[A-Za-z0-9-]{20,255}\b"),
}
# Literal-prefix searches use the fast bytes implementation; avoid six complete
# regex scans of image/PDF payloads that cannot contain any matching signature.
SECRET_PREFIXES = {
    "private_key": (b"-----BEGIN ",),
    "github_token": (b"ghp_", b"gho_", b"ghu_", b"ghs_", b"ghr_"),
    "github_fine_grained_token": (b"github_pat_",),
    "aws_access_key": (b"AKIA", b"ASIA"),
    "openai_project_key": (b"sk-proj-",),
    "slack_token": (b"xoxb-", b"xoxa-", b"xoxp-", b"xoxr-", b"xoxs-"),
}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_text(value):
    data = value if isinstance(value, bytes) else str(value).encode("utf-8", "replace")
    for name, pattern in SECRET_PATTERNS.items():
        data = pattern.sub(("<REDACTED:" + name + ">").encode(), data)
    return data.decode("utf-8", "replace")


def source_role(path):
    return "historical" if any(
        part in ("source_snapshot", "frozen", "vendor")
        or part.startswith("legacy_") or part.endswith(".sources")
        for part in path.parts
    ) else "current"


def hash_and_scan(path):
    digest, found, seen = hashlib.sha256(), [], set()
    tail, consumed, newlines = b"", 0, 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            window = tail + block
            offset = consumed - len(tail)
            first_line = newlines - tail.count(b"\n") + 1
            for kind, pattern in SECRET_PATTERNS.items():
                # Inspect the same overlapping window as the regex, including
                # prefixes/tokens split across the one-MiB read boundary.
                if not any(prefix in window for prefix in SECRET_PREFIXES[kind]):
                    continue
                for match in pattern.finditer(window):
                    key = (kind, offset + match.start())
                    if key not in seen:
                        seen.add(key)
                        found.append({"kind": kind, "line": first_line + window[:match.start()].count(b"\n")})
            consumed += len(block)
            newlines += block.count(b"\n")
            tail = window[-1024:]
    return digest.hexdigest(), found


def environment(root):
    installed = sorted(
        ({"name": item.metadata.get("Name", "unknown"), "version": item.version}
         for item in metadata.distributions()), key=lambda item: item["name"].lower()
    )
    direct = set(DIRECT_DEPENDENCIES)
    for path in root.glob("requirements*.txt"):
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9_.-]*)(?:\[.*?\])?\s*(?:[<>=!~;#]|$)", line)
            if match:
                direct.add(match.group(1))
    observed = {}
    for name in sorted(direct, key=str.lower):
        try:
            observed[name] = {"installed": True, "version": metadata.version(name)}
        except metadata.PackageNotFoundError:
            observed[name] = {"installed": False, "version": None}
    return {
        "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "machine": platform.machine(),
        "direct_dependencies": observed, "installed_distributions": installed,
        "resources": {key: os.environ[key] for key in (
            "SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_CPUS_PER_TASK", "SLURM_JOB_NODELIST",
            "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        ) if key in os.environ},
        "method": "importlib.metadata only; no third-party package imported",
    }


def run_check(name, command, root, output, env=None):
    log_path = output / (name + ".log")
    started = now()
    print("CHECK_START", name, shlex.join(command), flush=True)
    # Captured output is scrubbed before it is persisted or displayed.
    try:
        result = subprocess.run(command, cwd=root, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=600, check=False)
        code, content = result.returncode, result.stdout
    except subprocess.TimeoutExpired as error:
        code, content = 124, (error.stdout or b"") + b"\nCHECK_TIMEOUT=600_seconds\n"
    except OSError as error:
        code, content = 127, str(error).encode()
    ended = now()
    check_env = {key: env[key] for key in (
        "ECG_PYTHON", "ECG_PROJECT_ROOT", "ECG_TORCH_TESTS", "ECG_TEST_DEVICE",
        "ECG_TEST_THREADS", "PYTHONPATH", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
    ) if env is not None and key in env}
    log_path.write_text(
        "START_UTC=" + started + "\nCOMMAND=" + shlex.join(command) + "\n"
        + "CHECK_ENVIRONMENT=" + safe_text(json.dumps(check_env, sort_keys=True)) + "\n"
        + safe_text(content) + "\nEND_UTC=" + ended + " EXIT_STATUS=" + str(code) + "\n",
        encoding="utf-8",
    )
    print("CHECK_END", name, "EXIT_STATUS=" + str(code), "LOG=" + str(log_path), flush=True)
    return {"name": name, "command": command, "started_at_utc": started,
            "ended_at_utc": ended, "exit_status": code, "log": str(log_path),
            "log_sha256": sha_file(log_path), "environment": check_env}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path("provenance/reproducibility_audit"))
    parser.add_argument("--checks", nargs="?", const="standard", choices=("standard", "runtime"),
                        help="standard: metadata checks; runtime: also synthetic CPU suites; omit for inventory only")
    args = parser.parse_args()
    root = args.project_root.resolve()
    output_root = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + str(os.getpid())
    output = output_root.resolve() / stamp
    output.mkdir(parents=True, exist_ok=False)
    started = now()
    command = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
    listing = subprocess.run(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if listing.returncode:
        parser.error("Git candidate enumeration failed; initialize Git first: " + safe_text(listing.stderr))
    paths = sorted(set(os.fsdecode(name) for name in listing.stdout.split(b"\0") if name))
    candidate_paths = set(paths)
    active_log = os.environ.get("ECG_AUDIT_LOG")
    omitted = []
    rows, findings, tasks = [], [], {}
    print("INVENTORY_START", "CANDIDATES=" + str(len(paths)), "OUTPUT=" + str(output), flush=True)
    for candidate_index, relative in enumerate(paths):
        if candidate_index and candidate_index % 500 == 0:
            print("INVENTORY_PROGRESS", "PROCESSED=" + str(candidate_index),
                  "TOTAL=" + str(len(paths)), "FILES=" + str(len(rows)),
                  "FINDINGS=" + str(len(findings)), "UTC=" + now(), flush=True)
        path = root / relative
        if active_log and path.absolute() == Path(active_log).absolute():
            omitted.append({"path": relative, "reason": "active audit log is still being written"})
            continue
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue  # Deleted tracked entries are not publishable file contents.
        if not (stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)):
            continue
        row = {"path": relative, "kind": "symlink" if path.is_symlink() else "file",
               "bytes": info.st_size, "sha256": None, "source_role": source_role(Path(relative)),
               "python_parse": "not_applicable", "bash_syntax": "not_applicable"}
        rows.append(row)
        top = Path(relative).parts[0] if len(Path(relative).parts) > 1 else "(root files)"
        summary = tasks.setdefault(top, {"files": 0, "bytes": 0, "source_files": 0})
        summary["files"] += 1
        summary["bytes"] += info.st_size
        if path.suffix in (".py", ".sh", ".slurm"):
            summary["source_files"] += 1
        if path.is_symlink():
            row["link_target"] = os.readlink(path)
            row["sha256"] = hashlib.sha256(os.fsencode(row["link_target"])).hexdigest()
            try:
                resolved = path.resolve(strict=True)
            except (FileNotFoundError, RuntimeError, OSError):
                findings.append({"severity": "error", "kind": "broken_symlink", "path": relative})
                continue
            if root != resolved and root not in resolved.parents:
                findings.append({"severity": "error", "kind": "external_symlink", "path": relative})
                continue
            if not resolved.is_file():
                findings.append({"severity": "warning", "kind": "directory_symlink", "path": relative})
                continue
            target_relative = str(resolved.relative_to(root))
            if target_relative not in candidate_paths:
                payload = resolved.suffix.lower() in (".pt", ".pth", ".npz", ".npy", ".zip", ".gz")
                findings.append({"severity": "warning" if payload else "error",
                                 "kind": "symlink_target_not_publishable", "path": relative,
                                 "target_path": target_relative,
                                 "note": "Target will be absent from a clone unless restored separately."})
            row["target_bytes"] = resolved.stat().st_size
        size = row.get("target_bytes", row["bytes"])
        if size >= MAX_PUBLISH_BYTES:
            findings.append({"severity": "error", "kind": "oversized_publish_file", "path": relative,
                             "bytes": size, "limit_bytes": MAX_PUBLISH_BYTES})
            continue
        try:
            digest, secrets = hash_and_scan(path)
            row["target_sha256" if path.is_symlink() else "sha256"] = digest
            for match in secrets:
                findings.append({"severity": "error", "kind": "possible_secret", "path": relative,
                                 "signature": match["kind"], "line": match["line"]})
            if secrets:
                continue
            if path.suffix == ".py":
                try:
                    ast.parse(path.read_bytes(), filename=relative)
                    row["python_parse"] = "passed"
                except (SyntaxError, ValueError, UnicodeError) as error:
                    row["python_parse"] = "failed"
                    findings.append({"severity": "error", "kind": "python_parse", "path": relative,
                                     "source_role": row["source_role"], "line": getattr(error, "lineno", None),
                                     "message": safe_text(str(error).splitlines()[0])})
            if path.suffix in (".sh", ".slurm"):
                result = subprocess.run(["bash", "-n", str(path)], capture_output=True, timeout=15)
                row["bash_syntax"] = "passed" if result.returncode == 0 else "failed"
                if result.returncode:
                    findings.append({"severity": "error", "kind": "bash_syntax", "path": relative,
                                     "source_role": row["source_role"], "message": safe_text(result.stderr)})
        except (OSError, subprocess.TimeoutExpired) as error:
            findings.append({"severity": "error", "kind": "inspection_error", "path": relative,
                             "message": safe_text(error)})
    checks = []
    if args.checks in ("standard", "runtime"):
        env = dict(os.environ, ECG_TORCH_TESTS="0", PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
        checks.append(run_check("unittest_metadata", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], root, output, env))
        if os.environ.get("ECG_ARTIFACT_TESTS") == "1":
            checks.append(run_check("hypersearch_report", [sys.executable, str(root / "hypersearch_bench/benchmark.py"),
                                                          "--project-dir", str(root), "--output-dir", str(output / "hypersearch_report")], root, output, env))
        else:
            checks.append({"name": "hypersearch_report", "exit_status": 0, "status": "skipped",
                           "reason": "Historical pre-V2 report needs owner-supplied artifacts; set ECG_ARTIFACT_TESTS=1 to require them."})
        if args.checks == "runtime":
            runtime_env = dict(env, ECG_PYTHON=sys.executable, ECG_PROJECT_ROOT=str(root),
                               ECG_TORCH_TESTS="1", ECG_TEST_DEVICE="cpu", ECG_TEST_THREADS="1")
            checks.append(run_check("synthetic_runtime", ["bash", "tests/validate.slurm"], root, output, runtime_env))
            normalization = root / "scripts/normalization"
            if not normalization.is_dir():
                normalization = root / "transformer_eeg_normalization"
            normalization_env = dict(env, PYTHONPATH=str(normalization))
            checks.append(run_check("normalization_synthetic", [sys.executable, "-m", "unittest", "discover",
                                                                 "-s", str(normalization), "-p", "test_*.py", "-v"],
                                    root, output, normalization_env))
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    failed = any(item["severity"] == "error" for item in findings) or any(item["exit_status"] for item in checks)
    report = {
        "schema_version": 1, "status": "issues_found" if failed else "passed", "started_at_utc": started,
        "ended_at_utc": now(), "project_root": str(root), "output_directory": str(output),
        "command": [sys.executable, *sys.argv], "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "candidate_command": command, "publish_limit_bytes": MAX_PUBLISH_BYTES,
        "scope": "Tracked/nonignored publish inventory and optional declared checks; no experiment fitting, bootstrap or dataset inference.",
        "inventory_scope": "Ignored artifacts are not inventoried or modified; optional artifact tests may verify available checkpoint bytes.",
        "inventory_files": len(rows), "inventory_bytes": sum(row["bytes"] for row in rows),
        "top_level_tasks": tasks, "omitted_active_outputs": omitted, "findings": findings, "checks": checks,
        "environment": environment(root),
        "auditor_sources": {str(path): sha_file(path) for path in (Path(__file__).resolve(), Path(__file__).with_suffix(".sh").resolve()) if path.is_file()},
        "limits": ["Syntax and metadata checks do not establish training reproducibility.",
                   "Narrow secret signatures cannot prove the absence of all credentials.",
                   "Historical snapshots are parsed and reported without editing their frozen bytes."],
    }
    for name, value in (("inventory.json", rows), ("report.json", report)):
        (output / name).write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    columns = ("path", "kind", "bytes", "sha256", "source_role", "python_parse", "bash_syntax")
    with (output / "inventory.tsv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"status": report["status"], "files": len(rows), "findings": len(findings),
                      "report": str(output / "report.json"), "exit_status": int(failed)}, sort_keys=True), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
