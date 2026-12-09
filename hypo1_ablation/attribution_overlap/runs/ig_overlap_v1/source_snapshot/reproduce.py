#!/usr/bin/env python3
"""Portable, non-destructive entry point for the frozen hypo1 ablation bundle.

Use reproduce.sh so command output is also captured by Bash tee. Verification
and data hashing need only Python's standard library. Scientific code is the
unchanged code included in this bundle, not imported from a parent repository.
For sbatch, set --chdir=/path/to/hypo1_ablation and
--export=ALL,HYPO1_PROJECT_ROOT=/path/to/hypo1_ablation so a Slurm spool copy
resolves the bundle correctly. Explicit HYPO1_PROJECT_ROOT takes precedence
over SLURM_SUBMIT_DIR and the Bash script directory.
"""

import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shlex
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "provenance/bundle_manifest.json"
PROTOCOL = ROOT / "baseline_bench/protocols/main_v2_ablation_v1.yaml"
RUNS = ROOT / "baseline_bench/protocols/main_v2_ablation_v1_runs.json"
ORIGINAL_REPORT = ROOT / "baseline_bench/comparisons/main_v2_ablation_v1"
EXPECTED_REQUEST_SHA256 = "401d3ce58f095ca732ece89d6358679eb4489221644ee37df6389fcf32e7c716"
EXPECTED_REPORT_FINGERPRINT = "db099405c8db4ee5a6c25d0cb7f47e6fb15a3af48f0feee71c459873afb0c71a"
DATA_METADATA = ROOT / "data/manifests/original/data_normalized_500hz"
LABEL_METADATA = ROOT / "data/manifests/original/1_data_check/normalization_input_audit/benchmd_labels"
MODEL_CONFIGS = {
    "main_v2": "model/configs/best_hyperpara.yaml",
    "main_v2_no_positional": "model/configs/ablations/main_v2_no_positional.yaml",
    "main_v2_no_cnn_fusion": "model/configs/ablations/main_v2_no_cnn_fusion.yaml",
    "main_v2_no_transformer_fusion": "model/configs/ablations/main_v2_no_transformer_fusion.yaml",
}
MODEL_ALIASES = {
    "full": "main_v2", "no_pe": "main_v2_no_positional",
    "no_cnn": "main_v2_no_cnn_fusion", "no_transformer": "main_v2_no_transformer_fusion",
    "no_positional": "main_v2_no_positional", "no_cnn_fusion": "main_v2_no_cnn_fusion",
    "no_transformer_fusion": "main_v2_no_transformer_fusion",
}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def stamp():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_new_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def safe_relative(base, name):
    require(isinstance(name, str) and name and "\\" not in name,
            "Expected a nonempty POSIX relative path: %r" % name)
    parts = name.split("/")
    require(not PurePosixPath(name).is_absolute() and all(p not in ("", ".", "..") for p in parts),
            "Unsafe relative path: " + name)
    candidate = base.joinpath(*parts)
    current = base
    for part in parts:
        current = current / part
        require(not current.is_symlink(), "Symlinks are not allowed: " + str(current))
    require(candidate.resolve().is_relative_to(base.resolve()), "Path escapes its root: " + name)
    return candidate


def verify_bundle():
    require(MANIFEST.is_file() and not MANIFEST.is_symlink(), "Missing regular provenance/bundle_manifest.json")
    manifest = read_json(MANIFEST)
    require(manifest.get("schema_version") == 1 and isinstance(manifest.get("files"), list)
            and manifest["files"], "Unsupported or empty bundle manifest")
    seen = set()
    total = 0
    for entry in manifest["files"]:
        require(isinstance(entry, dict), "Manifest entry must be an object")
        name = entry.get("path")
        path = safe_relative(ROOT, name)
        require(name not in seen and path != MANIFEST, "Duplicate or self-referential manifest entry: " + str(name))
        require(isinstance(entry.get("role"), str) and entry["role"], "Missing file role: " + name)
        require(isinstance(entry.get("size_bytes"), int) and entry["size_bytes"] >= 0,
                "Invalid file size: " + name)
        require(re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256", ""))) is not None,
                "Invalid SHA256: " + name)
        require(path.is_file(), "Missing bundle file: " + name)
        require(path.stat().st_size == entry["size_bytes"], "Size mismatch: " + name)
        require(sha256(path) == entry["sha256"], "SHA256 mismatch: " + name)
        seen.add(name)
        total += entry["size_bytes"]
    required = {"reproduce.py", "reproduce.sh", "model/train.py", "model/train.slurm",
                "baseline_bench/benchmark.py", "baseline_bench/benchmark.slurm",
                "tests/test_main_v2_ablation.py", "figures/plot_results.py",
                str(PROTOCOL.relative_to(ROOT)), str(RUNS.relative_to(ROOT)), *MODEL_CONFIGS.values()}
    require(required <= seen, "Manifest does not cover required executable/configuration files: " + str(sorted(required - seen)))
    request_path = ROOT / "baseline_bench/protocols/main_v2_ablation_v1.request.json"
    require(str(request_path.relative_to(ROOT)) in seen and sha256(request_path) == EXPECTED_REQUEST_SHA256,
            "Frozen original experiment request changed")
    request = read_json(request_path)
    original_checks = 0
    for group in ("source_sha256", "artifacts_sha256", "reference_sha256"):
        require(isinstance(request.get(group), dict) and request[group], "Missing original request hash group: " + group)
        for name, digest in request[group].items():
            require(name in seen, "Original experiment artifact not covered by bundle manifest: " + name)
            require(sha256(safe_relative(ROOT, name)) == digest, "Original experiment artifact differs: " + name)
            original_checks += 1
    require(read_json(ORIGINAL_REPORT / "manifest.json")["report_fingerprint"] == EXPECTED_REPORT_FINGERPRINT,
            "Original report fingerprint changed")
    summary = {"files_checked": len(seen), "bytes_checked": total, "manifest_sha256": sha256(MANIFEST),
               "original_request_hash_checks": original_checks,
               "expected_report_fingerprint": EXPECTED_REPORT_FINGERPRINT}
    print("BUNDLE_VERIFY=" + json.dumps(summary, sort_keys=True), flush=True)
    return summary


def fresh_output(kind, requested=None):
    output = Path(requested) if requested else ROOT / "reproduced" / (stamp() + "_" + kind)
    if not output.is_absolute():
        output = ROOT / output
    # Check the lexical components before resolve() so existing symlinks cannot
    # redirect writes, even if their final target happens to remain in the bundle.
    try:
        relative = output.relative_to(ROOT).as_posix()
    except ValueError as exc:
        raise ValueError("Output must be a new directory under this bundle's reproduced/") from exc
    output = safe_relative(ROOT, relative)
    require(output.resolve().is_relative_to(ROOT / "reproduced") and output != ROOT / "reproduced",
            "Output must be a new directory beneath reproduced/")
    require(not output.exists(), "Output already exists; choose a new name: " + str(output))
    output.mkdir(parents=True, exist_ok=False)
    return output


def cpu_environment():
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


def run(command, env=None):
    print("SUBPROCESS_START=" + now(), flush=True)
    print("COMMAND=" + shlex.join(map(str, command)), flush=True)
    result = subprocess.run(list(map(str, command)), cwd=ROOT, env=env, check=False)
    print("SUBPROCESS_END=" + now() + " EXIT_STATUS=" + str(result.returncode), flush=True)
    require(result.returncode == 0, "Command failed with status " + str(result.returncode))


def compare_reports(output):
    original = ORIGINAL_REPORT / "reports"
    reproduced = output / "reports"
    original_csvs = {p.name for p in original.glob("*.csv")}
    require(original_csvs == {p.name for p in reproduced.glob("*.csv")}, "Report CSV file sets differ")
    keys = ("dataset", "analysis", "model", "aggregation", "seed", "class", "metric")
    ignored = {"report_fingerprint"}
    compared = {}
    numeric_cells = 0
    max_difference = 0.0
    require(read_json(output / "manifest.json")["report_fingerprint"] == EXPECTED_REPORT_FINGERPRINT,
            "Replay fingerprint differs: original inputs, code, alignment and bootstrap settings must be identical")

    def load_csv(path):
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            require(fields is not None and all(k in fields for k in keys), "Missing identity columns in " + str(path))
            rows = {}
            for row in reader:
                key = tuple(row[k] for k in keys)
                require(key not in rows, "Duplicate scientific row in " + str(path) + ": " + str(key))
                rows[key] = row
        return fields, rows

    for name in sorted(original_csvs):
        old_fields, old = load_csv(original / name)
        new_fields, new = load_csv(reproduced / name)
        require(old_fields == new_fields and old.keys() == new.keys(), "CSV columns or row identities differ: " + name)
        for key in old:
            for column in old_fields:
                if column in ignored:
                    continue
                a, b = old[key][column], new[key][column]
                if a == "" or b == "":
                    require(a == b, "Missing-value mismatch: " + str((name, key, column)))
                    continue
                try:
                    x, y = float(a), float(b)
                except (TypeError, ValueError):
                    require(a == b, "Text mismatch: " + str((name, key, column, a, b)))
                    continue
                require(math.isfinite(x) and math.isfinite(y), "Non-finite numeric result: " + str((name, key, column)))
                difference = abs(x - y)
                require(difference <= 1e-12, "Numeric mismatch: " + str((name, key, column, a, b)))
                numeric_cells += 1
                max_difference = max(max_difference, difference)
        compared[name] = len(old)
    require(read_json(original / "confusion_matrices.json") == read_json(reproduced / "confusion_matrices.json"),
            "Confusion matrices differ")
    summary = {"status": "passed", "csv_rows": compared, "numeric_cells_compared": numeric_cells,
               "absolute_tolerance": 1e-12, "maximum_absolute_difference": max_difference,
               "ignored_columns": sorted(ignored), "confusion_matrices_exact_match": True,
               "expected_report_fingerprint": EXPECTED_REPORT_FINGERPRINT, "report_fingerprint_exact_match": True,
               "comparison_scope": "All CSV scientific values/metadata and all confusion counts; report fingerprint checked separately for exact equality."}
    write_new_json(output / "reproduction_verification.json", summary)
    return summary


def reports(args):
    output = fresh_output("reports", args.output)
    env = cpu_environment()
    env["ECG_PROJECT_ROOT"] = str(ROOT)
    env["PYTHON_BIN"] = sys.executable
    run(["bash", ROOT / "baseline_bench/benchmark.slurm", "--runs", RUNS, "--protocol", PROTOCOL,
         "--output", output, "--bootstrap-repetitions", "1000", "--bootstrap-seed", "42",
         "--skip-secondary-georgia"], env)
    summary = compare_reports(output)
    print("REPORT_REPRODUCTION=" + json.dumps(summary, sort_keys=True), flush=True)
    return {"output": str(output), **summary}


def figures(args):
    output = fresh_output("figures", args.output)
    env = cpu_environment()
    env["MPLCONFIGDIR"] = str(output / ".matplotlib")
    run([sys.executable, ROOT / "figures/plot_results.py", "--project-root", ROOT,
         "--output-dir", output], env)
    images = sorted(str(p.relative_to(output)) for p in output.rglob("*")
                    if p.is_file() and p.suffix.lower() in {".png", ".pdf", ".svg"})
    require(images, "Figure program completed without image outputs")
    return {"output": str(output), "figures": images}


def test(args):
    env = cpu_environment()
    env.update(ECG_TORCH_TESTS="1", ECG_TEST_DEVICE="cpu", ECG_TEST_THREADS="1")
    # The fixed count and no-skips assertion prevent a misleading success on a
    # machine where the runtime tests have silently been disabled.
    source = (
        "import pathlib,sys,unittest; "
        "root=pathlib.Path(sys.argv[1]); sys.path.insert(0,str(root)); "
        "suite=unittest.defaultTestLoader.discover(str(root/'tests'),pattern='test_main_v2_ablation.py'); "
        "result=unittest.TextTestRunner(verbosity=2).run(suite); "
        "print('ACTUAL_TESTS_RUN=',result.testsRun,'SKIPPED=',len(result.skipped)); "
        "sys.exit(0 if result.wasSuccessful() and result.testsRun==7 and not result.skipped else 1)"
    )
    run([sys.executable, "-c", source, ROOT], env)
    return {"status": "passed", "tests_run": 7, "skipped": 0, "device": "cpu", "cpu_threads": 1}


def verify_data(args):
    directory, labels = Path(args.data_dir).expanduser().resolve(), Path(args.label_dir).expanduser().resolve()
    require(directory.is_dir() and labels.is_dir(), "Both data and label directories must exist")
    checked = []

    def check(path, expected, expected_size=None):
        require(path.is_file(), "Missing external input: " + str(path))
        if expected_size is not None:
            require(path.stat().st_size == expected_size, "Input size differs: " + str(path))
        print("DATA_HASH_START=" + str(path) + " BYTES=" + str(path.stat().st_size), flush=True)
        actual = sha256(path)
        require(actual == expected, "External input SHA256 differs: " + str(path))
        checked.append({"path": str(path), "sha256": actual, "size_bytes": path.stat().st_size})
        print("DATA_HASH_OK=" + str(path), flush=True)

    # Check the original metadata bytes before trusting any claimed payload hash.
    names = ["training_npz_manifest.json", "manifest.json", "normalization_stats.json",
             "train.npz.manifest.json", "validation.npz.manifest.json", "test.npz.manifest.json"]
    for name in names:
        check(directory / name, sha256(DATA_METADATA / name))
    training = read_json(DATA_METADATA / "training_npz_manifest.json")
    require(training.get("complete") is True and {e["split"] for e in training["splits"]} == {"train", "validation", "test"},
            "Frozen training manifest is incomplete")
    for entry in training["splits"]:
        check(directory / (entry["split"] + ".npz"), entry["npz_sha256"], entry["bytes"])
    for source in ("external1_ecg_arrhythmia", "external2_georgia"):
        check(directory / source / "manifest.json", sha256(DATA_METADATA / source / "manifest.json"))
        metadata = read_json(DATA_METADATA / source / "manifest.json")
        require(metadata.get("complete") is True and metadata.get("stats_id") == training["stats_id"],
                "External normalization or completion mismatch: " + source)
        require(set(metadata["sha256"]) == {"signals.npy", "offsets.npy", "records.jsonl"},
                "Unexpected external data manifest schema: " + source)
        for name, digest in sorted(metadata["sha256"].items()):
            check(safe_relative(directory / source, name), digest)
    provenance = read_json(LABEL_METADATA / "provenance_manifest.json")
    require({entry["file"] for entry in provenance["files"]} ==
            {"ptbxl_splits.csv", "ChapmanShaoxing_splits.csv", "Ga_splits.csv"}, "Unexpected label provenance schema")
    for entry in provenance["files"]:
        check(safe_relative(labels, entry["file"]), entry["sha256"], entry["bytes"])
    result = {"status": "passed", "data_dir": str(directory), "label_dir": str(labels),
              "files_checked": checked, "stats_id": training["stats_id"],
              "scope": "Full byte hashes of all training/test NPZ and external signals/offsets/metadata/label CSVs; no training or inference."}
    print("DATA_VERIFY_PASSED_FILES=" + str(len(checked)), flush=True)
    return result


def train(args):
    model = MODEL_ALIASES.get(args.model, args.model)
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", args.run_id) is not None,
            "run-id must contain 1-100 letters, numbers, underscores, dots or hyphens, starting with a letter or number")
    if args.allocation:
        require(re.fullmatch(r"[0-9]+", args.allocation) is not None, "Allocation must be a numeric Slurm job ID")
    else:
        require(os.environ.get("SLURM_JOB_ID"), "Training requires a Slurm GPU allocation; supply --allocation or submit reproduce.sh using sbatch")
        require(os.environ.get("SLURM_CPUS_PER_TASK") == "8", "Training requires exactly 8 allocated CPUs per task")
    output = fresh_output("train", "reproduced/" + args.run_id)
    data_audit = verify_data(args)
    write_new_json(output / "input_verification.json", data_audit)
    run_dir = output / "runs" / model / args.run_id
    command = ["bash", ROOT / "model/train.slurm"]
    if args.allocation:
        # Synchronous launcher: preserve the allocation lock and exact 8-CPU
        # checks in the original wrapper, and record the actual training exit.
        command += ["--launch-on-allocation", args.allocation]
    command += ["train", "--config", ROOT / MODEL_CONFIGS[model], "--seed", "44", "--device", "cuda",
                "--run-dir", run_dir, "--data-dir", data_audit["data_dir"], "--label-dir", data_audit["label_dir"],
                "--check-output", output / "preflight", "--evaluate-after", "--evaluation-id", "frozen_test"]
    env = os.environ.copy()
    env.update(ECG_PROJECT_ROOT=str(ROOT), ECG_PYTHON=sys.executable, PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    launch = {"model": model, "run_id": args.run_id, "run_directory": str(run_dir),
              "config_sha256": sha256(ROOT / MODEL_CONFIGS[model]), "seed": 44,
              "resources": {"gpus": 1, "cpus_per_task": 8, "precision": "bf16"},
              "allocation": args.allocation or os.environ.get("SLURM_JOB_ID"),
              "command": command, "started_at_utc": now()}
    write_new_json(output / "launch.json", {**launch, "command": list(map(str, command))})
    run(command, env)
    completed = read_json(run_dir / "manifest.json")
    require(completed.get("status") == "completed" and completed.get("exit_code") == 0,
            "Training wrapper returned successfully but the train/evaluation manifest is incomplete")
    selection = read_json(run_dir / "selection.json")
    require(sha256(run_dir / "checkpoints/best.pt") == selection["best_checkpoint_sha256"],
            "Completed best checkpoint does not match selection.json")
    result = {"status": "completed", "output": str(output), "run_directory": str(run_dir),
              "best_epoch": selection["best_epoch"], "best_checkpoint_sha256": selection["best_checkpoint_sha256"],
              "ended_at_utc": now()}
    write_new_json(output / "completion.json", result)
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="Verify every frozen bundle file; standard-library only")
    report = sub.add_parser("reports", help="Recompute 1000 paired bootstraps and compare every scientific CSV cell")
    report.add_argument("--output", help="New directory beneath reproduced/ (default: unique timestamp)")
    figure = sub.add_parser("figures", help="Regenerate figures into a new directory")
    figure.add_argument("--output", help="New directory beneath reproduced/ (default: unique timestamp)")
    sub.add_parser("test", help="Run all 7 synthetic architecture checks on one CPU, with no skips")
    data = sub.add_parser("verify-data", help="Hash externally supplied waveforms and labels; no training")
    data.add_argument("--data-dir", required=True, help="Normalized data root containing 3 NPZ and 2 external datasets")
    data.add_argument("--label-dir", required=True, help="Directory containing frozen BenchMD label CSVs")
    training = sub.add_parser("train", help="Explicit fresh one-GPU/8-CPU training and all 3 evaluations; never overwrites originals")
    training.add_argument("model", choices=sorted(set(MODEL_CONFIGS) | set(MODEL_ALIASES)))
    training.add_argument("--run-id", required=True, help="New unique run ID; output under reproduced/<run-id>/")
    training.add_argument("--data-dir", required=True)
    training.add_argument("--label-dir", required=True)
    training.add_argument("--allocation", help="Existing idle Slurm GPU allocation ID; synchronous srun through original wrapper")
    return result


def main():
    args = parser().parse_args()
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    attempt = logs / ("attempt_" + stamp() + "_" + str(os.getpid()) + ".json")
    packages = {}
    for name in ("numpy", "torch", "scipy", "scikit-learn", "PyYAML", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    record = {"started_at_utc": now(), "command": [sys.executable, *sys.argv],
              "arguments": vars(args), "project_root": str(ROOT), "python": sys.version,
              "platform": platform.platform(), "packages": packages,
              "source_sha256": {"reproduce.py": sha256(__file__), "reproduce.sh": sha256(ROOT / "reproduce.sh")},
              "bash_log": os.environ.get("HYPO1_LOG_FILE"),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_step_id": os.environ.get("SLURM_STEP_ID")}
    print("ATTEMPT=" + json.dumps(record, sort_keys=True), flush=True)
    exit_status = 0
    try:
        record["verification"] = verify_bundle()
        if args.command == "verify":
            record["result"] = {"status": "passed"}
        else:
            record["result"] = {"reports": reports, "figures": figures, "test": test,
                                "verify-data": verify_data, "train": train}[args.command](args)
    except (Exception, KeyboardInterrupt) as exc:
        exit_status = 130 if isinstance(exc, KeyboardInterrupt) else 1
        record["error"] = repr(exc)
        traceback.print_exc()
    finally:
        record.update(ended_at_utc=now(), exit_status=exit_status)
        write_new_json(attempt, record)
        print("ATTEMPT_RECORD=" + str(attempt), flush=True)
        print("END_UTC=" + record["ended_at_utc"] + " EXIT_STATUS=" + str(exit_status), flush=True)
    return exit_status


if __name__ == "__main__":
    raise SystemExit(main())
