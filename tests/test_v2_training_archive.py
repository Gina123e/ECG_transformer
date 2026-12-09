"""Standard-library, no-training checks for the real portable V2 collection.

Build the archive first, or set ECG_V2_43_ARCHIVE to an existing archive.
Metadata-only Git checkouts skip payload tests when fewer than two original
checkpoints are present. Set ECG_ARTIFACT_TESTS=1 to require those payloads and
fail if they are missing. When payloads exist the full checks run by default.
Only a TemporaryDirectory copy is ever changed. No Torch import, SSH, Slurm
submission, model computation, or write to an original run is performed.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "hypersearch_bench/v2_training_archive.py"
ARCHIVE = Path(os.environ.get(
    "ECG_V2_43_ARCHIVE",
    str(ROOT / "hypersearch_bench/campaigns/main_v2_valf1_43_runs"),
)).resolve()
SPEC = importlib.util.spec_from_file_location("v2_training_archive_under_test", PROGRAM)
archive_api = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(archive_api)


class PortableV2TrainingArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ARCHIVE / "artifact_manifest.json").is_file():
            raise AssertionError(
                "Build the real archive first, or set ECG_V2_43_ARCHIVE; "
                "the tracked archive metadata is required."
            )
        index = archive_api.read(ARCHIVE / "run_index.json")
        available = [r for r in index["rows"] if (ARCHIVE / r["checkpoint_path"]).is_file()]
        if len(available) < 2:
            message = (
                "At least two original weight payloads are needed for byte-hash "
                "checks; restore the manifest-listed checkpoints and set "
                "ECG_ARTIFACT_TESTS=1 to require artifact verification."
            )
            if os.environ.get("ECG_ARTIFACT_TESTS") == "1":
                raise AssertionError(message)
            raise unittest.SkipTest("Metadata-only checkout: " + message)
        cls.temp = tempfile.TemporaryDirectory(prefix="ecg_v2_43_validation_")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.project = Path(cls.temp.name) / "independent_project"
        cls.copy = cls.project / "hypersearch_bench/campaigns/main_v2_valf1_43_runs"
        shutil.copytree(ARCHIVE, cls.copy, ignore=shutil.ignore_patterns("*.pt", "*.partial"))
        cls.program = cls.project / "hypersearch_bench/v2_training_archive.py"
        shutil.copyfile(PROGRAM, cls.program)
        cls.index = index
        # Include the designated best, when available, plus one different run.
        available.sort(key=lambda r: (r["run_id"] != cls.index["best_run_id"], r["run_id"]))
        cls.payload_rows = available[:2]
        for row in cls.payload_rows:
            target = cls.copy / row["checkpoint_path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ARCHIVE / row["checkpoint_path"], target)
        cls.alias_present = any(r["run_id"] == cls.index["best_run_id"] for r in cls.payload_rows)
        if cls.alias_present:
            best = next(r for r in cls.payload_rows if r["run_id"] == cls.index["best_run_id"])
            shutil.copyfile(cls.copy / best["checkpoint_path"], cls.copy / "best/hyper_best_checkpoint.pt")
        cls.original_index_sha = archive_api.sha(ARCHIVE / "run_index.json")
        cls.original_manifest_sha = archive_api.sha(ARCHIVE / "artifact_manifest.json")

    @classmethod
    def tearDownClass(cls):
        # The source evidence must remain byte-identical throughout the suite.
        if archive_api.sha(ARCHIVE / "run_index.json") != cls.original_index_sha:
            raise AssertionError("Original run index was changed")
        if archive_api.sha(ARCHIVE / "artifact_manifest.json") != cls.original_manifest_sha:
            raise AssertionError("Original artifact manifest was changed")

    def quiet(self, fn, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*args, **kwargs)

    def cli(self, *args):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
        env.pop("PYTHONPATH", None)
        return subprocess.run(
            [sys.executable, str(self.program), "--project-dir", str(self.project),
             "--archive", str(self.copy), *args],
            cwd=self.temp.name, env=env, text=True, capture_output=True,
            timeout=60, check=False,
        )

    @contextlib.contextmanager
    def changed(self, path, content):
        original = path.read_bytes()
        path.write_bytes(content)
        try:
            yield
        finally:
            path.write_bytes(original)

    def test_01_real_counts_and_single_run_maximum(self):
        result = self.quiet(archive_api.verify, self.copy, "none")
        self.assertEqual(result["counts"]["runs"], 43)
        self.assertEqual(result["counts"]["parameter_weight_configurations"], 37)
        self.assertEqual(result["counts"]["recorded_epochs"], 890)
        self.assertEqual(result["history_audits_passed"], 43)
        self.assertEqual(result["counts"]["origins"], {"fresh_hpo": 42, "prior_compatible_retraining": 1})
        winner = max(self.index["rows"], key=lambda r: r["validation_macro_f1"])
        self.assertEqual(winner["run_id"], self.index["best_run_id"])
        self.assertEqual(winner["validation_macro_f1"], 0.4954673944381526)
        self.assertEqual((winner["seed"], winner["best_epoch"], winner["stop_epoch"]), (44, 11, 23))

    def test_02_relocated_cli_without_original_model_runs(self):
        self.assertFalse((self.project / "model").exists())
        result = self.cli("verify", "--checkpoints", "available")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('"unique_training_checkpoints_verified": 2', result.stdout)
        self.assertIn("EXIT_STATUS=0", result.stdout)

    def test_03_report_rebuild_is_byte_identical(self):
        outputs = archive_api.read(self.copy / "reports/report_manifest.json")["outputs"]
        expected_manifest = (self.copy / "reports/report_manifest.json").read_bytes()
        shutil.rmtree(self.copy / "reports")
        result = self.cli("report", "--checkpoints", "none")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((self.copy / "reports/report_manifest.json").read_bytes(), expected_manifest)
        for name, digest in outputs.items():
            self.assertEqual(archive_api.sha(self.copy / name), digest)
        self.assertFalse(list(self.copy.rglob("*.partial")))

    def test_04_history_byte_tampering_rejected(self):
        history = self.copy / self.index["rows"][0]["run_path"] / "history.csv"
        with self.changed(history, history.read_bytes() + b"\n"):
            with self.assertRaisesRegex(ValueError, "Artifact SHA mismatch: .*history.csv"):
                self.quiet(archive_api.verify, self.copy, "none")

    def test_05_manifest_path_escape_rejected(self):
        path = self.copy / "artifact_manifest.json"
        evidence = archive_api.read(path)
        evidence["files"]["../outside.txt"] = {"kind": "metadata", "sha256": "0" * 64}
        with self.changed(path, archive_api.encoded(evidence)):
            with self.assertRaisesRegex(ValueError, "Unsafe relative path"):
                self.quiet(archive_api.verify, self.copy, "none")

    def test_06_external_symlink_rejected_even_for_identical_bytes(self):
        target = self.copy / "README.md"
        original = target.read_bytes()
        outside = Path(self.temp.name) / "outside_readme.md"
        outside.write_bytes(original)
        target.unlink()
        target.symlink_to(outside)
        try:
            with self.assertRaisesRegex(ValueError, "Path escapes archive|Symlinks are not archived"):
                self.quiet(archive_api.verify, self.copy, "none")
        finally:
            target.unlink()
            target.write_bytes(original)

    def test_07_all_checkpoint_policy_refuses_missing_weights(self):
        with self.assertRaisesRegex(ValueError, "Missing checkpoint"):
            self.quiet(archive_api.verify, self.copy, "all")

    def test_08_available_checkpoint_policy_hashes_two_unique_runs(self):
        result = self.quiet(archive_api.verify, self.copy, "available")
        self.assertEqual(result["unique_training_checkpoints_verified"], 2)
        self.assertEqual(result["checkpoint_payloads_verified"], 2 + int(self.alias_present))
        self.assertEqual(len(result["missing_checkpoint_payloads"]), 44 - 2 - int(self.alias_present))
        weight = self.copy / self.payload_rows[0]["checkpoint_path"]
        with self.changed(weight, b"corrupted checkpoint"):
            with self.assertRaisesRegex(ValueError, "Artifact SHA mismatch: .*best.pt"):
                self.quiet(archive_api.verify, self.copy, "available")

    def test_09_plan_has_exactly_43_commands_and_creates_no_output(self):
        output = Path(self.temp.name) / "future replay with spaces"
        self.assertFalse(output.exists())
        result = self.cli("plan", "--output-root", str(output))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        commands = [shlex.split(line) for line in result.stdout.splitlines()
                    if line.startswith("ECG_PROJECT_ROOT=")]
        self.assertEqual(len(commands), 43)
        self.assertEqual(len({c[c.index("--run-dir") + 1] for c in commands}), 43)
        for command, row in zip(commands, self.index["rows"]):
            self.assertEqual(command[command.index("--seed") + 1], str(row["seed"]))
            self.assertEqual(Path(command[command.index("--config") + 1]).resolve(),
                             (self.copy / row["config_path"]).resolve())
            self.assertNotIn("--resume", command)
            self.assertNotIn("--evaluate-after", command)
        self.assertFalse(output.exists())

    def test_10_replay_worker_refuses_non_slurm_before_subprocess(self):
        output = Path(self.temp.name) / "forbidden replay"
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(archive_api.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "Refusing replay outside allocated worker"):
                archive_api.replay_worker(self.copy, output, Path(self.temp.name) / "data", 0, 6)
            run.assert_not_called()
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
