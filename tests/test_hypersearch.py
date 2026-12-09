"""Metadata-only selection/provenance checks using tiny temporary fixtures.

No PyTorch import, ECG records, real checkpoints, or GPU work is required.
The fixture's .pt file is a few opaque bytes: these checks concern provenance
and validation-only selection, not deserialization or model correctness.
"""
import contextlib
import copy
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ecg_hypersearch_contract_target",
                                            ROOT / "hypersearch_bench/search.py")
search = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(search)


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


class HypersearchContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="ecg_search_metadata_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.root_patch = patch.object(search, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.campaign = self.root / "hypersearch_bench/campaigns/synthetic"
        self.campaign.mkdir(parents=True)
        source = self.root / "model/train.py"
        source.parent.mkdir(parents=True)
        source.write_text("# synthetic immutable training source\n")
        self.sources = {"model/train.py": digest_file(source)}

    def write_json(self, path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json_bytes(value))

    def trial(self, name, scores=(0.25, 0.55, 0.55), lr=0.0003, weight_decay=0.01):
        """Independent on-disk trainer-style evidence, with no production writes."""
        config = {"model_id": "main_v2", "protocol_id": "synthetic_only",
                  "architecture": {"module": "model.architectures.main_model_v2"},
                  "training": {"seed": 42, "lr": lr, "weight_decay": weight_decay}}
        config_path = self.campaign / "configs" / (name + ".yaml")
        self.write_json(config_path, config)
        run = self.root / "model/runs/main_v2" / name
        resolved = {**config, "seed": 42}
        self.write_json(run / "config.resolved.yaml", resolved)
        checkpoint = run / "checkpoints/best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"opaque tiny checkpoint fixture: " + name.encode())
        for relative in self.sources:
            snapshot = run / "source_snapshot" / relative
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes((self.root / relative).read_bytes())
        data = {"directory": "/synthetic/unused", "split_hashes": {"train": "train-hash", "validation": "val-hash"}}
        identity = {"config": resolved, "sources": self.sources,
                    "data": {"split_hashes": data["split_hashes"]}}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        selected_epoch = scores.index(max(scores)) + 1
        selected = {"seed": 42, "test_access": False, "selection_data": "PTB-XL fold 9 only",
                    "run_fingerprint": fingerprint, "best_checkpoint_sha256": digest_file(checkpoint),
                    "epochs_completed": len(scores), "best_epoch": selected_epoch,
                    "best_validation_macro_f1": max(scores)}
        self.write_json(run / "selection.json", selected)
        manifest = {"status": "training_completed", "exit_code": 0,
                    "config_sha256": digest_file(run / "config.resolved.yaml"),
                    "source_sha256": self.sources, "run_fingerprint": fingerprint,
                    "checkpoint_sha256": digest_file(checkpoint), "data": data}
        self.write_json(run / "manifest.json", manifest)
        with (run / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("epoch", "validation_macro_f1", "test_macro_f1"))
            writer.writeheader()
            for epoch, score in enumerate(scores, 1):
                writer.writerow({"epoch": epoch, "validation_macro_f1": score,
                                 "test_macro_f1": 1000 - epoch})
        return {"candidate_id": name, "lr": lr, "weight_decay": weight_decay,
                "seed": 42, "origin": "new_fit", "worker_index": 0,
                "config_path": str(config_path.relative_to(self.root)),
                "config_sha256": digest_file(config_path), "run_dir": str(run.relative_to(self.root))}

    def plan(self, candidates):
        self.write_json(self.campaign / "plan.json", {
            "training_sources": self.sources, "worker_sources": {}, "candidates": candidates,
            "selection_rule": "descending validation Macro-F1, then lower lr and lower weight decay",
        })

    def test_valid_audit_uses_earliest_maximum_validation_epoch(self):
        row = self.trial("valid")
        result = search.audit_trial(row, self.sources)
        self.assertEqual(result["best_epoch"], 2)
        self.assertEqual(result["validation_macro_f1"], 0.55)
        self.assertEqual(result["epochs_completed"], 3)
        self.assertEqual(result["checkpoint_sha256"], digest_file(self.root / row["run_dir"] / "checkpoints/best.pt"))

    def test_audit_rejects_changed_configuration_source_selection_or_checkpoint(self):
        row = self.trial("tamper_checks")
        run = self.root / row["run_dir"]

        def changed_json(path, change):
            value = json.loads(path.read_text())
            change(value)
            return json_bytes(value)

        cases = [
            (self.root / row["config_path"], lambda path: path.read_bytes() + b" ", "Candidate config changed"),
            (run / "config.resolved.yaml", lambda path: changed_json(path, lambda d: d.update(seed=43)), "Resolved configuration differs"),
            (run / "source_snapshot/model/train.py", lambda path: b"# changed source\n", "Training snapshot differs"),
            (run / "manifest.json", lambda path: changed_json(path, lambda d: d.update(source_sha256={})), "Training source identity differs"),
            (run / "selection.json", lambda path: changed_json(path, lambda d: d.update(run_fingerprint="wrong")), "Selection identity differs"),
            (run / "selection.json", lambda path: changed_json(path, lambda d: d.update(best_validation_macro_f1=0.99)), "History/selection mismatch"),
            (run / "selection.json", lambda path: changed_json(path, lambda d: d.update(best_epoch=3)), "History/selection mismatch"),
            (run / "selection.json", lambda path: changed_json(path, lambda d: d.update(test_access=True)), "Selection must use validation only"),
            (run / "selection.json", lambda path: changed_json(path, lambda d: d.update(selection_data="PTB-XL test")), "Unexpected selection split"),
            (run / "checkpoints/best.pt", lambda path: b"changed checkpoint", "Best checkpoint changed"),
        ]
        for path, mutate, error in cases:
            with self.subTest(artifact=str(path.relative_to(run)) if path.is_relative_to(run) else path.name,
                              rejected_change=error):
                original = path.read_bytes()
                try:
                    path.write_bytes(mutate(path))
                    with self.assertRaisesRegex(ValueError, error):
                        search.audit_trial(row, self.sources)
                finally:
                    path.write_bytes(original)

    def test_selection_refuses_any_incomplete_candidate(self):
        complete = self.trial("complete", scores=(0.7,))
        incomplete = self.trial("incomplete", scores=(0.3,))
        self.plan([complete, incomplete])
        manifest_path = self.root / incomplete["run_dir"] / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.update(status="training", exit_code=1)
        self.write_json(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "Training not complete"):
            search.select(self.campaign)
        self.assertFalse((self.campaign / "selection.json").exists())
        self.assertFalse((self.campaign / "leaderboard.csv").exists())

    def test_selection_uses_only_full_precision_validation_and_declared_tiebreaks(self):
        candidates = [
            self.trial("test_favorite", scores=(0.5,), lr=0.0001, weight_decay=0.001),
            self.trial("high_lr", scores=(0.6,), lr=0.001, weight_decay=0.001),
            self.trial("low_lr_high_wd", scores=(0.6,), lr=0.0001, weight_decay=0.05),
            self.trial("low_lr_low_wd", scores=(0.6,), lr=0.0001, weight_decay=0.001),
            self.trial("precise_winner", scores=(0.600000000000001,), lr=0.001, weight_decay=0.05),
        ]
        self.plan(candidates)
        for row in candidates:
            metrics = {"test_macro_f1": 9999 if row["candidate_id"] == "test_favorite" else -9999}
            self.write_json(self.root / row["run_dir"] / "evaluations/frozen_test/metrics.json", metrics)
        original_read = search.read

        def forbid_evaluation_reads(path):
            self.assertNotIn("evaluations", Path(path).parts, "Selection accessed held-out evaluation results")
            return original_read(path)

        with patch.object(search, "read", side_effect=forbid_evaluation_reads), contextlib.redirect_stdout(io.StringIO()):
            search.select(self.campaign)
        selected = json.loads((self.campaign / "selection.json").read_text())
        self.assertFalse(selected["selection_test_access"])
        self.assertEqual(selected["winner"]["candidate_id"], "precise_winner")
        expected = ["precise_winner", "low_lr_low_wd", "low_lr_high_wd", "high_lr", "test_favorite"]
        self.assertEqual([row["candidate_id"] for row in selected["ranking"]], expected)
        with (self.campaign / "leaderboard.csv").open() as stream:
            leaderboard = list(csv.DictReader(stream))
        self.assertEqual([row["candidate_id"] for row in leaderboard], expected)
        self.assertFalse(any("test" in key for key in leaderboard[0]))

    def test_selection_rechecks_current_source_and_frozen_candidate_hashes(self):
        row = self.trial("immutable")
        self.plan([row])
        for path, error in ((self.root / "model/train.py", "Source changed"),
                            (self.root / row["config_path"], "Frozen candidate modified")):
            with self.subTest(file=path.name):
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b"\n")
                    with self.assertRaisesRegex(ValueError, error):
                        search.select(self.campaign)
                    self.assertFalse((self.campaign / "selection.json").exists())
                finally:
                    path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
