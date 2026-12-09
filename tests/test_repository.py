"""Fast metadata/protocol regression checks; no waveform, checkpoint, or GPU reads."""
import ast
import hashlib
import json
import os
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = os.environ.get("ECG_ARTIFACT_TESTS") == "1"


def read(path):
    return json.loads((ROOT / path).read_text())


class RepositoryContracts(unittest.TestCase):
    def test_frozen_reference_fixtures_match_recorded_sources(self):
        expected = {
            "patch25_search.py": "ccdf8bbabb35a392c19c3962f91d005a4f181fc23d1e42dba631753bd0c04185",
            "sequential_search_frozen.py": "ab58953cfe3633ad17f40c80d0c6611e5e0a93be0cadcbd5a3ba39c551b3ccf7",
            "sequential_search_worker2.py": "40929f9da8aacbf68b8cc6ccd5bf9189a230f5fc9c911c150583115084742a04",
        }
        for name, digest in expected.items():
            path = ROOT / "tests/fixtures" / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest, name)

    def test_published_baselines_keep_matched_training_settings(self):
        configs = [read(path) for path in (
            "model/configs/main_d256_w2.yaml",
            "model/configs/baselines/bilstm.yaml",
            "model/configs/baselines/resnet.yaml",
        )]
        for config in configs:
            self.assertEqual(config["training"], configs[0]["training"])
            self.assertEqual(config["training"]["eps"], 1e-8)
            self.assertEqual(config["seeds"], [42, 43, 44])
            self.assertEqual(config["data"]["recorded_split_sha256"],
                             configs[0]["data"]["recorded_split_sha256"])

    @unittest.skipUnless(ARTIFACTS, "historical d256 run audit requires ECG_ARTIFACT_TESTS=1 and original run metadata")
    def test_matched_settings_are_original_main_settings(self):
        original = read("model/runs/d256_w2/weights_5a508720514921fd_seed42/legacy/config.json")["identity"]
        paths = ["model/configs/main_d256_w2.yaml", "model/configs/baselines/bilstm.yaml", "model/configs/baselines/resnet.yaml"]
        configs = [read(p) for p in paths]
        reference = {k:v for k,v in original["training"].items() if k not in ("dropout", "feedforward")}
        for config in configs:
            for key, value in reference.items():
                self.assertEqual(config["training"][key], value, (config["model_id"], key))
            self.assertEqual(config["training"]["eps"], 1e-8)
            self.assertEqual(config["seeds"], [42,43,44])
            self.assertEqual(config["data"]["recorded_split_sha256"], original["data"]["recorded_split_sha256"])
        self.assertEqual(configs[0]["training"], configs[1]["training"])
        self.assertEqual(configs[0]["training"], configs[2]["training"])

    def test_registry_factories_and_architecture_sources_exist(self):
        registry = read("model/registry.yaml")
        self.assertEqual(registry["current_main_model_id"], "d256_w2")
        for item in registry["models"]:
            if item["implementation_status"] == "not_implemented":
                continue
            spec = item["architecture"]
            path = ROOT / (spec["module"].replace(".", "/") + ".py")
            definitions = {n.name for n in ast.parse(path.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            self.assertIn(spec["factory"], definitions, item["model_id"])
            for config in item["configs"]:
                read(config)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), item["source_sha256"])

    @unittest.skipUnless(ARTIFACTS, "historical d256 histories require ECG_ARTIFACT_TESTS=1 and original run metadata")
    def test_selected_history_and_checkpoint_selection(self):
        import csv
        for seed in (42,43,44):
            folder = ROOT / f"model/runs/d256_w2/weights_5a508720514921fd_seed{seed}/legacy"
            with (folder / "history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            selection = json.loads((folder / "selection.json").read_text())
            best = max(history, key=lambda row: float(row["validation_macro_f1"]))
            self.assertEqual(int(best["epoch"]), selection["best_epoch"])
            self.assertEqual(float(best["validation_macro_f1"]), selection["best_validation_macro_f1"])
            self.assertEqual(len(history), selection["epochs_completed"])

    def test_data_manifest_is_original_frozen_input(self):
        path = ROOT / "data/manifests/original/data_normalized_500hz/training_npz_manifest.json"
        config = read("model/configs/main_d256_w2.yaml")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), config["data"]["manifest_sha256"])
        manifest = json.loads(path.read_text())
        self.assertTrue(manifest["complete"])
        self.assertEqual({r["split"]:r["n_records"] for r in manifest["splits"]}, {"train":14204,"validation":1787,"test":1798})


if __name__ == "__main__":
    unittest.main()
