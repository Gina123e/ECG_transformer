"""Optional synthetic training regressions; no ECG data or experiment runs.

Enable only in an allocated compute environment with the training dependencies:
  ECG_TORCH_TESTS=1 ECG_TEST_DEVICE=cpu python -m unittest discover -s tests -p test_training.py -v
Use ECG_TEST_DEVICE=cuda for architecture forwards on an available GPU. The tiny
objective/resume fixtures stay on CPU for exact reproducibility. The caller must
save stdout/stderr and resource/environment details in its execution log. Nothing
here submits jobs or changes the frozen trainer/architectures. All checkpoints
and intentionally interrupted runs use automatically removed temporary folders.
"""
import ast
import copy
import csv
import gc
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ENABLED = os.environ.get("ECG_TORCH_TESTS") == "1"
FROZEN_SEARCH = ROOT / (
    "hypersearch_bench/campaigns/patch25_v10_w2_weighted_search/"
    "frozen/source_snapshot/search_patch25_v10_w2_weighted.py"
)


class TrainingLossStoppingContracts(unittest.TestCase):
    """Execute the actual pure state transitions without importing Torch."""

    @classmethod
    def setUpClass(cls):
        source = ROOT / "model/train.py"
        names = {"validate_training", "monitor_policy", "new_training_state", "validate_monitor_state",
                 "update_training_state", "selected_validation_metrics", "best_checkpoint_payload",
                 "epoch_loss_diagnostics", "diagnostic_data_metadata"}
        tree = ast.parse(source.read_text())
        definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        if {node.name for node in definitions} != names:
            raise AssertionError("Trainer monitor functions missing")

        def require(condition, message):
            if not condition:
                raise ValueError(message)

        namespace = {"math": math, "h": SimpleNamespace(require=require)}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), namespace)
        cls.policy = SimpleNamespace(**{name: namespace[name] for name in names})

    def setUp(self):
        self.t = json.loads((ROOT / "model/configs/main_v2.yaml").read_text())["training"]
        self.t.pop("min_delta", None)
        self.t.update(epochs=100, patience=12,
                      early_stopping={"monitor": "train_loss", "mode": "min"},
                      checkpoint_monitor={"monitor": "validation_macro_f1", "mode": "max"})

    def step(self, state, train_loss, f1, validation_loss=1.0):
        epoch = state["epoch"] + 1
        changed = self.policy.update_training_state(
            state, {"loss": train_loss}, {"loss": validation_loss, "macro_f1": f1}, epoch, self.t)
        state["history"].append({"epoch": epoch, "train_loss": train_loss,
                                 "validation_loss": validation_loss, "validation_macro_f1": f1})
        return changed

    def test_flat_training_loss_stops_after_twelve_epochs_despite_validation_improvement(self):
        state = self.policy.new_training_state(self.t)
        for epoch in range(1, 14):
            self.step(state, 1.0, epoch / 20, 2.0 - epoch / 20)
            self.assertEqual(state["training_finished"], epoch == 13)
        self.assertEqual((state["bad_epochs"], state["best_train_loss"], state["best_epoch"]), (12, 1.0, 13))

    def test_training_loss_decrease_continues_when_validation_worsens(self):
        state = self.policy.new_training_state(self.t)
        for epoch in range(1, 31):
            self.step(state, 2.0 - epoch / 100, .9 - epoch / 100, 1.0 + epoch / 100)
        self.assertFalse(state["training_finished"])
        self.assertEqual(state["bad_epochs"], 0)
        self.assertEqual(state["best_epoch"], 1)
        self.assertEqual(state["best_f1"], .89)

    def test_smallest_representable_strict_decrease_resets_patience(self):
        state = self.policy.new_training_state(self.t)
        self.step(state, 1.0, .5)
        for _ in range(11):
            self.step(state, 1.0, .4)
        self.assertEqual(state["bad_epochs"], 11)
        tiny_decrease = math.nextafter(1.0, 0.0)
        self.step(state, tiny_decrease, .3)
        self.assertEqual(state["best_train_loss"], tiny_decrease)
        self.assertEqual(state["bad_epochs"], 0)
        self.assertFalse(state["training_finished"])
        self.step(state, tiny_decrease, .2)
        self.assertEqual(state["bad_epochs"], 1)

    def test_checkpoint_uses_validation_f1_and_keeps_earlier_tie(self):
        state = self.policy.new_training_state(self.t)
        self.assertTrue(self.step(state, 1.0, .5, .3))
        self.assertTrue(self.step(state, 1.0, .6, .9))
        self.assertFalse(self.step(state, .5, .6, .1))
        self.assertFalse(self.step(state, .4, .4, .05))
        self.assertEqual((state["best_epoch"], state["best_f1"], state["best_loss"]), (2, .6, .9))
        self.assertEqual(state["best_train_loss"], .4)
        metadata = self.policy.selected_validation_metrics(state, self.t)
        self.assertEqual(metadata["selection_metric"], "validation_macro_f1")
        self.assertEqual(metadata["selected_validation_loss"], .9)
        self.assertEqual(metadata["checkpoint_tie_rule"], "earlier epoch")
        self.assertEqual(metadata["early_stopping"], {"monitor": "train_loss", "mode": "min"})

    def test_maximum_epoch_limit_stops_continuously_decreasing_training_loss(self):
        state = self.policy.new_training_state(self.t)
        for epoch in range(1, 101):
            self.step(state, 2.0 - epoch / 100, .5)
            self.assertEqual(state["training_finished"], epoch == 100)
        self.assertEqual(state["bad_epochs"], 0)
        with self.assertRaisesRegex(ValueError, "cannot continue"):
            self.step(state, .9, .9)

    def test_serialized_resume_preserves_training_minimum_and_checkpoint_decision(self):
        sequence = [(1.0, .7), (.9, .6)] + [(.9, .4 + index / 100) for index in range(12)]
        uninterrupted = self.policy.new_training_state(self.t)
        interrupted = self.policy.new_training_state(self.t)
        for train_loss, f1 in sequence:
            self.step(uninterrupted, train_loss, f1)
        for train_loss, f1 in sequence[:8]:
            self.step(interrupted, train_loss, f1)
        resumed = json.loads(json.dumps(interrupted))
        self.policy.validate_monitor_state(resumed, self.t)
        for train_loss, f1 in sequence[8:]:
            self.step(resumed, train_loss, f1)
        self.assertEqual(resumed, uninterrupted)
        self.assertEqual((resumed["epoch"], resumed["bad_epochs"], resumed["best_epoch"]), (14, 12, 1))
        payload = self.policy.best_checkpoint_payload({"fixture": True}, resumed, "fingerprint", self.t)
        self.assertEqual((payload["epoch"], payload["validation_macro_f1"]), (1, .7))
        changed = copy.deepcopy(resumed)
        changed["early_stopping"] = {"monitor": "validation_loss", "mode": "min"}
        with self.assertRaisesRegex(ValueError, "monitor policy differs"):
            self.policy.validate_monitor_state(changed, self.t)
        changed = copy.deepcopy(resumed)
        changed["training_finished"] = False
        with self.assertRaisesRegex(ValueError, "stopping state"):
            self.policy.validate_monitor_state(changed, self.t)

    def test_nonfinite_losses_or_f1_are_rejected_before_state_changes(self):
        for train_loss, val_loss, f1 in ((float("nan"), 1., .5), (float("inf"), 1., .5),
                                        (1., float("nan"), .5), (1., float("inf"), .5),
                                        (1., 1., float("nan")), (1., 1., float("inf"))):
            with self.subTest(train_loss=train_loss, validation_loss=val_loss, f1=f1):
                state = self.policy.new_training_state(self.t)
                before = copy.deepcopy(state)
                with self.assertRaises(ValueError):
                    self.step(state, train_loss, f1, val_loss)
                self.assertEqual(state, before)

    def test_current_training_rejects_legacy_or_delta_based_configuration(self):
        self.policy.validate_training(self.t)
        for field in ("early_stopping", "checkpoint_monitor"):
            changed = copy.deepcopy(self.t)
            changed.pop(field)
            with self.assertRaisesRegex(ValueError, "Current training requires"):
                self.policy.validate_training(changed)
        for field in ("min_delta", "delta_loss"):
            changed = copy.deepcopy(self.t)
            changed[field] = 0.0
            with self.assertRaisesRegex(ValueError, "remove min_delta/delta_loss"):
                self.policy.validate_training(changed)
        changed = copy.deepcopy(self.t)
        changed["early_stopping"] = {"monitor": "validation_loss", "mode": "min"}
        with self.assertRaisesRegex(ValueError, "Current training requires"):
            self.policy.validate_training(changed)

    def validation_loss_policy(self):
        self.t["early_stopping"] = {"monitor": "validation_loss", "mode": "min", "initial_best": 100.0}
        return self.policy.new_training_state(self.t)

    def validation_f1_policy(self):
        self.t["early_stopping"] = {"monitor": "validation_macro_f1", "mode": "max"}
        return self.policy.new_training_state(self.t)

    def test_validation_f1_zero_first_epoch_ties_declines_and_global_best(self):
        state = self.validation_f1_policy()
        self.assertEqual(state["best_f1"], -1.)
        self.assertTrue(self.step(state, 4., 0., 4.))
        self.assertEqual((state["best_epoch"], state["bad_epochs"]), (1, 0))
        self.assertTrue(self.step(state, 3., .6, 3.))
        # Both losses keep improving; only a new global F1 maximum resets patience.
        for index, f1 in enumerate((.6, .4, .5), 1):
            self.assertFalse(self.step(state, 3. - index / 10, f1, 3. - index / 10))
            self.assertEqual(state["bad_epochs"], index)
        self.assertEqual((state["best_epoch"], state["best_f1"], state["best_loss"]), (2, .6, 3.))
        bad_state = copy.deepcopy(state)
        bad_state["bad_epochs"] -= 1
        with self.assertRaisesRegex(ValueError, "epochs since"):
            self.policy.validate_monitor_state(bad_state, self.t)

    def test_validation_f1_tiny_global_improvement_resets_eleven_bad_epochs(self):
        state = self.validation_f1_policy()
        self.step(state, 1., .5)
        for _ in range(11):
            self.step(state, .5, .5)
        self.assertEqual(state["bad_epochs"], 11)
        tiny = math.nextafter(.5, 1.)
        self.assertTrue(self.step(state, 100., tiny, 100.))
        self.assertEqual((state["best_epoch"], state["best_f1"], state["bad_epochs"]), (13, tiny, 0))
        self.assertFalse(state["training_finished"])

    def test_validation_f1_best_epoch_eleven_stops_at_twenty_three_and_resumes(self):
        state = self.validation_f1_policy()
        for epoch in range(1, 24):
            self.step(state, 3. - epoch / 100, min(epoch, 11) / 20, 3. - epoch / 100)
            self.assertEqual(state["training_finished"], epoch == 23)
            if epoch == 17:
                resumed = json.loads(json.dumps(state))
            elif epoch > 17:
                self.step(resumed, 3. - epoch / 100, min(epoch, 11) / 20, 3. - epoch / 100)
        self.assertEqual(state, resumed)
        self.assertEqual((state["epoch"], state["best_epoch"], state["bad_epochs"]), (23, 11, 12))
        metadata = self.policy.selected_validation_metrics(state, self.t)
        self.assertEqual(metadata["early_stopping"], self.t["early_stopping"])
        self.assertIn("strict new global maximum", metadata["early_stopping_rule"])
        with self.assertRaisesRegex(ValueError, "cannot continue"):
            self.step(state, 0., 1.)

    def test_validation_f1_epoch_limit_can_stop_before_patience(self):
        state = self.validation_f1_policy()
        for epoch in range(1, 101):
            self.step(state, 1., min(epoch, 99) / 100)
            self.assertEqual(state["training_finished"], epoch == 100)
        self.assertEqual((state["best_epoch"], state["bad_epochs"]), (99, 1))

    def test_validation_monitor_initial_100_and_equality_stop_at_twelve(self):
        state = self.validation_loss_policy()
        self.assertEqual(state["best_validation_loss"], 100.0)
        for epoch in range(1, 13):
            # Neither improving training loss nor improving F1 can reset this monitor.
            self.step(state, 2.0 - epoch / 100, epoch / 20, 100.0)
            self.assertEqual(state["bad_epochs"], epoch)
            self.assertEqual(state["training_finished"], epoch == 12)
        self.assertEqual(state["best_validation_loss"], 100.0)

    def test_validation_monitor_uses_global_best_and_accepts_tiny_improvement(self):
        state = self.validation_loss_policy()
        self.step(state, 1., .5, 90.)
        self.step(state, 1., .4, 100.)
        self.step(state, 1., .3, 95.)  # Lower than previous epoch, still above global best.
        self.assertEqual(state["bad_epochs"], 2)
        self.assertEqual(state["best_validation_loss"], 90.)
        for _ in range(9):
            self.step(state, 1., .3, 90.)
        self.assertEqual(state["bad_epochs"], 11)
        tiny = math.nextafter(90., 0.)
        self.step(state, 1., .3, tiny)
        self.assertEqual(state["bad_epochs"], 0)
        self.assertEqual(state["best_validation_loss"], tiny)
        for index in range(12):
            self.step(state, 1. - index / 100, .3, tiny)
        self.assertTrue(state["training_finished"])
        self.assertEqual(state["bad_epochs"], 12)

    def test_validation_loss_monitor_keeps_f1_checkpoint_and_distinct_losses_on_resume(self):
        state = self.validation_loss_policy()
        for train_loss, f1, val_loss in ((1., .5, 90.), (.9, .6, 80.), (.8, .6, 85.), (.7, .4, 70.)):
            self.step(state, train_loss, f1, val_loss)
        state = json.loads(json.dumps(state))
        self.policy.validate_monitor_state(state, self.t)
        self.assertEqual((state["best_epoch"], state["best_f1"], state["best_loss"]), (2, .6, 80.))
        self.assertEqual(state["best_validation_loss"], 70.)
        metadata = self.policy.selected_validation_metrics(state, self.t)
        self.assertEqual(metadata["selected_validation_loss"], 80.)
        self.assertEqual(metadata["best_validation_loss"], 70.)
        self.assertEqual(metadata["early_stopping"], self.t["early_stopping"])
        for invalid in (0., 99., None):
            changed = copy.deepcopy(self.t)
            changed["early_stopping"]["initial_best"] = invalid
            with self.assertRaisesRegex(ValueError, "Current training requires"):
                self.policy.validate_training(changed)
        for key in ("min_delta", "delta_loss"):
            changed = copy.deepcopy(self.t)
            changed[key] = 0.0
            with self.assertRaisesRegex(ValueError, "remove min_delta/delta_loss"):
                self.policy.validate_training(changed)

    def test_diagnostic_policy_is_explicit_and_default_data_metadata_unchanged(self):
        self.assertIsNone(self.policy.epoch_loss_diagnostics({}))
        data = {"test_access_before_selection": "identifiers/provenance only"}
        self.assertIs(self.policy.diagnostic_data_metadata({}, data), data)
        settings = {"enabled": True, "train_eval": True, "test_split": "test", "purpose": "observation_only"}
        metadata = self.policy.epoch_loss_diagnostics({"epoch_loss_diagnostics": settings})
        self.assertEqual(set(metadata["loss_definitions"]),
                         {"train_loss", "train_eval_loss", "validation_loss", "test_loss"})
        self.assertFalse(metadata["test_used_for_selection"])
        self.assertFalse(metadata["test_used_for_early_stopping"])
        for key, invalid in (("enabled", 1), ("train_eval", False),
                             ("test_split", "validation"), ("purpose", "selection")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "epoch_loss_diagnostics requires"):
                self.policy.epoch_loss_diagnostics({"epoch_loss_diagnostics": {**settings, key: invalid}})


@unittest.skipUnless(ENABLED, "set ECG_TORCH_TESTS=1 in an allocated compute environment")
class SyntheticTrainingContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT))
        # Keep ordinary metadata-only unittest discovery independent of torch.
        global torch, np, trainer, protocol
        import numpy as np
        import torch
        from model import train as trainer
        from model.common import protocol

        cls.device = torch.device(os.environ.get("ECG_TEST_DEVICE", "cpu"))
        if cls.device.type not in ("cpu", "cuda"):
            raise ValueError("ECG_TEST_DEVICE must be cpu or cuda")
        if cls.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA tests requested but CUDA is unavailable; no silent fallback")
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(int(os.environ.get("ECG_TEST_THREADS", "1")))
        cls.main_config = json.loads((ROOT / "model/configs/main_d256_w2.yaml").read_text())

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)
        if str(ROOT) in sys.path:
            sys.path.remove(str(ROOT))

    def assert_nested_equal(self, left, right):
        """Exact checkpoint/RNG equality, including tensors and NumPy state."""
        if torch.is_tensor(left):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, dict):
            self.assertEqual(set(left), set(right))
            for key in left:
                with self.subTest(checkpoint_key=key):
                    self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(left, right)

    def test_all_implemented_config_factories_forward(self):
        config_files = []
        for path in sorted((ROOT / "model/configs").rglob("*.yaml")):
            config = trainer.read_config(path)
            if "architecture" in config:
                config_files.append((path, config))
        self.assertGreaterEqual(len(config_files), 27)
        inputs = torch.randn(2, 12, 2500, generator=torch.Generator().manual_seed(314)).to(self.device)
        for path, config in config_files:
            with self.subTest(config=str(path.relative_to(ROOT)), device=str(self.device)):
                protocol.seed_all(42)
                model = trainer.build_model(config).to(self.device).eval()
                with torch.inference_mode():
                    logits = model(inputs)
                self.assertEqual(tuple(logits.shape), (2, 4))
                self.assertTrue(bool(torch.isfinite(logits).all()))
                del model, logits
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

    def test_main_initial_tensors_equal_frozen_search_constructor(self):
        """Execute only the original factory AST, never its search/main script."""
        frozen_tree = ast.parse(FROZEN_SEARCH.read_text())
        factory_ast = next(node for node in frozen_tree.body
                           if isinstance(node, ast.FunctionDef) and node.name == "build_model")
        module = ast.Module(body=[copy.deepcopy(factory_ast)], type_ignores=[])
        definition = importlib.import_module("model.architectures.patch25_transformer_v10")
        namespace = {"torch": torch, "model_definition": definition,
                     "DROPOUTS": (0.1, 0.2, 0.3, 0.4), "FEEDFORWARDS": (512, 1024, 2048),
                     "require": protocol.require}
        exec(compile(ast.fix_missing_locations(module), str(FROZEN_SEARCH), "exec"), namespace)
        for seed in (42, 43, 44):
            with self.subTest(seed=seed):
                protocol.seed_all(seed)
                current = trainer.build_model(self.main_config)
                protocol.seed_all(seed)
                reference = namespace["build_model"]({"dropout": 0.3, "feedforward": 2048})
                self.assert_nested_equal(current.state_dict(), reference.state_dict())
                del current, reference

    def test_weighted_epoch_preserves_frozen_native_precision_path(self):
        """An added logits.float() would change historical BF16 CE semantics."""
        frozen = ast.parse(FROZEN_SEARCH.read_text())
        current = ast.parse((ROOT / "model/common/protocol.py").read_text())

        def function(tree):
            return next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "weighted_training_epoch")

        class RemoveHelperQualifier(ast.NodeTransformer):
            def visit_Attribute(self, node):
                self.generic_visit(node)
                if isinstance(node.value, ast.Name) and node.value.id == "helpers":
                    return ast.Name(id=node.attr, ctx=node.ctx)
                return node

        original = RemoveHelperQualifier().visit(copy.deepcopy(function(frozen)))
        self.assertEqual(ast.dump(original, include_attributes=False),
                         ast.dump(function(current), include_attributes=False))

    def test_weighted_objective_and_updates_against_logsumexp_oracle(self):
        """Check unequal class weights and an incomplete final batch independently."""
        class TinyLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(12, 4)

            def forward(self, values):
                return self.head(values.mean(dim=2))

        protocol.seed_all(9)
        current = TinyLinear()
        reference = copy.deepcopy(current)
        inputs = torch.randn(5, 12, 2500, generator=torch.Generator().manual_seed(321))
        targets = torch.tensor([0, 1, 3, 2, 1])
        weights = torch.tensor([1., 5., 2., 9249 / 1942])
        dataset = torch.utils.data.TensorDataset(inputs, targets)
        loader = torch.utils.data.DataLoader(dataset, batch_size=3, shuffle=False)
        optimizer = torch.optim.AdamW(current.parameters(), lr=3e-4, weight_decay=.01)
        oracle_optimizer = torch.optim.AdamW(reference.parameters(), lr=3e-4, weight_decay=.01)
        observed, _, _ = protocol.weighted_training_epoch(
            current, loader, torch.device("cpu"), "fp32", optimizer, weights)
        numerator, denominator = 0., 0.
        for start in (0, 3):
            x, y = inputs[start:start + 3], targets[start:start + 3]
            oracle_optimizer.zero_grad(set_to_none=True)
            logits = reference(x)
            # The oracle does not call cross_entropy or the production epoch.
            nll = torch.logsumexp(logits, dim=1) - logits[torch.arange(len(y)), y]
            batch_numerator = (weights[y] * nll).sum()
            batch_denominator = weights[y].sum()
            (batch_numerator / batch_denominator).backward()
            oracle_optimizer.step()
            numerator += float(batch_numerator.detach())
            denominator += float(batch_denominator)
        self.assertAlmostEqual(observed["loss"], numerator / denominator, places=6)
        self.assertAlmostEqual(observed["target_weight_sum"], denominator, places=6)
        for actual, expected in zip(current.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_gaussian_noise_has_replayable_dedicated_rng(self):
        protocol.seed_all(73)
        clean = torch.utils.data.TensorDataset(torch.zeros(2, 12, 2500), torch.tensor([0, 3]))
        noise_rng = torch.Generator().manual_seed(1000073)
        loader_rng = torch.Generator().manual_seed(73)
        wrapped = trainer.GaussianTrainingDataset(clean, .05, noise_rng)
        global_before = (torch.get_rng_state().clone(), np.random.get_state(), random.getstate())
        loader_before, noise_before = loader_rng.get_state().clone(), noise_rng.get_state().clone()
        first, label = wrapped[0]
        second, _ = wrapped[0]
        self.assertEqual(int(label), 0)
        self.assertFalse(torch.equal(first, second))
        self.assertTrue(torch.equal(clean[0][0], torch.zeros_like(first)))
        self.assertTrue(torch.equal(loader_rng.get_state(), loader_before))
        self.assert_nested_equal(global_before, (torch.get_rng_state(), np.random.get_state(), random.getstate()))
        noise_rng.set_state(noise_before)
        replayed, _ = wrapped[0]
        self.assertTrue(torch.equal(first, replayed))
        self.assertAlmostEqual(float(first.std()), .05, delta=.002)

    def test_diagnostics_verify_test_bytes_only_when_explicitly_enabled(self):
        settings = {"enabled": True, "train_eval": True, "test_split": "test", "purpose": "observation_only"}
        data = {"split_hashes": {"test": "expected-frozen-hash"}}
        with patch.object(protocol, "sha256", return_value="expected-frozen-hash") as checksum, \
                patch.object(protocol, "load_split", return_value="verified-test-fixture") as load:
            self.assertIsNone(trainer.load_diagnostic_test({}, Path("unused"), data))
            checksum.assert_not_called()
            load.assert_not_called()
            result = trainer.load_diagnostic_test({"epoch_loss_diagnostics": settings}, Path("unused"), data)
            self.assertEqual(result, "verified-test-fixture")
            checksum.assert_called_once_with(Path("unused/test.npz"))
            load.assert_called_once_with(Path("unused"), "test", "expected-frozen-hash")
        with patch.object(protocol, "sha256", return_value="changed"), patch.object(protocol, "load_split") as load:
            with self.assertRaisesRegex(ValueError, "diagnostic test NPZ changed"):
                trainer.load_diagnostic_test({"epoch_loss_diagnostics": settings}, Path("unused"), data)
            load.assert_not_called()

    def test_loss_diagnostics_preserve_complete_rng_modes_bn_gradients_and_next_update(self):
        class TinyBN(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = torch.nn.BatchNorm1d(12)
                self.dropout = torch.nn.Dropout(.3)
                self.head = torch.nn.Linear(12, 4)

            def forward(self, values):
                return self.head(self.dropout(self.bn(values.mean(dim=2))))

        class RandomConsumingDataset(torch.utils.data.TensorDataset):
            def __getitem__(self, index):
                random.random()
                np.random.random()
                torch.rand(1)
                return super().__getitem__(index)

        protocol.seed_all(71)
        model = TinyBN()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        values = torch.randn(6, 12, 2500, generator=torch.Generator().manual_seed(111))
        targets = torch.tensor([0, 1, 2, 3, 0, 1])
        dataset = RandomConsumingDataset(values, targets)
        generator = torch.Generator().manual_seed(71)
        train_loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True, generator=generator)
        protocol.run_epoch(model, train_loader, torch.device("cpu"), "fp32", optimizer)
        model.train()
        model.dropout.eval()  # Mixed module modes must be restored exactly.
        original = copy.deepcopy(model)
        original_optimizer = torch.optim.AdamW(original.parameters(), lr=.001)
        original_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        states = copy.deepcopy(model.state_dict())
        grads = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
        modes = [module.training for module in model.modules()]
        rng = protocol.rng_state(generator)
        diagnostic_rng = torch.Generator().manual_seed(10071)
        diagnostic_rng_before = diagnostic_rng.get_state().clone()
        loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False, generator=diagnostic_rng)
        observations = trainer.run_loss_diagnostics(model, {"train_eval": loader, "test": loader},
                                                    torch.device("cpu"), "fp32", generator)
        self.assertEqual(set(observations), {"train_eval_loss", "train_eval_seconds", "test_loss", "test_seconds"})
        self.assert_nested_equal(protocol.rng_state(generator), rng)
        self.assertTrue(torch.equal(diagnostic_rng.get_state(), diagnostic_rng_before))
        self.assert_nested_equal(model.state_dict(), states)
        self.assertEqual([module.training for module in model.modules()], modes)
        self.assert_nested_equal([p.grad for p in model.parameters()], grads)
        protocol.run_epoch(model, train_loader, torch.device("cpu"), "fp32", optimizer)
        after_rng = protocol.rng_state(generator)
        protocol.restore_rng(rng, generator)
        protocol.run_epoch(original, train_loader, torch.device("cpu"), "fp32", original_optimizer)
        self.assert_nested_equal(model.state_dict(), original.state_dict())
        self.assert_nested_equal(optimizer.state_dict(), original_optimizer.state_dict())
        self.assert_nested_equal(protocol.rng_state(generator), after_rng)

        def fail_during_eval(*args, **kwargs):
            model.eval()
            random.random()
            np.random.random()
            torch.rand(1)
            raise RuntimeError("injected observation failure")

        before_failure = protocol.rng_state(generator)
        modes = [module.training for module in model.modules()]
        with patch.object(protocol, "run_epoch", side_effect=fail_during_eval):
            with self.assertRaisesRegex(RuntimeError, "observation failure"):
                trainer.run_loss_diagnostics(model, {"test": loader}, torch.device("cpu"), "fp32", generator)
        self.assert_nested_equal(protocol.rng_state(generator), before_failure)
        self.assertEqual([module.training for module in model.modules()], modes)

    def test_fit_diagnostics_preserve_updates_and_monitors_and_record_truthful_metadata(self):
        class TinyBNDropout(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Sequential(torch.nn.BatchNorm1d(12), torch.nn.Dropout(.2),
                                                torch.nn.Linear(12, 4))

            def forward(self, values):
                return self.head(values.mean(dim=2))

        config = copy.deepcopy(self.main_config)
        config.update(model_id="synthetic_test_only", protocol_id="synthetic_test_only", data={"fixture": True})
        config["training"].pop("min_delta", None)
        config["training"].update(seed=17, precision="fp32", batch_size=2, epochs=6, patience=2,
                                  threads=torch.get_num_threads(), loss_weights=None,
                                  early_stopping={"monitor": "validation_loss", "mode": "min", "initial_best": 100.0},
                                  checkpoint_monitor={"monitor": "validation_macro_f1", "mode": "max"})
        enabled_config = copy.deepcopy(config)
        enabled_config["epoch_loss_diagnostics"] = {
            "enabled": True, "train_eval": True, "test_split": "test", "purpose": "observation_only"}
        values = torch.randn(6, 12, 2500, generator=torch.Generator().manual_seed(107))
        targets = torch.tensor([0, 1, 2, 3, 0, 1])
        datasets = {"train": torch.utils.data.TensorDataset(values, targets),
                    "validation": torch.utils.data.TensorDataset(values[:4], targets[:4]),
                    "test": torch.utils.data.TensorDataset(values[:4] + 3, targets[:4])}
        context = ({}, {"fixture": "synthetic-only", "directory": "no-data-files",
                        "test_access_before_selection": "identifiers/provenance only"}, datasets)
        original_epoch = protocol.run_epoch

        def scripted_evaluation():
            index = 0

            def run(model, loader, device, precision, optimizer=None, **kwargs):
                nonlocal index
                metrics, y, p = original_epoch(model, loader, device, precision, optimizer, **kwargs)
                if optimizer is None and loader.dataset is datasets["validation"]:
                    metrics.update(loss=(.9, .8, .8, .85)[index], macro_f1=(.4, .6, .6, .5)[index])
                    index += 1
                elif optimizer is None and loader.dataset is datasets["test"]:
                    # Improving test loss must not extend validation-loss patience.
                    metrics["loss"] = 4.0 - index
                return metrics, y, p

            return run

        with tempfile.TemporaryDirectory(prefix="ecg_synthetic_diagnostics_") as temporary:
            outputs = [Path(temporary) / "disabled", Path(temporary) / "enabled"]
            selections = []
            with patch.object(trainer, "build_model", side_effect=lambda _: TinyBNDropout()), \
                    patch.object(trainer, "source_hashes", return_value={}):
                for selected_config, output in zip((config, enabled_config), outputs):
                    output.mkdir()
                    with patch.object(protocol, "run_epoch", side_effect=scripted_evaluation()):
                        selections.append(trainer.fit(selected_config, SimpleNamespace(resume=False), output,
                                                      torch.device("cpu"), context))
            saved = [protocol.load_checkpoint(output / "checkpoints/last.pt", "cpu") for output in outputs]
            for key in ("model", "optimizer", "rng", "best_model"):
                self.assert_nested_equal(saved[0][key], saved[1][key])
            for key in ("best_train_loss", "best_validation_loss", "bad_epochs", "best_epoch", "best_f1",
                        "best_loss", "early_stopping", "checkpoint_monitor", "training_finished"):
                self.assertEqual(saved[0]["training_state"][key], saved[1]["training_state"][key])
            for selection in selections:
                self.assertEqual((selection["epochs_completed"], selection["best_epoch"]), (4, 2))
                self.assertEqual(selection["stopping_reason"], "patience")
                self.assertEqual(selection["best_validation_loss"], .8)
                self.assertEqual(selection["selected_validation_loss"], .8)
            self.assertFalse(selections[0]["test_access"])
            self.assertNotIn("epoch_loss_diagnostics", selections[0])
            self.assertTrue(selections[1]["test_access"])
            self.assertFalse(selections[1]["test_used_for_selection"])
            self.assertFalse(selections[1]["test_used_for_early_stopping"])
            enabled_manifest = json.loads((outputs[1] / "manifest.json").read_text())
            self.assertIn("waveforms and labels evaluated each epoch", enabled_manifest["data"]["test_access_before_selection"])
            self.assertEqual(enabled_manifest["epoch_loss_diagnostics"], selections[1]["epoch_loss_diagnostics"])
            histories = []
            for output in outputs:
                with (output / "history.csv").open() as stream:
                    histories.append(list(csv.DictReader(stream)))
            self.assertEqual([float(row["test_loss"]) for row in histories[1]], [3., 2., 1., 0.])
            for plain, observed in zip(histories[0], histories[1]):
                self.assertNotIn("test_loss", plain)
                for key in ("train_loss", "validation_loss", "validation_macro_f1"):
                    self.assertEqual(plain[key], observed[key])
                self.assertTrue(math.isfinite(float(observed["train_eval_loss"])))

    def test_validation_f1_fit_restores_full_best_state_and_resumes_true_last_state(self):
        """F1 alone stops; diagnostics and later loss decreases cannot select weights."""
        class TinyBNDropout(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = torch.nn.BatchNorm1d(12)
                self.head = torch.nn.Sequential(torch.nn.Dropout(.2), torch.nn.Linear(12, 4))

            def forward(self, values):
                return self.head(self.bn(values.mean(dim=2)))

        class InjectedInterruption(RuntimeError):
            pass

        config = copy.deepcopy(self.main_config)
        config.update(model_id="synthetic_test_only", protocol_id="synthetic_test_only", data={"fixture": True},
                      epoch_loss_diagnostics={"enabled": True, "train_eval": True,
                                              "test_split": "test", "purpose": "observation_only"})
        config["training"].pop("min_delta", None)
        config["training"].update(seed=17, precision="fp32", batch_size=2, epochs=100, patience=2,
                                  threads=torch.get_num_threads(), loss_weights=None,
                                  early_stopping={"monitor": "validation_macro_f1", "mode": "max"},
                                  checkpoint_monitor={"monitor": "validation_macro_f1", "mode": "max"})
        values = torch.randn(6, 12, 2500, generator=torch.Generator().manual_seed(123))
        targets = torch.tensor([0, 1, 2, 3, 0, 1])
        datasets = {"train": torch.utils.data.TensorDataset(values, targets),
                    "validation": torch.utils.data.TensorDataset(values[:4], targets[:4]),
                    "test": torch.utils.data.TensorDataset(values[:4] + 2, targets[:4])}
        context = ({}, {"fixture": "synthetic-only", "directory": "no-data-files"}, datasets)
        original_epoch, original_save = protocol.run_epoch, protocol.save_checkpoint
        built_models = []

        def build(_):
            model = TinyBNDropout()
            built_models.append(model)
            return model

        def scripted_evaluation(offset):
            index = offset

            def run(model, loader, device, precision, optimizer=None, **kwargs):
                nonlocal index
                metrics, y, p = original_epoch(model, loader, device, precision, optimizer, **kwargs)
                if optimizer is None and loader.dataset is datasets["validation"]:
                    metrics.update(loss=(.9, .8, .7, .6)[index], macro_f1=(0., .6, .6, .5)[index])
                    index += 1
                elif optimizer is None and loader.dataset is datasets["test"]:
                    metrics["loss"] = 4.0 - index
                return metrics, y, p

            return run

        def commit_then_interrupt(path, payload):
            original_save(path, payload)
            if Path(path).name == "last.pt" and payload["training_state"]["epoch"] == 3:
                raise InjectedInterruption("synthetic interruption at one bad epoch")

        with tempfile.TemporaryDirectory(prefix="ecg_synthetic_f1_resume_") as temporary:
            outputs = [Path(temporary) / "complete", Path(temporary) / "resumed"]
            for output in outputs:
                output.mkdir()
            with patch.object(trainer, "build_model", side_effect=build), \
                    patch.object(trainer, "source_hashes", return_value={}):
                with patch.object(protocol, "run_epoch", side_effect=scripted_evaluation(0)):
                    first = trainer.fit(config, SimpleNamespace(resume=False), outputs[0], torch.device("cpu"), context)
                with patch.object(protocol, "run_epoch", side_effect=scripted_evaluation(0)), \
                        patch.object(protocol, "save_checkpoint", side_effect=commit_then_interrupt):
                    with self.assertRaisesRegex(InjectedInterruption, "one bad epoch"):
                        trainer.fit(config, SimpleNamespace(resume=False), outputs[1], torch.device("cpu"), context)
                with patch.object(protocol, "run_epoch", side_effect=scripted_evaluation(3)):
                    resumed = trainer.fit(config, SimpleNamespace(resume=True), outputs[1], torch.device("cpu"), context)
            last = [protocol.load_checkpoint(output / "checkpoints/last.pt", "cpu") for output in outputs]
            for key in ("model", "optimizer", "rng", "best_model", "run_fingerprint"):
                self.assert_nested_equal(last[0][key], last[1][key])
            for output, selection, model, saved in zip(outputs, (first, resumed), (built_models[0], built_models[2]), last):
                self.assertEqual((selection["best_epoch"], selection["epochs_completed"]), (2, 4))
                self.assertEqual(selection["stopping_reason"], "patience")
                self.assertEqual(selection["selected_validation_loss"], .8)
                self.assertEqual(selection["best_validation_macro_f1"], .6)
                self.assertTrue(selection["test_access"])
                self.assertFalse(selection["test_used_for_selection"])
                self.assertFalse(selection["test_used_for_early_stopping"])
                self.assertTrue(selection["final_model_restored_from_best"])
                self.assertEqual(selection["restore_final_best_epoch"], 2)
                self.assertEqual(selection["restore_final_best_checkpoint_sha256"],
                                 protocol.sha256(output / "checkpoints/best.pt"))
                best = protocol.load_checkpoint(output / "checkpoints/best.pt", "cpu")
                self.assert_nested_equal(best["model"], model.state_dict())
                self.assert_nested_equal(best["model"], saved["best_model"])
                self.assertTrue(all(not module.training for module in model.modules()))
                # Complete BatchNorm buffers and weights really reverted to epoch 2;
                # last.pt still contains epoch 4 and remains valid for recovery.
                self.assertEqual(int(best["model"]["bn.num_batches_tracked"]), 6)
                self.assertEqual(int(saved["model"]["bn.num_batches_tracked"]), 12)
                self.assertFalse(torch.equal(best["model"]["head.1.weight"], saved["model"]["head.1.weight"]))
                history = saved["training_state"]["history"]
                self.assertEqual([row["best_f1"] for row in history], [0., .6, .6, .6])
                self.assertEqual([row["best_validation_macro_f1"] for row in history], [0., .6, .6, .6])
                self.assertEqual([row["best_epoch"] for row in history], [1, 2, 2, 2])
                self.assertEqual([row["bad_epochs"] for row in history], [0, 0, 1, 2])
                self.assertEqual([row["test_loss"] for row in history], [3., 2., 1., 0.])
                self.assertTrue(all(math.isfinite(row["train_eval_loss"]) for row in history))
                progress = json.loads((output / "progress.json").read_text())
                self.assertEqual((progress["status"], progress["epoch"], progress["best_epoch"], progress["bad_epochs"]),
                                 ("completed", 4, 2, 2))
                self.assertTrue(progress["final_model_restored_from_best"])

    def test_interrupted_checkpoint_resume_matches_uninterrupted_training(self):
        """Exercise the real fit loop on five synthetic ECG-shaped records.

        Scores .40/.45/.45 give best epoch 2 but flat training loss stops epoch 3
        with patience2. Improving validation and lower loss at the tied-F1 epoch
        must not alter the training-loss counter or replace the earlier best.
        An interruption immediately after last.pt commits is resumed after a
        deliberately extra history row; parameters, optimizer and RNG must match.
        """
        class TinyDropout(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Sequential(torch.nn.Linear(12, 8), torch.nn.GELU(),
                                                torch.nn.Dropout(.2), torch.nn.Linear(8, 4))

            def forward(self, values):
                return self.head(values.mean(dim=2))

        class InjectedInterruption(RuntimeError):
            pass

        config = copy.deepcopy(self.main_config)
        config.update(model_id="synthetic_test_only", protocol_id="synthetic_test_only", data={"fixture": True})
        config["training"].pop("min_delta", None)
        config["training"].update(seed=17, precision="fp32", batch_size=2, epochs=6,
                                  patience=2, threads=torch.get_num_threads(),
                                  early_stopping={"monitor": "train_loss", "mode": "min"},
                                  checkpoint_monitor={"monitor": "validation_macro_f1", "mode": "max"})
        data_rng = torch.Generator().manual_seed(97)
        inputs = torch.randn(5, 12, 2500, generator=data_rng)
        targets = torch.tensor([0, 1, 2, 3, 1])
        datasets = {"train": torch.utils.data.TensorDataset(inputs, targets),
                    "validation": torch.utils.data.TensorDataset(inputs[:4], targets[:4])}
        context = ({}, {"fixture": "synthetic-only", "directory": "no-data-files"}, datasets)
        original_epoch, original_save = protocol.run_epoch, protocol.save_checkpoint
        original_training_epoch = trainer.training_epoch

        def scripted_training(*args, **kwargs):
            metrics, y, probabilities = original_training_epoch(*args, **kwargs)
            metrics["loss"] = 1.0
            return metrics, y, probabilities

        def scripted_validation(offset):
            index = offset

            def evaluate(*args, **kwargs):
                nonlocal index
                metrics, y, probabilities = original_epoch(*args, **kwargs)
                metrics["macro_f1"] = (.40, .45, .45)[index]
                metrics["loss"] = (.9, 1.1, .8)[index]
                index += 1
                return metrics, y, probabilities

            return evaluate

        def commit_then_interrupt(path, payload):
            original_save(path, payload)
            if Path(path).name == "last.pt" and payload["training_state"]["epoch"] == 1:
                raise InjectedInterruption("synthetic interruption after atomic checkpoint commit")

        with tempfile.TemporaryDirectory(prefix="ecg_synthetic_resume_") as temporary:
            complete, interrupted = Path(temporary) / "complete", Path(temporary) / "interrupted"
            complete.mkdir()
            interrupted.mkdir()
            with patch.object(trainer, "build_model", side_effect=lambda _: TinyDropout()), \
                    patch.object(trainer, "source_hashes", return_value={}), \
                    patch.object(trainer, "training_epoch", side_effect=scripted_training):
                with patch.object(protocol, "run_epoch", side_effect=scripted_validation(0)):
                    complete_selection = trainer.fit(config, SimpleNamespace(resume=False), complete,
                                                     torch.device("cpu"), context)
                with patch.object(protocol, "run_epoch", side_effect=scripted_validation(0)), \
                        patch.object(protocol, "save_checkpoint", side_effect=commit_then_interrupt):
                    with self.assertRaisesRegex(InjectedInterruption, "after atomic checkpoint"):
                        trainer.fit(config, SimpleNamespace(resume=False), interrupted, torch.device("cpu"), context)

                history_path = interrupted / "history.csv"
                with history_path.open("a") as handle:
                    handle.write(history_path.read_text().splitlines()[-1] + "\n")

                environment_path = interrupted / "environment.json"
                original_environment = environment_path.read_text()
                changed = json.loads(original_environment)
                changed["torch"] = "intentionally_changed_for_negative_test"
                environment_path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, "Resume environment changed: torch"):
                    trainer.fit(config, SimpleNamespace(resume=True), interrupted, torch.device("cpu"), context)
                environment_path.write_text(original_environment)

                with patch.object(protocol, "run_epoch", side_effect=scripted_validation(1)):
                    resumed_selection = trainer.fit(config, SimpleNamespace(resume=True), interrupted,
                                                    torch.device("cpu"), context)

            for selection in (complete_selection, resumed_selection):
                self.assertEqual(selection["best_epoch"], 2)
                self.assertEqual(selection["epochs_completed"], 3)
                self.assertEqual(selection["stopping_reason"], "patience")
                self.assertEqual(selection["best_validation_macro_f1"], .45)
                self.assertEqual(selection["selected_validation_loss"], 1.1)
                self.assertEqual(selection["best_train_loss"], 1.0)
                self.assertEqual(selection["early_stopping"], {"monitor": "train_loss", "mode": "min"})
                self.assertEqual(selection["selection_metric"], "validation_macro_f1")
            self.assertTrue(list(interrupted.glob("history.csv.before_resume.*")))
            with history_path.open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 3)
            uninterrupted_state = protocol.load_checkpoint(complete / "checkpoints/last.pt", "cpu")
            resumed_state = protocol.load_checkpoint(interrupted / "checkpoints/last.pt", "cpu")
            for key in ("model", "optimizer", "rng", "best_model", "run_fingerprint"):
                with self.subTest(saved_state=key):
                    self.assert_nested_equal(uninterrupted_state[key], resumed_state[key])
            for key in ("best_train_loss", "bad_epochs", "best_epoch", "best_f1", "best_loss",
                        "early_stopping", "checkpoint_monitor", "training_finished"):
                self.assertEqual(uninterrupted_state["training_state"][key], resumed_state["training_state"][key])
            for history in (uninterrupted_state["training_state"]["history"], resumed_state["training_state"]["history"]):
                self.assertEqual([row["validation_macro_f1"] for row in history], [.40, .45, .45])


if __name__ == "__main__":
    unittest.main(verbosity=2)
