"""Synthetic contracts for controlled V2 ablations; no ECG data are read.

Run through ``bash tests/validate.slurm test_main_v2_ablation.py`` in the
allocated reference environment. Runtime checks require ECG_TORCH_TESTS=1;
the existing wrapper records commands, resources, environment and source hashes.
"""

import ast
import os
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
ENABLED = os.environ.get("ECG_TORCH_TESTS") == "1"
VARIANTS = ("none", "no_positional", "no_cnn_fusion", "no_transformer_fusion")
REMOVED = {"none": None, "no_positional": "posenc",
           "no_cnn_fusion": "cnn_fusion", "no_transformer_fusion": "transformer_encoder"}
COUNTS = {"none": 3250853, "no_positional": 3250852,
          "no_cnn_fusion": 2774917, "no_transformer_fusion": 620709}


class AblationStructure(unittest.TestCase):
    def test_adapter_inherits_frozen_model_and_only_overrides_required_methods(self):
        source = ROOT / "model/architectures/main_model_v2_ablation.py"
        tree = ast.parse(source.read_text())
        definition = next(node for node in tree.body
                          if isinstance(node, ast.ClassDef) and node.name == "MainModelV2Ablation")
        self.assertEqual([ast.unparse(base) for base in definition.bases], ["MainModelV2Search"])
        self.assertEqual([node.name for node in definition.body
                          if isinstance(node, ast.FunctionDef)], ["__init__", "encode_tokens"])


@unittest.skipUnless(ENABLED, "set ECG_TORCH_TESTS=1 in an allocated compute environment")
class MainModelV2AblationContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT))
        global torch, reference, adapter
        import torch
        from model.architectures import main_model_v2_search as reference
        from model.architectures import main_model_v2_ablation as adapter

        cls.device = torch.device(os.environ.get("ECG_TEST_DEVICE", "cpu"))
        if cls.device.type not in ("cpu", "cuda"):
            raise ValueError("ECG_TEST_DEVICE must be cpu or cuda")
        if cls.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; no silent fallback")
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(int(os.environ.get("ECG_TEST_THREADS", "1")))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)
        if str(ROOT) in sys.path:
            sys.path.remove(str(ROOT))

    def assert_state_equal(self, actual, expected):
        self.assertEqual(list(actual.state_dict()), list(expected.state_dict()))
        for name, tensor in actual.state_dict().items():
            with self.subTest(tensor=name):
                self.assertTrue(torch.equal(tensor, expected.state_dict()[name]))

    def test_none_is_exact_complete_model_in_train_and_eval(self):
        values = torch.randn(2, 12, 2500, generator=torch.Generator().manual_seed(301))
        for seed in (42, 44):
            with self.subTest(seed=seed):
                torch.manual_seed(seed)
                complete = reference.build_model()
                expected_rng = torch.get_rng_state().clone()
                torch.manual_seed(seed)
                candidate = adapter.build_model(ablation="none")
                self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
                self.assert_state_equal(candidate, complete)
                for training in (False, True):
                    complete.train(training)
                    candidate.train(training)
                    torch.manual_seed(seed + 100)
                    before = torch.get_rng_state().clone()
                    with torch.no_grad():
                        expected = complete(values)
                    after = torch.get_rng_state().clone()
                    torch.set_rng_state(before)
                    with torch.no_grad():
                        actual = candidate(values)
                    self.assertTrue(torch.equal(actual, expected), (seed, training))
                    self.assertTrue(torch.equal(after, torch.get_rng_state()))
                    self.assert_state_equal(candidate, complete)

    def test_each_ablation_preserves_retained_initialization_and_rng(self):
        for seed in (42, 44):
            torch.manual_seed(seed)
            complete = reference.build_model()
            expected_rng = torch.get_rng_state().clone()
            for variant in VARIANTS:
                with self.subTest(seed=seed, ablation=variant):
                    torch.manual_seed(seed)
                    candidate = adapter.build_model(ablation=variant)
                    self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
                    prefix = REMOVED[variant]
                    expected = {name: value for name, value in complete.state_dict().items()
                                if prefix is None or not name.startswith(prefix + ".")}
                    actual = candidate.state_dict()
                    self.assertEqual(list(actual), list(expected))
                    for name, value in actual.items():
                        self.assertTrue(torch.equal(value, expected[name]), (variant, name))
                    self.assertEqual(sum(p.numel() for p in candidate.parameters()), COUNTS[variant])
                    self.assertTrue(torch.equal(candidate.attn_mask, complete.attn_mask))
                    if prefix:
                        self.assertIsInstance(getattr(candidate, prefix), torch.nn.Identity)
                        self.assertFalse(any(name.startswith(prefix + ".")
                                             for name, _ in candidate.named_parameters()))

    def test_module_bypass_matches_manual_reference_and_preserves_shapes(self):
        values = torch.randn(2, 12, 2500, generator=torch.Generator().manual_seed(302))
        for variant in VARIANTS:
            with self.subTest(ablation=variant):
                torch.manual_seed(44)
                complete = reference.build_model().eval()
                torch.manual_seed(44)
                candidate = adapter.build_model(ablation=variant).eval()
                calls = {name: 0 for name in ("posenc", "cnn_fusion", "transformer_encoder")}

                def hook_for(name):
                    def record(_module, _inputs, _output):
                        calls[name] += 1
                    return record

                handles = [getattr(candidate, name).register_forward_hook(hook_for(name)) for name in calls]
                try:
                    with torch.no_grad():
                        patches = complete.encode_patches(values)
                        positioned = patches if variant == "no_positional" else complete.position_patches(patches)
                        fused = positioned if variant == "no_cnn_fusion" else complete.fuse_patches(positioned)
                        tokens = (torch.cat([complete.cls.expand(2, -1, -1), fused], dim=1)
                                  if variant == "no_transformer_fusion" else complete.encode_tokens(fused))
                        expected = complete.head(torch.cat([tokens[:, 0], tokens[:, 1:].amax(dim=1)], dim=1))
                        actual = candidate(values)
                    self.assertEqual(tuple(tokens.shape), (2, 101, 256))
                    self.assertEqual(tuple(actual.shape), (2, 4))
                    self.assertTrue(torch.equal(actual, expected), variant)
                    self.assertEqual(calls, {"posenc": 1, "cnn_fusion": 1,
                                             "transformer_encoder": int(variant != "no_transformer_fusion")})
                    with torch.no_grad():
                        self.assertTrue(torch.equal(candidate.forward_features(values), tokens))
                finally:
                    for handle in handles:
                        handle.remove()

    def test_all_retained_parameters_have_finite_gradients(self):
        for variant in VARIANTS:
            with self.subTest(ablation=variant):
                torch.manual_seed(44)
                candidate = adapter.build_model(ablation=variant).to(self.device).train()
                values = torch.randn(2, 12, 2500, device=self.device, requires_grad=True)
                logits = candidate(values)
                self.assertEqual(tuple(logits.shape), (2, 4))
                loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 3], device=self.device))
                self.assertTrue(bool(torch.isfinite(loss)))
                loss.backward()
                for name, parameter in candidate.named_parameters():
                    self.assertIsNotNone(parameter.grad, (variant, name))
                    self.assertTrue(bool(torch.isfinite(parameter.grad).all()), (variant, name))
                self.assertGreater(float(values.grad.abs().sum()), 0)
                self.assertTrue(bool(torch.isfinite(values.grad).all()))
                self.assertGreater(float(candidate.cls.grad.abs().sum()), 0)
                removed = REMOVED[variant]
                if removed:
                    self.assertEqual(list(getattr(candidate, removed).parameters()), [])

    def test_no_transformer_cls_is_trainable_but_sample_independent(self):
        candidate = adapter.build_model(ablation="no_transformer_fusion").eval()
        values = torch.randn(2, 12, 2500, generator=torch.Generator().manual_seed(303))
        with torch.no_grad():
            tokens = candidate.forward_features(values)
        self.assertTrue(candidate.cls.requires_grad)
        self.assertTrue(torch.equal(tokens[:, :1], candidate.cls.expand(2, -1, -1)))
        self.assertGreater(float((tokens[0, 1:].amax(0) - tokens[1, 1:].amax(0)).abs().sum()), 0)
        self.assertEqual(candidate.head[1].in_features, 512)
        with self.assertRaises(ValueError):
            candidate.encode_tokens(torch.zeros(2, 99, 256))

    def test_factory_passes_search_settings_and_rejects_invalid_ablation_without_rng(self):
        for variant in VARIANTS:
            candidate = adapter.build_model(ablation=variant, dropout=0.2, feedforward=512, window_patches=5)
            self.assertEqual(candidate.head[3].p, 0.2)
            self.assertEqual(candidate.window, 5)
            if variant != "no_transformer_fusion":
                self.assertEqual(candidate.transformer_encoder.layers[0].linear1.out_features, 512)
                self.assertEqual(candidate.transformer_encoder.layers[0].self_attn.dropout, 0.2)
        for invalid in (None, True, 0, [], "both", "NO_POSITIONAL"):
            before = torch.get_rng_state().clone()
            with self.assertRaises(ValueError):
                adapter.build_model(ablation=invalid)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
