"""Search-adapter contracts; synthetic fixtures only, with no ECG artifacts.

Runtime tests follow the existing ECG_TORCH_TESTS opt-in. In an allocated
environment, use `bash tests/validate.slurm test_main_v2_search.py` to retain
resource, command, environment, source-hash and result logs. Default equivalence
uses CPU for exact tensor/RNG comparisons; varied-config forwards/gradients use
ECG_TEST_DEVICE=cpu|cuda. Ordinary discovery does not import PyTorch.
"""

import ast
import os
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
ENABLED = os.environ.get("ECG_TORCH_TESTS") == "1"


class SearchAdapterStructure(unittest.TestCase):
    def test_computation_methods_are_inherited(self):
        tree = ast.parse((ROOT / "model/architectures/main_model_v2_search.py").read_text())
        definition = next(node for node in tree.body
                          if isinstance(node, ast.ClassDef) and node.name == "MainModelV2Search")
        self.assertEqual([ast.unparse(base) for base in definition.bases], ["MainModelV2"])
        self.assertEqual([node.name for node in definition.body
                          if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))], ["__init__"])


@unittest.skipUnless(ENABLED, "set ECG_TORCH_TESTS=1 in an allocated compute environment")
class MainModelV2SearchContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT))
        global torch, base, adapter
        import torch
        from model.architectures import main_model_v2 as base
        from model.architectures import main_model_v2_search as adapter

        cls.device = torch.device(os.environ.get("ECG_TEST_DEVICE", "cpu"))
        if cls.device.type not in ("cpu", "cuda"):
            raise ValueError("ECG_TEST_DEVICE must be cpu or cuda")
        if cls.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA tests requested but CUDA unavailable; no silent fallback")
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(int(os.environ.get("ECG_TEST_THREADS", "1")))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)
        if str(ROOT) in sys.path:
            sys.path.remove(str(ROOT))

    def assert_state_equal(self, actual, expected):
        self.assertEqual(list(actual.state_dict()), list(expected.state_dict()))
        for name, value in actual.state_dict().items():
            with self.subTest(tensor=name):
                self.assertTrue(torch.equal(value, expected.state_dict()[name]))
        self.assertTrue(torch.equal(actual.attn_mask, expected.attn_mask))

    def test_defaults_preserve_initial_tensors_rng_and_eval_train_logits(self):
        values = torch.randn(2, 12, 2500, generator=torch.Generator().manual_seed(314))
        for seed in (42, 43, 44):
            with self.subTest(seed=seed):
                torch.manual_seed(seed)
                reference = base.build_model(window_patches=2)
                reference_rng = torch.get_rng_state().clone()
                torch.manual_seed(seed)
                candidate = adapter.build_model()
                self.assertTrue(torch.equal(torch.get_rng_state(), reference_rng))
                self.assert_state_equal(candidate, reference)
                for training in (False, True):
                    reference.train(training)
                    candidate.train(training)
                    torch.manual_seed(seed + 1000)
                    forward_rng = torch.get_rng_state().clone()
                    with torch.no_grad():
                        expected = reference(values)
                    after_reference = torch.get_rng_state().clone()
                    torch.set_rng_state(forward_rng)
                    with torch.no_grad():
                        actual = candidate(values)
                    self.assertTrue(torch.equal(actual, expected), (seed, training))
                    self.assertTrue(torch.equal(torch.get_rng_state(), after_reference))
                    # Includes BatchNorm running state changed by training-mode forward.
                    self.assert_state_equal(candidate, reference)

    def test_varied_ffn_dropout_shapes_and_finite_gradients(self):
        torch.manual_seed(313)
        default_count = sum(parameter.numel() for parameter in base.build_model().parameters())
        for dropout, width in ((0.1, 512), (0.2, 1024), (0.4, 2048)):
            with self.subTest(dropout=dropout, feedforward=width):
                model = adapter.build_model(window_patches=2, dropout=dropout,
                                            feedforward=width).to(self.device).train()
                self.assertEqual(len(model.transformer_encoder.layers), 2)
                self.assertEqual(sum(parameter.numel() for parameter in model.parameters()),
                                 default_count + 2 * (width - 2048) * (2 * 256 + 1))
                for layer in model.transformer_encoder.layers:
                    self.assertEqual(tuple(layer.linear1.weight.shape), (width, 256))
                    self.assertEqual(tuple(layer.linear2.weight.shape), (256, width))
                    self.assertEqual(layer.self_attn.num_heads, 4)
                    self.assertEqual(layer.self_attn.dropout, dropout)
                    for name in ("dropout", "dropout1", "dropout2"):
                        self.assertEqual(getattr(layer, name).p, dropout)
                self.assertEqual(model.head[3].p, dropout)
                values = torch.randn(2, 12, 2500, device=self.device, requires_grad=True)
                logits = model(values)
                self.assertEqual(tuple(logits.shape), (2, 4))
                self.assertTrue(bool(torch.isfinite(logits).all()))
                loss = torch.nn.functional.cross_entropy(
                    logits, torch.tensor([0, 3], device=self.device))
                loss.backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
                self.assertTrue(bool(torch.isfinite(values.grad).all()))
                self.assertGreater(float(values.grad.abs().sum()), 0)

    def test_w2_mask_and_one_way_encoder_locality_survive_parameterization(self):
        torch.manual_seed(514)
        model = adapter.build_model(dropout=0.4, feedforward=512).to(self.device).eval()
        mask = torch.ones(101, 101, dtype=torch.bool, device=self.device)
        mask[0] = False
        for first in range(1, 101, 2):
            mask[first:first + 2, first:first + 2] = False
        self.assertTrue(torch.equal(model.attn_mask, mask))
        self.assertNotIn("attn_mask", model.state_dict())
        tokens = torch.randn(2, 100, 256, device=self.device)
        changed = tokens.clone()
        changed[:, 2:] += torch.randn_like(changed[:, 2:]) * 3
        with torch.no_grad():
            expected = model.encode_tokens(tokens)
            actual = model.encode_tokens(changed)
        # This isolation concerns Transformer inputs, after CNN/SE fusion.
        torch.testing.assert_close(actual[:, 1:3], expected[:, 1:3], rtol=1e-5, atol=1e-6)
        self.assertGreater(float((actual[:, 0] - expected[:, 0]).abs().max()), 1e-4)

    def test_invalid_parameters_fail_before_consuming_rng(self):
        invalid = ([{"dropout": value} for value in (-0.1, 1, float("nan"), True, "0.3")]
                   + [{"feedforward": value} for value in (0, -1, 512.5, True, "512")]
                   + [{"window_patches": value} for value in (3, True, "invalid")])
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                before = torch.get_rng_state().clone()
                with self.assertRaises(ValueError):
                    adapter.build_model(**kwargs)
                self.assertTrue(torch.equal(torch.get_rng_state(), before))


if __name__ == "__main__":
    unittest.main()
