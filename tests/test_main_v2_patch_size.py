"""Synthetic patch-size controls; no ECG data, checkpoints, or training jobs.

Use the existing logged CPU wrapper in an allocated environment:
    bash tests/validate.slurm test_main_v2_patch_size.py
The wrapper records resource limits, environment, source hashes and exit status.
Ordinary discovery skips runtime tests and does not import PyTorch.
"""

import math
import os
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
ENABLED = os.environ.get("ECG_TORCH_TESTS") == "1"


@unittest.skipUnless(ENABLED, "set ECG_TORCH_TESTS=1 in an allocated compute environment")
class MainModelV2PatchSizeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT))
        global torch, reference, variant
        import torch
        from model.architectures import main_model_v2_search as reference
        from model.architectures import main_model_v2_patch_size as variant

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

    def setUp(self):
        torch.manual_seed(44)

    def model(self):
        return variant.build_model(patch_points=5).to(self.device)

    def test_25_points_preserve_reference_initialization_and_train_eval_outputs(self):
        """CPU exact parity includes RNG consumption and BatchNorm running state."""
        values = torch.randn(2, 12, 2500, generator=torch.Generator().manual_seed(314))
        torch.manual_seed(44)
        original = reference.build_model(window_patches=2, dropout=0.3, feedforward=2048)
        original_rng = torch.get_rng_state().clone()
        torch.manual_seed(44)
        candidate = variant.build_model(patch_points=25, window_patches=2,
                                        dropout=0.3, feedforward=2048)
        self.assertTrue(torch.equal(torch.get_rng_state(), original_rng))
        self.assertEqual(list(candidate.state_dict()), list(original.state_dict()))
        self.assertTrue(torch.equal(candidate.attn_mask, original.attn_mask))
        for training in (False, True):
            original.train(training)
            candidate.train(training)
            for name, value in candidate.state_dict().items():
                self.assertTrue(torch.equal(value, original.state_dict()[name]), name)
            torch.manual_seed(1044)
            forward_rng = torch.get_rng_state().clone()
            with torch.no_grad():
                expected = original(values)
            expected_rng = torch.get_rng_state().clone()
            torch.set_rng_state(forward_rng)
            with torch.no_grad():
                actual = candidate(values)
            self.assertTrue(torch.equal(actual, expected), training)
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
            for name, value in candidate.state_dict().items():
                self.assertTrue(torch.equal(value, original.state_dict()[name]), name)

    def test_5_point_encoder_equals_500_explicit_disjoint_projections(self):
        model = self.model().eval()
        values = torch.randn(2, 12, 2500, device=self.device)
        explicit = values.reshape(2, 12, 500, 5).permute(0, 2, 1, 3).reshape(2, 500, 60)
        with torch.no_grad():
            projected = torch.nn.functional.linear(explicit, model.patch_conv.weight.reshape(256, 60))
            expected = torch.nn.functional.gelu(torch.nn.functional.layer_norm(
                projected, (256,), model.patch_norm.weight, model.patch_norm.bias,
                model.patch_norm.eps))
            actual = model.encode_patches(values)
        self.assertEqual(tuple(actual.shape), (2, 500, 256))
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        self.assertEqual(model.patch_conv.kernel_size, (5,))
        self.assertEqual(model.patch_conv.stride, (5,))
        self.assertEqual(model.patch_conv.padding, (0,))

    def test_5_point_encoding_and_positions_preserve_patch_and_sample_independence(self):
        model = self.model()
        values = torch.randn(2, 12, 2500, device=self.device)
        for training in (True, False):
            model.train(training)
            with torch.no_grad():
                baseline = model.position_patches(model.encode_patches(values))
                for index in (0, 249, 499):
                    changed = values.clone()
                    changed[0, :, 5 * index:5 * (index + 1)] += torch.randn(
                        12, 5, device=self.device) * 3
                    actual = model.position_patches(model.encode_patches(changed))
                    unaffected = torch.ones(500, dtype=torch.bool, device=self.device)
                    unaffected[index] = False
                    torch.testing.assert_close(actual[0, unaffected], baseline[0, unaffected],
                                               rtol=0, atol=0)
                    torch.testing.assert_close(actual[1], baseline[1], rtol=0, atol=0)
                    self.assertGreater(float((actual[0, index] - baseline[0, index]).abs().max()),
                                       1e-4)
        model.train()
        values.requires_grad_(True)
        encoded = model.encode_patches(values)
        for index in (0, 249, 499):
            gradient, = torch.autograd.grad(encoded[0, index, 0], values, retain_graph=True)
            inside = torch.zeros_like(gradient, dtype=torch.bool)
            inside[0, :, 5 * index:5 * (index + 1)] = True
            self.assertEqual(int(torch.count_nonzero(gradient[~inside])), 0)
            support = gradient[0, :, 5 * index:5 * (index + 1)].abs().sum(dim=0)
            self.assertTrue(bool((support > 0).all()))

    def test_dynamic_mask_positions_and_two_layer_window_locality(self):
        model = self.model().eval()
        expected_mask = torch.ones(501, 501, dtype=torch.bool, device=self.device)
        expected_mask[0] = False
        for start in range(1, 501, 2):
            expected_mask[start:start + 2, start:start + 2] = False
        self.assertTrue(torch.equal(model.attn_mask, expected_mask))
        self.assertNotIn("attn_mask", model.state_dict())
        self.assertEqual(len(model.transformer_encoder.layers), 2)
        self.assertEqual(tuple(model.posenc.pe.shape), (1, 500, 256))
        positions = torch.arange(500, dtype=torch.float32)[:, None]
        frequencies = torch.exp(torch.arange(0, 256, 2, dtype=torch.float32)
                                * (-math.log(10000.0) / 256))
        expected_pe = torch.empty(500, 256)
        expected_pe[:, 0::2] = torch.sin(positions * frequencies)
        expected_pe[:, 1::2] = torch.cos(positions * frequencies)
        torch.testing.assert_close(model.posenc.pe[0], expected_pe.to(self.device),
                                   rtol=0, atol=0)
        tokens = torch.randn(1, 500, 256, device=self.device)
        changed = tokens.clone()
        changed[:, 2:] += torch.randn_like(changed[:, 2:]) * 3
        with torch.no_grad():
            expected = model.encode_tokens(tokens)
            actual = model.encode_tokens(changed)
        self.assertEqual(tuple(actual.shape), (1, 501, 256))
        torch.testing.assert_close(actual[:, 1:3], expected[:, 1:3], rtol=1e-5, atol=1e-6)
        self.assertGreater(float((actual[:, 0] - expected[:, 0]).abs().max()), 1e-4)

    def test_full_500_token_model_applies_pe_once_and_has_finite_training_gradients(self):
        model = self.model().train()
        self.assertEqual(model.cnn_fusion[0].kernel_size, (7,))
        self.assertEqual(model.cnn_fusion[0].stride, (1,))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 3_189_413)
        self.assertEqual(model.head[3].p, 0.3)
        for layer in model.transformer_encoder.layers:
            self.assertEqual(layer.self_attn.num_heads, 4)
            self.assertEqual(layer.linear1.out_features, 2048)
        values = torch.randn(2, 12, 2500, device=self.device, requires_grad=True)
        recorded = {"pe_calls": 0}

        def save_position(_module, _inputs, output):
            recorded["pe_calls"] += 1
            recorded["positioned"] = output.detach().clone()

        def save_fusion_input(_module, inputs):
            recorded["fusion_input"] = inputs[0].detach().clone()

        def save_encoder_output(_module, _inputs, output):
            recorded["encoded"] = output.detach().clone()

        def save_head_input(_module, inputs):
            recorded["pooled"] = inputs[0].detach().clone()

        handles = [model.posenc.register_forward_hook(save_position),
                   model.cnn_fusion[0].register_forward_pre_hook(save_fusion_input),
                   model.transformer_encoder.register_forward_hook(save_encoder_output),
                   model.head.register_forward_pre_hook(save_head_input)]
        try:
            logits = model(values)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(recorded["pe_calls"], 1)
        torch.testing.assert_close(recorded["fusion_input"], recorded["positioned"].transpose(1, 2),
                                   rtol=0, atol=0)
        encoded = recorded["encoded"]
        self.assertEqual(tuple(encoded.shape), (2, 501, 256))
        torch.testing.assert_close(recorded["pooled"],
                                   torch.cat((encoded[:, 0], encoded[:, 1:].amax(dim=1)), dim=1),
                                   rtol=0, atol=0)
        self.assertEqual(tuple(logits.shape), (2, 4))
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 3], device=self.device))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
        self.assertTrue(bool(torch.isfinite(values.grad).all()))
        self.assertGreater(float(values.grad.abs().sum()), 0)

    def test_invalid_patch_size_and_fixed_input_contract_fail_explicitly(self):
        for patch_points in (0, 1, 10, 26, 2500, True, 5.0, "5"):
            with self.subTest(patch_points=patch_points):
                rng = torch.get_rng_state().clone()
                with self.assertRaises(ValueError):
                    variant.build_model(patch_points=patch_points)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        model = self.model()
        for shape in ((1, 12, 2499), (1, 12, 2501), (1, 11, 2500)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                model.encode_patches(torch.zeros(shape, device=self.device))
        for method in (model.position_patches, model.fuse_patches, model.encode_tokens):
            with self.subTest(method=method.__name__), self.assertRaises(ValueError):
                method(torch.zeros(1, 100, 256, device=self.device))


if __name__ == "__main__":
    unittest.main()
