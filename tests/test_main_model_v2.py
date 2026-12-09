"""Opt-in synthetic contracts for independent patch encoding and V2 fusion.

No ECG data, checkpoints, or training runs are read. Enable in the allocated
verification environment with ECG_TORCH_TESTS=1, ECG_TEST_DEVICE=cpu|cuda, and
ECG_TEST_THREADS=1, then run unittest discovery for this file. The caller must
record its command, environment, source hashes, and exit status in the existing
verification log. Ordinary metadata-only discovery does not import PyTorch.
"""
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ENABLED = os.environ.get("ECG_TORCH_TESTS") == "1"


@unittest.skipUnless(ENABLED, "set ECG_TORCH_TESTS=1 in an allocated compute environment")
class MainModelV2Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT))
        global torch, functional, definition
        import torch
        import torch.nn.functional as functional
        from model.architectures import main_model_v2 as definition

        cls.device = torch.device(os.environ.get("ECG_TEST_DEVICE", "cpu"))
        if cls.device.type not in ("cpu", "cuda"):
            raise ValueError("ECG_TEST_DEVICE must be cpu or cuda")
        if cls.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA tests requested but CUDA is unavailable; no silent fallback")
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(int(os.environ.get("ECG_TEST_THREADS", "1")))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)
        if str(ROOT) in sys.path:
            sys.path.remove(str(ROOT))

    def setUp(self):
        torch.manual_seed(913)

    def model(self):
        return definition.build_model(window_patches=2).to(self.device)

    def inputs(self):
        return torch.randn(2, 12, 2500, device=self.device)

    def test_encoding_equals_shared_projection_of_explicit_disjoint_patches(self):
        """All 100 positions, including both endpoints, use exactly 12 x 25 inputs."""
        model = self.model().eval()
        values = self.inputs()
        explicit = values.reshape(2, 12, 100, 25).permute(0, 2, 1, 3).reshape(2, 100, 300)
        with torch.no_grad():
            projected = functional.linear(explicit, model.patch_conv.weight.reshape(256, 300),
                                          model.patch_conv.bias)
            expected = functional.gelu(functional.layer_norm(
                projected, (256,), model.patch_norm.weight, model.patch_norm.bias,
                model.patch_norm.eps))
            actual = model.encode_patches(values)
        self.assertEqual(tuple(actual.shape), (2, 100, 256))
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)

    def test_patch_and_sample_independence_before_and_after_positions(self):
        """Training normalization must not leak another patch or another sample."""
        model = self.model()
        values = self.inputs()
        for training in (True, False):
            model.train(training)
            with torch.no_grad():
                baseline = model.encode_patches(values)
                positioned_baseline = model.position_patches(baseline)
                for index in (0, 49, 99):
                    with self.subTest(training=training, changed_patch=index):
                        changed = values.clone()
                        changed[0, :, 25 * index:25 * (index + 1)] += torch.randn(
                            12, 25, device=self.device) * 3
                        encoded = model.encode_patches(changed)
                        positioned = model.position_patches(encoded)
                        unaffected = torch.ones(100, dtype=torch.bool, device=self.device)
                        unaffected[index] = False
                        for actual, expected in ((encoded, baseline),
                                                 (positioned, positioned_baseline)):
                            torch.testing.assert_close(actual[0, unaffected], expected[0, unaffected],
                                                       rtol=0, atol=0)
                            torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
                            self.assertGreater(float((actual[0, index] - expected[0, index]).abs().max()),
                                               1e-4)

    def test_patch_gradient_support_covers_only_its_25_raw_timepoints(self):
        """Detect overlap, padding, skipped endpoints, and batch-coupled normalization."""
        model = self.model().train()
        values = self.inputs().requires_grad_(True)
        encoded = model.encode_patches(values)
        for index in (0, 50, 99):
            with self.subTest(patch=index):
                gradient, = torch.autograd.grad(encoded[0, index, 0], values, retain_graph=True)
                inside = torch.zeros_like(gradient, dtype=torch.bool)
                inside[0, :, 25 * index:25 * (index + 1)] = True
                self.assertEqual(int(torch.count_nonzero(gradient[~inside])), 0)
                support_per_timepoint = gradient[0, :, 25 * index:25 * (index + 1)].abs().sum(dim=0)
                self.assertTrue(bool((support_per_timepoint > 0).all()))

    def test_positions_distinguish_identical_patches_and_start_at_zero(self):
        model = self.model().eval()
        values = torch.randn(2, 12, 25, device=self.device).repeat(1, 1, 100)
        with torch.no_grad():
            encoded = model.encode_patches(values)
            positioned = model.position_patches(encoded)
        torch.testing.assert_close(encoded, encoded[:, :1].expand_as(encoded), rtol=0, atol=0)
        # The fixed buffer is constructed on CPU before the model moves device.
        # Match that numerical precision rather than compare CPU/CUDA trig kernels.
        positions = torch.arange(100, dtype=torch.float32)[:, None]
        frequencies = torch.exp(torch.arange(0, 256, 2, dtype=torch.float32)
                                * (-math.log(10000.0) / 256))
        expected = torch.empty(100, 256)
        expected[:, 0::2] = torch.sin(positions * frequencies)
        expected[:, 1::2] = torch.cos(positions * frequencies)
        torch.testing.assert_close(positioned, encoded + model.posenc.scale * expected.to(self.device)[None],
                                   rtol=1e-5, atol=1e-6)
        self.assertGreater(float((positioned[:, 0] - positioned[:, 99]).abs().max()), 0.1)

    def test_positions_are_applied_once_before_neighbor_convolution(self):
        model = self.model().eval()
        values = self.inputs()
        with torch.no_grad():
            positioned = model.position_patches(model.encode_patches(values))
            fused = model.fuse_patches(positioned)
        recorded = {"position_calls": 0}

        def count_positions(_module, _inputs, _output):
            recorded["position_calls"] += 1

        def save_fusion_input(_module, inputs):
            recorded["fusion_input"] = inputs[0].detach().clone()

        def save_transformer_input(_module, inputs):
            recorded["transformer_input"] = inputs[0].detach().clone()

        handles = [model.posenc.register_forward_hook(count_positions),
                   model.cnn_fusion[0].register_forward_pre_hook(save_fusion_input),
                   model.transformer_encoder.register_forward_pre_hook(save_transformer_input)]
        try:
            with torch.no_grad():
                features = model.forward_features(values)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(recorded["position_calls"], 1)
        torch.testing.assert_close(recorded["fusion_input"], positioned.transpose(1, 2))
        torch.testing.assert_close(recorded["transformer_input"][:, 1:], fused)
        torch.testing.assert_close(recorded["transformer_input"][:, :1], model.cls.expand(2, -1, -1))
        self.assertEqual(tuple(features.shape), (2, 101, 256))

    def test_input_contract_rejects_silent_crop_padding_or_dimension_changes(self):
        model = self.model()
        for shape in ((2, 12, 2499), (2, 12, 2501), (2, 11, 2500), (2, 12, 100, 25)):
            with self.subTest(raw_shape=shape), self.assertRaises(ValueError):
                model.encode_patches(torch.zeros(shape, device=self.device))
        for operation in (model.position_patches, model.fuse_patches, model.encode_tokens):
            for shape in ((2, 99, 256), (2, 100, 64), (2, 256, 100)):
                with self.subTest(operation=operation.__name__, token_shape=shape), self.assertRaises(ValueError):
                    operation(torch.zeros(shape, device=self.device))

    def test_fixed_two_patch_attention_cannot_broadcast_cls_context(self):
        model = self.model().eval()
        expected_mask = torch.ones(101, 101, dtype=torch.bool, device=self.device)
        expected_mask[0] = False
        for start in range(1, 101, 2):
            expected_mask[start:start + 2, start:start + 2] = False
        torch.testing.assert_close(model.attn_mask, expected_mask, rtol=0, atol=0)
        tokens = torch.randn(2, 100, 256, device=self.device)
        changed = tokens.clone()
        changed[:, 2:] += torch.randn_like(changed[:, 2:]) * 3
        with torch.no_grad():
            baseline = model.encode_tokens(tokens)
            perturbed = model.encode_tokens(changed)
        torch.testing.assert_close(baseline[:, 1:3], perturbed[:, 1:3], rtol=1e-5, atol=1e-6)
        self.assertGreater(float((baseline[:, 0] - perturbed[:, 0]).abs().max()), 1e-4)

    def test_readout_concatenates_cls_and_patch_only_maximum(self):
        model = self.model().eval()
        features = torch.zeros(2, 101, 256, device=self.device)
        features[:, 0] = 1000  # Deliberately exceeds every patch value.
        features[:, 1:] = torch.arange(100, device=self.device)[None, :, None]
        captured = []
        handle = model.head.register_forward_pre_hook(
            lambda _module, inputs: captured.append(inputs[0].detach().clone()))
        try:
            with patch.object(model, "forward_features", return_value=features), torch.no_grad():
                logits = model(self.inputs())
        finally:
            handle.remove()
        self.assertEqual(tuple(logits.shape), (2, 4))
        self.assertEqual(tuple(captured[0].shape), (2, 512))
        torch.testing.assert_close(captured[0][:, :256], features[:, 0], rtol=0, atol=0)
        torch.testing.assert_close(captured[0][:, 256:], torch.full_like(features[:, 0], 99),
                                   rtol=0, atol=0)

    def test_full_model_supports_finite_training_gradients(self):
        model = self.model().train()
        values = self.inputs().requires_grad_(True)
        logits = model(values)
        self.assertEqual(tuple(logits.shape), (2, 4))
        self.assertTrue(bool(torch.isfinite(logits).all()))
        loss = functional.cross_entropy(logits, torch.tensor([0, 3], device=self.device))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
        self.assertTrue(bool(torch.isfinite(values.grad).all()))
        self.assertGreater(float(values.grad.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
