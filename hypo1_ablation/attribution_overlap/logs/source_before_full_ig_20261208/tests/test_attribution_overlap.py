"""Independent numerical contracts for task-1 IG and reciprocal occlusion.

These tests use analytic toy functions and synthetic 12-lead signals only; no
checkpoint, ECG dataset, training, or network access is needed. Execute with
the analysis Bash entry in the recorded compute environment, for example:
``python -m unittest discover -s tests -p test_attribution_overlap.py -v``.
Unlike the historical model tests, missing numerical dependencies are errors,
not skipped validation.
"""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import numpy as np
import torch

from attribution_overlap.analyze import (
    integrated_gradients,
    replace_regions,
    score,
    similarities,
)


class AffineMargin(torch.nn.Module):
    """Four logits whose target-0 log-odds has exactly constant gradient.

    Other-class logits have the same slope but unequal intercepts. Their
    logsumexp therefore has that shared slope, without assuming equal logits.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("target_slope", torch.tensor([1., -2., 0., 3., -.5, 2.]))
        self.register_buffer("other_slope", torch.tensor([-.5, .25, 1., -.5, .5, 0.]))
        self.register_buffer("intercepts", torch.tensor([.3, -.7, .2, 1.1]))

    def forward(self, x):
        flat = x.flatten(1)
        target = flat @ self.target_slope
        other = flat @ self.other_slope
        return torch.stack([target, other, other, other], dim=1) + self.intercepts


class NonlinearMargin(torch.nn.Module):
    """Separable analytic score with a steep smooth term along the IG path."""

    @staticmethod
    def terms(x):
        flat = x.flatten(1)
        return torch.stack([
            torch.tanh(5 * flat[:, 0]),
            .2 * flat[:, 1] ** 3,
            .1 * torch.sin(4 * flat[:, 2]),
        ], dim=1)

    def forward(self, x):
        value = self.terms(x).sum(1)
        zero = torch.zeros_like(value)
        return torch.stack([value, zero, zero, zero], dim=1)


class CommonShift(torch.nn.Module):
    """Input-dependent common shifts must cancel in log-odds attribution."""

    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x):
        flat = x.flatten(1)
        shift = .37 * flat.square().sum(1) + .2 * torch.sin(flat[:, 0])
        return self.base(x) + shift[:, None]


class IntegratedGradientsNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_score_is_log_odds_and_invariant_to_large_common_shift(self):
        logits = torch.tensor([[1., -2., .5, 3.], [-4., 2., 1., -.5]], dtype=torch.float64)
        targets = torch.tensor([2, 1])
        probability = logits.softmax(1).gather(1, targets[:, None]).squeeze(1)
        expected = probability.log() - torch.log1p(-probability)
        torch.testing.assert_close(score(logits, targets), expected, atol=1e-12, rtol=1e-12)
        shifted = logits + torch.tensor([[1000.], [-1000.]], dtype=torch.float64)
        torch.testing.assert_close(score(shifted, targets), expected, atol=2e-12, rtol=1e-12)

    def test_affine_margin_exact_attribution_signed_and_complete(self):
        model = AffineMargin().eval()
        x = torch.tensor([
            [[1., 2., -1.], [.5, -2., 3.]],
            [[-1., .5, 2.], [2., .25, -1.]],
            [[.3, -.8, .2], [-.4, 1.5, .7]],
        ])
        baseline = torch.tensor([[[.1, -.2, .4], [.3, -.1, .2]]]).expand_as(x).clone()
        targets = torch.zeros(len(x), dtype=torch.long)
        before_x, before_baseline = x.clone(), baseline.clone()
        expected = (x - baseline) * (model.target_slope - model.other_slope).reshape(1, 2, 3)
        actual = integrated_gradients(model, x, baseline, targets, steps=8, internal_batch=7)
        self.assertEqual(actual.shape, x.shape)
        self.assertTrue(bool(torch.isfinite(actual).all()))
        self.assertTrue(bool((expected < 0).any()) and bool((expected > 0).any()))
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        difference = score(model(x), targets) - score(model(baseline), targets)
        torch.testing.assert_close(actual.flatten(1).sum(1), difference, atol=4e-6, rtol=2e-6)
        torch.testing.assert_close(x, before_x, atol=0, rtol=0)
        torch.testing.assert_close(baseline, before_baseline, atol=0, rtol=0)
        self.assertIsNone(x.grad)

    def test_nonlinear_quadrature_converges_to_componentwise_analytic_integral(self):
        model = NonlinearMargin().eval()
        x = torch.tensor([[[1.2, -.3, 1.1]], [[.9, 1.5, -.8]]])
        baseline = torch.tensor([[[-1.1, .6, -.7]], [[-.8, -.5, .4]]])
        targets = torch.zeros(len(x), dtype=torch.long)
        expected = (model.terms(x) - model.terms(baseline)).reshape_as(x)
        coarse = integrated_gradients(model, x, baseline, targets, steps=2, internal_batch=4)
        fine = integrated_gradients(model, x, baseline, targets, steps=64, internal_batch=10)
        coarse_error = float((coarse - expected).abs().max())
        fine_error = float((fine - expected).abs().max())
        self.assertGreater(coarse_error, 1e-3, "Toy path must expose insufficient quadrature resolution")
        self.assertLess(fine_error, coarse_error / 100)
        torch.testing.assert_close(fine, expected, atol=2e-5, rtol=2e-5)
        difference = score(model(x), targets) - score(model(baseline), targets)
        torch.testing.assert_close(fine.flatten(1).sum(1), difference, atol=3e-5, rtol=2e-5)

    def test_attribution_invariant_to_input_dependent_common_logit_shift(self):
        model = AffineMargin().eval()
        shifted = CommonShift(model).eval()
        x = torch.tensor([[[1., -.2, .3], [-.4, .5, -.6]],
                          [[-.3, .7, -.9], [.1, .8, -.5]]])
        baseline = torch.full_like(x, .15)
        targets = torch.zeros(len(x), dtype=torch.long)
        plain = integrated_gradients(model, x, baseline, targets, steps=16, internal_batch=5)
        actual = integrated_gradients(shifted, x, baseline, targets, steps=16, internal_batch=5)
        torch.testing.assert_close(actual, plain, atol=3e-6, rtol=3e-6)

    def test_internal_batch_partition_and_single_record_agree(self):
        model = NonlinearMargin().eval()
        x = torch.tensor([[[.4, -.3, .2]], [[-.5, .7, .9]], [[.3, .8, -.1]]])
        baseline = torch.full_like(x, -.15)
        targets = torch.zeros(len(x), dtype=torch.long)
        batch = integrated_gradients(model, x, baseline, targets, steps=32, internal_batch=7)
        singles = torch.cat([
            integrated_gradients(model, x[i:i+1], baseline[i:i+1], targets[i:i+1],
                                 steps=32, internal_batch=13)
            for i in range(len(x))
        ])
        torch.testing.assert_close(batch, singles, atol=3e-6, rtol=3e-6)
        repeated = integrated_gradients(model, x, baseline, targets, steps=32, internal_batch=7)
        torch.testing.assert_close(batch, repeated, atol=0, rtol=0)
        zero = integrated_gradients(model, x, x.clone(), targets, steps=8, internal_batch=7)
        torch.testing.assert_close(zero, torch.zeros_like(x), atol=0, rtol=0)


class RegionReplacementNumerics(unittest.TestCase):
    @staticmethod
    def waveform():
        return (np.arange(2500, dtype=np.float32)[None, :] / 10
                + np.arange(12, dtype=np.float32)[:, None] * 100)

    def test_no_mask_is_identity_and_does_not_mutate_inputs(self):
        x = self.waveform()
        baseline = np.full_like(x, -3.)
        mask = np.zeros(100, dtype=bool)
        for method in ("baseline", "interpolate"):
            with self.subTest(method=method):
                before = x.copy()
                actual = replace_regions(x, mask, method, baseline)
                np.testing.assert_array_equal(actual, before)
                np.testing.assert_array_equal(x, before)
                np.testing.assert_array_equal(baseline, np.full_like(x, -3.))

    def test_baseline_replaces_exact_selected_raw_patches_on_all_leads(self):
        x = self.waveform()
        baseline = -x - 2
        mask = np.zeros(100, dtype=bool)
        mask[[0, 2, 3, 99]] = True
        expected = x.copy()
        expanded = np.repeat(mask, 25)
        expected[:, expanded] = baseline[:, expanded]
        before = x.copy()
        actual = replace_regions(x, mask, "baseline", baseline)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(x, before)
        self.assertEqual(actual.shape, (12, 2500))
        self.assertEqual(actual.dtype, x.dtype)

    def test_adjacent_patches_interpolate_as_one_run_using_unmasked_endpoints(self):
        x = self.waveform()
        # The correct retained endpoints belong to the original linear signal.
        # A patch-by-patch fill would incorrectly use a corrupted neighboring
        # selected patch as one of its anchors.
        x[:, 25:75] = np.arange(12, dtype=np.float32)[:, None] - 9000
        mask = np.zeros(100, dtype=bool)
        mask[1:3] = True
        expected = x.copy()
        for lead in range(12):
            expected[lead, 25:75] = np.linspace(x[lead, 24], x[lead, 75], 52)[1:-1]
        actual = replace_regions(x, mask, "interpolate", np.zeros_like(x))
        np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=1e-7)
        np.testing.assert_array_equal(actual[:, :25], x[:, :25])
        np.testing.assert_array_equal(actual[:, 75:], x[:, 75:])

    def test_boundary_runs_use_nearest_retained_endpoint_without_wraparound(self):
        x = self.waveform()
        mask = np.zeros(100, dtype=bool)
        mask[[0, 99]] = True
        expected = x.copy()
        expected[:, :25] = x[:, 25:26]
        expected[:, -25:] = x[:, -26:-25]
        actual = replace_regions(x, mask, "interpolate", np.full_like(x, -1000.))
        np.testing.assert_array_equal(actual, expected)


class AttributionSimilarityNumerics(unittest.TestCase):
    def test_signed_antialignment_differs_from_absolute_location_agreement(self):
        a = np.arange(1., 101.)[None, :]
        b = -a
        signed = similarities(a, b)
        absolute = similarities(np.abs(a), np.abs(b))
        for metric in ("spearman", "cosine"):
            self.assertAlmostEqual(float(signed[metric][0]), -1., places=10)
            self.assertAlmostEqual(float(absolute[metric][0]), 1., places=10)
        for metric in ("top10", "top20"):
            self.assertEqual(float(signed[metric][0]), 0.)
            self.assertEqual(float(absolute[metric][0]), 1.)

    def test_topk_overlap_has_known_partial_intersection(self):
        a = np.arange(100., dtype=np.float64)
        b = np.roll(a, 5)
        values = similarities(a[None, :], b[None, :])
        # top10: positions90..99 vs95..99,0..4 =>5/10.
        # top20: positions80..99 vs85..99,0..4 =>15/20.
        self.assertEqual(float(values["top10"][0]), .5)
        self.assertEqual(float(values["top20"][0]), .75)

    def test_constants_are_undefined_and_rows_remain_independent(self):
        varying = np.arange(1., 101.)
        left = np.stack([np.zeros(100), np.ones(100), varying])
        right = np.stack([varying, varying, 3 * varying])
        values = similarities(left, right)
        for metric in ("spearman", "cosine", "top10", "top20"):
            with self.subTest(metric=metric):
                self.assertEqual(np.asarray(values[metric]).shape, (3,))
                self.assertTrue(np.isnan(values[metric][:2]).all())
                self.assertAlmostEqual(float(values[metric][2]), 1., places=10)


if __name__ == "__main__":
    unittest.main()
