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
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import numpy as np
import torch

from attribution_overlap.analyze import (
    InternalIGContinuation,
    adaptive_ig,
    full_ig_selection,
    internal_ig_patch_components,
    internal_ig_representations,
    internal_ig_select,
    integrated_gradients,
    replace_regions,
    score,
    similarities,
)
from model.architectures.main_model_v2_search import MainModelV2Search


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

    def test_mixed_class_targets_stay_aligned_with_each_record_and_path(self):
        # Only one feature changes in each record: its exact attribution is the
        # endpoint score difference, including for targets whose score is not
        # affine. Mixed targets expose alpha-major target repetition mistakes.
        model = AffineMargin().eval()
        baseline = torch.tensor([
            [[.1, -.2, .4], [.3, -.1, .2]],
            [[-.3, .2, .1], [-.5, .4, -.1]],
            [[.4, .1, -.3], [.2, -.2, .5]],
            [[-.1, .3, .2], [.1, -.4, -.2]],
        ])
        features = torch.tensor([5, 0, 4, 1])
        x = baseline.clone()
        x.flatten(1)[torch.arange(4), features] += torch.tensor([.7, -.4, .6, -.3])
        targets = torch.tensor([3, 0, 2, 1])
        endpoint = score(model(x), targets) - score(model(baseline), targets)
        expected = torch.zeros_like(x)
        expected.flatten(1)[torch.arange(4), features] = endpoint
        x.requires_grad_(True)
        baseline.requires_grad_(True)
        actual = integrated_gradients(model, x, baseline, targets, steps=64, internal_batch=13)
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
        singles = torch.cat([
            integrated_gradients(model, x[i:i+1], baseline[i:i+1], targets[i:i+1],
                                 steps=64, internal_batch=7)
            for i in range(len(x))
        ])
        torch.testing.assert_close(actual, singles, atol=3e-6, rtol=3e-6)
        self.assertIsNone(x.grad)
        self.assertIsNone(baseline.grad)

    def test_adaptive_steps_and_residuals_keep_original_record_mapping(self):
        model = NonlinearMargin().eval()
        baseline = torch.tensor([[[.1, .2, .3]], [[-1.1, .6, -.7]], [[-.8, -.5, .4]]])
        x = torch.tensor([[[.1, .2, .3]], [[1.2, -.3, 1.1]], [[.9, 1.5, -.8]]])
        targets = torch.tensor([2, 0, 3])
        args = SimpleNamespace(steps=2, max_steps=128, internal_batch=7, atol=1e-5, rtol=1e-5)
        attr, error, tolerance, steps, endpoint = adaptive_ig(model, x, baseline, targets, args)
        expected_endpoint = score(model(x), targets) - score(model(baseline), targets)
        torch.testing.assert_close(endpoint, expected_endpoint, atol=0, rtol=0)
        torch.testing.assert_close(error, (attr.flatten(1).sum(1) - endpoint).abs(), atol=0, rtol=0)
        torch.testing.assert_close(tolerance, args.atol + args.rtol * endpoint.abs(), atol=0, rtol=0)
        self.assertEqual(int(steps[0]), 2)
        self.assertTrue(bool((steps[1:] > 2).all()))
        self.assertTrue(bool((error <= tolerance).all()))
        for i in range(len(x)):
            single = integrated_gradients(model, x[i:i+1], baseline[i:i+1], targets[i:i+1],
                                          steps=int(steps[i]), internal_batch=7)
            torch.testing.assert_close(attr[i:i+1], single, atol=3e-6, rtol=3e-6)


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


class FullModelIGSelection(unittest.TestCase):
    """Selection and sparse class axes must not depend on heatmap appearance."""

    @staticmethod
    def cache():
        records = []
        for cls, n_errors in enumerate((3, 2, 1, 0)):
            for j in range(3):
                records.append((f'class{cls}_correct_{j}', cls, cls, True))
            for j in range(n_errors):
                records.append((f'class{cls}_error_{j}', cls, (cls+1) % 4, True))
            # Ineligible records must not create an otherwise empty error cell.
            records.append((f'class{cls}_excluded', cls, (cls+1) % 4, False))
        prediction = np.array([row[2] for row in records], dtype=np.int64)
        probability = np.full((len(records), 4), .05)
        probability[np.arange(len(records)), prediction] = .85
        return {
            'record_id': np.array([row[0] for row in records]),
            'y': np.array([row[1] for row in records], dtype=np.int64),
            'primary': np.array([row[3] for row in records], dtype=bool),
            'probabilities': probability,
        }

    def test_quantitative_caps_empty_strata_and_cache_order_independence(self):
        cache = self.cache()
        selected, quantitative, showcase, requested = full_ig_selection(
            cache, 'test', 2, 20261208, [], pilot_only=False)
        self.assertEqual(len(selected), 13)
        self.assertEqual(len(np.unique(selected)), len(selected))
        self.assertTrue(bool(cache['primary'][selected].all()))
        self.assertTrue(bool(quantitative.all()))
        self.assertFalse(bool(showcase.any()))
        self.assertEqual(requested.shape, (4, len(selected)))
        predicted = cache['probabilities'].argmax(1)
        correct = predicted == cache['y']
        for cls, n_errors in enumerate((2, 2, 1, 0)):
            selected_class = cache['y'][selected] == cls
            self.assertEqual(int((selected_class & correct[selected]).sum()), 2)
            self.assertEqual(int((selected_class & ~correct[selected]).sum()), n_errors)
        permutation = np.random.default_rng(341).permutation(len(cache['y']))
        permuted = {key: value[permutation] for key, value in cache.items()}
        again, _, _, _ = full_ig_selection(permuted, 'test', 2, 20261208, [], pilot_only=False)
        self.assertEqual(set(cache['record_id'][selected]), set(permuted['record_id'][again]))

    def test_showcase_union_preserves_quantitative_membership_and_target_axes(self):
        cache = self.cache()
        base, _, _, _ = full_ig_selection(cache, 'test', 2, 20261208, [], pilot_only=False)
        extra = next(i for i in np.flatnonzero(cache['primary']) if i not in base)
        # One existing and one additional example exercise overlap and union.
        examples = [int(base[0]), int(extra)]
        selected, quantitative, showcase, requested = full_ig_selection(
            cache, 'test', 2, 20261208, examples, pilot_only=False)
        self.assertEqual(set(selected[quantitative]), set(base))
        self.assertEqual(set(selected[showcase]), set(examples))
        self.assertEqual(set(selected), set(base) | set(examples))
        self.assertEqual(requested.dtype, np.dtype(bool))
        prediction = cache['probabilities'].argmax(1)
        for column, source in enumerate(selected):
            expected = np.zeros(4, dtype=bool)
            expected[[cache['y'][source], prediction[source]]] = True
            if source in examples:
                expected[:] = True
            np.testing.assert_array_equal(requested[:, column], expected)
        extra_column = int(np.flatnonzero(selected == extra)[0])
        self.assertFalse(bool(quantitative[extra_column]))

    def test_pilot_only_is_showcase_only_and_requests_every_class(self):
        cache = self.cache()
        examples = [0, 4]
        selected, quantitative, showcase, requested = full_ig_selection(
            cache, 'test', 2, 20261208, examples, pilot_only=True)
        self.assertEqual(set(selected), set(examples))
        self.assertFalse(bool(quantitative.any()))
        self.assertTrue(bool(showcase.all()))
        self.assertEqual(requested.shape, (4, 2))
        self.assertTrue(bool(requested.all()))

    def test_invalid_showcase_cannot_bypass_primary_or_index_bounds(self):
        cache = self.cache()
        excluded = int(np.flatnonzero(~cache['primary'])[0])
        for bad in (excluded, -1, len(cache['y'])):
            with self.subTest(source_index=bad):
                with self.assertRaises((RuntimeError, ValueError)):
                    full_ig_selection(cache, 'test', 2, 20261208, [bad], pilot_only=False)


class HiddenInteraction(torch.nn.Module):
    """An interaction has a known straight-hidden-path attribution split."""

    def forward(self, hidden):
        value = hidden[:, 0, 0] * hidden[:, 99, 255]
        zero = torch.zeros_like(value)
        return torch.stack([value, zero, zero, zero], dim=1)


class InternalRepresentationIGNumerics(unittest.TestCase):
    """Internal IG must explain the actual downstream model and hidden path."""

    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        cls.previous_fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.set_num_threads(1)
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.random.fork_rng():
            torch.manual_seed(712)
            cls.model = MainModelV2Search(dropout=.15, feedforward=32).eval()
            cls.model.requires_grad_(False)
            cls.waveform = torch.randn(2, 12, 2500)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)
        torch.backends.mha.set_fastpath_enabled(cls.previous_fastpath)

    def test_each_internal_endpoint_reproduces_full_model_for_ecg_and_baselines(self):
        inputs = {
            'ecg': self.waveform,
            'mean_baseline': self.waveform.mean(-1, keepdim=True).expand_as(self.waveform),
            'zero_baseline': torch.zeros_like(self.waveform),
        }
        with torch.no_grad():
            for name, waveform in inputs.items():
                expected = self.model(waveform)
                representations = internal_ig_representations(self.model, waveform)
                self.assertEqual(set(representations), {'patch_embedding', 'transformer_input'})
                for stage, hidden in representations.items():
                    with self.subTest(input=name, stage=stage):
                        self.assertEqual(tuple(hidden.shape), (2, 100, 256))
                        actual = InternalIGContinuation(self.model, stage).eval()(hidden)
                        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
                if name == 'zero_baseline':
                    # A zero raw ECG is not a zero Transformer-input reference:
                    # its fixed positional encoding passes through CNN + SE.
                    self.assertGreater(float(representations['transformer_input'].abs().max()), .01)

    def test_transformer_receives_one_position_encoding_and_unchanged_cls(self):
        observed = []
        hook = self.model.transformer_encoder.register_forward_pre_hook(
            lambda module, args: observed.append(args[0].detach().clone()))
        try:
            with torch.no_grad():
                endpoints = internal_ig_representations(self.model, self.waveform)
                baselines = internal_ig_representations(self.model, torch.zeros_like(self.waveform))
                for stage in endpoints:
                    continuation = InternalIGContinuation(self.model, stage).eval()
                    for alpha in (0., .37, 1.):
                        hidden = baselines[stage] + alpha * (endpoints[stage] - baselines[stage])
                        continuation(hidden)
                        tokens = observed[-1]
                        self.assertEqual(tuple(tokens.shape), (2, 101, 256))
                        torch.testing.assert_close(tokens[:, :1], self.model.cls.expand(2, -1, -1),
                                                   atol=0, rtol=0)
                        expected = hidden if stage == 'transformer_input' else self.model.fuse_patches(
                            self.model.position_patches(hidden))
                        torch.testing.assert_close(tokens[:, 1:], expected, atol=0, rtol=0)
        finally:
            hook.remove()

    def test_downstream_gradients_are_independent_of_other_batch_records(self):
        with torch.no_grad():
            representations = internal_ig_representations(self.model, self.waveform)
        targets = torch.tensor([0, 3])
        for stage, endpoint in representations.items():
            with self.subTest(stage=stage):
                continuation = InternalIGContinuation(self.model, stage).eval()
                batch = endpoint.detach().clone().requires_grad_(True)
                gradient, = torch.autograd.grad(score(continuation(batch), targets).sum(), batch)
                separate = []
                for index in range(2):
                    single = endpoint[index:index+1].detach().clone().requires_grad_(True)
                    derivative, = torch.autograd.grad(
                        score(continuation(single), targets[index:index+1]).sum(), single)
                    separate.append(derivative)
                torch.testing.assert_close(gradient, torch.cat(separate), atol=3e-6, rtol=3e-5)

    def test_hidden_straight_path_has_analytic_completeness_and_target_signs(self):
        model = HiddenInteraction().eval()
        hidden = torch.zeros(2, 100, 256)
        hidden[:, 0, 0] = 1.
        hidden[:, 99, 255] = 1.
        reference = torch.zeros_like(hidden)
        targets = torch.tensor([0, 1])
        actual = integrated_gradients(model, hidden, reference, targets,
                                      steps=32, internal_batch=7)
        endpoint = score(model(hidden), targets) - score(model(reference), targets)
        expected = torch.zeros_like(hidden)
        expected[:, 0, 0] = endpoint / 2
        expected[:, 99, 255] = endpoint / 2
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(actual.flatten(1).sum(1), endpoint, atol=2e-6, rtol=2e-6)
        self.assertGreater(float(actual[0, 0, 0]), 0)
        self.assertLess(float(actual[1, 0, 0]), 0)
        # If an upstream encoder were h(u)=(u1,u2**2), the raw straight
        # path u=(alpha,alpha) would instead trace h=(alpha,alpha**2).
        # Conductance along that curved path splits the target-0 score as
        # (1/3,2/3). Internal IG must follow the straight hidden path (1/2,1/2).
        observed_pair = actual[0, [0, 99], [0, 255]]
        torch.testing.assert_close(observed_pair, torch.tensor([.5, .5]), atol=2e-6, rtol=2e-6)
        self.assertGreater(float((observed_pair - torch.tensor([1/3, 2/3])).abs().max()), .1)

    def test_patch_focus_preserves_opposing_features_and_signed_completeness(self):
        # Features within a patch may cancel in signed evidence while both
        # carry focus. The 256 feature axis is never a lead axis.
        native = np.zeros((2, 100, 256), dtype=np.float64)
        native[:, 7, 0] = [4., 8.]
        native[:, 7, 255] = [-4., -8.]
        native[:, 99, 11] = [-1., -2.]
        cells = native.transpose(0, 2, 1)
        components = internal_ig_patch_components(cells)
        for name, values in components.items():
            with self.subTest(component=name):
                self.assertEqual(values.shape, (2, 100))
        np.testing.assert_array_equal(components['signed'][:, 7], [0., 0.])
        np.testing.assert_array_equal(components['absolute'][:, 7], [8., 16.])
        np.testing.assert_array_equal(components['positive'][:, 7], [4., 8.])
        np.testing.assert_array_equal(components['negative'][:, 7], [-4., -8.])
        np.testing.assert_array_equal(components['signed'].sum(1), [-1., -2.])
        np.testing.assert_array_equal(components['absolute'].sum(1), [9., 18.])
        np.testing.assert_array_equal(components['signed'],
                                      components['positive'] + components['negative'])
        np.testing.assert_array_equal(components['absolute'],
                                      components['positive'] - components['negative'])
        with self.assertRaises((RuntimeError, ValueError)):
            internal_ig_patch_components(native)


class InternalRepresentationIGSelection(unittest.TestCase):
    @staticmethod
    def saved():
        records = []
        for cls in range(4):
            for correct in (True, False):
                for index in range(50):
                    records.append((f'{cls}_{correct}_{index}', cls,
                                    cls if correct else (cls+1) % 4, True))
            records.append((f'{cls}_showcase', cls, (cls+1) % 4, False))
        return dict(record_id=np.array([r[0] for r in records]),
                    y=np.array([r[1] for r in records]),
                    cached_predicted_class=np.array([r[2] for r in records]),
                    quantitative=np.array([r[3] for r in records]))

    def test_frozen_quantitative_membership_and_pilot_coverage_survive_reordering(self):
        saved = self.saved()
        full = internal_ig_select(saved, 'test', 20261208)
        np.testing.assert_array_equal(full, np.flatnonzero(saved['quantitative']))
        pilot = internal_ig_select(saved, 'test', 20261208, pilot_only=True)
        self.assertEqual(len(pilot), 8)
        status = saved['y'] == saved['cached_predicted_class']
        self.assertEqual({(int(saved['y'][i]), bool(status[i])) for i in pilot},
                         {(cls, correct) for cls in range(4) for correct in (True, False)})
        permutation = np.random.default_rng(14).permutation(len(saved['y']))
        reordered = {key: values[permutation] for key, values in saved.items()}
        repeat = internal_ig_select(reordered, 'test', 20261208, pilot_only=True)
        self.assertEqual(set(saved['record_id'][pilot]), set(reordered['record_id'][repeat]))

    def test_missing_quantitative_record_cannot_be_replaced_by_showcase(self):
        saved = self.saved()
        saved['quantitative'][0] = False
        with self.assertRaises((RuntimeError, ValueError)):
            internal_ig_select(saved, 'test', 20261208)

    def test_all_correct_selection_has_no_fifty_record_cap(self):
        saved=self.saved()
        correct=saved['y']==saved['cached_predicted_class']
        saved={k:v[correct] for k,v in saved.items()}
        # Unequal class sizes must be preserved, without balancing or truncation.
        keep=np.arange(len(saved['y']))%3 != 0
        saved={k:v[keep] for k,v in saved.items()}
        full=internal_ig_select(saved,'test',20261208,all_correct=True)
        np.testing.assert_array_equal(full,np.arange(len(saved['y'])))
        pilot=internal_ig_select(saved,'test',20261208,pilot_only=True,all_correct=True)
        np.testing.assert_array_equal(np.bincount(saved['y'][pilot],minlength=4),[2,2,2,2])
        saved['cached_predicted_class'][0]=(saved['y'][0]+1)%4
        with self.assertRaises(RuntimeError):
            internal_ig_select(saved,'test',20261208,all_correct=True)


if __name__ == "__main__":
    unittest.main()
