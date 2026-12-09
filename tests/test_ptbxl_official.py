"""Opt-in CPU evidence for the pinned PTB-XL models and the frozen local port.

Run with the existing ``bash tests/validate.slurm test_ptbxl_official.py``.
Only synthetic inputs and newly initialized models are used: no ECG records,
training checkpoints, existing runs, or GPUs are read or changed. Passing finite
numerical examples is supporting evidence, not a proof for every possible input
or a claim that historical training executed the upstream Python files.
"""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "model/architectures/vendor"
ENABLED = os.environ.get("ECG_TORCH_TESTS") == "1"
PORT_SHA256 = "29ae7ff4ee80388c41ba0d6f28f10cb245b673082bcc66ade31c6e1af1abc7bd"
UPSTREAM_COMMIT = "cdbf4e66d7e57d9b6a2657b6024716212b8d0afa"
MODELS = ("bilstm", "resnet1d_wang")
# Declared before execution; no tolerance is selected from observed errors.
NUMERICAL_RTOL, NUMERICAL_ATOL = 2e-5, 2e-6
UPDATE_RTOL, UPDATE_ATOL = 1e-6, 1e-7


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evidence(kind, **values):
    print("PTBXL_OFFICIAL_EVIDENCE=" + json.dumps(
        dict(kind=kind, **values), sort_keys=True, allow_nan=False), flush=True)


@unittest.skipUnless(ENABLED, "use tests/validate.slurm in the CPU verification environment")
class OfficialPTBXLContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("ECG_TEST_DEVICE", "cpu") != "cpu":
            raise RuntimeError("This upstream equivalence validation is CPU-only")
        sys.path.insert(0, str(ROOT))
        global torch, functional, official, port
        import torch
        import torch.nn.functional as functional
        from model.architectures import ptbxl_official as official
        from model.architectures import baselines as port
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.source_manifest = json.loads((VENDOR / "source_manifest.json").read_text())
        evidence("environment", python=sys.version, torch=torch.__version__,
                 platform=platform.platform(), device="cpu", threads=torch.get_num_threads(),
                 mkldnn_enabled=torch.backends.mkldnn.enabled,
                 numerical_rtol=NUMERICAL_RTOL, numerical_atol=NUMERICAL_ATOL,
                 update_rtol=UPDATE_RTOL, update_atol=UPDATE_ATOL,
                 input_kind="synthetic; no dataset or training checkpoint access",
                 upstream_commit=UPSTREAM_COMMIT,
                 source_manifest_sha256=sha256(VENDOR / "source_manifest.json"),
                 adapter_sha256=sha256(official.__file__),
                 frozen_port_sha256=sha256(port.__file__),
                 test_sha256=sha256(__file__))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)
        if str(ROOT) in sys.path:
            sys.path.remove(str(ROOT))

    def pair(self, name, seed=44):
        torch.manual_seed(seed)
        local = port.build_model(name).cpu()
        torch.manual_seed(seed)
        upstream = official.build_model(name).cpu()
        return local, upstream

    def assert_state_exact(self, actual, expected, *, stage, name):
        self.assertEqual(set(actual), set(expected), (name, stage, "state keys"))
        for key in expected:
            self.assertEqual(actual[key].shape, expected[key].shape, (name, stage, key))
            self.assertEqual(actual[key].dtype, expected[key].dtype, (name, stage, key))
            self.assertTrue(torch.equal(actual[key], expected[key]), (name, stage, key))
        evidence(stage, model=name, tensor_count=len(expected), all_bitwise_equal=True)

    def assert_numerical(self, actual, expected, *, stage, name,
                         rtol=NUMERICAL_RTOL, atol=NUMERICAL_ATOL):
        """Record exactness and the largest absolute error before asserting."""
        if isinstance(actual, torch.Tensor):
            actual, expected = {"value": actual}, {"value": expected}
        self.assertEqual(set(actual), set(expected), (name, stage, "tensor keys"))
        largest, largest_key, exact_count = 0.0, None, 0
        for key in expected:
            a, b = actual[key], expected[key]
            self.assertEqual(a.shape, b.shape, (name, stage, key))
            self.assertEqual(a.dtype, b.dtype, (name, stage, key))
            exact_count += int(torch.equal(a, b))
            if a.is_floating_point():
                self.assertTrue(bool(torch.isfinite(a).all() and torch.isfinite(b).all()))
                error = float((a.detach().double() - b.detach().double()).abs().max()) if a.numel() else 0.0
                if error > largest:
                    largest, largest_key = error, key
            else:
                self.assertTrue(torch.equal(a, b), (name, stage, key, "integer buffer"))
        evidence(stage, model=name, tensor_count=len(expected), exact_tensor_count=exact_count,
                 max_absolute_error=largest, largest_error_tensor=largest_key,
                 rtol=rtol, atol=atol)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=rtol, atol=atol,
                                       msg=lambda text, key=key: f"{name}/{stage}/{key}: {text}")

    def test_01_sources_and_actual_official_constructors(self):
        self.assertEqual(sha256(port.__file__), PORT_SHA256, "Frozen training port changed")
        self.assertEqual(self.source_manifest["ptbxl_commit"], UPSTREAM_COMMIT)
        for relative, entry in self.source_manifest["files"].items():
            path = VENDOR / relative
            self.assertEqual(path.stat().st_size, entry["bytes"], relative)
            self.assertEqual(sha256(path), entry["sha256"], relative)
            evidence("vendor_source", path=relative, sha256=entry["sha256"], url=entry["url"])
        for name, filename in (("bilstm", "rnn1d.py"), ("resnet1d_wang", "resnet1d.py")):
            with self.subTest(model=name):
                model = official.build_model(name)
                actual_path = Path(type(model).__init__.__code__.co_filename).resolve()
                expected_path = (VENDOR / "ptbxl_benchmarking/code/models" / filename).resolve()
                self.assertEqual(actual_path, expected_path,
                                 "Official model must execute the pinned original constructor")
                evidence("official_constructor", model=name, class_name=type(model).__name__,
                         executed_source=str(actual_path.relative_to(ROOT)), sha256=sha256(actual_path))

    def test_02_seeded_initialization_and_bidirectional_state_mapping(self):
        for name in MODELS:
            with self.subTest(model=name):
                local, upstream = self.pair(name)
                initial = official.official_to_port_state_dict(name, upstream.state_dict(), local)
                self.assert_state_exact(initial, local.state_dict(), stage="same_seed_initialization", name=name)
                converted = official.port_to_official_state_dict(name, local.state_dict(), upstream)
                self.assertEqual(set(converted), set(upstream.state_dict()))
                for key, value in upstream.state_dict().items():
                    self.assertEqual(converted[key].shape, value.shape)
                    self.assertEqual(converted[key].dtype, value.dtype)
                upstream.load_state_dict(converted, strict=True)
                restored = official.official_to_port_state_dict(name, upstream.state_dict(), local)
                self.assert_state_exact(restored, local.state_dict(), stage="state_roundtrip", name=name)
                self.assertEqual(sum(p.numel() for p in upstream.parameters()),
                                 sum(p.numel() for p in local.parameters()))

    def test_03_eval_outputs_at_short_odd_and_full_input_lengths(self):
        for name in MODELS:
            local, upstream = self.pair(name)
            upstream.load_state_dict(official.port_to_official_state_dict(
                name, local.state_dict(), upstream), strict=True)
            local.eval(); upstream.eval()
            generator = torch.Generator(device="cpu").manual_seed(20261207)
            for length in (25, 101, 2500):
                with self.subTest(model=name, length=length):
                    values = torch.randn(2, 12, length, generator=generator)
                    with torch.no_grad():
                        expected, actual = local(values), upstream(values)
                    self.assertEqual(tuple(actual.shape), (2, 4))
                    self.assert_numerical(actual, expected, stage=f"eval_length_{length}", name=name)

    def test_04_train_rng_loss_gradients_buffers_and_adamw_update(self):
        for name in MODELS:
            with self.subTest(model=name):
                local, upstream = self.pair(name)
                upstream.load_state_dict(official.port_to_official_state_dict(
                    name, local.state_dict(), upstream), strict=True)
                local.train(); upstream.train()
                generator = torch.Generator(device="cpu").manual_seed(913)
                values = torch.randn(4, 12, 25, generator=generator)
                x_local, x_official = values.clone().requires_grad_(), values.clone().requires_grad_()
                target, weights = torch.arange(4), torch.tensor([1., 2., 5., 2.])
                opt_local = torch.optim.AdamW(local.parameters(), lr=0.0003, weight_decay=0.001, foreach=False)
                opt_official = torch.optim.AdamW(upstream.parameters(), lr=0.0003, weight_decay=0.001, foreach=False)
                torch.manual_seed(702)
                before = torch.get_rng_state().clone()
                out_local = local(x_local)
                after_local = torch.get_rng_state().clone()
                loss_local = functional.cross_entropy(out_local, target, weight=weights)
                loss_local.backward()
                torch.set_rng_state(before)
                out_official = upstream(x_official)
                after_official = torch.get_rng_state().clone()
                loss_official = functional.cross_entropy(out_official, target, weight=weights)
                loss_official.backward()
                self.assertTrue(torch.equal(after_local, after_official), "Dropout RNG consumption differs")
                self.assert_numerical(out_official, out_local, stage="train_logits_same_rng", name=name)
                self.assert_numerical(loss_official, loss_local, stage="weighted_ce", name=name)
                self.assert_numerical(x_official.grad, x_local.grad, stage="input_gradients", name=name)
                # Reuse the complete, strict state translation for gradient names;
                # no separate heuristic or positional parameter matching is used.
                gradient_state = OrderedDict(upstream.state_dict())
                for key, parameter in upstream.named_parameters():
                    self.assertIsNotNone(parameter.grad, (name, key, "missing official gradient"))
                    gradient_state[key] = parameter.grad.detach()
                converted_gradients = official.official_to_port_state_dict(name, gradient_state, local)
                local_gradients = {}
                for key, parameter in local.named_parameters():
                    self.assertIsNotNone(parameter.grad, (name, key, "missing port gradient"))
                    local_gradients[key] = parameter.grad.detach()
                self.assert_numerical({key: converted_gradients[key] for key in local_gradients},
                                      local_gradients, stage="all_parameter_gradients", name=name)
                translated = official.official_to_port_state_dict(name, upstream.state_dict(), local)
                buffers = dict(local.named_buffers())
                self.assertTrue(buffers, "Expected BatchNorm buffers")
                self.assert_numerical({key: translated[key] for key in buffers}, buffers,
                                      stage="train_batchnorm_buffers", name=name)
                opt_local.step(); opt_official.step()
                updated = official.official_to_port_state_dict(name, upstream.state_dict(), local)
                self.assert_numerical(updated, local.state_dict(), stage="adamw_one_step_state",
                                      name=name, rtol=UPDATE_RTOL, atol=UPDATE_ATOL)

    def test_05_mapping_rejects_missing_extra_shape_and_dtype(self):
        for name in MODELS:
            local, upstream = self.pair(name)
            directions = (("port_to_official", official.port_to_official_state_dict,
                           local.state_dict(), upstream),
                          ("official_to_port", official.official_to_port_state_dict,
                           upstream.state_dict(), local))
            for direction, converter, state, destination in directions:
                key = next(key for key, value in state.items() if value.is_floating_point() and value.ndim > 0)
                for fault in ("missing", "extra", "shape", "dtype"):
                    bad = OrderedDict(state)
                    if fault == "missing":
                        bad.pop(key)
                    elif fault == "extra":
                        bad["unrecognized_parameter"] = torch.zeros(1)
                    elif fault == "shape":
                        bad[key] = state[key].reshape(-1)[:1].clone()
                    else:
                        bad[key] = state[key].double()
                    with self.subTest(model=name, direction=direction, fault=fault):
                        with self.assertRaises((ValueError, RuntimeError, KeyError)):
                            converter(name, bad, destination)
                evidence("invalid_state_rejected", model=name, direction=direction,
                         faults=["missing", "extra", "shape", "dtype"])

    def test_06_official_unidirectional_lstm_is_separate_supported_model(self):
        torch.manual_seed(44)
        model = official.build_model("lstm").cpu().eval()
        recurrent = [module for module in model.modules() if isinstance(module, torch.nn.LSTM)]
        self.assertEqual(len(recurrent), 1)
        self.assertFalse(recurrent[0].bidirectional)
        self.assertEqual(recurrent[0].num_layers, 2)
        self.assertEqual(recurrent[0].hidden_size, 256)
        expected_path = VENDOR / "ptbxl_benchmarking/code/models/rnn1d.py"
        self.assertEqual(Path(type(model).__init__.__code__.co_filename).resolve(), expected_path.resolve())
        with torch.no_grad():
            output = model(torch.randn(2, 12, 25))
        self.assertEqual(tuple(output.shape), (2, 4))
        self.assertTrue(bool(torch.isfinite(output).all()))
        evidence("unidirectional_lstm_smoke", shape=list(output.shape), bidirectional=False,
                 current_comparison_changed=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
