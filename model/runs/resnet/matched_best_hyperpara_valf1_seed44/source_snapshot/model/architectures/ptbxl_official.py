"""Execute the pinned, unmodified PTB-XL benchmark model definitions.

The model classes and initialization come from helme/ecg_ptbxl_benchmarking
commit cdbf4e66d7e57d9b6a2657b6024716212b8d0afa (GPL-3.0). The source files
under ``vendor/ptbxl_benchmarking`` must remain byte-for-byte upstream files.

Only four small fastai 1.0.61 helpers are provided here; this is not a complete
fastai installation or a reproduction of its training/data pipeline. Their
semantics follow fastai/fastai1 tag 1.0.61, fastai/layers.py (Lambda, Flatten,
bn_drop_lin) and fastai/core.py (listify), Copyright fast.ai, Apache-2.0.
Lambda/Flatten explicitly initialize nn.Module instead of using fastai's
PrePostInitMeta/Module machinery. No official model forward is rewritten.

Imports are resolved inside each executed module's builtins dictionary.
Neither sys.modules nor the process-wide import function is modified. Use
state_dict checkpoints; the private modules and upstream Lambda closures are
not intended for full-model pickle serialization.
"""

import builtins
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from copy import deepcopy
import hashlib
from pathlib import Path
from threading import RLock
from types import ModuleType
from typing import Collection, Optional, Union

import torch
from torch import nn


REFERENCE_COMMIT = "cdbf4e66d7e57d9b6a2657b6024716212b8d0afa"
REFERENCE_URL = "https://github.com/helme/ecg_ptbxl_benchmarking"
MODEL_NAMES = ("bilstm", "lstm", "resnet1d_wang")
_VENDOR = Path(__file__).resolve().parent / "vendor" / "ptbxl_benchmarking"
# Verified against the raw files at REFERENCE_COMMIT, not a mutable branch.
_SOURCE_SHA256 = {
    "basic_conv1d.py": "c802ee9aedf00ae7f4f2395d60ad8b5177fde5647d976538c49b7936275561ef",
    "rnn1d.py": "a2cf77b43db17155c8f595616e8952d6d182da632099fd3e602a2e20d08518a9",
    "resnet1d.py": "f7daf632caed66a7d2f4ebcf5773828a3b92fbc2701d57a685c04d8eac21e659",
}
_MODULES = None
_LOAD_LOCK = RLock()


class _Lambda(nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)


class _Flatten(nn.Module):
    def __init__(self, full=False):
        super().__init__()
        self.full = full

    def forward(self, x):
        return x.view(-1) if self.full else x.view(x.size(0), -1)


def _bn_drop_lin(n_in, n_out, bn=True, p=0., actn=None):
    layers = [nn.BatchNorm1d(n_in)] if bn else []
    if p != 0:
        layers.append(nn.Dropout(p))
    layers.append(nn.Linear(n_in, n_out))
    if actn is not None:
        layers.append(actn)
    return layers


def _listify(p=None, q=None):
    if p is None:
        p = []
    elif isinstance(p, str):
        p = [p]
    elif not isinstance(p, Iterable):
        p = [p]
    else:
        try:
            len(p)
        except Exception:
            p = [p]
    n = q if type(q) == int else len(p) if q is None else len(q)
    if len(p) == 1:
        p = p * n
    assert len(p) == n, f"List len mismatch ({len(p)} vs {n})"
    return list(p)


def _shim(name, values):
    module = ModuleType(name)
    module.__dict__.update(values)
    module.__all__ = tuple(values)
    return module


def _source_bytes():
    expected = {"basic_conv1d.py", "rnn1d.py", "resnet1d.py"}
    if set(_SOURCE_SHA256) != expected:
        raise RuntimeError("The official source hash pins are incomplete")
    sources = {}
    for filename, expected_hash in _SOURCE_SHA256.items():
        path = _VENDOR / "code" / "models" / filename
        source = path.read_bytes()
        actual_hash = hashlib.sha256(source).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(f"Official source hash mismatch: {path}")
        sources[filename] = (path, source)
    return sources


def _official_modules():
    global _MODULES
    with _LOAD_LOCK:
        # Recheck disk even when classes are cached, so changed vendor files
        # cannot silently be recorded as the source of an existing class.
        sources = _source_bytes()
        if _MODULES is not None:
            return _MODULES
        imports = {
            "fastai.layers": _shim("fastai.layers", {
                "Lambda": _Lambda, "Flatten": _Flatten,
                "bn_drop_lin": _bn_drop_lin,
            }),
            "fastai.core": _shim("fastai.core", {
                "listify": _listify, "Optional": Optional,
                "Collection": Collection, "Floats": Union[float, Collection[float]],
            }),
        }
        original_import = builtins.__import__

        def isolated_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 0 and name in imports:
                if not fromlist:
                    raise ImportError(f"Unsupported compatibility import: {name}")
                return imports[name]
            if level == 0 and name.split(".")[0] in ("fastai", "models"):
                raise ImportError(f"Unprovided upstream dependency: {name}")
            return original_import(name, globals, locals, fromlist, level)

        modules = {}
        for filename in ("basic_conv1d.py", "rnn1d.py", "resnet1d.py"):
            path, source = sources[filename]
            stem = Path(filename).stem
            module = ModuleType(f"{__name__}._upstream_{stem}")
            module.__file__ = str(path)
            module.__package__ = ""
            module.__dict__["__builtins__"] = {
                **vars(builtins), "__import__": isolated_import,
            }
            exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
            modules[stem] = module
            imports[f"models.{stem}"] = module
        _MODULES = modules
        return _MODULES


def build_model(name):
    """Return an upstream class, with the official benchmark's [128] head.

    ``bilstm`` is official fastai_lstm_bidir; ``lstm`` explicitly selects the
    separate unidirectional configuration. Both use two 256-unit layers.
    Input/output are adapted to this project's 12-lead, four-class task.
    The caller controls the random seed, device, dtype and training policy.
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}; choose one of {MODEL_NAMES}")
    modules = _official_modules()
    kwargs = dict(input_channels=12, num_classes=4, lin_ftrs_head=[128], ps_head=0.5)
    if name == "resnet1d_wang":
        # fastai_model's kernel_size default is 5; upstream converts it to [5,3].
        model = modules["resnet1d"].resnet1d_wang(kernel_size=5, **kwargs)
    else:
        model = modules["rnn1d"].RNN1d(
            lstm=True, hidden_dim=256, num_layers=2,
            bidirectional=(name == "bilstm"), **kwargs,
        )
    model.apply(modules["basic_conv1d"].weight_init)
    return model


def state_key_mapping(name):
    """Return every port parameter/buffer key and its upstream key.

    The frozen port has no unidirectional LSTM; converting ``lstm`` is rejected
    rather than dropping/reinterpreting the reverse-direction parameters.
    """
    mapping = OrderedDict()

    def entries(port_prefix, official_prefix, names):
        for suffix in names:
            mapping[f"{port_prefix}.{suffix}"] = f"{official_prefix}.{suffix}"

    bn = ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")
    if name == "bilstm":
        for layer in (0, 1):
            for reverse in ("", "_reverse"):
                entries("lstm", "2", tuple(
                    f"{kind}_l{layer}{reverse}"
                    for kind in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
                ))
        official_head, offset = "5", 1
    elif name == "resnet1d_wang":
        entries("stem.0", "0", ("weight",))
        entries("stem.1", "1", bn)
        for index in range(3):
            port, official = f"blocks.{index}", f"{index + 3}.0"
            for conv in ("conv1", "conv2"):
                entries(f"{port}.{conv}", f"{official}.{conv}", ("weight",))
            for batchnorm in ("bn1", "bn2"):
                entries(f"{port}.{batchnorm}", f"{official}.{batchnorm}", bn)
            if index:
                entries(f"{port}.downsample.0", f"{official}.downsample.0", ("weight",))
                entries(f"{port}.downsample.1", f"{official}.downsample.1", bn)
        official_head, offset = "6", 2
    else:
        raise ValueError(f"No frozen port state mapping exists for {name!r}")
    for index in (0, 4):
        entries(f"head.{index}", f"{official_head}.{index + offset}", bn)
    for index in (2, 6):
        entries(f"head.{index}", f"{official_head}.{index + offset}", ("weight", "bias"))
    if len(set(mapping.values())) != len(mapping):
        raise RuntimeError("State mapping is not one-to-one")
    return mapping


def _convert_state(state, target_model, mapping):
    if not isinstance(state, Mapping) or not isinstance(target_model, nn.Module):
        raise TypeError("Expected a state mapping and a destination nn.Module")
    target = target_model.state_dict()
    for label, actual, expected in (
        ("source", set(state), set(mapping)),
        ("destination", set(target), set(mapping.values())),
    ):
        if actual != expected:
            raise ValueError(
                f"{label} state keys differ; missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )
    renamed = {}
    for old_key, new_key in mapping.items():
        value, reference = state[old_key], target[new_key]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Non-tensor state entry: {old_key}")
        if value.shape != reference.shape or value.dtype != reference.dtype:
            raise ValueError(
                f"Incompatible state entry {old_key} -> {new_key}: "
                f"{tuple(value.shape)}/{value.dtype} != "
                f"{tuple(reference.shape)}/{reference.dtype}"
            )
        renamed[new_key] = value
    # Preserve tensor identities: no casts, reshapes, device moves or mutation.
    result = OrderedDict((key, renamed[key]) for key in target)
    if hasattr(target, "_metadata"):
        result._metadata = deepcopy(target._metadata)
    return result


def port_to_official_state_dict(name, state, official_model):
    """Rename and validate a frozen port state for strict upstream loading."""
    return _convert_state(state, official_model, state_key_mapping(name))


def official_to_port_state_dict(name, state, port_model):
    """Reverse the same bijection; all parameters and buffers are required."""
    inverse = OrderedDict((new, old) for old, new in state_key_mapping(name).items())
    return _convert_state(state, port_model, inverse)
