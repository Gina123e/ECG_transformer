"""Read persisted ECG normalization outputs without normalizing a second time.

The dataset has no PyTorch dependency. Each item is ``(signal, metadata)``, where
``signal`` is a read-only NumPy view with shape ``(12, time)`` and ``metadata`` is
an immutable, picklable mapping. Variable-length records are not padded here.
Copy a signal before performing an in-place training augmentation. A PyTorch
DataLoader needs a suitable collate function for records of unequal length.
"""

from __future__ import annotations

import json
import operator
import os
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import numpy as np


def _freeze(value):
    if isinstance(value, Mapping):
        return FrozenMetadata(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


class FrozenMetadata(Mapping):
    """A recursively immutable JSON mapping that can cross worker processes."""

    def __init__(self, values):
        self._values = MappingProxyType(
            {key: _freeze(value) for key, value in values.items()}
        )

    def __getitem__(self, key):
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __repr__(self):
        return "FrozenMetadata({!r})".format(dict(self._values))

    def __reduce__(self):
        # MappingProxyType itself is not picklable; recreate it on receipt.
        return type(self), (dict(self._values),)


def _read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object in {}".format(path))
    return value


class NormalizedECGDataset:
    """Load one split from a completed normalization output directory.

    Memory maps use read-only mode and are reopened after pickling or a fork.
    Only metadata and paths are serialized with the dataset, so a worker never
    receives an open mmap handle from a pickled parent dataset.
    """

    def __init__(self, root, split, expected_stats_id=None):
        self.root = Path(root).expanduser().resolve()
        self.split = str(split)
        self.split_dir = self.root / self.split
        manifest = _read_json(self.split_dir / "manifest.json")
        if manifest.get("complete") is not True:
            raise ValueError("Split is not complete: {}".format(self.split_dir))
        stats_id = manifest.get("stats_id")
        if not isinstance(stats_id, str) or not stats_id:
            raise ValueError("Split manifest has no stats_id")
        if expected_stats_id is not None and stats_id != expected_stats_id:
            raise ValueError("Split uses a different normalization stats_id")
        stats = _read_json(self.root / "normalization_stats.json")
        if stats.get("stats_id") != stats_id:
            raise ValueError("Split and global normalization statistics have different stats_id values")
        if tuple(manifest.get("canonical_leads", ())) != (
            "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"
        ):
            raise ValueError("Split does not use the canonical lead order")
        self.manifest = FrozenMetadata(manifest)
        self.stats_id = stats_id

        records = []
        with (self.split_dir / "records.jsonl").open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "Invalid records.jsonl line {}".format(line_number)
                    ) from exc
                if not isinstance(record, dict):
                    raise ValueError("Each records.jsonl entry must be an object")
                records.append(FrozenMetadata(record))
        self.records = tuple(records)
        if manifest.get("n_records") != len(self.records):
            raise ValueError("Manifest and records.jsonl have different record counts")

        self._signals = None
        self._offsets = None
        self._pid = None
        self._ensure_open()

    def _ensure_open(self):
        pid = os.getpid()
        if self._pid == pid and self._signals is not None and self._offsets is not None:
            return
        signals = np.load(
            self.split_dir / "signals.npy", mmap_mode="r", allow_pickle=False
        )
        offsets = np.load(
            self.split_dir / "offsets.npy", mmap_mode="r", allow_pickle=False
        )
        if signals.ndim != 2 or signals.shape[1] != 12 or signals.dtype != np.float32:
            raise ValueError("signals.npy must have shape (timepoints, 12) and dtype float32")
        if offsets.ndim != 1 or offsets.dtype != np.int64:
            raise ValueError("offsets.npy must be a one-dimensional int64 array")
        if len(offsets) != len(self.records) + 1:
            raise ValueError("offsets.npy must contain one more entry than records.jsonl")
        if offsets[0] != 0 or offsets[-1] != signals.shape[0]:
            raise ValueError("Offsets do not cover the complete signals array")
        if np.any(np.diff(offsets) <= 0):
            raise ValueError("Each record must have a positive length and increasing offsets")
        if self.manifest.get("total_timepoints") != signals.shape[0]:
            raise ValueError("Manifest and signals.npy have different timepoint counts")
        if "shape" in self.manifest and tuple(self.manifest["shape"]) != signals.shape:
            raise ValueError("Manifest shape differs from signals.npy")
        self._signals = signals
        self._offsets = offsets
        self._pid = pid

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("ECG record index out of range")
        self._ensure_open()
        start = int(self._offsets[index])
        stop = int(self._offsets[index + 1])
        signal = self._signals[start:stop].T
        return signal, self.records[index]

    def close(self):
        """Release dataset references; outstanding signal views remain valid."""
        # Do not call mmap.close(): a returned signal may still reference it.
        self._signals = None
        self._offsets = None
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_signals"] = None
        state["_offsets"] = None
        state["_pid"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._signals = None
        self._offsets = None
        self._pid = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


__all__ = ["FrozenMetadata", "NormalizedECGDataset"]
