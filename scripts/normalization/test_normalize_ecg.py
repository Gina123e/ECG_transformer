"""Small artificial-data checks; run with python -m unittest -v test_normalize_ecg."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import multiprocessing
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

import normalize_ecg as normalization
from load_normalized import NormalizedECGDataset


LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def write_record(directory, name, physical_mv, order=None, use_mat=False,
                 explicit_baseline=True, invalid=None):
    """Write tiny, nonclinical calibrated WFDB fixtures with known mV values."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    order = list(range(12)) if order is None else list(order)
    suffix = ".mat" if use_mat else ".dat"
    data_name = name + suffix
    rows = ["{} {} 500 {}".format(name, len(order), len(physical_mv))]
    digital_columns = []
    for column, lead_index in enumerate(order):
        baseline = 123 + column * 7
        unit = "mV" if column % 2 == 0 else "uV"
        unit_factor = 1.0 if unit == "mV" else 1000.0
        gain = 1000.0 if unit == "mV" else 1.0
        digital = np.rint(physical_mv[:, lead_index] * unit_factor * gain + baseline)
        digital_columns.append(digital)
        if explicit_baseline:
            gain_text = "{:g}({})/{}".format(gain, baseline, unit)
            adc_zero = 11  # Must not override an explicit baseline.
        else:
            gain_text = "{:g}/{}".format(gain, unit)
            adc_zero = baseline
        signal_format = "16x1+24" if use_mat else "16"
        rows.append("{} {} {} 16 {} {} 0 0 {}".format(
            data_name, signal_format, gain_text, adc_zero, int(digital[0]), LEADS[lead_index]
        ))
    digital = np.column_stack(digital_columns)
    if invalid is not None:
        digital[1, 0] = invalid
    if use_mat:
        savemat(str(directory / data_name), {"val": digital.T})
    else:
        (directory / data_name).write_bytes(digital.astype("<i2").tobytes())
    header_path = directory / (name + ".hea")
    header_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return header_path


def synthetic_signals():
    scale = (np.arange(12, dtype=np.float64) + 1.0) / 100.0
    bias = np.arange(12, dtype=np.float64) / 20.0
    first = np.array([-3.0, -1.0, 0.0, 2.0, 4.0])[:, None] * scale + bias
    second = np.array([1.0, 3.0, 6.0])[:, None] * scale + bias
    return first, second


def write_loader_fixture(root, split="ptbxl_train"):
    first, second = synthetic_signals()
    combined = np.concatenate((first, second), axis=0)
    normalized = ((combined - combined.mean(axis=0)) / combined.std(axis=0)).astype(np.float32)
    split_dir = Path(root) / split
    split_dir.mkdir(parents=True)
    np.save(str(split_dir / "signals.npy"), normalized)
    np.save(str(split_dir / "offsets.npy"), np.array([0, len(first), len(combined)], dtype=np.int64))
    records = [
        {"record_id": "synthetic-001", "labels": ["artificial_A"],
         "source": "fixtures/a.hea", "extra": {"original_label": 101}},
        {"record_id": "synthetic-002", "labels": ["artificial_B", "artificial_C"],
         "source": "fixtures/b.hea", "extra": {"original_label": 202}},
    ]
    (split_dir / "records.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    manifest = {
        "complete": True, "status": "complete", "stats_id": "synthetic-train-stats",
        "canonical_leads": list(LEADS), "sampling_rate": 500,
        "n_records": 2, "total_timepoints": len(combined), "shape": list(normalized.shape),
    }
    (split_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (Path(root) / "normalization_stats.json").write_text(
        json.dumps({"stats_id": "synthetic-train-stats"}), encoding="utf-8"
    )
    return normalized, records


def write_project_fixture(root):
    """Create all five dataset partitions in the discovery layout."""
    root = Path(root)
    ptb_root = root / "data/1.data/physionet.org/files/ptb-xl/1.0.3"
    first, second = synthetic_signals()
    signals = [first, second, np.full((6, 12), 18.0), np.full((4, 12), -18.0)]
    rows = []
    headers = []
    for index, (fold, values) in enumerate(zip((1, 8, 9, 10), signals), start=1):
        name = "synthetic_{:03d}".format(index)
        header = write_record(ptb_root / "records500", name, values)
        headers.append(header)
        rows.append({
            "ecg_id": str(index), "patient_id": str(index), "strat_fold": str(fold),
            "filename_hr": "records500/" + name, "filename_lr": "records500/" + name,
            "scp_codes": "{'SYNTHETIC_LABEL_%d': 100.0}" % index,
        })
    with (ptb_root / "ptbxl_database.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    external_one = write_record(
        root / "data/2.data/physionet.org/files/ecg-arrhythmia/1.0.0/WFDBRecords",
        "synthetic_external_one", np.full((7, 12), 20.0), use_mat=True
    )
    external_two = write_record(
        root / "data/3.data/training/artificial_source",
        "synthetic_external_two", np.full((9, 12), -20.0), use_mat=True
    )
    for header in (external_one, external_two):
        with header.open("a", encoding="utf-8") as handle:
            handle.write("# Dx: SYNTHETIC_EXTERNAL_LABEL\n")
    return signals, headers, external_one, external_two


def write_repair_fixture(root):
    """Create a malformed artificial header and a technical-only donor."""
    root = Path(root)
    physical, _ = synthetic_signals()
    original = write_record(root / "original", "original", physical, use_mat=True)
    donor = write_record(root / "donor", "original", physical, use_mat=True)
    shutil.copyfile(str(original.with_suffix(".mat")), str(donor.with_suffix(".mat")))
    lines = original.read_text(encoding="utf-8").splitlines()
    merged_first_line = " ".join(
        lines[0].split()[:3] + ["500000/mV"] + lines[1].split()[3:]
    )
    original.write_text(
        merged_first_line + "\n" + "\n".join(lines[2:])
        + "\n# Dx: SYNTHETIC_ORIGINAL_LABEL\n# LabelSource: original-only\n",
        encoding="utf-8",
    )
    with donor.open("a", encoding="utf-8") as handle:
        handle.write("# Dx: SYNTHETIC_DONOR_LABEL\n# LabelSource: donor-only\n")
    entry = {
        "original_header_sha256": normalization.file_sha256(original),
        "original_signal_sha256": normalization.file_sha256(original.with_suffix(".mat")),
        "donor_header_path": str(donor.relative_to(root)),
        "donor_header_sha256": normalization.file_sha256(donor),
        "donor_url": "https://example.invalid/artificial-donor.hea",
    }
    sidecar = root / "header_repairs.json"
    sidecar.write_text(json.dumps({
        "format_version": 1, "repairs": {str(original.relative_to(root)): entry}
    }), encoding="utf-8")
    return original, donor, physical, entry, sidecar


def write_quarantine_fixture(root):
    """Keep usable external records and add two explicitly invalid artificial ones."""
    root = Path(root)
    signals, headers, external_one, external_two = write_project_fixture(root)
    invalid_headers = [
        write_record(external_one.parent, "synthetic_invalid_one", np.full((6, 12), -5.0),
                     use_mat=True, invalid=-32768),
        write_record(external_two.parent, "synthetic_invalid_two", np.full((8, 12), 5.0),
                     use_mat=True, invalid=-32768),
    ]
    exclusions = {}
    for index, (header, dataset) in enumerate(zip(invalid_headers, ("ecg-arrhythmia", "artificial_source"))):
        with header.open("a", encoding="utf-8") as handle:
            handle.write("# Dx: SYNTHETIC_QUARANTINED_LABEL_{}\n".format(index))
        exclusions[str(header.relative_to(root))] = {
            "dataset": dataset,
            "header_sha256": normalization.file_sha256(header),
            "signal_sha256": normalization.file_sha256(header.with_suffix(".mat")),
            "reason": "wfdb_invalid_sample_-32768",
            "invalid_sample_count": 1,
        }
    plan = {
        "format_version": 1, "plan_kind": "quarantine_invalid_external_records",
        "audit_sha256": "a" * 64, "expected_excluded_records": len(exclusions),
        "exclusions": exclusions,
    }
    plan_path = root / "synthetic_quarantine_plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    return headers, invalid_headers, plan, plan_path


def worker_read_dataset(payload, connection):
    """Exercise spawn-process deserialization without adding a Torch dependency."""
    try:
        dataset = pickle.loads(payload)
        signal, metadata = dataset[1]
        connection.send((signal.shape, float(signal.sum()), metadata))
    except Exception as exc:
        connection.send(("error", repr(exc)))
    finally:
        connection.close()


class NormalizationNumericsTests(unittest.TestCase):
    def test_distinct_lead_statistics_match_all_valid_training_timepoints(self):
        first, second = synthetic_signals()
        moments = normalization.RunningMoments()
        moments.update(first)
        moments.update(second)
        expected = np.concatenate((first, second), axis=0)
        self.assertEqual(moments.count, len(expected))
        np.testing.assert_allclose(moments.mean, expected.mean(axis=0), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(moments.std, expected.std(axis=0, ddof=0), rtol=1e-13, atol=1e-13)
        self.assertEqual(np.unique(moments.std).size, 12)

        normalized = normalization.normalize_values(expected, moments.mean, moments.std)
        self.assertEqual(normalized.dtype, np.float32)
        np.testing.assert_allclose(normalized.mean(axis=0), 0.0, atol=2e-6)
        np.testing.assert_allclose(normalized.std(axis=0), 1.0, atol=2e-6)
        fixed_mean, fixed_std = moments.mean.copy(), moments.std.copy()
        for extreme_external in (np.full((3, 12), 1e6), np.full((7, 12), -1e6)):
            normalization.normalize_values(extreme_external, moments.mean, moments.std)
        np.testing.assert_array_equal(moments.mean, fixed_mean)
        np.testing.assert_array_equal(moments.std, fixed_std)

    def test_dat_and_mat_calibration_units_reorder_and_baseline(self):
        physical, _ = synthetic_signals()
        order = [11, 4, 1, 6, 3, 9, 2, 10, 7, 0, 8, 5]
        with tempfile.TemporaryDirectory() as temporary:
            for use_mat in (False, True):
                for explicit_baseline in (False, True):
                    with self.subTest(mat=use_mat, explicit_baseline=explicit_baseline):
                        name = "fixture_{}_{}".format(use_mat, explicit_baseline)
                        header = write_record(temporary, name, physical, order,
                                              use_mat=use_mat,
                                              explicit_baseline=explicit_baseline)
                        result = normalization.read_record(header, sampling_rate=500)
                        self.assertEqual(result.shape, physical.shape)
                        np.testing.assert_allclose(result, physical, atol=1e-12, rtol=1e-12)
                        if use_mat:
                            header.write_text(
                                header.read_text(encoding="utf-8").replace(" 16x1+24 ", " 16x1:0+24 "),
                                encoding="utf-8",
                            )
                            zero_skew = normalization.read_record(header, sampling_rate=500)
                            np.testing.assert_allclose(zero_skew, physical, atol=1e-12, rtol=1e-12)

    def test_missing_lead_missing_file_and_nonfinite_input_are_rejected(self):
        physical, _ = synthetic_signals()
        with tempfile.TemporaryDirectory() as temporary:
            header = write_record(temporary, "missing_lead", physical, order=range(11))
            with self.assertRaises(ValueError):
                normalization.read_record(header, sampling_rate=500)
            header = write_record(temporary, "missing_file", physical)
            header.with_suffix(".dat").unlink()
            with self.assertRaises((OSError, ValueError)):
                normalization.read_record(header, sampling_rate=500)
            for invalid in (np.nan, np.inf, -np.inf):
                with self.subTest(invalid=invalid):
                    header = write_record(temporary, "nonfinite", physical,
                                          use_mat=True, invalid=invalid)
                    with self.assertRaises(ValueError):
                        normalization.read_record(header, sampling_rate=500)
            header = write_record(temporary, "wfdb_missing_sample", physical, invalid=-32768)
            with self.assertRaises(ValueError):
                normalization.read_record(header, sampling_rate=500)
            for unsupported_format in ("16x2+24", "16x1:1+24"):
                with self.subTest(signal_format=unsupported_format):
                    header = write_record(temporary, "unsupported_format", physical, use_mat=True)
                    header.write_text(
                        header.read_text(encoding="utf-8").replace(" 16x1+24 ", " {} ".format(unsupported_format)),
                        encoding="utf-8",
                    )
                    with self.assertRaises(ValueError):
                        normalization.read_record(header, sampling_rate=500)
            header = write_record(temporary, "malformed_sample_count", physical, use_mat=True)
            lines = header.read_text(encoding="utf-8").splitlines()
            fields = lines[0].split()
            fields[3] = "500000/mV"
            lines[0] = " ".join(fields)
            header.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError) as caught:
                normalization.read_record(header, sampling_rate=500)
            self.assertIn(str(header), str(caught.exception))
            self.assertIn("sample-count", str(caught.exception))
            self.assertNotIn("500000/mV", str(caught.exception))


class HeaderRepairTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.original, self.donor, self.physical, self.entry, self.sidecar = write_repair_fixture(self.root)
        self.trusted_patch = patch.dict(normalization.TRUSTED_HEADER_REPAIRS, self._trusted_entry())
        self.trusted_patch.start()
        self.addCleanup(self.trusted_patch.stop)

    def _trusted_entry(self):
        return {self.entry["original_header_sha256"]: {
            "donor_header_sha256": self.entry["donor_header_sha256"],
            "original_signal_sha256": self.entry["original_signal_sha256"],
        }}

    def _write_sidecar(self):
        self.sidecar.write_text(json.dumps({
            "format_version": 1,
            "repairs": {str(self.original.relative_to(self.root)): self.entry},
        }), encoding="utf-8")

    def _repair(self):
        return normalization.load_header_repairs(self.sidecar, self.root)[self.original.resolve()]

    def _record(self, repair):
        return normalization.make_record(
            self.original,
            {"record_id": "synthetic-original", "labels": ["ORIGINAL_LABEL"]},
            self.root, 500, repair=repair,
        )

    def test_donor_repairs_technical_fields_and_preserves_original_labels(self):
        before = self.original.read_bytes()
        with self.assertRaises(ValueError):
            normalization.parse_header(self.original)
        repair = self._repair()
        header = normalization.parse_header(self.original, repair=repair)
        result = normalization.read_record(self.original, 500, repair=repair)
        np.testing.assert_allclose(result, self.physical, atol=1e-12, rtol=1e-12)
        self.assertIn("Dx: SYNTHETIC_ORIGINAL_LABEL", header.comments)
        self.assertIn("LabelSource: original-only", header.comments)
        self.assertNotIn("Dx: SYNTHETIC_DONOR_LABEL", header.comments)
        self.assertNotIn("LabelSource: donor-only", header.comments)
        self.assertEqual(self.original.read_bytes(), before)
        record = self._record(repair)
        self.assertEqual(record.metadata["record_id"], "synthetic-original")
        self.assertEqual(record.metadata["labels"], ["ORIGINAL_LABEL"])
        self.assertIn("Dx: SYNTHETIC_ORIGINAL_LABEL", record.metadata["header_comments"])
        self.assertNotIn("Dx: SYNTHETIC_DONOR_LABEL", record.metadata["header_comments"])

    def test_original_header_donor_header_and_signal_hashes_are_enforced(self):
        for path in (self.original, self.donor, self.original.with_suffix(".mat")):
            with self.subTest(path=path.name, parent=path.parent.name):
                before = path.read_bytes()
                try:
                    modified = bytearray(before)
                    modified[len(modified) // 2] ^= 1
                    path.write_bytes(modified)
                    with self.assertRaises(ValueError):
                        repair = self._repair()
                        normalization.read_record(self.original, 500, repair=repair)
                finally:
                    path.write_bytes(before)
        # A self-consistent sidecar is insufficient without explicit authorization.
        with patch.dict(normalization.TRUSTED_HEADER_REPAIRS, {}, clear=True):
            with self.assertRaises(ValueError):
                repair = self._repair()
                normalization.read_record(self.original, 500, repair=repair)

    def test_disagreement_with_an_intact_original_lead_is_rejected(self):
        lines = self.original.read_text(encoding="utf-8").splitlines()
        fields = lines[1].split()
        gain, calibration_suffix = fields[2].split("(", 1)
        fields[2] = "{:g}({}".format(float(gain) * 2.0, calibration_suffix)
        lines[1] = " ".join(fields)
        self.original.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.entry["original_header_sha256"] = normalization.file_sha256(self.original)
        self._write_sidecar()
        # Pass the exact-hash gate to specifically exercise the semantic check.
        with patch.dict(normalization.TRUSTED_HEADER_REPAIRS, self._trusted_entry()):
            with self.assertRaises(ValueError):
                repair = self._repair()
                normalization.read_record(self.original, 500, repair=repair)

    def test_effective_header_digest_invalidates_input_identity(self):
        repair = self._repair()
        header = normalization.parse_header(self.original, repair=repair)
        record = self._record(repair)
        self.assertEqual(record.signature["effective_header_sha256"], header.effective_header_sha256)
        self.assertNotEqual(header.effective_header_sha256, self.entry["original_header_sha256"])
        original_split = normalization.make_split("synthetic_external", "external_test_1", [record])
        changed_record = replace(record, signature={
            **record.signature, "effective_header_sha256": "0" * 64,
        })
        changed_split = normalization.make_split("synthetic_external", "external_test_1", [changed_record])
        self.assertNotEqual(original_split.input_id, changed_split.input_id)

    def test_joined_record_and_signal_line_is_split_losslessly(self):
        path = write_record(self.root / "joined", "joined", self.physical, use_mat=True)
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text(
            lines[0] + " " + lines[1] + "\n" + "\n".join(lines[2:])
            + "\n# Dx: SYNTHETIC_JOINED_ORIGINAL_LABEL\n",
            encoding="utf-8",
        )
        before = path.read_bytes()
        entry = {
            "repair_kind": "split_joined_record_signal_line",
            "original_header_sha256": normalization.file_sha256(path),
            "original_signal_sha256": normalization.file_sha256(path.with_suffix(".mat")),
        }
        sidecar = self.root / "joined_repairs.json"
        sidecar.write_text(json.dumps({
            "format_version": 1, "repairs": {str(path.relative_to(self.root)): entry},
        }), encoding="utf-8")
        trusted = {entry["original_header_sha256"]: {
            "repair_kind": entry["repair_kind"],
            "original_signal_sha256": entry["original_signal_sha256"],
        }}
        with patch.dict(normalization.TRUSTED_HEADER_REPAIRS, trusted):
            repair = normalization.load_header_repairs(sidecar, self.root)[path.resolve()]
            result = normalization.read_record(path, 500, repair=repair)
            np.testing.assert_allclose(result, self.physical, atol=1e-12, rtol=1e-12)
            record = normalization.make_record(
                path, {"record_id": "synthetic-joined", "labels": ["JOINED_ORIGINAL"]},
                self.root, 500, repair=repair,
            )
            self.assertEqual(record.metadata["record_id"], "synthetic-joined")
            self.assertEqual(record.metadata["labels"], ["JOINED_ORIGINAL"])
            self.assertIn("Dx: SYNTHETIC_JOINED_ORIGINAL_LABEL", record.metadata["header_comments"])
            self.assertEqual(path.read_bytes(), before)
            waveform = path.with_suffix(".mat")
            modified = bytearray(waveform.read_bytes())
            modified[-1] ^= 1
            waveform.write_bytes(modified)
            with self.assertRaises(ValueError):
                normalization.read_record(path, 500, repair=repair)


class EndToEndNormalizationTests(unittest.TestCase):
    def test_five_splits_use_only_train_statistics_and_stale_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "project"
            signals, headers, external_one, external_two = write_project_fixture(project)

            def arguments(output, stats_file=None):
                return argparse.Namespace(
                    project_root=str(project), output_dir=str(output), sampling_rate=500,
                    challenge_sources="artificial_source", stats_file=stats_file, epsilon=1e-8,
                    source_manifest_dir=None,
                )

            output_a = root / "normalized_a"
            manifest_a = normalization.run(arguments(output_a))
            stats_a = json.loads((output_a / "normalization_stats.json").read_text())
            train = np.concatenate(signals[:2], axis=0)
            np.testing.assert_allclose(stats_a["mean"], train.mean(axis=0), atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(stats_a["std"], train.std(axis=0), atol=1e-12, rtol=1e-12)
            self.assertEqual(stats_a["training_record_count"], 2)
            self.assertEqual(stats_a["timepoints_per_lead"], 8)
            self.assertEqual(len(manifest_a["splits"]), 5)
            expected_names = {
                "ptbxl_train", "ptbxl_validation", "ptbxl_test",
                "external1_ecg_arrhythmia", "external2_artificial_source",
            }
            self.assertEqual({split["name"] for split in manifest_a["splits"]}, expected_names)
            for split in manifest_a["splits"]:
                dataset = NormalizedECGDataset(output_a, split["name"])
                self.assertEqual(dataset.stats_id, stats_a["stats_id"])
                for index in range(len(dataset)):
                    signal, metadata = dataset[index]
                    raw = normalization.read_record(project / metadata["source_header"], 500)
                    expected = ((raw - np.asarray(stats_a["mean"])) / np.asarray(stats_a["std"])).astype(np.float32)
                    np.testing.assert_allclose(signal, expected.T, atol=2e-6, rtol=2e-6)
                    self.assertEqual(signal.shape[1], metadata["n_samples"])
                if split["role"] == "train":
                    self.assertEqual(dataset[0][1]["scp_codes"], "{'SYNTHETIC_LABEL_1': 100.0}")
                    self.assertEqual(dataset[0][0].shape[1], 5)
                    self.assertEqual(dataset[1][0].shape[1], 3)
                elif split["role"] in ("external_test_1", "external_test_2"):
                    self.assertIn("Dx: SYNTHETIC_EXTERNAL_LABEL", dataset[0][1]["header_comments"])

            # Changing every non-training partition must not alter fitted stats.
            for index, header in enumerate(headers[2:]):
                write_record(header.parent, header.stem,
                             np.full((signals[index + 2].shape[0], 12), (-1) ** index * 25.0))
            write_record(external_one.parent, external_one.stem,
                         np.full((7, 12), -25.0), use_mat=True)
            write_record(external_two.parent, external_two.stem,
                         np.full((9, 12), 25.0), use_mat=True)
            output_b = root / "normalized_b"
            manifest_b = normalization.run(arguments(output_b))
            stats_b = json.loads((output_b / "normalization_stats.json").read_text())
            self.assertEqual(stats_a, stats_b)
            self.assertEqual(manifest_a["stats_id"], manifest_b["stats_id"])
            np.testing.assert_array_equal(
                np.load(str(output_a / "ptbxl_train/signals.npy")),
                np.load(str(output_b / "ptbxl_train/signals.npy")),
            )
            # Same inputs may safely reuse the validated output cache.
            manifest_reused = normalization.run(arguments(output_b))
            self.assertEqual(manifest_reused["run_id"], manifest_b["run_id"])

            # Changing a train source invalidates both saved stats and old outputs.
            changed = signals[0].copy()
            changed[1, 0] += 0.1
            write_record(headers[0].parent, headers[0].stem, changed)
            before = (output_b / "normalization_stats.json").read_bytes()
            with self.assertRaises(ValueError):
                normalization.run(arguments(output_b))
            self.assertEqual((output_b / "normalization_stats.json").read_bytes(), before)
            with self.assertRaises(ValueError):
                normalization.run(arguments(
                    root / "normalized_stale_stats", str(output_a / "normalization_stats.json")
                ))


class QuarantinePlanTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.project = self.root / "project"
        self.train_headers, self.invalid_headers, self.plan, self.plan_path = write_quarantine_fixture(self.project)

    def _arguments(self, output, quarantine_plan=None):
        return argparse.Namespace(
            project_root=str(self.project), output_dir=str(output), sampling_rate=500,
            challenge_sources="artificial_source", stats_file=None, epsilon=1e-8,
            source_manifest_dir=None, header_repairs=None,
            quarantine_plan=str(quarantine_plan) if quarantine_plan else None,
        )

    def _splits(self):
        return normalization.discover_datasets(self.project, 500, ["artificial_source"])

    def _write_plan(self):
        self.plan_path.write_text(json.dumps(self.plan), encoding="utf-8")

    def test_explicit_external_quarantine_preserves_audit_counts_and_ptb_cache(self):
        output = self.root / "normalized"
        source_splits = self._splits()
        original_metadata = {
            record.signature["header"]: record.metadata
            for split in source_splits for record in split.records
        }
        raw_files = {
            path: path.read_bytes()
            for header in self.invalid_headers for path in (header, header.with_suffix(".mat"))
        }
        # No flag means no exclusions: invalid external samples must stop the run.
        with self.assertRaises(ValueError):
            normalization.run(self._arguments(output))
        self.assertFalse((output / "manifest.json").exists())
        self.assertFalse((output / "quarantine").exists())
        cache_paths = [output / "normalization_stats.json"] + [
            output / split / filename
            for split in ("ptbxl_train", "ptbxl_validation", "ptbxl_test")
            for filename in ("signals.npy", "offsets.npy", "records.jsonl", "manifest.json")
        ]
        cached = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in cache_paths}
        saved_stats = json.loads(cached[output / "normalization_stats.json"][0])

        updated_splits, info = normalization.apply_quarantine_plan(source_splits, self.project, self.plan_path)
        for before, after in zip(source_splits[:3], updated_splits[:3]):
            self.assertEqual(before.input_id, after.input_id)
            self.assertEqual(before.records, after.records)
            self.assertEqual(after.quarantined, [])
        self.assertEqual(info["excluded_count"], 2)
        manifest = normalization.run(self._arguments(output, self.plan_path))
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["stats_id"], saved_stats["stats_id"])
        for path, (contents, mtime) in cached.items():
            self.assertEqual(path.read_bytes(), contents)
            self.assertEqual(path.stat().st_mtime_ns, mtime)
        for path, contents in raw_files.items():
            self.assertEqual(path.read_bytes(), contents)

        counts = manifest["quarantine"]["counts"]
        self.assertEqual(sum(item["original_count"] for item in counts), 8)
        self.assertEqual(sum(item["usable_count"] for item in counts), 6)
        self.assertEqual(sum(item["excluded_count"] for item in counts), 2)
        for item in counts:
            self.assertEqual(item["original_count"], item["usable_count"] + item["excluded_count"])
            dataset = NormalizedECGDataset(output, item["name"])
            self.assertEqual(len(dataset), item["usable_count"])
            if item["role"] in ("external_test_1", "external_test_2"):
                self.assertEqual(item["original_count"], 2)
                self.assertEqual(item["excluded_count"], 1)
                self.assertEqual(dataset.manifest["quarantine"]["original_count"], 2)
                self.assertNotIn("invalid", dataset[0][1]["record_id"])
        with (output / "quarantine/records.jsonl").open(encoding="utf-8") as handle:
            quarantined = [json.loads(line) for line in handle]
        self.assertEqual(len(quarantined), 2)
        self.assertEqual({record["source_header"] for record in quarantined}, set(self.plan["exclusions"]))
        for record in quarantined:
            source = record["source_header"]
            audit = record.pop("quarantine")
            self.assertEqual(record, original_metadata[source])
            self.assertEqual(audit["entry"], self.plan["exclusions"][source])
            self.assertEqual(audit["invalid_sample_count"], 1)
            self.assertTrue(any("SYNTHETIC_QUARANTINED_LABEL" in comment for comment in record["header_comments"]))

    def test_training_records_and_valid_external_records_cannot_be_quarantined(self):
        for name in ("ptbxl_train", "external1_ecg_arrhythmia"):
            with self.subTest(split=name):
                split = next(split for split in self._splits() if split.name == name)
                record = next(record for record in split.records if "invalid" not in record.header.path.stem)
                if name == "ptbxl_train":
                    waveform = record.header.data_file
                    values = np.fromfile(str(waveform), dtype="<i2").reshape(-1, 12)
                    values[1, 0] = -32768
                    waveform.write_bytes(values.tobytes())
                relative = str(record.header.path.relative_to(self.project))
                self.plan["exclusions"] = {relative: {
                    "dataset": record.metadata["source"],
                    "header_sha256": normalization.file_sha256(record.header.path),
                    "signal_sha256": normalization.file_sha256(record.header.data_file),
                    "reason": "wfdb_invalid_sample_-32768", "invalid_sample_count": 1,
                }}
                self.plan["expected_excluded_records"] = 1
                self._write_plan()
                with self.assertRaises(ValueError):
                    normalization.apply_quarantine_plan(self._splits(), self.project, self.plan_path)

    def test_stale_source_hashes_and_incorrect_invalid_counts_are_rejected(self):
        for path in (self.invalid_headers[0], self.invalid_headers[0].with_suffix(".mat")):
            with self.subTest(source=path.suffix):
                before = path.read_bytes()
                try:
                    if path.suffix == ".hea":
                        path.write_bytes(before + b"# artificial changed metadata\n")
                    else:
                        modified = bytearray(before)
                        modified[-1] ^= 1
                        path.write_bytes(modified)
                    with self.assertRaises(ValueError):
                        normalization.apply_quarantine_plan(self._splits(), self.project, self.plan_path)
                finally:
                    path.write_bytes(before)
        first_entry = next(iter(self.plan["exclusions"].values()))
        first_entry["invalid_sample_count"] = 2
        self._write_plan()
        with self.assertRaises(ValueError):
            normalization.apply_quarantine_plan(self._splits(), self.project, self.plan_path)


class NormalizedLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.expected, self.original_records = write_loader_fixture(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def test_lengths_offsets_original_metadata_and_no_second_normalization(self):
        dataset = NormalizedECGDataset(self.root, "ptbxl_train")
        self.assertEqual(len(dataset), 2)
        first, first_metadata = dataset[0]
        second, second_metadata = dataset[1]
        self.assertEqual(first.shape, (12, 5))
        self.assertEqual(second.shape, (12, 3))
        np.testing.assert_array_equal(first, self.expected[:5].T)
        np.testing.assert_array_equal(second, self.expected[5:].T)
        self.assertEqual(first_metadata["record_id"], "synthetic-001")
        self.assertEqual(second_metadata["labels"], ("artificial_B", "artificial_C"))
        self.assertEqual(second_metadata["extra"]["original_label"], 202)
        self.assertEqual(second_metadata["source"], "fixtures/b.hea")
        np.testing.assert_array_equal(dataset[-1][0], second)
        with self.assertRaises(IndexError):
            dataset[2]
        with self.assertRaises(IndexError):
            dataset[-3]
        with self.assertRaises(ValueError):
            first[0, 0] = 0
        with self.assertRaises(TypeError):
            first_metadata["labels"] = ()
        with self.assertRaises(TypeError):
            first_metadata["extra"]["original_label"] = -1

    def test_pickle_reopens_memmaps_and_metadata_can_cross_worker_boundary(self):
        dataset = NormalizedECGDataset(self.root, "ptbxl_train")
        dataset[0]
        payload = pickle.dumps(dataset)
        restored = pickle.loads(payload)
        self.assertIsNone(restored._signals)
        self.assertIsNone(restored._offsets)
        np.testing.assert_array_equal(restored[1][0], self.expected[5:].T)
        self.assertFalse(restored[1][0].flags.writeable)
        metadata = pickle.loads(pickle.dumps(restored[1][1]))
        self.assertEqual(metadata["labels"], ("artificial_B", "artificial_C"))

        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe(duplex=False)
        process = context.Process(target=worker_read_dataset, args=(payload, child))
        process.start()
        child.close()
        try:
            self.assertTrue(parent.poll(15), "spawn worker did not return within 15 seconds")
            result = parent.recv()
            self.assertEqual(result[0], (12, 3), result)
            self.assertAlmostEqual(result[1], float(self.expected[5:].sum()), places=5)
            self.assertEqual(result[2]["record_id"], "synthetic-002")
            process.join(5)
            self.assertEqual(process.exitcode, 0)
        finally:
            parent.close()
            if process.is_alive():
                process.terminate()
                process.join(5)

    def test_incomplete_output_stats_mismatch_and_corrupt_offsets_are_rejected(self):
        with self.assertRaises(ValueError):
            NormalizedECGDataset(self.root, "ptbxl_train", expected_stats_id="different")
        split_dir = self.root / "ptbxl_train"
        np.save(str(split_dir / "offsets.npy"), np.array([0, 6, 7], dtype=np.int64))
        with self.assertRaises(ValueError):
            NormalizedECGDataset(self.root, "ptbxl_train")
        np.save(str(split_dir / "offsets.npy"), np.array([0, 5, 8], dtype=np.int64))
        manifest_path = split_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["complete"] = False
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(ValueError):
            NormalizedECGDataset(self.root, "ptbxl_train")


class PTBXLExtractionTests(unittest.TestCase):
    """Check the separate fold-export step using only synthetic 500 Hz ECGs."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.project = Path(self.temporary.name) / "project"
        self.source = self.project / "data/1.data/physionet.org/files/ptb-xl/1.0.3"
        self.manifests = self.project / "manifests"
        self.manifests.mkdir(parents=True)
        self.output = self.project / "export"
        self.headers = []
        self.rows = []
        for fold in range(1, 11):
            name = "synthetic_{:02d}".format(fold)
            values = (np.arange(5000)[:, None] % 100) * 0.001 + np.arange(12)[None, :] * 0.01 + fold * 0.1
            self.headers.append(write_record(self.source / "records500", name, values, order=list(reversed(range(12)))))
            self.rows.append({"ecg_id": str(fold), "patient_id": str(1000 + fold), "strat_fold": str(fold),
                              "filename_hr": "records500/" + name, "scp_codes": "{'SYNTHETIC_é': 100.0}",
                              "synthetic_note": "quoted, field; preserved"})
        self._write_database()
        here = Path(__file__).resolve().parent
        self.script = here / "1_extract_ptbxl.py"
        if not self.script.is_file():
            self.script = here.parent.parent / "1_data_check/1_extract_ptbxl.py"
        self.assertTrue(self.script.is_file())

    def _write_database(self):
        with (self.source / "ptbxl_database.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        entries = ["{}  {}".format(normalization.file_sha256(path), path.relative_to(self.source).as_posix())
                   for path in sorted(self.source.rglob("*")) if path.is_file()]
        (self.manifests / "ptbxl.SHA256SUMS.txt").write_text("\n".join(entries) + "\n")

    def invoke(self, *extra):
        result = subprocess.run([sys.executable, str(self.script), "--project-root", str(self.project),
                                 "--output-dir", str(self.output), "--source-manifest-dir", str(self.manifests),
                                 *extra], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return result

    def assert_success(self, result):
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_fold_archives_preserve_values_metadata_and_reuse(self):
        self.assert_success(self.invoke())
        for name, indices in (("train", range(8)), ("validation", [8]), ("test", [9])):
            with np.load(self.output / (name + ".npz"), allow_pickle=False) as data:
                values = data["X"]
                self.assertEqual(values.shape, (len(indices), 12, 5000))
                self.assertEqual(values.dtype, np.float64)
                self.assertFalse(bool(data["normalization_applied"]))
                self.assertEqual(str(data["physical_unit"]), "mV")
                self.assertEqual(int(data["sampling_rate"]), 500)
                self.assertEqual(data["lead_names"].tolist(), list(LEADS))
                for key in data.files:
                    self.assertNotEqual(data[key].dtype.kind, "O")
                for local_index, source_index in enumerate(indices):
                    expected = normalization.read_record(self.headers[source_index], 500).T
                    np.testing.assert_array_equal(values[local_index], expected)
                    self.assertEqual(int(data["ecg_id"][local_index]), source_index + 1)
                    self.assertEqual(int(data["strat_fold"][local_index]), source_index + 1)
                    self.assertEqual(str(data["scp_codes"][local_index]), self.rows[source_index]["scp_codes"])
                    self.assertEqual(json.loads(str(data["metadata_json"][local_index])), self.rows[source_index])
        before = {path.name: (path.stat().st_mtime_ns, normalization.file_sha256(path)) for path in self.output.glob("*.npz")}
        self.assert_success(self.invoke())
        self.assert_success(self.invoke("--verify"))
        after = {path.name: (path.stat().st_mtime_ns, normalization.file_sha256(path)) for path in self.output.glob("*.npz")}
        self.assertEqual(before, after)

    def test_cross_partition_patient_is_rejected(self):
        self.rows[8]["patient_id"] = self.rows[0]["patient_id"]
        self._write_database()
        self.assertNotEqual(self.invoke().returncode, 0)
        self.assertFalse(any(self.output.glob("*.npz")))

    def test_waveform_change_cannot_reuse_cache(self):
        self.assert_success(self.invoke())
        path = self.headers[0].with_suffix(".dat")
        changed = bytearray(path.read_bytes())
        changed[0] ^= 1
        path.write_bytes(changed)
        before = normalization.file_sha256(self.output / "train.npz")
        self.assertNotEqual(self.invoke().returncode, 0)
        self.assertEqual(normalization.file_sha256(self.output / "train.npz"), before)

    def test_modified_archive_is_rejected(self):
        self.assert_success(self.invoke())
        with (self.output / "train.npz").open("ab") as handle:
            handle.write(b"synthetic_tamper")
        before = normalization.file_sha256(self.output / "train.npz")
        self.assertNotEqual(self.invoke("--verify").returncode, 0)
        self.assertEqual(normalization.file_sha256(self.output / "train.npz"), before)


class TrainingNPZTests(unittest.TestCase):
    """Exercise the model-ready export with small, artificial ECG records only."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.project = Path(self.temporary.name) / "project"
        self.source = self.project / "data/1.data/physionet.org/files/ptb-xl/1.0.3"
        self.normalized = self.project / "data_normalized_500hz"
        self.output = self.normalized
        self.labels = self.project / "ptbxl_splits.csv"
        here = Path(__file__).resolve().parent
        script = here / "3_export_training_npz.py"
        if not script.is_file():
            script = here.parent.parent / "1_data_check/3_export_training_npz.py"
        self.assertTrue(script.is_file(), str(script))
        name = "training_npz_export_under_test"
        spec = importlib.util.spec_from_file_location(name, script)
        self.exporter = importlib.util.module_from_spec(spec)
        previous = sys.modules.get(name)
        sys.modules[name] = self.exporter
        self.addCleanup(self._restore_module, name, previous)
        spec.loader.exec_module(self.exporter)

        self.rows, self.label_rows = [], []
        # All seven saved classes are present, with four-class records first.
        # Deliberately conflicting indicators catch an accidental new argmax.
        self.source_labels = (0, 1, 3, 6, 2, 4, 5, 0, 6)
        for index, source_label in enumerate(self.source_labels, start=1):
            fold = index if index <= 7 else (9 if index == 8 else 10)
            basename = "{:05d}_hr".format(index)
            times = np.arange(5000, dtype=np.float64)[:, None]
            values = (times % 137) * 0.001 + np.arange(12)[None, :] * 0.01 + index * 0.05
            write_record(self.source / "records500/00000", basename, values)
            self.rows.append({
                "ecg_id": str(index), "patient_id": str(1000 + index),
                "strat_fold": str(fold), "filename_hr": "records500/00000/" + basename,
                "scp_codes": "{'SYNTHETIC_WRONG_TARGET': 100.0}",
            })
            self.label_rows.append({
                "patient": "HR{:05d}".format(index), "label": str(source_label),
                "file_name": "synthetic/HR{:05d}.hea".format(index),
                "split": "val" if index <= 7 else "train",
                "normal": "0", "cd": "0", "mi": "100", "sttc": "0",
                "other": "0", "afib": "0", "hyp": "0",
            })
        self._write_csv(self.source / "ptbxl_database.csv", self.rows)
        self._write_csv(self.labels, self.label_rows)
        for relative, basename in (
            ("data/2.data/physionet.org/files/ecg-arrhythmia/1.0.0/WFDBRecords", "synthetic_external_one"),
            ("data/3.data/training/artificial_source", "synthetic_external_two"),
        ):
            header = write_record(self.project / relative, basename, np.full((5, 12), 0.2), use_mat=True)
            with header.open("a", encoding="utf-8") as handle:
                handle.write("# Dx: SYNTHETIC_EXTERNAL_LABEL\n")
        normalization.run(argparse.Namespace(
            project_root=str(self.project), output_dir=str(self.normalized), sampling_rate=500,
            challenge_sources="artificial_source", stats_file=None, epsilon=1e-8,
            source_manifest_dir=None,
        ))

    @staticmethod
    def _restore_module(name, previous):
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous

    @staticmethod
    def _write_csv(path, rows):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def _snapshot_archives(self):
        return {path.name: (path.stat().st_mtime_ns, normalization.file_sha256(path))
                for path in self.output.glob("*.npz")}

    def _run(self, verify=False, expected_hash=None):
        expected_hash = expected_hash or normalization.file_sha256(self.labels)
        arguments = argparse.Namespace(
            project_root=str(self.project), normalized_dir=str(self.normalized),
            label_csv=str(self.labels), compression="stored", verify=verify,
        )
        with patch.object(self.exporter, "LABEL_SHA256", expected_hash), patch.object(
            self.exporter, "SOURCE_COUNTS", {"train": 7, "validation": 1, "test": 1}
        ):
            return self.exporter.run(arguments)

    def _records(self, split):
        return [json.loads(line) for line in
                (self.normalized / ("ptbxl_" + split) / "records.jsonl").read_text().splitlines()]

    def _replace_manifest_hash(self, split, old_hash, new_hash):
        """Re-seal a deliberately changed fixture, to reach semantic validators."""
        def replacement(value, before, after):
            if isinstance(value, dict):
                return {key: replacement(item, before, after) for key, item in value.items()}
            if isinstance(value, list):
                return [replacement(item, before, after) for item in value]
            return after if value == before else value

        split_manifest = self.normalized / ("ptbxl_" + split) / "manifest.json"
        previous_manifest_hash = normalization.file_sha256(split_manifest)
        data = json.loads(split_manifest.read_text())
        split_manifest.write_text(json.dumps(replacement(data, old_hash, new_hash)))
        root_manifest = self.normalized / "manifest.json"
        data = replacement(json.loads(root_manifest.read_text()), old_hash, new_hash)
        data = replacement(data, previous_manifest_hash, normalization.file_sha256(split_manifest))
        root_manifest.write_text(json.dumps(data))

    def test_saved_single_label_controls_mapping_and_exclusions(self):
        references = self.exporter.read_reference_labels(
            self.labels, expected_sha256=normalization.file_sha256(self.labels))
        selected, excluded = self.exporter.select_records(
            self._records("train"), references, tuple(range(1, 9)))
        self.assertEqual([record["source_label"] for record in selected], [0, 1, 3, 6])
        self.assertEqual([record["y"] for record in selected], [0, 1, 2, 3])
        self.assertEqual([record["source_label"] for record in excluded], [2, 4, 5])
        self.assertEqual([record["ecg_id"] for record in selected], [1, 2, 3, 4])
        self.assertTrue(all(record["exclusion_reason"] for record in excluded))

    def test_wrong_fold_and_real_patient_leakage_are_rejected(self):
        references = self.exporter.read_reference_labels(
            self.labels, expected_sha256=normalization.file_sha256(self.labels))
        with self.assertRaisesRegex(ValueError, "Fold mismatch"):
            self.exporter.select_records(self._records("train"), references, (9,))

        # Use the real patient identity, not distinct record IDs HR00001/HR00008.
        patient = self._records("train")[0]["patient_id"]
        records = self._records("validation")
        records[0]["patient_id"] = patient
        records[0]["ptbxl_metadata"]["patient_id"] = patient
        path = self.normalized / "ptbxl_validation/records.jsonl"
        old_hash = normalization.file_sha256(path)
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
        self._replace_manifest_hash("validation", old_hash, normalization.file_sha256(path))
        with self.assertRaisesRegex(ValueError, "Patients overlap"):
            self._run()
        self.assertEqual(self._snapshot_archives(), {})

    def test_archives_are_exact_crops_with_training_dtypes_and_reusable(self):
        summary = self._run()
        self.assertTrue(summary["complete"])
        expected_ids = {"train": [1, 2, 3, 4], "validation": [8], "test": [9]}
        expected_targets = {"train": [0, 1, 2, 3], "validation": [0], "test": [3]}
        expected_folds = {"train": [1, 2, 3, 4], "validation": [9], "test": [10]}
        for split in expected_ids:
            with self.subTest(split=split), np.load(self.output / (split + ".npz"), allow_pickle=False) as archive:
                self.assertEqual(archive["X"].shape, (len(expected_ids[split]), 12, 2500))
                self.assertEqual(archive["X"].dtype, np.float32)
                self.assertEqual(archive["y"].dtype, np.int64)
                self.assertEqual(archive["y"].tolist(), expected_targets[split])
                self.assertEqual(archive["ecg_id"].tolist(), expected_ids[split])
                self.assertEqual(archive["strat_fold"].tolist(), expected_folds[split])
                self.assertEqual(archive["lead_names"].tolist(), list(LEADS))
                self.assertTrue(bool(archive["normalization_applied"]))
                self.assertTrue(np.isfinite(archive["X"]).all())
                for key in archive.files:
                    self.assertNotEqual(archive[key].dtype.kind, "O", key)
                source = NormalizedECGDataset(self.normalized, "ptbxl_" + split)
                for local_index, original_index in enumerate(archive["original_index"]):
                    expected, _ = source[int(original_index)]
                    np.testing.assert_array_equal(archive["X"][local_index], expected[:, :2500])
        before = self._snapshot_archives()
        self._run()
        self._run(verify=True)
        self.assertEqual(self._snapshot_archives(), before)

    def test_wrong_label_checksum_is_rejected_before_publication(self):
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.exporter.read_reference_labels(self.labels, expected_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self._run(expected_hash="0" * 64)
        self.assertEqual(self._snapshot_archives(), {})

    def test_changed_normalized_source_cannot_reuse_or_overwrite_cache(self):
        self._run()
        before = self._snapshot_archives()
        path = self.normalized / "ptbxl_train/signals.npy"
        old_hash = normalization.file_sha256(path)
        values = np.load(path, allow_pickle=False)
        values[0, 0] += np.float32(0.25)
        np.save(path, values, allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "Source checksum mismatch"):
            self._run()
        self.assertEqual(self._snapshot_archives(), before)
        # Even a consistently re-sealed source represents a different dataset.
        self._replace_manifest_hash("train", old_hash, normalization.file_sha256(path))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self._run()
        self.assertEqual(self._snapshot_archives(), before)

    def test_tampered_archive_is_rejected_without_overwrite(self):
        self._run()
        with (self.output / "train.npz").open("ab") as handle:
            handle.write(b"synthetic_tampering")
        before = self._snapshot_archives()
        for verify in (True, False):
            with self.subTest(verify=verify), self.assertRaisesRegex(ValueError, "NPZ checksum"):
                self._run(verify=verify)
            self.assertEqual(self._snapshot_archives(), before)


if __name__ == "__main__":
    unittest.main()
