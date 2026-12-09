#!/usr/bin/env python3
"""Frozen best-V2 Grad-CAM: one inference/report entry, no training or parameter edits."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import shlex
import shutil
import sys
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from scipy.stats import rankdata
from model import train
from model.common import protocol as h
import reproduce

CLASSES = list(h.CLASSES)
COHORTS = list(h.COHORTS)
LAYERS = ("cnn", "transformer", "transformer_input")
REFERENCE = ROOT / "model/runs/main_v2/main_v2_valf1_earlystop_seed44"
LOG = logging.getLogger("gradcam")


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, sort_keys=True) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require(test, message):
    if not test:
        raise RuntimeError(message)


def normalize(cam):
    peak = cam.max(axis=1, keepdims=True)
    return np.divide(cam, peak, out=np.zeros_like(cam), where=peak > 0)


def cam_from_activation(activation, gradient):
    """A/G have [B,100,256]. Spatial-mean gradient, then channel sum, then ReLU."""
    alpha = gradient.mean(dim=1)
    signed = (activation * alpha[:, None, :]).sum(dim=2)
    positive = signed.clamp_min(0)
    return {"alpha": alpha, "signed": signed, "cam": positive}


def attribute(model, x, targets, features=False):
    captured = {}

    def cnn_hook(module, inputs, output):
        captured["cnn"] = output

    def output_hook(module, inputs, output):
        captured["transformer"] = output

    def input_hook(module, inputs):
        captured["transformer_input"] = inputs[0]

    handles = [model.cnn_fusion.register_forward_hook(cnn_hook),
               model.transformer_encoder.register_forward_hook(output_hook),
               model.transformer_encoder.layers[-1].register_forward_pre_hook(input_hook)]
    try:
        with torch.enable_grad():
            logits = model(x.detach().requires_grad_(True))
            gradients = torch.autograd.grad(logits.gather(1, targets[:, None]).sum(),
                                            [captured[name] for name in LAYERS])
        out = {"logits": logits.detach().cpu().numpy(),
               "fp32_pred": logits.detach().argmax(1).cpu().numpy()}
        for name, gradient in zip(LAYERS, gradients):
            activation = captured[name]
            if name == "cnn":
                activation, gradient = activation.transpose(1, 2), gradient.transpose(1, 2)
            else:
                out[name + "_cls_dot"] = (activation[:, 0] * gradient[:, 0]).sum(1).detach().cpu().numpy()
                out[name + "_cls_activation"] = activation[:, 0].detach().cpu().numpy()
                out[name + "_cls_gradient"] = gradient[:, 0].detach().cpu().numpy()
                activation, gradient = activation[:, 1:], gradient[:, 1:]
            require(tuple(activation.shape[1:]) == (100, 256), "Unexpected activation shape")
            for key, value in cam_from_activation(activation, gradient).items():
                out[name + "_" + key] = value.detach().cpu().numpy()
            out[name + "_normalized"] = normalize(out[name + "_cam"])
            out[name + "_gradient_nonzero_fraction"] = (gradient != 0).float().mean((1, 2)).cpu().numpy()
            if name == "transformer":
                winners = activation == activation.amax(1, keepdim=True)
                bad = ((gradient.abs() > 1e-7) & ~winners).sum().item()
                require(bad == 0, "Final Transformer patch gradients escaped max-pool winners")
            if features:
                out[name + "_activation"] = activation.detach().cpu().numpy()
                out[name + "_gradient"] = gradient.detach().cpu().numpy()
        require(all(np.isfinite(v).all() for v in out.values()), "Nonfinite Grad-CAM result")
        return out
    finally:
        for handle in handles:
            handle.remove()


def validate_gradients(model, x, target):
    """Synthetic algebra, batch independence, and finite differences at actual target layers."""
    # A linear GAP classifier has an analytically known Grad-CAM, including sign/ReLU.
    a = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).requires_grad_()
    w = torch.tensor([1., -2., 0.5, 3.])
    score = (a.mean(1) * w).sum()
    g, = torch.autograd.grad(score, a)
    algebra = cam_from_activation(a, g)
    require(torch.allclose(algebra["alpha"], w.expand(2, -1) / 3), "Channel averaging test failed")
    require(torch.allclose(algebra["cam"], ((a * w).sum(2) / 3).clamp_min(0)), "CAM algebra failed")
    batch = attribute(model, x[:2], target[:2])
    singles = [attribute(model, x[i:i+1], target[i:i+1]) for i in range(2)]
    batch_checks = {}
    for key in ("logits", *(name + "_signed" for name in LAYERS)):
        single = np.concatenate([r[key] for r in singles])
        difference = float(np.max(np.abs(batch[key] - single)))
        np.testing.assert_allclose(batch[key], single, atol=3e-5, rtol=3e-4)
        batch_checks[key] = difference
    baseline = attribute(model, x[:1], target[:1], features=True)
    repeated = attribute(model, x[:2], target[:2])
    for key in ("logits", *(name + "_signed" for name in LAYERS)):
        np.testing.assert_array_equal(batch[key], repeated[key])
    finite_checks = []
    for name, module in (("cnn", model.cnn_fusion), ("transformer", model.transformer_encoder)):
        activation = baseline[name + "_activation"]
        gradient = baseline[name + "_gradient"]
        indices = np.argsort(np.abs(gradient[0]).ravel())[-3:]
        for flat in indices:
            patch, channel = np.unravel_index(flat, (100, 256))
            expected = float(gradient[0, patch, channel])
            eps = 0.01
            scores = []
            for sign in (-1, 1):
                def change(module, inputs, output, sign=sign):
                    changed = output.clone()
                    if name == "cnn":
                        changed[0, channel, patch] += sign * eps
                    else:
                        changed[0, patch + 1, channel] += sign * eps
                    return changed
                handle = module.register_forward_hook(change)
                try:
                    # Enable the same non-fused autograd execution path as attribution.
                    with torch.enable_grad():
                        scores.append(float(model(x[:1].detach().requires_grad_(True))[0, target[0]].detach()))
                finally:
                    handle.remove()
            observed = (scores[1] - scores[0]) / (2 * eps)
            error = abs(observed - expected)
            tolerance = 0.02 * abs(expected) + 1e-4
            require(error <= tolerance, f"Finite difference failed {name} patch{patch} channel{channel}: {observed} vs {expected}")
            finite_checks.append(dict(layer=name, patch=int(patch), channel=int(channel),
                                      analytic=expected, finite_difference=observed,
                                      epsilon=eps, absolute_error=error, tolerance=tolerance))
    with torch.no_grad():
        ordinary = model(x[:2]).cpu().numpy()
    np.testing.assert_allclose(ordinary, batch["logits"], atol=3e-5, rtol=3e-4)
    return {"status": "passed", "analytic_cam_algebra": True,
            "repeated_batch_bitwise_equal": True,
            "batch_vs_single_max_abs": batch_checks, "finite_difference": finite_checks,
            "ordinary_vs_attribution_logits_max_abs": float(np.max(np.abs(ordinary - batch["logits"]))),
            "final_transformer_max_pool_gradient_support": "checked every batch"}


def similarity(a, b):
    """Constants are undefined. Stable ties are explicit; no zero-CAM fabricated agreement."""
    ranks_a, ranks_b = rankdata(a, axis=1), rankdata(b, axis=1)
    ranks_a -= ranks_a.mean(1, keepdims=True)
    ranks_b -= ranks_b.mean(1, keepdims=True)
    den = np.linalg.norm(ranks_a, axis=1) * np.linalg.norm(ranks_b, axis=1)
    rho = np.divide((ranks_a * ranks_b).sum(1), den, out=np.full(len(a), np.nan), where=den > 0)
    overlap = np.full(len(a), np.nan)
    valid = (den > 0) & ((a > 0).sum(1) >= 10) & ((b > 0).sum(1) >= 10)
    for i in np.flatnonzero(valid):
        left = np.argsort(-a[i], kind="stable")[:10]
        right = np.argsort(-b[i], kind="stable")[:10]
        overlap[i] = len(set(left) & set(right)) / 10
    return rho, overlap


def cluster_ci(values, groups, rng, repetitions):
    valid = np.isfinite(values)
    if not valid.any():
        return {"n_valid": 0, "mean": None, "ci95": [None, None]}
    values, groups = values[valid], groups[valid]
    unique, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    estimates = []
    for _ in range(repetitions):
        draw = rng.integers(0, len(unique), size=len(unique))
        estimates.append(float(sums[draw].sum() / counts[draw].sum()))
    return {"n_valid": int(valid.sum()), "n_clusters": len(unique), "mean": float(values.mean()),
            "ci95": np.quantile(estimates, [0.025, 0.975]).tolist()}


def choose_examples(ids, y, target, seed):
    chosen = []
    for cls in range(4):
        for correct in (True, False):
            candidates = np.flatnonzero((y == cls) & ((target == y) == correct))
            if len(candidates):
                chosen.append(min(candidates, key=lambda i: hashlib.sha256(f"{seed}:{ids[i]}".encode()).hexdigest()))
    return np.array(chosen, dtype=np.int64)


def load_cohort(cohort, args, metadata, data, external, selection):
    cache_path = REFERENCE / "evaluations/frozen_test/predictions" / (cohort + "_predictions.npz")
    with np.load(cache_path, allow_pickle=False) as saved:
        cache = {key: saved[key] for key in saved.files}
    require(cache["checkpoint_sha256"].item() == selection["best_checkpoint_sha256"], "Wrong cache checkpoint")
    require(cache["run_fingerprint"].item() == selection["run_fingerprint"], "Wrong cache run")
    if cohort == "test":
        dataset = h.load_split(args.data_dir, "test", data["split_hashes"]["test"])
        ids, groups = metadata["test"]["record_id"].astype(str), metadata["test"]["patient_id"].astype(str)
        primary = np.ones(len(dataset), dtype=bool)
        y = dataset.tensors[1].numpy()
    else:
        entry = external[cohort]
        dataset = h.ExternalDataset(args.data_dir, entry["source"], entry["selected"])
        ids, groups, primary = entry["record_id"].astype(str), entry["groups"].astype(str), entry["primary"]
        y = np.array([r["y"] for r in entry["selected"]])
    for key, actual in (("record_id", ids), ("groups", groups), ("primary", primary), ("y", y)):
        require(np.array_equal(cache[key], actual), "Frozen cohort changed: " + cohort + "/" + key)
    indices = np.flatnonzero(primary)
    require(len(indices) == train.EXPECTED_PRIMARY[cohort], "Wrong primary count")
    if args.limit:
        indices = indices[:args.limit]
    return dataset, cache, indices, cache_path


def summarize(cohort, results, args):
    rows, stats = [], {}
    pairs = (("cnn", "transformer"), ("cnn", "transformer_input"))
    all_metrics = {}
    for left, right in pairs:
        pair = left + "_vs_" + right
        rho, overlap = similarity(results[left + "_cam"], results[right + "_cam"])
        all_metrics[pair + "_spearman"] = rho
        all_metrics[pair + "_top10_overlap"] = overlap
        stats[pair] = {}
        for group_name, mask in [("all", np.ones(len(rho), dtype=bool))] + [
                ("target_" + cls, results["target_class"] == i) for i, cls in enumerate(CLASSES)]:
            stats[pair][group_name] = {
                key: cluster_ci(values[mask], results["groups"][mask], np.random.default_rng(args.seed), args.bootstrap)
                for key, values in (("spearman", rho), ("top10_overlap", overlap))}
    for i, rid in enumerate(results["record_id"]):
        row = {"cohort": cohort, "record_id": str(rid), "group": str(results["groups"][i]),
               "true_class": CLASSES[results["y_true"][i]], "target_class": CLASSES[results["target_class"][i]],
               "fp32_pred": CLASSES[results["fp32_pred"][i]]}
        for name in LAYERS:
            row[name + "_positive_sum"] = float(results[name + "_cam"][i].sum())
            row[name + "_all_zero"] = bool(not results[name + "_cam"][i].any())
            row[name + "_gradient_nonzero_fraction"] = float(results[name + "_gradient_nonzero_fraction"][i])
        for key, values in all_metrics.items():
            row[key] = float(values[i]) if np.isfinite(values[i]) else ""
        rows.append(row)
    return rows, {"similarity": stats, "zero_cam_count": {
        name: int((results[name + "_cam"].max(1) == 0).sum()) for name in LAYERS}}


def run(args, output):
    source_paths = [Path(__file__), HERE / "run.slurm", HERE / "plotting.py", HERE / "README.md"]
    config_path = ROOT / "model/configs/best_hyperpara.yaml"
    config = train.read_config(config_path)
    selection = h.read_json(REFERENCE / "selection.json")
    checkpoint = REFERENCE / "checkpoints/best.pt"
    sources = {str(p.relative_to(ROOT)): h.sha256(p) for p in source_paths}
    sources.update(train.source_hashes(config))
    sources[str(config_path.relative_to(ROOT))] = h.sha256(config_path)
    plan = {"created_at_utc": now(), "command": shlex.join(sys.argv), "args": vars(args) | {"data_dir": str(args.data_dir), "label_dir": str(args.label_dir)},
            "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": selection["best_checkpoint_sha256"],
            "best_epoch": selection["best_epoch"], "source_sha256": sources,
            "target": "frozen BF16 cache argmax, first-index ties; same class at every layer",
            "precision": "FP32 activation and gradients; BF16 no-grad cache replay separately",
            "attribution_kernels": "deterministic algorithms; CUBLAS_WORKSPACE_CONFIG=:4096:8; MHA fastpath disabled; SDPA math backend only",
            "replay_kernels": "BF16 autocast with original default SDPA backend flags and MHA fastpath restored temporarily; Georgia batches contain only primary records, unlike the historical cache",
            "layers": {"cnn": "cnn_fusion output, after Conv/BN/GELU/SE",
                       "transformer": "transformer_encoder final output, patch tokens only; CLS saved separately",
                       "transformer_input": "last TransformerEncoderLayer input; supplemental, not final output"},
            "cls": "CLS activations/gradients and signed dot product saved separately; dot is activation-times-gradient, not a 100-position Grad-CAM",
            "spatial_axis": "100 output positions, not exact raw-patch causal attributions",
            "environment": {"python": sys.version, "platform": platform.platform(),
                "packages": {p: importlib.metadata.version(p) for p in ("torch", "numpy", "scipy", "matplotlib", "scikit-learn")},
                "job_id": os.environ.get("SLURM_JOB_ID"), "step_id": os.environ.get("SLURM_STEP_ID")},
            "similarity": "descriptive spatial comparison only; final Transformer patch CAM has max branch, CNN includes CLS+max; normalized CAM not absolute importance",
            "bootstrap": f"{args.bootstrap} percentile cluster draws by PTB patient, Chapman subject, Georgia record; one fitted seed only",
            "examples": "lowest SHA256(seed:record_id) per true class and correct/incorrect stratum; no CAM-based selection"}
    write_json(output / "plan.json", plan)
    for relative in sources:
        destination = output / "source_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    LOG.info("PLAN %s", json.dumps(plan, default=str))
    write_json(output / "bundle_verification.json", reproduce.verify_bundle())
    write_json(output / "input_verification.json", reproduce.verify_data(args))
    require(h.sha256(checkpoint) == selection["best_checkpoint_sha256"], "Checkpoint hash mismatch")
    metadata, data = train.verify_data(config, args.data_dir)
    external = h.prepare_external(SimpleNamespace(data_dir=args.data_dir, label_dir=args.label_dir,
                                                  georgia_patient_map=None), data["stats_id"])
    h.seed_all(args.seed)
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Use run.slurm to set deterministic CuBLAS workspace")
    torch.use_deterministic_algorithms(True)
    original_sdp = {key: getattr(torch.backends.cuda, key + "_sdp_enabled")()
                    for key in ("flash", "mem_efficient", "math", "cudnn")}
    torch.backends.mha.set_fastpath_enabled(False)
    for key in original_sdp:
        getattr(torch.backends.cuda, "enable_" + key + "_sdp")(key == "math")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = train.build_model(config).to(device).eval()
    state = h.load_checkpoint(checkpoint, "cpu")
    require(state["run_fingerprint"] == selection["run_fingerprint"] and state["epoch"] == selection["best_epoch"], "Wrong checkpoint selection")
    model.load_state_dict(state["model"], strict=True)
    del state
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if device.type == "cuda":
        plan["environment"]["gpu"] = torch.cuda.get_device_name(device)
        write_json(output / "plan.json", plan)
    all_rows, summary = [], {"cohorts": {}, "precision": plan["precision"], "target": plan["target"]}
    validation_done = False
    for cohort in COHORTS:
        dataset, cache, indices, cache_path = load_cohort(cohort, args, metadata, data, external, selection)
        loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=args.batch_size,
                            num_workers=0, shuffle=False, pin_memory=device.type == "cuda")
        target = cache["probabilities"][indices].argmax(1)
        y_true = cache["y"][indices]
        ids, groups = cache["record_id"][indices], cache["groups"][indices]
        example_indices = choose_examples(ids, y_true, target, args.seed)
        collected, example_parts = {}, {"row_indices": [], "x": []}
        replay_diff, replay_pred_changes, offset = [], 0, 0
        LOG.info("COHORT_START %s n=%d original_selected=%d primary_excluded=%d", cohort, len(indices), len(dataset), int((~cache["primary"]).sum()))
        for x, y in loader:
            n = len(x)
            require(np.array_equal(y.numpy(), y_true[offset:offset+n]), "Loader label mismatch")
            x = x.to(device)
            targets = torch.as_tensor(target[offset:offset+n], device=device)
            if not validation_done:
                write_json(output / "gradient_validation.json", validate_gradients(model, x, targets))
                validation_done = True
            try:
                torch.backends.mha.set_fastpath_enabled(True)
                for key, value in original_sdp.items():
                    getattr(torch.backends.cuda, "enable_" + key + "_sdp")(value)
                with torch.no_grad(), h.autocast_context(device, "bf16"):
                    replay = model(x).float().softmax(1).cpu().numpy()
            finally:
                torch.backends.mha.set_fastpath_enabled(False)
                for key in original_sdp:
                    getattr(torch.backends.cuda, "enable_" + key + "_sdp")(key == "math")
            frozen = cache["probabilities"][indices[offset:offset+n]]
            replay_diff.append(np.abs(replay - frozen))
            replay_pred_changes += int((replay.argmax(1) != target[offset:offset+n]).sum())
            example_local = [i-offset for i in example_indices if offset <= i < offset+n]
            batch = attribute(model, x, targets, features=bool(example_local))
            for key, values in batch.items():
                if key.endswith("_activation") or key.endswith("_gradient"):
                    if "_cls_" not in key:
                        if example_local:
                            example_parts.setdefault(key, []).append(values[example_local])
                        continue
                collected.setdefault(key, []).append(values)
            if example_local:
                example_parts["row_indices"].append(np.array(example_local) + offset)
                example_parts["x"].append(x.detach().cpu().numpy()[example_local])
            offset += n
            if offset % (args.batch_size * 20) == 0 or offset == len(indices):
                LOG.info("PROGRESS cohort=%s records=%d/%d", cohort, offset, len(indices))
        results = {key: np.concatenate(values) for key, values in collected.items()}
        results.update(record_id=ids, groups=groups, y_true=y_true, target_class=target,
                       probability_cached=cache["probabilities"][indices], original_index=indices)
        examples = {key: np.concatenate(values) for key, values in example_parts.items()}
        (output / "results").mkdir(exist_ok=True)
        (output / "examples").mkdir(exist_ok=True)
        np.savez_compressed(output / "results" / (cohort + ".npz"), **results)
        np.savez_compressed(output / "examples" / (cohort + ".npz"), **examples)
        rows, stats = summarize(cohort, results, args)
        all_rows.extend(rows)
        replay_diff = np.concatenate(replay_diff)
        fp32_prob = torch.from_numpy(results["logits"]).softmax(1).numpy()
        fp32_diff = np.abs(fp32_prob - results["probability_cached"])
        changed = results["fp32_pred"] != target
        stats.update(n_records=len(indices), n_examples=len(examples["row_indices"]),
                     prediction_cache_sha256=h.sha256(cache_path),
                     bf16_replay_max_abs_probability_difference=float(replay_diff.max()),
                     bf16_replay_mean_abs_probability_difference=float(replay_diff.mean()),
                     bf16_replay_prediction_changes=replay_pred_changes,
                     fp32_max_abs_probability_difference=float(fp32_diff.max()),
                     fp32_mean_abs_probability_difference=float(fp32_diff.mean()),
                     fp32_prediction_changes=int(changed.sum()),
                     fp32_changed_record_ids=ids[changed].tolist(),
                     target_class_counts=np.bincount(target, minlength=4).tolist(),
                     bootstrap_unit="patient" if cohort != "georgia" else "record")
        summary["cohorts"][cohort] = stats
        write_json(output / "summary.json", summary)
        LOG.info("COHORT_COMPLETE %s %s", cohort, json.dumps(stats))
        del dataset, results, examples, collected
    write_csv(output / "per_record.csv", all_rows)
    require(h.sha256(checkpoint) == selection["best_checkpoint_sha256"], "Checkpoint modified")
    require(all(h.sha256(ROOT / p) == sha for p, sha in sources.items()), "Source changed during execution")
    from plotting import render_run
    figures = render_run(output)
    summary["figures"] = figures
    summary["n_total"] = sum(item["n_records"] for item in summary["cohorts"].values())
    summary["complete"] = True
    write_json(output / "summary.json", summary)
    write_result_readme(output, summary)
    return summary


def write_result_readme(output, summary):
    lines = ["# Best V2 Grad-CAM results", "", "Checkpoint: seed44 / epoch11. Target: frozen original predicted class. FP32 gradients; no training.", "",
             "CNN: complete fusion output. Transformer: final 100 patch outputs (max-pool readout branch). Supplemental: final encoder layer INPUT.",
             "CLS activations, gradients and signed activation×gradient dot are stored separately; CLS dot is not spatial Grad-CAM.", "",
             "The CNN CAM includes both downstream CLS and max paths. The final Transformer patch CAM only includes the max branch. Similarity is descriptive and does not establish equal contribution or redundancy.", "",
             "| Cohort | N | CNN↔final TF mean Spearman (95% CI) | Undefined pairs | FP32 target disagreements |", "|---|---:|---|---:|---:|"]
    for cohort, item in summary["cohorts"].items():
        stats = item["similarity"]["cnn_vs_transformer"]["all"]["spearman"]
        description = "undefined" if stats["mean"] is None else f'{stats["mean"]:.4f} [{stats["ci95"][0]:.4f}, {stats["ci95"][1]:.4f}]'
        lines.append(f'| {cohort} | {item["n_records"]} | {description} | {item["n_records"] - stats["n_valid"]} | {item["fp32_prediction_changes"]} |')
    lines += ["", "Raw/signed/ReLU/peak-normalized maps and channel coefficients: results/*.npz. Per-record CSV and summary JSON include zero-map counts, undefined correlations, precision differences and spatial similarity.",
              "Examples are selected by record-ID hash within true-class × correct/incorrect strata, without inspecting CAM values. Example waveforms and feature activations/gradients: examples/*.npz.",
              "All 100 positions correspond to output feature indices. k7 convolution and global SE prevent interpreting each bin as a uniquely causal raw 25-sample patch.",
              "ReLU suppresses negative evidence; signed maps are retained. Channel coefficients are gradient-derived, not trained convolution kernel parameters.",
              "CI: percentile cluster bootstrap on this fixed trained model; PTB/Chapman patient units, Georgia record units; not training-seed uncertainty.", "",
              "## Figures", ""]
    lines += [f"- [{p}]({p})" for p in summary["figures"] if p.endswith(".png")]
    (output / "README.md").write_text("\n".join(lines) + "\n")


def seal(output):
    files = [{"path": str(p.relative_to(output)), "bytes": p.stat().st_size, "sha256": h.sha256(p)}
             for p in sorted(output.rglob("*")) if p.is_file() and p.name not in ("manifest.json", "run.log")
             and ".matplotlib" not in p.parts]
    write_json(output / "manifest.json", {"complete": True, "created_at_utc": now(), "files": files,
        "run_log": "run.log (excluded because final close messages follow manifest generation)"})


def verify(output):
    manifest = h.read_json(output / "manifest.json")
    require(manifest["complete"], "Incomplete manifest")
    for item in manifest["files"]:
        path = output / item["path"]
        require(path.is_file() and path.stat().st_size == item["bytes"] and h.sha256(path) == item["sha256"], "Result checksum mismatch: " + str(path))
    return {"status": "passed", "files_checked": len(manifest["files"])}


def render_saved(output, figure_root):
    """Render a separate figure delivery without changing the sealed inference run."""
    validation = verify(output)
    destination = figure_root / "figures"
    require(not destination.exists(), "Refusing to overwrite figures: " + str(destination))
    destination.mkdir(parents=True)
    provenance = {"status": "running", "started_at_utc": now(),
                  "source_run": str(output), "source_validation": validation,
                  "source_manifest_sha256": h.sha256(output / "manifest.json"),
                  "command": shlex.join(sys.argv), "job_id": os.environ.get("SLURM_JOB_ID"),
                  "step_id": os.environ.get("SLURM_STEP_ID"),
                  "python": sys.version, "platform": platform.platform(),
                  "packages": {p: importlib.metadata.version(p) for p in ("numpy", "matplotlib", "torch")},
                  "purpose": "Layout-only re-render from saved CAM arrays; no inference or target changes."}
    for source in (Path(__file__), HERE / "plotting.py", HERE / "run.slurm"):
        snapshot = destination / "source_snapshot" / source.name
        snapshot.parent.mkdir(exist_ok=True)
        shutil.copy2(source, snapshot)
    write_json(destination / "render_manifest.json", provenance)
    try:
        from plotting import render_run
        figures = render_run(output, figure_root)
        provenance.update(status="completed", exit_code=0, ended_at_utc=now(), figures=figures,
                          source_validation_after=verify(output))
        provenance["files"] = [{"path": str(p.relative_to(destination)), "bytes": p.stat().st_size,
                                "sha256": h.sha256(p)} for p in sorted(destination.rglob("*"))
                               if p.is_file() and p.name != "render_manifest.json"]
    except BaseException:
        provenance.update(status="failed", exit_code=1, ended_at_utc=now(), error=traceback.format_exc())
        raise
    finally:
        write_json(destination / "render_manifest.json", provenance)
    print(json.dumps({"status": provenance["status"], "figures": figures}))


def render_channels(output, destination):
    """Keep all 256 channel terms for the 24 archived examples, before CAM summation."""
    validation = verify(output)
    require(not destination.exists(), "Refusing to overwrite channel output: " + str(destination))
    destination.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(destination / "run.log")])
    status = {"status": "running", "started_at_utc": now(), "command": shlex.join(sys.argv),
              "job_id": os.environ.get("SLURM_JOB_ID"), "step_id": os.environ.get("SLURM_STEP_ID"),
              "source_run": str(output), "source_manifest_sha256": h.sha256(output / "manifest.json"),
              "source_validation": validation, "python": sys.version, "platform": platform.platform(),
              "packages": {p: importlib.metadata.version(p) for p in ("numpy", "matplotlib", "torch")},
              "method": "Signed Grad-CAM channel terms: alpha[channel] * activation[position,channel], transposed to [256,100]. No channel sum or elementwise ReLU.",
              "scope": "Only 24 previously selected examples; no new inference or retraining."}
    for source in (Path(__file__), HERE / "plotting.py", HERE / "run.slurm", HERE / "README.md"):
        snapshot = destination / "source_snapshot" / source.name
        snapshot.parent.mkdir(exist_ok=True)
        shutil.copy2(source, snapshot)
    write_json(destination / "status.json", status)
    try:
        from plotting import render_channel_features
        LOG.info("START channel-resolved Grad-CAM from verified saved examples")
        summary = render_channel_features(output, destination)
        summary["source_validation_after"] = verify(output)
        write_json(destination / "summary.json", summary)
        lines = ["# CNN / Transformer：256 × 100 逐通道加权特征图", "",
                 "本输出保留24条已固定选择的示例（每测试集8条），每条记录有CNN和Transformer各一张256行×100列矩阵。没有重新训练或推理。", "",
                 "每行是原始通道索引1–256，每列是输出patch索引1–100。每格为该通道的Grad-CAM梯度平均权重乘以该位置激活，保留正负值，不做逐格ReLU。对256行求和后再ReLU，才得到此前100位置的标准Grad-CAM。", "",
                 "显示时仅对每张完整矩阵除以最大绝对值；未按行归一化或排序。红色为正、蓝色为负，表示Grad-CAM近似中的有符号项，不是精确因果贡献或logit的完整分解。原始数值保存在results/*.npz。", "",
                 "CNN和Transformer的相同通道编号不保证相同语义。最终Transformer patch图仅涵盖max-pool路径，CLS不在这100列内。旧版19079条记录的相关性是100位置汇总图的相关性，不能解释为本256×100矩阵的相似性。", "",
                 "[样本与图像索引](index.csv)；[验证与输出汇总](summary.json)；[执行日志](run.log)；[逐文件SHA256](manifest.json)。", "",
                 "## 图片", ""]
        lines += [f"- [{p}]({p})" for p in summary["figures"]]
        (destination / "README.md").write_text("\n".join(lines) + "\n")
        status.update(status="completed", exit_code=0, ended_at_utc=now(), n_examples=summary["n_examples"])
        write_json(destination / "status.json", status)
        seal(destination)
        LOG.info("COMPLETE %s", json.dumps(verify(destination)))
    except BaseException:
        status.update(status="failed", exit_code=1, ended_at_utc=now(), error=traceback.format_exc())
        write_json(destination / "status.json", status)
        LOG.exception("CHANNEL_RENDER_FAILED")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify", "figures", "channels"))
    parser.add_argument("--output", required=True, help="New run folder for run; existing source run for verify/figures")
    parser.add_argument("--figure-output", type=Path, help="For figures/channels: output root for saved-array rendering")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--label-dir", type=Path, default=ROOT / "data/manifests/original/1_data_check/normalization_input_audit/benchmd_labels")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=0, help="Explicit smoke-test limit per cohort; 0 uses all primary records")
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    if args.command == "verify":
        print(json.dumps(verify(output)))
        return
    if args.command == "figures":
        require(args.figure_output is not None, "--figure-output is required")
        render_saved(output, args.figure_output.expanduser().resolve())
        return
    if args.command == "channels":
        require(args.figure_output is not None, "--figure-output is required")
        render_channels(output, args.figure_output.expanduser().resolve())
        return
    require(args.data_dir is not None, "--data-dir is required")
    require(args.batch_size >= 2 and args.limit >= 0 and args.limit != 1 and args.bootstrap > 0, "Need >=2 samples/batch, limit 0 or >=2, and positive bootstrap repetitions")
    require(not output.exists(), "Refusing to overwrite existing run: " + str(output))
    output.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(output / "run.log")])
    status = {"status": "running", "started_at_utc": now(), "command": shlex.join(sys.argv),
              "job_id": os.environ.get("SLURM_JOB_ID"), "step_id": os.environ.get("SLURM_STEP_ID")}
    write_json(output / "status.json", status)
    try:
        summary = run(args, output)
        status.update(status="completed", exit_code=0, ended_at_utc=now(), n_records=summary["n_total"])
        write_json(output / "status.json", status)
        seal(output)
        LOG.info("COMPLETE %s", json.dumps(verify(output)))
    except BaseException:
        status.update(status="failed", exit_code=1, ended_at_utc=now(), error=traceback.format_exc())
        write_json(output / "status.json", status)
        LOG.exception("RUN_FAILED")
        raise


if __name__ == "__main__":
    main()
