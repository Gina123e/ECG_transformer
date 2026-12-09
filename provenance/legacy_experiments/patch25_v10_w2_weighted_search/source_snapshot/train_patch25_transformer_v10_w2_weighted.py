#!/usr/bin/env python3
"""V10 D256/window-2 weighted-CE experiment; train, freeze, evaluate, report.

Only the training objective changes: class weights N_Normal/N_class come from
PTB-XL folds 1--8 labels. Fold 9 selects checkpoints using unweighted Macro-F1;
fold 10 and both external cohorts are evaluated after selection is frozen.
Frozen V10/helper modules supply unchanged architecture, evaluation and recovery
utilities. Existing model checkpoints/predictions are strictly read-only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import logging
import os
from pathlib import Path
import shlex
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch.utils.data import DataLoader

CLASSES = ("Normal", "CD", "STTC", "HYP")
COHORTS = ("test", "chapman_shaoxing", "georgia")
COHORT_NAMES = {"test": "PTB-XL fold 10", "chapman_shaoxing": "Chapman-Shaoxing", "georgia": "Georgia"}
MODEL_SHA = "4c067cb7eff68b72f1048698de83f7ebeb381182d7ae55f0242da56119cc48b6"
BASE_SHA = "4540d1e967743dfcf3da8615334dba837ee469a41ad4da2fca9291dbcb500d63"
HELPER_SHA = "782d5883e97b508610cead7995b5464e5eb6900a1f8aec757cf4b100bc975441"
HELPER_MODEL_SHA = "7610181cb907178f07864d37a8b07abb597567281083608cfb8970c2cfb8bb29"
STATS_SHA = "ad5425d19d66331054aa19c693e2d581a9bafa665995003765c523f0adeef690"
COMPARISON_SHA = "1868a783d8501d2e02bdf57f3f120e4f0357559fc739b19bb5bee889c37dfb15"
W2_FINGERPRINT = "2606689e55c158e62378f537dfcef521df2598cc70ca0fc4dccef374bb59b310"
W2_CHECKPOINT_SHA = "b6216dfe9536054b0c2ed3f1abbb2522d99630b08c78610f504c139dfaa5fc9a"
LOG = logging.getLogger("patch25_v10_w2_weighted")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    """Hash code, metadata, predictions or checkpoints; never waveform archives."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(path, name, expected):
    require(sha256(path) == expected, "Frozen dependency changed: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fingerprint(value):
    return hashlib.sha256(helpers.canonical(value).encode()).hexdigest()


def run_directory(args, window=2):
    require(window == 2, "Only window 2 is authorized")
    return args.output_dir / "w2_seed42"


def write_csv(path, rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    helpers.atomic_write(path, lambda stream: stream.write(output.getvalue().encode()))


def training_class_audit(args, metadata, data_info):
    """NPZ access is lazy: read only train y; never X, validation y or test y."""
    path = args.data_dir / "train.npz"
    with np.load(path, allow_pickle=False) as archive:
        y = archive["y"]
    require(y.shape == (14204,) and y.dtype == np.int64 and np.isin(y, range(4)).all(), "Invalid training labels")
    meta = metadata["train"]
    require(tuple(meta["class_names"].astype(str)) == CLASSES and set(meta["strat_fold"].tolist()) == set(range(1, 9)),
            "Class order/folds changed")
    counts = np.bincount(y, minlength=4)
    require((counts > 0).all(), "Every weighted class must occur in training")
    weights = counts[0] / counts.astype(np.float64)
    rows = [{"class_index": i, "class": name, "count": int(counts[i]), "proportion": float(counts[i] / len(y)),
             "normal_minus_class_count": int(counts[0] - counts[i]), "class_count_over_normal": float(counts[i] / counts[0]),
             "normal_count_over_class": float(weights[i]), "training_loss_weight": float(weights[i]),
             "weighted_class_mass": float(counts[i] * weights[i])} for i, name in enumerate(CLASSES)]
    audit = {"class_names": list(CLASSES), "rows": rows, "counts": counts.tolist(), "weights": weights.tolist(),
             "weight_formula": "w_c = N_Normal / N_c; Normal weight = 1; no clipping, exponent, or smoothing",
             "source": str(path), "source_split": "train", "source_folds": list(range(1, 9)), "n_records": len(y),
             "training_labels_sha256": hashlib.sha256(y.astype("<i8", copy=False).tobytes(order="C")).hexdigest(),
             "training_label_hash_encoding": "int64 little-endian, C-order, existing record order",
             "fold_class_counts": {str(f): np.bincount(y[meta["strat_fold"] == f], minlength=4).tolist() for f in range(1, 9)},
             "manifest_sha256": data_info["manifest_sha256"], "recorded_train_npz_sha256": data_info["split_hashes"]["train"],
             "stats_id": data_info["stats_id"], "waveform_access": "none for class counting; reuse recorded archive hash",
             "weight_scope": "training objective only; validation/test losses and all metrics are unweighted",
             "batch_reduction": "sum(w[y_i] * negative_log_probability_i) / sum(w[y_i])",
             "epoch_loss_aggregation": "sum(batch_weighted_loss * batch_target_weight_sum) / sum(all_target_weights)",
             "balanced_sampling": False, "augmentation": None}
    audit_path = args.output_dir / "class_weights.json"
    if audit_path.exists():
        require(helpers.read_json(audit_path) == audit, "Previously frozen class counts/weights changed")
    else:
        helpers.write_json(audit_path, audit)
    write_csv(args.output_dir / "class_weights.csv", rows)
    LOG.info("TRAIN_CLASS_COUNTS counts=%s weights=%s train_label_sha256=%s", counts.tolist(), weights.tolist(), audit["training_labels_sha256"])
    return audit


def check_loss(args, audit, device):
    """Reuse frozen model check; verify only the newly introduced loss formula."""
    source = args.unweighted_results.parent / "check.json"
    previous = helpers.read_json(source)
    environment = helpers.environment(device)
    require(previous.get("complete") and previous["checks"].get("passed") and previous["model_sha256"] == MODEL_SHA,
            "Original V10 model check is absent or does not match")
    require(all(previous["environment"].get(k) == environment.get(k) for k in ("torch", "cuda_runtime", "cudnn", "gpu")),
            "Frozen model check software/GPU differs")
    identity = {"class_weight_fingerprint": fingerprint(audit), "model_sha256": MODEL_SHA, "trainer_sha256": sha256(__file__),
                "reused_model_check": str(source), "reused_model_check_sha256": sha256(source),
                "environment": {k: environment.get(k) for k in ("torch", "cuda_runtime", "cudnn", "gpu")}}
    path = args.output_dir / "check.json"
    if path.exists():
        existing = helpers.read_json(path)
        require(existing.get("complete") and existing.get("identity") == identity and existing.get("passed"), "Loss-check identity changed")
        LOG.info("LOSS_CHECK_REUSED source=%s", path)
        return existing
    weights = torch.tensor(audit["weights"], dtype=torch.float32, device=device)
    labels = torch.tensor([0, 1, 2, 3, 0, 3, 0], dtype=torch.long, device=device)
    logits = torch.tensor([[.2, -.3, .5, .8], [.6, -.4, .9, .3], [.1, .2, -.8, .7],
                          [.3, .4, .2, -.5], [.9, .2, .3, -.2], [.5, -.4, .8, .1], [.7, .3, -.4, .2]],
                         dtype=torch.float32, device=device, requires_grad=True)
    with helpers.autocast_context(device, args.precision):
        loss = torch.nn.functional.cross_entropy(logits, labels, weight=weights, reduction="mean")
        nll = -torch.log_softmax(logits, dim=1).gather(1, labels[:, None]).squeeze(1)
        expected = (weights[labels] * nll).sum() / weights[labels].sum()
        scaled = torch.nn.functional.cross_entropy(logits, labels, weight=weights * 7, reduction="mean")
    require(torch.allclose(loss, expected, atol=1e-6, rtol=1e-6), "Weighted CE differs from explicit per-example formula")
    require(torch.allclose(loss, scaled, atol=1e-6, rtol=1e-6), "Global weight normalization changed mean CE")
    loss.backward()
    expected_gradient = (logits.detach().softmax(1) - torch.nn.functional.one_hot(labels, 4)) * (weights[labels] / weights[labels].sum())[:, None]
    require(logits.grad is not None and bool(torch.isfinite(logits.grad).all()) and
            torch.allclose(logits.grad, expected_gradient, atol=1e-6, rtol=1e-6), "Weighted-loss gradient is invalid")
    result = {"identity": identity, "complete": True, "passed": True, "completed_at_utc": helpers.utcnow(),
              "weighted_loss": float(loss.detach()), "manual_loss": float(expected.detach()),
              "gradient_max_abs_error": float((logits.grad - expected_gradient).abs().max()),
              "model_synthetic_check_repeated": False, "test_labels_or_waveforms_read": False,
              "rng_consumed": False, "autocast": args.precision, "precision_of_ce": str(loss.dtype)}
    helpers.write_json(path, result)
    LOG.info("LOSS_CHECK_COMPLETE %s", helpers.canonical(result))
    return result


def establish_experiment(args, device, metadata, data_info, audit, loss_check):
    v7_reference, _ = base.original_reference(args)
    root = args.unweighted_results
    old_config, selection, metrics = (helpers.read_json(root / name) for name in ("config.json", "selection.json", "metrics.json"))
    require(old_config["model"] == metrics["model"] == "patch25_v10_w2" and metrics.get("complete") is True,
            "Expected completed unweighted V10 window-2 reference")
    require(old_config["run_fingerprint"] == selection["run_fingerprint"] == metrics["run_fingerprint"] == W2_FINGERPRINT and
            selection["best_checkpoint_sha256"] == metrics["best_checkpoint_sha256"] == sha256(root / "best.pt") == W2_CHECKPOINT_SHA,
            "Unweighted W2 reference identity changed")
    require(old_config["architecture"] == model_definition.architecture(2) and old_config["data"] == data_info,
            "Architecture or normalized data/splits differ from unweighted W2")
    training = {k: getattr(args, k) for k in ("device", "seed", "epochs", "batch_size", "lr", "weight_decay", "patience",
                "min_delta", "precision", "workers", "threads", "bootstrap")}
    require(all(old_config["training"][k] == v for k, v in training.items()), "Training parameters differ from unweighted W2")
    training.update(selection="highest validation Macro-F1, earlier on ties", shuffle=True, drop_last=False, optimizer="AdamW",
                    betas=[.9, .999], scheduler=None, loss="training: weighted cross entropy; validation/test: unweighted cross entropy",
                    class_weights=audit["weights"], class_weight_formula=audit["weight_formula"], early_stopping=True, grad_clip=None,
                    sampling="ordinary shuffled records; no balanced sampler")
    external = helpers.prepare_external(args, data_info["stats_id"])
    here = Path(__file__).resolve().parent
    wrapper = Path(__file__).with_suffix(".slurm")
    source_paths = {"trainer": Path(__file__).resolve(), "launcher": wrapper, "model": here / "patch25_transformer_v10.py",
                    "v10_protocol": here / "train_patch25_transformer_v10.py", "helper": here / "train_cnn_transformer_nope.py",
                    "helper_model_dependency": here / "cnn_transformer_nope.py", "macro_f1_statistics": args.protocol_dir / "compare_token_scale.py",
                    "baseline_statistics": args.protocol_dir / "finalize_benchmark.py"}
    sources = {name: {"path": str(path), "sha256": sha256(path)} for name, path in source_paths.items()}
    baseline_sources = {}
    for name, folder in (("bilstm", "bistm"), ("resnet", "resnet")):
        baseline = args.protocol_dir / folder / "results/seed42"
        saved = helpers.read_json(baseline / "metrics.json")
        require(saved.get("complete") is True and saved["model"] == name and tuple(saved["class_names"]) == CLASSES,
                "Expected completed baseline: " + name)
        baseline_sources[name] = {"directory": str(baseline), "read_only": True,
                                  "sha256": {f: sha256(baseline / f) for f in ("config.json", "selection.json", "metrics.json", "best.pt")}}
    identity = {"experiment": "patch25_v10_w2_weighted", "windows": [2], "sources": sources,
                "architecture": model_definition.architecture(2), "training": training, "data": data_info,
                "class_weights": audit, "loss_check_identity": loss_check["identity"], "class_names": list(CLASSES),
                "reference_unweighted_w2": {"directory": str(root), "read_only": True, "run_fingerprint": W2_FINGERPRINT,
                    "checkpoint_sha256": W2_CHECKPOINT_SHA, "config_sha256": sha256(root / "config.json"),
                    "selection_sha256": sha256(root / "selection.json")},
                "reference_v7": v7_reference, "benchmark_references": baseline_sources,
                "external": {name: {"metadata": item["metadata"], "csv_sha256": item["csv_sha256"], "audit": item["audit"]}
                             for name, item in external.items()},
                "augmentation": None, "normalization_reapplied": False, "initialization": "from scratch, same seed/model/loader as unweighted W2",
                "test_policy": "freeze checkpoint using fold 9 before new test waveform inference",
                "comparison_scope": "weighted versus unweighted D256 W2 changes only training class weights; other models are reference benchmarks",
                "interpretation": "exploratory single-seed experiment proposed after prior test results were viewed; descriptive unadjusted bootstrap"}
    run_id = fingerprint(identity)
    config_path = args.output_dir / "config.json"
    if config_path.exists():
        require(args.resume, "Existing experiment requires --resume")
        old = helpers.read_json(config_path)
        require(old["run_fingerprint"] == run_id and all(old.get(k) == v for k, v in identity.items()), "Frozen experiment changed")
    else:
        require(args.stage in ("all", "train") and not args.resume, "Begin a new experiment with all/train, without --resume")
        require(all(p.name in {"logs", "check.json", "class_weights.json", "class_weights.csv"} for p in args.output_dir.iterdir()),
                "New output contains unrelated artifacts")
        helpers.write_json(config_path, {**identity, "run_fingerprint": run_id, "started_at_utc": helpers.utcnow(),
                                        "command": shlex.join(sys.argv), "environment": helpers.environment(device)})
    snapshot = args.output_dir / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for item in sources.values():
        source, target = Path(item["path"]), snapshot / Path(item["path"]).name
        if not target.exists():
            helpers.atomic_write(target, lambda stream, source=source: stream.write(source.read_bytes()))
        require(sha256(target) == item["sha256"], "Frozen source snapshot changed")
    output = run_directory(args)
    output.mkdir(exist_ok=True)
    run_identity = {"experiment_fingerprint": run_id, "model": "patch25_v10_w2_weighted", "window": 2,
                    "architecture": identity["architecture"], "training": training, "data": data_info, "class_names": list(CLASSES),
                    "class_weights": audit, "model_code_sha256": MODEL_SHA, "code_sha256": sources["trainer"]["sha256"]}
    candidate_id = fingerprint(run_identity)
    if (output / "config.json").exists():
        saved = helpers.read_json(output / "config.json")
        require(saved["run_fingerprint"] == candidate_id and all(saved.get(k) == v for k, v in run_identity.items()), "Candidate configuration changed")
    else:
        require(not any(output.iterdir()), "Uncommitted candidate directory is not empty")
        helpers.write_json(output / "config.json", {**run_identity, "run_fingerprint": candidate_id, "started_at_utc": helpers.utcnow(),
                           "environment": helpers.environment(device), "command": shlex.join(sys.argv)})
    LOG.info("EXPERIMENT fingerprint=%s configuration=%s", run_id, helpers.canonical(identity))
    return {"metadata": metadata, "data": data_info, "external": external, "identity": identity, "fingerprint": run_id, "class_weights": audit}


def weighted_training_epoch(model, loader, device, precision, optimizer, weights):
    """Frozen V7/V10 epoch behavior with only weighted training CE substituted."""
    model.train(True)
    total_weighted_loss, total_target_weight, total_unweighted_loss = 0., 0., 0.
    truth, probabilities = [], []
    started = time.perf_counter()
    with torch.set_grad_enabled(True):
        for x, y in loader:
            require(x.ndim == 3 and tuple(x.shape[1:]) == (12, 2500), "Input adapter requires B,12,2500")
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with helpers.autocast_context(device, precision):
                logits = model(x)
                require(logits.shape == (len(x), 4), "Expected four logits")
                loss = torch.nn.functional.cross_entropy(logits, y, weight=weights, reduction="mean")
                unweighted = torch.nn.functional.cross_entropy(logits.detach(), y, reduction="sum")
            require(bool(torch.isfinite(loss).item()), "Non-finite weighted loss")
            loss.backward()
            optimizer.step()
            target_weight_sum = float(weights[y].sum().detach())
            total_weighted_loss += float(loss.detach()) * target_weight_sum
            total_target_weight += target_weight_sum
            total_unweighted_loss += float(unweighted)
            truth.append(y.detach().cpu().numpy())
            probabilities.append(logits.detach().float().softmax(dim=1).cpu().numpy())
    y, prob = np.concatenate(truth), np.concatenate(probabilities)
    metrics = dict(helpers.quick_metrics(y, prob.argmax(axis=1)), loss=total_weighted_loss / total_target_weight,
                   unweighted_loss=total_unweighted_loss / len(y), target_weight_sum=total_target_weight,
                   seconds=time.perf_counter() - started)
    return metrics, y, prob


def train_candidate(args, window, context, device):
    output = run_directory(args, window)
    config = helpers.read_json(output / "config.json")
    run_id = config["run_fingerprint"]
    if (output / "selection.json").exists():
        selection = helpers.read_json(output / "selection.json")
        require(selection["run_fingerprint"] == run_id and
                sha256(output / "best.pt") == selection["best_checkpoint_sha256"], "Frozen candidate selection changed")
        LOG.info("TRAINING_REUSED window=%s best_epoch=%d no training waveform reads", window, selection["best_epoch"])
        return selection
    state = {"epoch": 0, "history": [], "best_f1": -1.0, "best_epoch": 0, "patience_reference": -1.0,
             "bad_epochs": 0, "training_finished": False}
    saved = None
    if (output / "last.pt").exists():
        require(args.resume, "Checkpoint recovery requires --resume")
        saved = helpers.load_checkpoint(output / "last.pt", "cpu")
        require(saved["run_fingerprint"] == run_id, "Candidate checkpoint identity changed")
        state = saved["training_state"]
        helpers.rebuild_history(output, state["history"])
        LOG.info("RESUME window=%s committed_epoch=%d finished=%s", window, state["epoch"], state["training_finished"])
    elif args.resume:
        helpers.rebuild_history(output, [])
    helpers.seed_all(args.seed)
    if not state["training_finished"]:
        model = model_definition.build_model(window).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        generator = torch.Generator().manual_seed(args.seed)
        if saved is not None:
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            helpers.restore_rng(saved["rng"], generator)
            if saved.get("best_model") is not None:
                helpers.save_checkpoint(output / "best.pt", {"model": saved["best_model"], "epoch": state["best_epoch"],
                    "validation_macro_f1": state["best_f1"], "run_fingerprint": run_id})
        datasets = {split: helpers.load_split(args.data_dir, split, context["data"]["split_hashes"][split])
                    for split in ("train", "validation")}
        actual_y = datasets["train"].tensors[1].numpy()
        require(np.bincount(actual_y, minlength=4).tolist() == context["class_weights"]["counts"] and
                hashlib.sha256(actual_y.astype("<i8", copy=False).tobytes(order="C")).hexdigest() ==
                context["class_weights"]["training_labels_sha256"], "Loaded training labels differ from frozen weight audit")
        weights = torch.tensor(context["class_weights"]["weights"], dtype=torch.float32, device=device)
        common = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": True, "persistent_workers": False}
        train_loader = DataLoader(datasets["train"], shuffle=True, generator=generator, **common)
        val_loader = DataLoader(datasets["validation"], shuffle=False, **common)
        best_model = helpers.load_checkpoint(output / "best.pt", "cpu")["model"] if state["best_epoch"] else None
        LOG.info("TRAIN_START window=%s parameter_count=%d", window, sum(p.numel() for p in model.parameters()))
        while state["epoch"] < args.epochs and not state["training_finished"]:
            epoch = state["epoch"] + 1
            tm, _, _ = weighted_training_epoch(model, train_loader, device, args.precision, optimizer, weights)
            vm, _, _ = helpers.run_epoch(model, val_loader, device, args.precision)
            row = {"epoch": epoch, **{"train_" + k: v for k, v in tm.items()},
                   **{"validation_" + k: v for k, v in vm.items()}, "completed_at_utc": helpers.utcnow()}
            state["history"].append(row)
            if vm["macro_f1"] > state["best_f1"]:
                state.update(best_f1=vm["macro_f1"], best_epoch=epoch)
                best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                helpers.save_checkpoint(output / "best.pt", {"model": best_model, "epoch": epoch,
                    "validation_macro_f1": state["best_f1"], "run_fingerprint": run_id})
            if vm["macro_f1"] > state["patience_reference"] + args.min_delta:
                state.update(patience_reference=vm["macro_f1"], bad_epochs=0)
            else:
                state["bad_epochs"] += 1
            state["epoch"] = epoch
            state["training_finished"] = state["bad_epochs"] >= args.patience or epoch == args.epochs
            helpers.history_append(output, row)
            helpers.save_checkpoint(output / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": helpers.rng_state(generator), "training_state": state, "best_model": best_model, "run_fingerprint": run_id})
            LOG.info("EPOCH window=%s epoch=%d train_loss=%.6f train_f1=%.5f val_loss=%.6f val_f1=%.5f seconds=%.1f best_epoch=%d patience=%d/%d",
                     window, epoch, tm["loss"], tm["macro_f1"], vm["loss"], vm["macro_f1"],
                     tm["seconds"] + vm["seconds"], state["best_epoch"], state["bad_epochs"], args.patience)
        del datasets, train_loader, val_loader, optimizer, model, best_model
        torch.cuda.empty_cache()
    require(state["training_finished"] and state["best_epoch"] > 0, "Candidate training is not complete")
    selection = {"best_epoch": state["best_epoch"], "best_validation_macro_f1": state["best_f1"],
                 "best_checkpoint_sha256": sha256(output / "best.pt"), "run_fingerprint": run_id,
                 "epochs_completed": state["epoch"],
                 "stopping_reason": "patience" if state["bad_epochs"] >= args.patience else "epoch_limit"}
    helpers.write_json(output / "selection.json", selection)
    LOG.info("TRAINING_FROZEN window=%s selection=%s", window, helpers.canonical(selection))
    return selection


def formal_comparison(args, context):
    """Paired cached predictions only; no old-model construction/inference."""
    bundles, baseline_hashes = statistics.load_completed_results(args.protocol_dir)
    inputs = {"baseline_inputs": baseline_hashes}
    configurations = {}
    metrics_by_model = {}
    directories = {"bilstm": args.protocol_dir / "bistm/results/seed42", "resnet": args.protocol_dir / "resnet/results/seed42",
                   "v7": args.source_results, "unweighted_w2": args.unweighted_results, "w2_weighted": run_directory(args)}
    names = ("bilstm", "resnet", "v7", "unweighted_w2", "w2_weighted")
    for name, root in directories.items():
        config, selection, metrics = (helpers.read_json(root / f) for f in ("config.json", "selection.json", "metrics.json"))
        require((metrics.get("complete") or (name == "w2_weighted" and metrics.get("model_stage_complete"))) and
                tuple(metrics["class_names"]) == CLASSES, "Model evaluation is incomplete: " + name)
        require(config["run_fingerprint"] == selection["run_fingerprint"] == metrics["run_fingerprint"] and
                selection["best_checkpoint_sha256"] == metrics["best_checkpoint_sha256"] == sha256(root / "best.pt"),
                "Comparison checkpoint mismatch: " + name)
        if name in ("bilstm", "resnet"):
            require(all(sha256(root / f) == h for f, h in context["identity"]["benchmark_references"][name]["sha256"].items()),
                    "Frozen baseline provenance changed")
        inputs[name] = {f: sha256(root / f) for f in ("config.json", "selection.json", "best.pt", "evaluation.json")}
        metrics_by_model[name] = metrics
        configurations[name] = {"directory": str(root), "architecture": config["architecture"], "training": config["training"],
                                "parameter_count": metrics["parameter_count"], "selection": selection}
        if name not in bundles:
            bundles[name] = {}
            for cohort in COHORTS:
                item = base.read_cache(root, cohort, selection)
                require(helpers.read_json(root / "evaluation.json")[cohort].get("status") == "completed", "Cache audit incomplete")
                item["unit"] = metrics[cohort].get("bootstrap_unit") or metrics[cohort]["bootstrap_95ci"]["unit"]
                bundles[name][cohort] = item
        for cohort in COHORTS:
            inputs[name][cohort + "_predictions.npz"] = sha256(root / (cohort + "_predictions.npz"))
            require(metrics[cohort]["n_records"] == int(bundles[name][cohort]["primary"].sum()), "Primary cohort size changed")
    provenance = {"experiment_fingerprint": context["fingerprint"], "inputs": inputs,
                  "bootstrap_repetitions": args.bootstrap, "seed": args.seed, "anchor": "unweighted_w2",
                  "bootstrap_group_order": "np.unique of unweighted-W2 cache groups in original dtype; same draws across all models",
                  "statistic_source_sha256": COMPARISON_SHA, "difference_references": ["unweighted_w2", "v7", "bilstm", "resnet"],
                  "primary_policy": "same paired primary records; exclude 58 Georgia all-zero-indicator records"}
    report_id = fingerprint(provenance)
    path = args.output_dir / "summary.json"
    if path.exists():
        existing = helpers.read_json(path)
        require(existing["report_fingerprint"] == report_id, "Existing report inputs changed")
        if existing.get("complete"):
            require(all(sha256(args.output_dir / f) == h for f, h in existing["artifacts_sha256"].items()), "Report artifact changed")
            LOG.info("REPORT_REUSED fingerprint=%s", report_id)
            return existing
    rows, class_rows, cohort_audits, confusion_matrices = [], [], {}, {}
    for index, cohort in enumerate(COHORTS):
        anchor = bundles["unweighted_w2"][cohort]
        mask = anchor["primary"]
        ids = anchor["record_id"][mask].astype(str)
        y, raw_groups = anchor["y"][mask], anchor["groups"][mask]
        unit = anchor["unit"]
        cells, aligned = {}, {}
        for name in names:
            other = bundles[name][cohort]
            other_mask = other["primary"]
            other_ids = other["record_id"][other_mask].astype(str)
            lookup = {record: i for i, record in enumerate(other_ids)}
            require(len(lookup) == len(ids) and set(ids) == set(lookup), "Primary record IDs differ: " + name + "/" + cohort)
            order = np.asarray([lookup[record] for record in ids])
            require(np.array_equal(y, other["y"][other_mask][order]) and
                    np.array_equal(raw_groups.astype(str), other["groups"][other_mask][order].astype(str)), "Aligned labels/groups differ")
            require(unit.startswith("patient (") == other["unit"].startswith("patient ("), "Bootstrap unit provenance differs")
            pred = other["probabilities"][other_mask][order].argmax(1)
            cells[name] = y * 4 + pred
            aligned[name] = bool(np.array_equal(order, np.arange(len(order))))
            cm = np.bincount(cells[name], minlength=16).reshape(4, 4)
            confusion_matrices.setdefault(cohort, {})[name] = cm.tolist()
            support, predicted = cm.sum(1), cm.sum(0)
            precision = np.divide(cm.diagonal(), predicted, out=np.zeros(4), where=predicted > 0)
            recall = np.divide(cm.diagonal(), support, out=np.zeros(4), where=support > 0)
            f1 = np.divide(2 * cm.diagonal(), support + predicted, out=np.zeros(4), where=support + predicted > 0)
            for c, label in enumerate(CLASSES):
                class_rows.append({"dataset": cohort, "model": name, "class": label, "support": int(support[c]),
                                   "predicted_count": int(predicted[c]), "precision": float(precision[c]), "recall": float(recall[c]),
                                   "f1": float(f1[c]), "report_fingerprint": report_id})
        unique, inverse = np.unique(raw_groups, return_inverse=True)
        require(len(y) == {"test": 1798, "chapman_shaoxing": 8795, "georgia": 8486}[cohort], "Primary count changed")
        require(len(unique) == {"test": 1604, "chapman_shaoxing": 8795, "georgia": 8486}[cohort], "Bootstrap unit count changed")
        points = {name: comparison.macro_f1(value) for name, value in cells.items()}
        require(all(abs(points[name] - metrics_by_model[name][cohort]["macro_f1"]) < 1e-12 for name in names),
                "Recomputed Macro-F1 differs from committed metrics")
        seed = args.seed + 10000 + index
        rng = np.random.default_rng(seed)
        samples = {name: np.empty(args.bootstrap) for name in names}
        LOG.info("BOOTSTRAP_START cohort=%s records=%d units=%d seed=%d repetitions=%d", cohort, len(y), len(unique), seed, args.bootstrap)
        for draw in range(args.bootstrap):
            multiplicity = np.bincount(rng.integers(0, len(unique), size=len(unique)), minlength=len(unique))
            draw_weights = multiplicity[inverse]
            for name in names:
                samples[name][draw] = comparison.macro_f1(cells[name], draw_weights)
            if (draw + 1) % 100 == 0:
                LOG.info("BOOTSTRAP_PROGRESS cohort=%s draw=%d/%d", cohort, draw + 1, args.bootstrap)
        common = {"dataset": cohort, "n_records": len(y), "n_bootstrap_units": len(unique), "bootstrap_unit": unit,
                  "bootstrap_seed": seed, "bootstrap_repetitions": args.bootstrap, "ci_level": .95,
                  "ci_method": "cluster percentile, shared draws, fixed trained models", "report_fingerprint": report_id}
        for name in names:
            low, high = np.quantile(samples[name], [.025, .975])
            rows.append({**common, "model": name, "reference": "", "metric": "macro_f1", "estimate": points[name],
                         "ci_low": float(low), "ci_high": float(high)})
        for reference in provenance["difference_references"]:
            low, high = np.quantile(samples["w2_weighted"] - samples[reference], [.025, .975])
            rows.append({**common, "model": "w2_weighted", "reference": reference, "metric": "delta_macro_f1",
                         "estimate": points["w2_weighted"] - points[reference], "ci_low": float(low), "ci_high": float(high)})
        cohort_audits[cohort] = {"record_order_already_matches_anchor": aligned, "group_dtype": str(raw_groups.dtype),
                                 "n_records": len(y), "n_bootstrap_units": len(unique), "bootstrap_unit": unit}
    for row in class_rows:
        reference = next(r for r in class_rows if r["dataset"] == row["dataset"] and r["class"] == row["class"] and r["model"] == "unweighted_w2")
        row.update({"delta_" + metric + "_vs_unweighted_w2": row[metric] - reference[metric] for metric in ("precision", "recall", "f1")})
    write_csv(args.output_dir / "summary.csv", rows)
    write_csv(args.output_dir / "classwise_metrics.csv", class_rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"bilstm": "BiLSTM", "resnet": "ResNet", "v7": "Original V7", "unweighted_w2": "D256 W2, unweighted", "w2_weighted": "D256 W2, class weighted"}
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0), sharey=True)
    for ax, cohort in zip(axes, COHORTS):
        relevant = [r for r in rows if r["dataset"] == cohort and r["metric"] == "macro_f1"]
        for pos, name in enumerate(names):
            row = next(r for r in relevant if r["model"] == name)
            color = "#cf5a24" if name == "w2_weighted" else "#277da1" if name == "unweighted_w2" else "#777777"
            ax.hlines(pos, row["ci_low"], row["ci_high"], color=color, linewidth=2)
            ax.plot(row["estimate"], pos, "o", color=color)
            ax.annotate(" %.4f" % row["estimate"], (row["ci_high"], pos), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set(yticks=range(len(names)), yticklabels=[labels[n] for n in names], xlabel="Macro-F1", title=COHORT_NAMES[cohort])
        ax.set_xlim(max(0, min(r["ci_low"] for r in relevant) - .025), min(1, max(r["ci_high"] for r in relevant) + .075))
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("V10 window 2: inverse-frequency weighted training loss | seed 42")
    fig.text(.5, .02, "95% paired bootstrap: PTB-XL/Shaoxing patients; Georgia records. Single seed; descriptive, unadjusted intervals.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .94))
    for suffix in ("png", "pdf"):
        helpers.atomic_write(args.output_dir / ("summary." + suffix), lambda stream, suffix=suffix: fig.savefig(stream, format=suffix, dpi=180))
    plt.close(fig)
    artifacts = ("summary.csv", "classwise_metrics.csv", "summary.png", "summary.pdf", "class_weights.json", "class_weights.csv")
    report = {"complete": True, "completed_at_utc": helpers.utcnow(), "report_fingerprint": report_id,
              "provenance": provenance, "models": configurations, "rows": rows, "classwise_metrics": class_rows,
              "confusion_matrices": confusion_matrices, "cohort_alignment": cohort_audits, "class_weights": context["class_weights"],
              "validation_selection": helpers.read_json(args.output_dir / "selection.json"),
              "metric_definition": "argmax prediction; mean F1 over all four fixed classes, zero division = 0; metrics never class weighted",
              "limitations": ["Single training seed; bootstrap conditions on frozen models and excludes training variability.",
                              "Exploratory experiment selected after prior test results were viewed; tests are not an untouched final holdout.",
                              "Intervals are descriptive and unadjusted for multiple comparisons.",
                              "Georgia lacks patient identities; its interval resamples records.",
                              "Only weighted versus unweighted D256 W2 isolates the training class-weight change; other architectures differ."],
              "artifacts_sha256": {f: sha256(args.output_dir / f) for f in artifacts}}
    helpers.write_json(path, report)
    LOG.info("REPORT_COMPLETE fingerprint=%s rows=%d class_rows=%d output=%s", report_id, len(rows), len(class_rows), args.output_dir)
    return report


def commit_completion(args, report):
    path = run_directory(args) / "metrics.json"
    metrics = helpers.read_json(path)
    if metrics.get("complete"):
        require(metrics["report_fingerprint"] == report["report_fingerprint"], "Completed report identity changed")
        return
    metrics.update(complete=True, completed_at_utc=helpers.utcnow(), report_fingerprint=report["report_fingerprint"],
                   report_path=str(args.output_dir / "summary.json"),
                   macro_f1_report=[r for r in report["rows"] if r["model"] == "w2_weighted"])
    helpers.write_json(path, metrics)


def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "test", "report", "check"), default="all")
    parser.add_argument("--check-only", action="store_true", help="Count training labels and check weighted loss; no training/test waveforms")
    parser.add_argument("--data-dir", type=Path, default=here.parent / "data_normalized_500hz")
    parser.add_argument("--label-dir", type=Path, default=here.parent / "1_data_check/normalization_input_audit/benchmd_labels")
    parser.add_argument("--output-dir", type=Path, default=here / "results/patch25_v10_w2_weighted_seed42")
    parser.add_argument("--source-results", type=Path, default=here / "results/patch25_v7_seed42")
    parser.add_argument("--unweighted-results", type=Path, default=here / "results/patch25_v10_seed42/w2_seed42")
    parser.add_argument("--protocol-dir", type=Path, default=here.parent / "3_benchmarking")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--precision", choices=("bf16",), default="bf16")
    for name, value in (("seed", 42), ("epochs", 100), ("batch-size", 64), ("patience", 12), ("workers", 0), ("threads", 8), ("bootstrap", 1000)):
        parser.add_argument("--" + name, type=int, default=value)
    for name, value in (("lr", 3e-4), ("weight-decay", .01), ("min-delta", .0001)):
        parser.add_argument("--" + name, type=float, default=value)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.windows = [2]
    args.georgia_patient_map = None
    if args.check_only:
        args.stage = "check"
    for key in ("data_dir", "label_dir", "output_dir", "source_results", "unweighted_results", "protocol_dir"):
        setattr(args, key, getattr(args, key).resolve())
    require(args.output_dir == (here / "results/patch25_v10_w2_weighted_seed42").resolve(), "Write only the dedicated weighted experiment")
    require(args.source_results == (here / "results/patch25_v7_seed42").resolve(), "Reference must be original V7")
    require(args.unweighted_results == (here / "results/patch25_v10_seed42/w2_seed42").resolve(), "Primary reference must be completed V10 W2")
    expected = {"seed": 42, "epochs": 100, "batch_size": 64, "lr": 3e-4, "weight_decay": .01,
                "patience": 12, "min_delta": .0001, "workers": 0, "threads": 8, "bootstrap": 1000}
    require(all(getattr(args, key) == value for key, value in expected.items()), "Retain the unweighted W2 training protocol")
    require(os.environ.get("SLURM_JOB_ID"), "Use a real Slurm allocation, never the login node")
    return args


def main():
    global helpers, comparison, statistics, base, model_definition
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "logs").mkdir(exist_ok=True)
    logging.Formatter.converter = time.gmtime
    log_name = time.strftime("execution_%Y%m%dT%H%M%SZ_", time.gmtime()) + str(os.getpid()) + ".log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.output_dir / "logs" / log_name)])
    here = Path(__file__).resolve().parent
    LOG.info("START stage=%s command=%s job=%s step=%s source_sha256=%s", args.stage, shlex.join(sys.argv),
             os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_STEP_ID"), sha256(__file__))
    try:
        require(sha256(here / "cnn_transformer_nope.py") == HELPER_MODEL_SHA, "Frozen helper model dependency changed")
        require(sha256(here / "patch25_transformer_v10.py") == MODEL_SHA, "Frozen V10 architecture changed")
        helpers = load_module(here / "train_cnn_transformer_nope.py", "weighted_frozen_helpers", HELPER_SHA)
        base = load_module(here / "train_patch25_transformer_v10.py", "weighted_frozen_v10_protocol", BASE_SHA)
        model_definition = base.model_definition
        sys.path.insert(0, str(args.protocol_dir))
        require(sha256(args.protocol_dir / "finalize_benchmark.py") == STATS_SHA, "Frozen baseline loader changed")
        comparison = load_module(args.protocol_dir / "compare_token_scale.py", "weighted_frozen_statistics", COMPARISON_SHA)
        statistics = sys.modules["finalize_benchmark"]
        # Frozen V10 functions are library routines whose dependencies normally
        # come from its main(); inject those modules, without changing functions.
        base.helpers, base.comparison = helpers, comparison
        torch.set_num_threads(args.threads)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        device = torch.device(args.device)
        require(torch.cuda.is_available(), "CUDA required; no CPU fallback")
        require(torch.cuda.is_bf16_supported(including_emulation=False), "Allocated GPU must support BF16")
        LOG.info("ENVIRONMENT %s", helpers.canonical(helpers.environment(device)))
        metadata, data_info = helpers.inspect_data(args.data_dir)
        audit = training_class_audit(args, metadata, data_info)
        loss_check = check_loss(args, audit, device)
        if args.stage != "check":
            context = establish_experiment(args, device, metadata, data_info, audit, loss_check)
            if args.stage in ("all", "train"):
                train_candidate(args, 2, context, device)
            base.freeze_all(args, context)
            if args.stage in ("all", "test"):
                base.evaluate_candidate(args, 2, context, device)
            if args.stage in ("all", "test", "report"):
                report = formal_comparison(args, context)
                commit_completion(args, report)
    except BaseException:
        LOG.exception("FAILED time=%s exit_status=1", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        raise
    LOG.info("END time=%s exit_status=0", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


if __name__ == "__main__":
    main()
