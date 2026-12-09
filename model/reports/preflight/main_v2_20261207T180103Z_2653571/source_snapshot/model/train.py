#!/usr/bin/env python3
"""Portable single-model ECG training/evaluation with immutable run provenance."""
from __future__ import annotations

import argparse
import ast
import contextlib
import fcntl
import importlib
import json
import logging
import math
import os
from pathlib import Path
import shlex
import shutil
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import numpy as np
import torch
from torch.utils.data import DataLoader
from model.common import protocol as h

LOG = logging.getLogger("ecg_train")
COHORTS = ("test", "chapman_shaoxing", "georgia")
EXPECTED_PRIMARY = {"test": 1798, "chapman_shaoxing": 8795, "georgia": 8486}


def read_config(path):
    text = Path(path).read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import yaml
        return yaml.safe_load(text)


def digest(value):
    import hashlib
    return hashlib.sha256(h.canonical(value).encode()).hexdigest()


def immutable(path, value):
    if path.exists():
        h.require(h.read_json(path) == value, "Frozen metadata changed: " + str(path))
    else:
        h.write_json(path, value)


def build_model(config):
    spec = config["architecture"]
    h.require(spec["module"].startswith("model.architectures."), "Model module must belong to model.architectures")
    # Historical architecture modules sometimes use sibling imports.
    sys.path.insert(0, str(ROOT / "model/architectures"))
    try:
        return getattr(importlib.import_module(spec["module"]), spec.get("factory", "build_model"))(**spec.get("kwargs", {}))
    finally:
        sys.path.pop(0)


def source_hashes(config):
    files = [Path(__file__), Path(__file__).with_suffix(".slurm"), ROOT / "model/common/protocol.py"]
    directory = ROOT / "model/architectures"
    pending = [config["architecture"]["module"].split(".")[-1]]
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        path = directory / (name + ".py")
        h.require(path.is_file(), "Missing architecture dependency: " + str(path))
        files.append(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [x.name.split(".")[-1] for x in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = ([node.module.split(".")[-1]] if node.module else []) + [x.name for x in node.names]
            pending += [n for n in names if (directory / (n + ".py")).is_file()]
    return {str(p.relative_to(ROOT)): h.sha256(p) for p in files}


def snapshot(output, sources):
    for relative, sha in sources.items():
        source, target = ROOT / relative, output / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
        h.require(h.sha256(target) == sha, "Source snapshot changed: " + relative)


def validate_training(t):
    h.require(t["optimizer"] == "AdamW" and t["scheduler"] is None, "This core implements AdamW with constant LR")
    h.require(t["grad_clip"] is None or t["grad_clip"] > 0, "Invalid gradient clipping")
    h.require(t["augmentation"] is None or t["augmentation"].get("type") == "gaussian", "Unsupported augmentation")
    h.require(t["shuffle"] and not t["drop_last"], "Unsupported sampling profile")
    h.require(t["precision"] in ("bf16", "fp32") and t["workers"] == 0, "Unsupported precision/workers")
    h.require(t["batch_size"] > 1 and t["epochs"] > 0 and t["patience"] > 0, "Invalid training parameters")
    h.require(t["loss_weights"] is None or (len(t["loss_weights"]) == 4 and all(w > 0 for w in t["loss_weights"])), "Expected null or four positive CE weights")
    monitor_policy(t)


def monitor_policy(t):
    """Validate the explicit stopping monitor and validation-F1 selection.

    Historical configurations remain readable/evaluable, but training them with
    this entry point is rejected; their frozen trainer snapshots reproduce them.
    All monitors use strict global improvement, without a delta threshold.
    """
    stopping = t.get("early_stopping")
    train_policy = {"monitor": "train_loss", "mode": "min"}
    validation_policy = {"monitor": "validation_loss", "mode": "min", "initial_best": 100.0}
    checkpoint = {"monitor": "validation_macro_f1", "mode": "max"}
    h.require(stopping in (train_policy, validation_policy, checkpoint) and t.get("checkpoint_monitor") == checkpoint,
              "Current training requires explicit train_loss/min, validation_loss/min/initial_best=100, or validation_macro_f1/max early stopping and validation_macro_f1/max checkpoint selection; use frozen trainer snapshots for historical protocols")
    h.require("min_delta" not in t and "delta_loss" not in t,
              "Current stopping uses strict global improvement; remove min_delta/delta_loss")
    return {"early_stopping": dict(stopping), "checkpoint_monitor": checkpoint}


def new_training_state(t):
    policy = monitor_policy(t)
    state = {"epoch": 0, "history": [], "best_f1": -1., "best_loss": None,
             "best_epoch": 0, "best_train_loss": None, "bad_epochs": 0,
             "training_finished": False, **policy}
    if policy["early_stopping"]["monitor"] == "validation_loss":
        state["best_validation_loss"] = 100.0
    return state


def validate_monitor_state(state, t):
    """Reject resume metadata from a different stopping/checkpoint policy."""
    policy = monitor_policy(t)
    h.require(all(state.get(name) == value for name, value in policy.items()), "Resume monitor policy differs")
    h.require(0 <= state["best_epoch"] <= state["epoch"] <= t["epochs"], "Invalid monitor epoch state")
    h.require(0 <= state["bad_epochs"] <= t["patience"], "Invalid patience counter")
    h.require(state["training_finished"] ==
              (state["bad_epochs"] >= t["patience"] or state["epoch"] == t["epochs"]),
              "Saved stopping state disagrees with its patience counter or epoch limit")
    if policy["early_stopping"]["monitor"] == "validation_loss":
        best = state.get("best_validation_loss")
        h.require(isinstance(best, (int, float)) and math.isfinite(best) and 0 <= best <= 100.0,
                  "Invalid saved minimum validation loss")
    if policy["early_stopping"]["monitor"] == "validation_macro_f1":
        h.require(state["bad_epochs"] == state["epoch"] - state["best_epoch"],
                  "Validation-F1 patience must equal epochs since the selected global best")
    if state["epoch"]:
        h.require(state["best_epoch"] > 0 and math.isfinite(state["best_f1"]), "Missing selected checkpoint state")
        h.require(state.get("best_train_loss") is not None and math.isfinite(state["best_train_loss"]),
                  "Invalid saved minimum training loss")
        h.require(state.get("best_loss") is not None and math.isfinite(state["best_loss"]),
                  "Invalid selected validation loss")


def update_training_state(state, training_metrics, validation_metrics, epoch, t):
    """Stop on the configured strict global improvement; select on validation F1.

    Test diagnostics never enter this transition. The selected loss monitor
    cannot choose the validation-F1 checkpoint, including at tied F1 values.
    """
    validate_monitor_state(state, t)
    h.require(not state["training_finished"] and epoch == state["epoch"] + 1 and epoch <= t["epochs"],
              "Training cannot continue past its stopping rule")
    train_loss = float(training_metrics["loss"])
    loss, f1 = float(validation_metrics["loss"]), float(validation_metrics["macro_f1"])
    h.require(math.isfinite(train_loss) and train_loss >= 0, "Non-finite or negative training loss")
    h.require(math.isfinite(loss) and loss >= 0, "Non-finite or negative validation loss")
    h.require(math.isfinite(f1) and 0 <= f1 <= 1, "Invalid validation Macro-F1")
    changed = f1 > state["best_f1"]
    if changed:
        state.update(best_loss=loss, best_f1=f1, best_epoch=epoch)
    improved = state["best_train_loss"] is None or train_loss < state["best_train_loss"]
    if improved:
        state["best_train_loss"] = train_loss
    if state["early_stopping"]["monitor"] == "validation_loss":
        improved = loss < state["best_validation_loss"]
        if improved:
            state["best_validation_loss"] = loss
    elif state["early_stopping"]["monitor"] == "validation_macro_f1":
        # One decision both saves the checkpoint and resets its patience counter.
        improved = changed
    if improved:
        state["bad_epochs"] = 0
    else:
        state["bad_epochs"] += 1
    state["epoch"] = epoch
    state["training_finished"] = state["bad_epochs"] >= t["patience"] or epoch == t["epochs"]
    validate_monitor_state(state, t)
    return changed


def selected_validation_metrics(state, t):
    policy = monitor_policy(t)
    result = {"best_validation_macro_f1": state["best_f1"],
              "selected_validation_macro_f1": state["best_f1"], "selected_validation_loss": state["best_loss"],
              "selection_metric": "validation_macro_f1", "selection_mode": "max",
              "checkpoint_tie_rule": "earlier epoch", "best_train_loss": state["best_train_loss"],
              "early_stopping_rule": "strict new minimum epoch training loss; no delta threshold", **policy}
    if policy["early_stopping"]["monitor"] == "validation_loss":
        result.update(best_validation_loss=state["best_validation_loss"],
                      early_stopping_rule="strict new minimum epoch validation loss; initial best=100.0; no delta threshold")
    elif policy["early_stopping"]["monitor"] == "validation_macro_f1":
        result["early_stopping_rule"] = "strict new global maximum validation Macro-F1; initial best=-1.0; ties retain earlier epoch; no delta threshold"
    return result


def best_checkpoint_payload(best_model, state, fingerprint, t):
    monitor_policy(t)
    return {"model": best_model, "epoch": state["best_epoch"], "validation_loss": state["best_loss"],
            "validation_macro_f1": state["best_f1"], "run_fingerprint": fingerprint,
            "selection_metric": "validation_macro_f1", "selection_mode": "max"}


def epoch_loss_diagnostics(config):
    """Validate the opt-in observation policy and describe every loss column."""
    if "epoch_loss_diagnostics" not in config:
        return None
    settings = config["epoch_loss_diagnostics"]
    expected = {"enabled": True, "train_eval": True, "test_split": "test", "purpose": "observation_only"}
    h.require(isinstance(settings, dict) and settings == expected
              and settings["enabled"] is True and settings["train_eval"] is True,
              "epoch_loss_diagnostics requires enabled=true, train_eval=true, test_split=test, purpose=observation_only")
    return {**settings, "test_cohort": "PTB-XL fold 10", "test_used_for_selection": False,
            "test_used_for_early_stopping": False,
            "loss_definitions": {
                "train_loss": "Online training-mode objective across changing batch weights; configured class weighting and training augmentation apply; loss monitor only when explicitly configured.",
                "train_eval_loss": "Unweighted CE on the complete clean training split using the end-of-epoch model in evaluation mode; observation only.",
                "validation_loss": "Unweighted CE on PTB-XL fold 9 using the end-of-epoch model in evaluation mode; early-stopping input only when validation_loss is the configured monitor.",
                "test_loss": "Unweighted CE on PTB-XL fold 10 using the end-of-epoch model in evaluation mode; observation only, never stopping or checkpoint selection.",
            }}


def diagnostic_data_metadata(config, data):
    if epoch_loss_diagnostics(config) is None:
        return data
    return {**data, "test_access_before_selection":
            "PTB-XL fold 10 waveforms and labels evaluated each epoch for observation only; no test-based stopping or checkpoint selection"}


def load_diagnostic_test(config, directory, data):
    """Open test waveforms only for the explicit policy, after verifying bytes."""
    if epoch_loss_diagnostics(config) is None:
        return None
    expected = data["split_hashes"]["test"]
    h.require(h.sha256(directory / "test.npz") == expected, "Frozen diagnostic test NPZ changed")
    return h.load_split(directory, "test", expected)


def run_loss_diagnostics(model, loaders, device, precision, training_generator):
    """Observe losses without changing RNG, mixed module modes, BN or gradients."""
    rng = h.rng_state(training_generator)
    modes = [(module, module.training) for module in model.modules()]
    loader_rngs = [(loader.generator, loader.generator.get_state()) for loader in loaders.values()
                   if loader.generator is not None and loader.generator is not training_generator]
    observed = {}
    try:
        for name, loader in loaders.items():
            metrics, _, _ = h.run_epoch(model, loader, device, precision)
            observed[name + "_loss"] = metrics["loss"]
            observed[name + "_seconds"] = metrics["seconds"]
    finally:
        for module, training in modes:
            module.training = training
        for generator, state in loader_rngs:
            generator.set_state(state)
        h.restore_rng(rng, training_generator)
    return observed


def verify_data(config, data_dir):
    metadata, info = h.inspect_data(data_dir)
    expected = config["data"]
    h.require(info["stats_id"] == expected["stats_id"], "Normalization statistics changed")
    h.require(info["manifest_sha256"] == expected["manifest_sha256"], "Data manifest changed")
    for split, sha in expected["recorded_split_sha256"].items():
        h.require(info["split_hashes"][split] == sha, "Frozen split differs: " + split)
    for split, n in expected["patient_counts"].items():
        h.require(info["patient_counts"][split] == n, "Patient count changed: " + split)
    return metadata, diagnostic_data_metadata(config, info)


def training_epoch(model, loader, device, t, optimizer, weights):
    if t["grad_clip"] is None:
        if weights is None:
            return h.run_epoch(model, loader, device, t["precision"], optimizer)
        return h.weighted_training_epoch(model, loader, device, t["precision"], optimizer, weights)
    model.train()
    losses, counts, truth, probabilities = 0., 0., [], []
    started = time.perf_counter()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with h.autocast_context(device, t["precision"]):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y, weight=weights)
        h.require(bool(torch.isfinite(loss)), "Non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        optimizer.step()
        count = len(y) if weights is None else float(weights[y].sum())
        losses += float(loss.detach()) * count
        counts += count
        truth.append(y.detach().cpu().numpy())
        probabilities.append(logits.detach().float().softmax(1).cpu().numpy())
    y, prob = np.concatenate(truth), np.concatenate(probabilities)
    return {**h.quick_metrics(y, prob.argmax(1)), "loss": losses/counts, "seconds": time.perf_counter()-started}, y, prob


class GaussianTrainingDataset(torch.utils.data.Dataset):
    def __init__(self, clean_dataset, std, generator):
        self.clean_dataset, self.std, self.generator = clean_dataset, std, generator

    def __len__(self):
        return len(self.clean_dataset)

    def __getitem__(self, index):
        x, y = self.clean_dataset[index]
        noise = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=self.generator)
        return x + noise * self.std, y


def init_log(output, mode):
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_{os.getpid()}"
    logs = output / "logs" / ("attempt_" + stamp)
    logs.mkdir(parents=True)
    handler = logging.FileHandler(logs / (mode + ".log"))
    handler.setFormatter(logging.Formatter("%(asctime)sZ %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    h.write_json(logs / "attempt.json", {"started_at_utc": h.utcnow(), "mode": mode,
        "command": shlex.join(sys.argv), "job_id": os.environ.get("SLURM_JOB_ID"),
        "step_id": os.environ.get("SLURM_STEP_ID"), "status": "running"})
    return logs, handler


def check(config, device, output):
    """Real requested batch size; synthetic data only. Never updates a training run."""
    t = config["training"]
    validate_training(t)
    epoch_loss_diagnostics(config)
    h.seed_all(t["seed"])
    model = build_model(config).to(device).train()
    x = torch.randn(t["batch_size"], 12, 2500, device=device)
    y = torch.arange(t["batch_size"], device=device) % 4
    weights = None if t["loss_weights"] is None else torch.tensor(t["loss_weights"], device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"],
                                 betas=tuple(t["betas"]), eps=t.get("eps", 1e-8))
    before = torch.cuda.memory_allocated() if device.type == "cuda" else 0
    started = time.perf_counter()
    with h.autocast_context(device, t["precision"]):
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y, weight=weights)
    h.require(logits.shape == (t["batch_size"], 4), "Unexpected output shape")
    loss.backward()
    h.require(bool(torch.isfinite(loss)) and all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
              "Non-finite loss or gradient")
    h.require(any(p.grad is not None for p in model.parameters()), "No gradients")
    optimizer.step()
    h.require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "Non-finite updated parameters")
    model.eval()
    with torch.no_grad(), h.autocast_context(device, t["precision"]):
        val_logits = model(x[:4])
    h.require(bool(torch.isfinite(val_logits).all()), "Non-finite evaluation")
    report = {"passed": True, "model_id": config["model_id"], "batch_size": t["batch_size"],
        "precision": t["precision"], "logits_dtype": str(logits.dtype), "loss": float(loss.detach()),
        "parameters": sum(p.numel() for p in model.parameters()), "seconds": time.perf_counter() - started,
        "gpu_peak_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "environment": h.environment(device), "source_sha256": source_hashes(config),
        "config": config, "synthetic_only": True, "finished_at_utc": h.utcnow()}
    output = output / (config["model_id"] + "_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_{os.getpid()}")
    output.mkdir(parents=True, exist_ok=False)
    h.write_json(output / (config["model_id"] + "_check.json"), report)
    snapshot(output, report["source_sha256"])
    LOG.info("PREFLIGHT_PASS model=%s batch=%s precision=%s parameters=%s seconds=%.2f",
             config["model_id"], t["batch_size"], t["precision"], report["parameters"], report["seconds"])


def fit(config, args, output, device, context):
    t = config["training"]
    validate_training(t)
    metadata, data, datasets = context
    diagnostics = epoch_loss_diagnostics(config)
    data = diagnostic_data_metadata(config, data)
    if diagnostics:
        h.require("test" in datasets, "Enabled loss diagnostics require the verified test dataset")
    sources = source_hashes(config)
    identity = {"config": config, "sources": sources, "data": {k:v for k,v in data.items() if k != "directory"}}
    fingerprint = digest(identity)
    identity_path = output / "config.resolved.yaml"
    immutable(identity_path, config)
    if (output / "manifest.json").exists():
        manifest = h.read_json(output / "manifest.json")
        h.require(manifest["run_fingerprint"] == fingerprint, "Existing run identity differs")
        if (output / "selection.json").exists():
            selection = h.read_json(output / "selection.json")
            h.require(h.sha256(output / "checkpoints/best.pt") == selection["best_checkpoint_sha256"], "Completed checkpoint changed")
            LOG.info("TRAINING_REUSED %s", output)
            return selection
        h.require(args.resume, "Existing incomplete run requires --resume")
        old_env, new_env = h.read_json(output / "environment.json"), h.environment(device)
        for key in ("python", "numpy", "torch", "sklearn", "cuda_runtime", "cudnn", "device", "gpu", "torch_threads"):
            h.require(old_env[key] == new_env[key], "Resume environment changed: " + key)
    else:
        h.require(not args.resume or not (output / "checkpoints/last.pt").exists(), "Unidentified checkpoint cannot resume")
        manifest = {"schema_version": 1, "model_id": config["model_id"], "run_id": output.name,
            "run_fingerprint": fingerprint, "protocol_id": config["protocol_id"],
            "protocol_sha256": digest({k:v for k,v in t.items() if k != "seed"}), "seed": t["seed"],
            "data": data, "source_sha256": sources, "config_sha256": h.sha256(identity_path),
            "command": shlex.join(sys.argv), "started_at_utc": h.utcnow(), "status": "training",
            "job_id": os.environ.get("SLURM_JOB_ID"), "step_id": os.environ.get("SLURM_STEP_ID")}
        if diagnostics:
            manifest["epoch_loss_diagnostics"] = diagnostics
        h.write_json(output / "manifest.json", manifest)
        h.write_json(output / "environment.json", h.environment(device))
        (output / "command.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + shlex.join([sys.executable, *sys.argv]) + "\n")
        snapshot(output, sources)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    state = new_training_state(t)
    saved = None
    if (checkpoints / "last.pt").exists():
        h.require(args.resume, "Checkpoint recovery requires --resume")
        saved = h.load_checkpoint(checkpoints / "last.pt", "cpu")
        h.require(saved["run_fingerprint"] == fingerprint, "Resume checkpoint identity differs")
        state = saved["training_state"]
        validate_monitor_state(state, t)
        h.rebuild_history(output, state["history"])
    h.seed_all(t["seed"])
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"],
                                 betas=tuple(t["betas"]), eps=t.get("eps", 1e-8))
    generator = torch.Generator().manual_seed(t["seed"])
    best_model = None
    if saved is not None:
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        h.restore_rng(saved["rng"], generator)
        best_model = saved["best_model"]
        if best_model is not None:
            h.save_checkpoint(checkpoints / "best.pt", best_checkpoint_payload(best_model, state, fingerprint, t))
    else:
        immutable(output / "initialization.json", {"seed": t["seed"], "from_scratch": True,
            "parameter_count": sum(p.numel() for p in model.parameters())})
    weights = None if t["loss_weights"] is None else torch.tensor(t["loss_weights"], dtype=torch.float32, device=device)
    common = dict(batch_size=t["batch_size"], num_workers=t["workers"], pin_memory=device.type == "cuda", persistent_workers=False)
    train_dataset, noise_generator = datasets["train"], None
    if t["augmentation"]:
        aug = t["augmentation"]
        noise_generator = torch.Generator(device="cpu").manual_seed(t["seed"] + aug.get("seed_offset", 1000000))
        if saved is not None:
            noise_generator.set_state(saved["noise_rng"].cpu())
        train_dataset = GaussianTrainingDataset(train_dataset, aug["std"], noise_generator)
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, drop_last=False, **common)
    val_loader = DataLoader(datasets["validation"], shuffle=False, **common)
    diagnostic_loaders = {}
    if diagnostics:
        for name, split in (("train_eval", "train"), ("test", "test")):
            diagnostic_loaders[name] = DataLoader(datasets[split], shuffle=False,
                generator=torch.Generator().manual_seed(t["seed"]), **common)
    LOG.info("TRAIN_START model=%s seed=%s config=%s", config["model_id"], t["seed"], h.canonical(t))
    while state["epoch"] < t["epochs"] and not state["training_finished"]:
        epoch = state["epoch"] + 1
        tm, _, _ = training_epoch(model, train_loader, device, t, optimizer, weights)
        vm, _, _ = h.run_epoch(model, val_loader, device, t["precision"])
        observed = run_loss_diagnostics(model, diagnostic_loaders, device, t["precision"], generator) if diagnostics else {}
        changed = update_training_state(state, tm, vm, epoch, t)
        row = {"epoch": epoch, **{"train_" + k:v for k,v in tm.items()},
               **{"validation_" + k:v for k,v in vm.items()}, **observed, "completed_at_utc": h.utcnow()}
        row.update(best_f1=state["best_f1"], best_validation_macro_f1=state["best_f1"],
                   best_epoch=state["best_epoch"], bad_epochs=state["bad_epochs"])
        state["history"].append(row)
        if changed:
            best_model = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            h.save_checkpoint(checkpoints / "best.pt", best_checkpoint_payload(best_model, state, fingerprint, t))
        h.history_append(output, row)
        h.save_checkpoint(checkpoints / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "rng": h.rng_state(generator), "noise_rng": noise_generator.get_state() if noise_generator else None,
            "training_state": state, "best_model": best_model, "run_fingerprint": fingerprint})
        h.write_json(output / "progress.json", {"status": "training", "epoch": epoch,
            "best_epoch": state["best_epoch"], **selected_validation_metrics(state, t),
            "bad_epochs": state["bad_epochs"],
            "updated_at_utc": h.utcnow()})
        LOG.info("EPOCH model=%s seed=%s epoch=%s train_loss=%.6f validation_loss=%.6f validation_macro_f1=%.6f seconds=%.1f best_epoch=%s patience=%s/%s",
                 config["model_id"], t["seed"], epoch, tm["loss"], vm["loss"], vm["macro_f1"],
                 tm["seconds"] + vm["seconds"], state["best_epoch"], state["bad_epochs"], t["patience"])
        if diagnostics:
            LOG.info("EPOCH_LOSS_DIAGNOSTICS model=%s seed=%s epoch=%s observations=%s purpose=observation_only",
                     config["model_id"], t["seed"], epoch, h.canonical(observed))
    # last.pt above retains the true final model, optimizer and RNG for recovery.
    # Restore every selected tensor, including BatchNorm buffers, only afterwards.
    h.require(best_model is not None, "Training finished without a selected checkpoint")
    model.load_state_dict(best_model, strict=True)
    model.eval()
    best_sha256 = h.sha256(checkpoints / "best.pt")
    selection = {"model_id": config["model_id"], "seed": t["seed"], "best_epoch": state["best_epoch"],
        **selected_validation_metrics(state, t), "best_checkpoint_sha256": best_sha256,
        "final_model_restored_from_best": True, "restore_final_best_epoch": state["best_epoch"],
        "restore_final_best_checkpoint_sha256": best_sha256,
        "run_fingerprint": fingerprint, "epochs_completed": state["epoch"],
        "stopping_reason": "patience" if state["bad_epochs"] >= t["patience"] else "epoch_limit",
        "completed_at_utc": h.utcnow(), "selection_data": "PTB-XL fold 9 only", "test_access": False}
    if diagnostics:
        selection.update(test_access=True, test_used_for_selection=False, test_used_for_early_stopping=False,
                         epoch_loss_diagnostics=diagnostics)
    h.write_json(output / "selection.json", selection)
    manifest.update(status="training_completed", training_ended_at_utc=h.utcnow(), selection="selection.json",
                    checkpoint_sha256=selection["best_checkpoint_sha256"], exit_code=0)
    h.write_json(output / "manifest.json", manifest)
    h.write_json(output / "progress.json", {"status": "completed", "epoch": state["epoch"],
        "best_epoch": state["best_epoch"], "best_f1": state["best_f1"],
        **selected_validation_metrics(state, t), "bad_epochs": state["bad_epochs"],
        "stopping_reason": selection["stopping_reason"], "final_model_restored_from_best": True,
        "restore_final_best_epoch": state["best_epoch"], "restore_final_best_checkpoint_sha256": best_sha256,
        "updated_at_utc": h.utcnow()})
    LOG.info("TRAIN_COMPLETE %s", h.canonical(selection))
    del model, optimizer, train_loader, val_loader, saved, best_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return selection


def evaluate(config, args, output, device):
    t = config["training"]
    h.require(args.label_dir is not None, "Evaluation requires --label-dir")
    selection_path = args.selection or output / "selection.json"
    checkpoint = args.checkpoint or output / "checkpoints/best.pt"
    selection = h.read_json(selection_path)
    h.require(h.sha256(checkpoint) == selection["best_checkpoint_sha256"], "Frozen checkpoint changed")
    metadata, data = verify_data(config, args.data_dir)
    external = h.prepare_external(SimpleNamespace(data_dir=args.data_dir, label_dir=args.label_dir, georgia_patient_map=None), data["stats_id"])
    eval_dir = output / "evaluations" / args.evaluation_id
    pred_dir = eval_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    identity = {"run_fingerprint": selection["run_fingerprint"], "checkpoint_sha256": selection["best_checkpoint_sha256"],
        "selection_sha256": h.sha256(selection_path), "config": config, "data": data, "sources": source_hashes(config),
        "evaluation": {"batch_size": t["batch_size"], "precision": t["precision"], "cohorts": list(COHORTS)}}
    immutable(eval_dir / "evaluation_plan.json", identity)
    h.seed_all(t["seed"])
    model = build_model(config).to(device)
    state = h.load_checkpoint(checkpoint, "cpu")
    h.require(state["run_fingerprint"] == selection["run_fingerprint"] and state["epoch"] == selection["best_epoch"], "Checkpoint/selection mismatch")
    model.load_state_dict(state["model"], strict=True)
    del state
    common = dict(batch_size=t["batch_size"], num_workers=t["workers"], pin_memory=device.type == "cuda", persistent_workers=False)
    metrics = {}
    for cohort in COHORTS:
        if cohort == "test":
            ids, groups = metadata["test"]["record_id"], metadata["test"]["patient_id"]
            primary = np.ones(len(ids), dtype=bool)
            factory = lambda: DataLoader(h.load_split(args.data_dir, "test", data["split_hashes"]["test"]), shuffle=False, **common)
        else:
            entry = external[cohort]
            ids, groups, primary = entry["record_id"], entry["groups"], entry["primary"]
            immutable(eval_dir / (cohort + "_cohort.json"), {"selected": entry["selected"], "excluded": entry["excluded"], "audit": entry["audit"]})
            factory = lambda entry=entry: DataLoader(h.ExternalDataset(args.data_dir, entry["source"], entry["selected"]), shuffle=False, **common)
        h.require(int(primary.sum()) == EXPECTED_PRIMARY[cohort], "Unexpected primary cohort size")
        y, prob = h.cache_evaluation(model, factory, pred_dir, cohort, selection, ids, groups, primary, device, t["precision"])
        h.require(prob.shape == (len(y), 4) and np.isfinite(prob).all(), "Invalid predicted probabilities")
        metrics[cohort] = {**h.quick_metrics(y[primary], prob[primary].argmax(1)),
            "n_records": int(primary.sum()), "prediction_sha256": h.sha256(pred_dir / (cohort + "_predictions.npz"))}
        LOG.info("EVALUATION_RESULT model=%s seed=%s cohort=%s metrics=%s", config["model_id"], t["seed"], cohort, h.canonical(metrics[cohort]))
    h.write_json(eval_dir / "metrics.json", {"complete": True, "cohorts": metrics, "seed": t["seed"]})
    h.write_json(eval_dir / "manifest.json", {"status": "completed", "evaluation_id": args.evaluation_id,
        "model_id": config["model_id"], "seed": t["seed"], "run_id": output.name,
        "checkpoint_sha256": selection["best_checkpoint_sha256"], "evaluation_fingerprint": digest(identity),
        "completed_at_utc": h.utcnow(), "cohorts": metrics, "full_metrics_ci": "baseline_bench/benchmark.py"})
    h.require(h.sha256(checkpoint) == selection["best_checkpoint_sha256"], "Checkpoint changed during evaluation")
    if (output / "manifest.json").exists():
        manifest = h.read_json(output / "manifest.json")
        manifest.update(status="completed", ended_at_utc=h.utcnow(), evaluation=str(eval_dir.relative_to(output)), exit_code=0)
        h.write_json(output / "manifest.json", manifest)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "evaluate", "check"))
    p.add_argument("--config", type=Path, required=True)
    seed_group = p.add_mutually_exclusive_group()
    seed_group.add_argument("--seed", type=int)
    seed_group.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--label-dir", type=Path)
    p.add_argument("--output-root", type=Path, default=ROOT / "model/runs")
    p.add_argument("--run-id")
    p.add_argument("--run-prefix", default="matched_main_v1")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--selection", type=Path)
    p.add_argument("--evaluation-id", default="frozen_test")
    p.add_argument("--check-output", type=Path, default=ROOT / "model/reports/preflight")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--evaluate-after", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s")
    config = read_config(args.config)
    seeds = args.seeds or [args.seed if args.seed is not None else config["training"]["seed"]]
    h.require(len(set(seeds)) == len(seeds), "Duplicate seeds")
    h.require(not (len(seeds) > 1 and (args.run_id or args.run_dir)), "Multi-seed requires distinct generated run names")
    device = torch.device(args.device)
    h.require(not (config["training"]["precision"] == "bf16" and device.type != "cuda"),
              "BF16 profile requires CUDA; refusing silent FP32 fallback")
    if device.type == "cuda":
        h.require(torch.cuda.is_available(), "CUDA required")
        if config["training"]["precision"] == "bf16":
            h.require(torch.cuda.is_bf16_supported(), "Requested BF16 unsupported; do not silently change precision")
    torch.set_num_threads(config["training"]["threads"])
    context = None
    if args.mode != "check":
        h.require(args.data_dir is not None, "--data-dir required")
        args.data_dir = args.data_dir.resolve()
        if args.label_dir:
            args.label_dir = args.label_dir.resolve()
    if args.mode == "train":
        # Fail on real batch-size/dtype incompatibility before any training data is opened.
        check(config, device, args.check_output)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        metadata, data = verify_data(config, args.data_dir)
        datasets = {split: h.load_split(args.data_dir, split, data["split_hashes"][split]) for split in ("train", "validation")}
        diagnostic_test = load_diagnostic_test(config, args.data_dir, data)
        if diagnostic_test is not None:
            datasets["test"] = diagnostic_test
        import hashlib
        for split, expected in (("train", "e69d607fbf90ebc46c8fb0978113c441ecad0f1cdb2e5e3860bb949ac73b4e2f"),
                                ("validation", config["data"]["validation_labels_sha256"])):
            y = datasets[split].tensors[1].numpy()
            h.require(hashlib.sha256(y.astype("<i8", copy=False).tobytes()).hexdigest() == expected, "Frozen target labels/order changed: " + split)
            if split == "train":
                h.require(np.bincount(y, minlength=4).tolist() == [9249,1383,1630,1942], "Train class counts changed")
        context = metadata, data, datasets
    for seed in seeds:
        run_config = json.loads(json.dumps(config))
        run_config["training"]["seed"] = seed
        run_config["seed"] = seed
        if args.mode == "check":
            check(run_config, device, args.check_output)
            continue
        output = args.run_dir or args.output_root / config["model_id"] / (args.run_id or f"{args.run_prefix}_seed{seed}")
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            logs, handler = init_log(output, args.mode)
            rc = 1
            try:
                LOG.info("ATTEMPT_START command=%s environment=%s", shlex.join(sys.argv), h.canonical(h.environment(device)))
                if args.mode == "train":
                    fit(run_config, args, output, device, context)
                if args.mode == "evaluate" or args.evaluate_after:
                    evaluate(run_config, args, output, device)
                rc = 0
            except BaseException as error:
                LOG.exception("ATTEMPT_FAILED")
                h.write_json(logs / "failure.json", {"at_utc": h.utcnow(), "error": repr(error)})
                raise
            finally:
                attempt = h.read_json(logs / "attempt.json")
                attempt.update(ended_at_utc=h.utcnow(), exit_code=rc, status="completed" if rc == 0 else "failed")
                h.write_json(logs / "attempt.json", attempt)
                LOG.info("ATTEMPT_END exit_status=%s", rc)
                logging.getLogger().removeHandler(handler)
                handler.close()


if __name__ == "__main__":
    main()
