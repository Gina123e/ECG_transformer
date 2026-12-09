#!/usr/bin/env python3
"""Four-class Colab adapters for pinned BenchMD and PTB-XL reference sources.

One entry point: setup, stage, selftest, train. Existing normalized inputs are
read-only. This is a documented four-class adaptation, not original-paper scores.
"""
from __future__ import annotations
import argparse
import base64
import contextlib
import datetime as dt
import getpass
import hashlib
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import platform
import random
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
LOG = logging.getLogger("colab_benchmarks")
CLASSES = ["Normal", "CD", "STTC", "HYP"]
COMMON_SHA = "3a36bba6323758ce1d1aca87a0083fc045867cfcb6d20d0c7167089f57a5afeb"
REPOSITORIES = {
    "BenchMD": ("https://github.com/rajpurkarlab/BenchMD.git", "2d1fe92290c65b685ad524b2f3c42306c704e212"),
    "ecg_ptbxl_benchmarking": ("https://github.com/helme/ecg_ptbxl_benchmarking.git", "cdbf4e66d7e57d9b6a2657b6024716212b8d0afa"),
}
REMOTE_ROOT = "/work/11260/jiafeng24/ML.course/transformer.EEG/data_normalized_500hz"
TACC_HOST = "login2.ls6.tacc.utexas.edu"
# Public host key already trusted by the user's working local SSH configuration.
TACC_HOST_KEY = "AAAAC3NzaC1lZDI1NTE5AAAAIIODsWnaVTTmcDHebIJNT+mGHEi+V09JSURwYzg6pdLW"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def common_module():
    path = ROOT / "3_benchmarking/transformer/run_transformer_benchmark.py"
    require(sha256(path) == COMMON_SHA, "Existing data-validation helper checksum changed")
    spec = importlib.util.spec_from_file_location("existing_project_validation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def command(argv):
    LOG.info("COMMAND %s", shlex.join(map(str, argv)))
    subprocess.run(list(map(str, argv)), check=True)


def verify_repositories(root):
    hashes = {}
    for name, (_, commit) in REPOSITORIES.items():
        directory = root / name
        head = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
        require(head == commit, "Wrong upstream revision: " + name)
        # Untracked import caches are harmless; tracked edits must be explicit.
        diff = subprocess.check_output(["git", "-C", str(directory), "diff", "HEAD", "--"], text=True)
        require(not diff, "Upstream tracked sources modified: " + name)
        hashes[name] = commit
    return hashes


def setup(args):
    args.repositories.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in REPOSITORIES.items():
        target = args.repositories / name
        if not target.exists():
            command(["git", "clone", "--filter=blob:none", url, target])
            command(["git", "-C", target, "checkout", "--detach", commit])
    verify_repositories(args.repositories)
    LOG.info("Pinned reference repositories ready; no training started")


def stage(args):
    """Authenticated SFTP pull directly into Colab; no laptop waveform copy."""
    import paramiko
    manifest = read_json(args.data / "training_npz_manifest.json")
    require(manifest["complete"], "Incomplete exported data")
    items = [(entry["split"] + ".npz", entry["npz_sha256"], entry["bytes"])
             for entry in manifest["splits"]]
    if args.external != "none":
        for name in ("external1_ecg_arrhythmia", "external2_georgia"):
            info = read_json(args.data / name / "manifest.json")
            require(info["complete"] and info["stats_id"] == manifest["stats_id"], "External provenance differs")
            items.extend((name + "/" + filename, digest, None) for filename, digest in info["sha256"].items())
    pending = []
    for relative, digest, size in items:
        path = args.data / relative
        if path.exists():
            require(sha256(path) == digest, "Existing input differs; preserve and investigate: " + str(path))
            LOG.info("REUSE verified %s", relative)
        else:
            pending.append((relative, digest, size))
    if not pending:
        LOG.info("All requested input files already verified")
        return
    LOG.info("Direct TACC -> Colab SFTP; %d files pending. Credentials are not saved.", len(pending))
    transport = paramiko.Transport((TACC_HOST, 22))
    try:
        transport.start_client(timeout=30)
        key = transport.get_remote_server_key()
        require(key.get_name() == "ssh-ed25519" and key.get_base64() == TACC_HOST_KEY,
                "TACC host key differs from the user's trusted key; stop and verify independently")
        def respond(title, instructions, prompts):
            if instructions:
                print(instructions)
            return [input(prompt) if echo else getpass.getpass(prompt) for prompt, echo in prompts]
        transport.auth_interactive(args.username, respond)
        require(transport.is_authenticated(), "TACC authentication not completed")
        transport.set_keepalive(30)
        with paramiko.SFTPClient.from_transport(transport) as sftp:
            for relative, digest, known_size in pending:
                remote = REMOTE_ROOT + "/" + relative
                target = args.data / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + ".partial")
                size = sftp.stat(remote).st_size
                require(known_size is None or size == known_size, "Remote size changed: " + relative)
                offset = partial.stat().st_size if partial.exists() else 0
                require(offset <= size, "Partial file larger than source: " + str(partial))
                require(shutil.disk_usage(target.parent).free > size - offset + 512 * 1024 ** 2,
                        "Insufficient Colab disk space")
                LOG.info("TRANSFER %s resume=%d total=%d", relative, offset, size)
                with sftp.open(remote, "rb") as source, partial.open("ab") as output:
                    source.seek(offset)
                    source.prefetch(file_size=size, max_concurrent_requests=16)
                    previous = time.monotonic()
                    while offset < size:
                        block = source.read(min(8 * 1024 ** 2, size - offset))
                        require(bool(block), "Remote file truncated")
                        output.write(block)
                        offset += len(block)
                        if time.monotonic() - previous >= 20:
                            LOG.info("TRANSFER_PROGRESS %s %d/%d bytes %.1f%%", relative, offset, size, 100 * offset / size)
                            previous = time.monotonic()
                require(sha256(partial) == digest, "Transfer checksum mismatch; partial retained: " + str(partial))
                os.replace(partial, target)
                LOG.info("TRANSFER_VERIFIED %s sha256=%s", relative, digest)
    finally:
        transport.close()


def environment():
    return {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "numpy": np.__version__, "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "packages": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()}


def metrics(y, scores, official_evaluator=None):
    y, scores = np.asarray(y), np.asarray(scores)
    require(scores.shape == (len(y), 4) and np.isfinite(scores).all(), "Invalid prediction matrix")
    truth = np.eye(4, dtype=np.float32)[y]
    per_class = [float(roc_auc_score(truth[:, k], scores[:, k]))
                 if 0 < truth[:, k].sum() < len(y) else None for k in range(4)]
    macro_auc = float(np.mean(per_class)) if all(v is not None for v in per_class) else None
    if official_evaluator is not None and macro_auc is not None:
        official = float(official_evaluator(truth, scores).iloc[0]["macro_auc"])
        require(abs(official - macro_auc) < 1e-12, "Official PTB-XL AUC differs")
    prediction = scores.argmax(axis=1)
    return {"n_records": len(y), "macro_auc": macro_auc, "class_auc": dict(zip(CLASSES, per_class)),
            "accuracy": float(accuracy_score(y, prediction)),
            "macro_f1": float(f1_score(y, prediction, labels=range(4), average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y, prediction, labels=range(4)).tolist(),
            "classification_report": classification_report(y, prediction, labels=range(4),
                target_names=CLASSES, zero_division=0, output_dict=True)}


def amp_context(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else contextlib.nullcontext()


def model_factory(name, repositories):
    if name == "benchmd":
        return build_benchmd(repositories / "BenchMD")
    return build_ptbxl(repositories / "ecg_ptbxl_benchmarking", name)


# Adapter definitions from audited reference files are inserted below.


def make_loaders(name, repositories, arrays, batch_size, seed, device):
    if name != "benchmd":
        return make_crop_loaders(repositories / "ecg_ptbxl_benchmarking", arrays,
                                 batch_size=batch_size, seed=seed, num_workers=0,
                                 pin_memory=device.type == "cuda")
    result = {}
    for split, (x, y) in arrays.items():
        generator = torch.Generator().manual_seed(seed + (0 if split == "train" else 1))
        result[split] = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
            batch_size=batch_size, shuffle=split == "train", num_workers=0,
            drop_last=split == "train",
            pin_memory=device.type == "cuda", generator=generator)
    return result


def evaluate(name, model, loader, y, device, repositories):
    model.eval()
    scores = []
    with torch.no_grad():
        for x, _ in loader:
            with amp_context(device) if name == "benchmd" else contextlib.nullcontext():
                logits = model(x.to(device, non_blocking=True))
            scores.append(torch.sigmoid(logits.float()).cpu().numpy())
    scores = np.concatenate(scores)
    if name != "benchmd":
        scores = aggregate_ptbxl_predictions(repositories / "ecg_ptbxl_benchmarking", loader, scores)
    report = metrics(y, scores)
    if name != "benchmd" and report["macro_auc"] is not None:
        official = float(evaluate_ptbxl(repositories / "ecg_ptbxl_benchmarking", y, scores).iloc[0]["macro_auc"])
        require(abs(official - report["macro_auc"]) < 1e-12, "Official evaluator disagreement")
        report["official_ptbxl_macro_auc"] = official
    return report, scores


def external_evaluation_arrays(args, stats_id):
    """Read held-out external data only after the checkpoint is frozen."""
    require(stats_id == EXPECTED_STATS_ID, "External and training normalization differ")
    arrays = {}
    audit_dir = args.output / "external_cohorts" / args.external
    audit_dir.mkdir(parents=True, exist_ok=True)
    for split in EXTERNAL_LABEL_CONFIG:
        selected, excluded, audit = select_external_records(args.data, split,
            args.repositories / "BenchMD/src/datasets/ecg", reference_partition=args.external)
        write_json(audit_dir / (split + "_audit.json"), audit)
        write_json(audit_dir / (split + "_selected.json"), selected)
        write_json(audit_dir / (split + "_excluded.json"), excluded)
        LOG.info("EXTERNAL_VERIFY %s; checking full source waveform hashes", split)
        signals, offsets = open_external_waveforms(args.data, split, verify_waveform_hashes=True)
        x = np.empty((len(selected), 12, 2500), dtype=np.float32)
        y = np.asarray([item["y"] for item in selected], dtype=np.int64)
        ids = np.asarray([item["record_id"] for item in selected])
        for index, item in enumerate(selected):
            x[index], label, identifier = read_external_crop(signals, offsets, item)
            require(label == y[index] and identifier == ids[index], "External order mismatch")
        audit["zero_indicator_indices"] = [i for i, item in enumerate(selected) if item["all_indicators_zero"]]
        arrays[split] = (x, y, ids, audit)
        LOG.info("EXTERNAL_READY %s n=%d", split, len(y))
    return arrays


def fit_one(args, name, common, metadata, data_info, arrays):
    common.seed_all(args.seed)
    device = torch.device(args.device)
    model, source_configuration = model_factory(name, args.repositories)
    model.to(device)
    benchmd = name == "benchmd"
    epochs = 100 if benchmd else 50
    learning_rate = 1e-4 if benchmd else (1e-2 if name == "resnet" else 1e-3)
    decay = 1e-4 if benchmd else 1e-2
    loaders = make_loaders(name, args.repositories, arrays, args.batch_size, args.seed, device)
    folder = args.output / name / ("seed" + str(args.seed))
    folder.mkdir(parents=True, exist_ok=True)
    evaluation_folder = folder / ("evaluation_" + args.external)
    evaluation_folder.mkdir(exist_ok=True)
    config = {"task": "four-class adaptation", "name": name, "seed": args.seed,
        "batch_size": args.batch_size, "epochs": epochs, "lr_max": learning_rate, "weight_decay": decay,
        "loss": "cross_entropy" if benchmd else "bce_with_logits_one_hot",
        "precision": "FP16 CUDA AMP" if benchmd and device.type == "cuda" else "FP32",
        "selection": "best_validation_macro_auc" if benchmd else "last_epoch_original_default",
        "device": str(device), "threads": args.threads,
        "workers": 0, "data": data_info, "source_configuration": source_configuration,
        "program_sha256": sha256(__file__), "helper_sha256": COMMON_SHA,
        "repositories": verify_repositories(args.repositories),
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "numpy": np.__version__, "cuda": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None},
        "protocol_deviations": ["existing four-class labels and official patient folds",
            "existing first-5-second 500-Hz per-lead-normalized inputs; no re-normalization",
            "native PyTorch training loop; no Lightning/fastai Learner", "fixed seed; Colab resources",
            "PTB-XL LR finder omitted (diagnostic only; RNG consumption differs)"]}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if (folder / "config.json").exists():
        require(read_json(folder / "config.json")["fingerprint"] == fingerprint,
                "Existing output has a different protocol; choose a new output directory")
    else:
        write_json(folder / "config.json", dict(config, fingerprint=fingerprint, environment=environment()))
    if (evaluation_folder / "metrics.json").exists() and read_json(evaluation_folder / "metrics.json").get("complete"):
        LOG.info("REUSE completed %s", evaluation_folder)
        return
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=decay,
                                 betas=(0.9, 0.999 if benchmd else 0.99))
    scaler = torch.amp.GradScaler("cuda", enabled=benchmd and device.type == "cuda")
    criterion = nn.CrossEntropyLoss() if benchmd else nn.BCEWithLogitsLoss()
    state = {"epoch": 0, "global_step": 0, "best_auc": -1.0, "selected_epoch": 0,
             "selected_checkpoint": None, "history": []}
    if (folder / "last.pt").exists():
        saved = common.load_checkpoint(folder / "last.pt", "cpu")
        require(saved["fingerprint"] == fingerprint, "Checkpoint protocol differs")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        state = saved["state"]
        common.restore_rng(saved["rng"], loaders["train"].generator)
        write_json(folder / "history.json", state["history"])
        LOG.info("RESUME %s committed_epoch=%d", name, state["epoch"])
    total_steps = epochs * len(loaders["train"])
    for epoch in range(state["epoch"] + 1, epochs + 1):
        start = time.monotonic()
        model.train()
        loss_sum, samples = 0.0, 0
        for batch_index, (x, y) in enumerate(loaders["train"]):
            if not benchmd:
                rate, beta1 = ptbxl_onecycle(state["global_step"], total_steps, learning_rate)
                for group in optimizer.param_groups:
                    group.update(lr=rate, betas=(beta1, 0.99))
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device) if benchmd else contextlib.nullcontext():
                logits = model(x)
                loss = criterion(logits, y)
            require(torch.isfinite(loss).item(), "Non-finite loss")
            scaler.scale(loss).backward()
            if name == "lstm":
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
            scaler.step(optimizer)
            scaler.update()
            state["global_step"] += 1
            loss_sum += loss.item() * len(x)
            samples += len(x)
            if batch_index % 25 == 0:
                LOG.info("PROGRESS %s epoch=%d/%d batch=%d/%d loss=%.6f", name, epoch, epochs,
                         batch_index + 1, len(loaders["train"]), loss.item())
        validation, _ = evaluate(name, model, loaders["validation"], arrays["validation"][1], device, args.repositories)
        require(validation["macro_auc"] is not None, "All four validation classes required")
        row = {"epoch": epoch, "train_loss": loss_sum / samples,
               "validation_macro_auc": validation["macro_auc"], "validation_macro_f1": validation["macro_f1"],
               "validation_accuracy": validation["accuracy"], "seconds": time.monotonic() - start}
        state["history"].append(row)
        if (benchmd and validation["macro_auc"] > state["best_auc"]) or (not benchmd and epoch == epochs):
            selected = "selected_epoch_%03d.pt" % epoch
            common.save_checkpoint(folder / selected, {"model": model.state_dict(), "epoch": epoch,
                                                       "fingerprint": fingerprint})
            state.update(selected_checkpoint=selected, selected_epoch=epoch, best_auc=validation["macro_auc"])
        state["epoch"] = epoch
        common.save_checkpoint(folder / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "state": state, "fingerprint": fingerprint,
            "rng": common.rng_state(loaders["train"].generator)})
        write_json(folder / "history.json", state["history"])
        LOG.info("EPOCH %s %s", name, json.dumps(row))
    selected_path = folder / state["selected_checkpoint"]
    selection = {"checkpoint": selected_path.name, "sha256": sha256(selected_path),
                 "epoch": state["selected_epoch"], "fingerprint": fingerprint,
                 "criterion": config["selection"], "frozen_before_held_out_evaluation": True}
    if (folder / "selection.json").exists():
        require(read_json(folder / "selection.json") == selection, "Previously frozen selection differs")
    else:
        write_json(folder / "selection.json", selection)
    model.load_state_dict(common.load_checkpoint(selected_path, "cpu")["model"], strict=True)
    reports = {}
    test = common.load_split(args.data, "test", data_info["split_hashes"]["test"])
    evaluation_sets = {"test": (test.tensors[0].numpy(), test.tensors[1].numpy(), metadata["test"]["record_id"], None)}
    if args.external != "none":
        evaluation_sets.update(external_evaluation_arrays(args, data_info["stats_id"]))
    for split, (x, y, ids, audit) in evaluation_sets.items():
        prediction_file = (folder if split == "test" else evaluation_folder) / (split + "_predictions.npz")
        if prediction_file.exists():
            with np.load(prediction_file, allow_pickle=False) as cache:
                require(cache["checkpoint_sha256"].item() == selection["sha256"] and
                        np.array_equal(cache["y"], y) and np.array_equal(cache["record_id"], ids),
                        "Held-out prediction cache differs")
                scores = cache["scores"]
            report = metrics(y, scores)
            if name != "benchmd" and report["macro_auc"] is not None:
                official = float(evaluate_ptbxl(args.repositories / "ecg_ptbxl_benchmarking", y, scores).iloc[0]["macro_auc"])
                require(abs(official - report["macro_auc"]) < 1e-12, "Cached official evaluator disagreement")
                report["official_ptbxl_macro_auc"] = official
        else:
            loader = make_loaders(name, args.repositories, {"test": (x, y)}, args.batch_size, args.seed, device)["test"]
            report, scores = evaluate(name, model, loader, y, device, args.repositories)
            common.atomic_write(prediction_file, lambda stream: np.savez(stream, y=y, scores=scores,
                                record_id=ids, checkpoint_sha256=np.asarray(selection["sha256"])))
        if audit is not None:
            report["cohort_audit"] = audit
            flagged = audit["zero_indicator_indices"]
            if flagged:
                keep = np.ones(len(y), dtype=bool)
                keep[flagged] = False
                report["sensitivity_excluding_frozen_zero_indicator_labels"] = metrics(y[keep], scores[keep])
        reports[split] = report
        write_json(evaluation_folder / (split + "_metrics.json"), report)
        LOG.info("EVALUATION %s %s n=%d macro_auc=%s macro_f1=%.5f", name, split, len(y),
                 report["macro_auc"], report["macro_f1"])
    write_json(evaluation_folder / "metrics.json", {"complete": True, "completed_utc": utcnow(),
        "external_partition": args.external,
        "selection": selection, "class_order": CLASSES, "evaluations": reports,
        "caution": "Four-class adapted benchmark; external exclusions and source-label quirks are recorded."})
    LOG.info("COMPLETE %s", folder)


def train(args):
    require(args.device == "cpu" or torch.cuda.is_available(), "CUDA is unavailable; select a Colab GPU runtime")
    verify_repositories(args.repositories)
    common = common_module()
    metadata, data_info = common.inspect_data(args.data)
    arrays = {}
    for split in ("train", "validation"):
        dataset = common.load_split(args.data, split, data_info["split_hashes"][split])
        arrays[split] = tuple(tensor.numpy() for tensor in dataset.tensors)
    for name in args.models:
        fit_one(args, name, common, metadata, data_info, arrays)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def selftest(args):
    require(args.device == "cpu" or torch.cuda.is_available(), "CUDA unavailable")
    common = common_module()
    device = torch.device(args.device)
    common.seed_all(args.seed)
    tests = []
    for name in args.models:
        model, config = model_factory(name, args.repositories)
        model.to(device)
        count = max(4, args.batch_size) if device.type == "cuda" else 4
        x = np.random.default_rng(0).normal(size=(count, 12, 2500)).astype(np.float32)
        y = np.arange(count, dtype=np.int64) % 4
        if name == "benchmd":
            fixture_benchmd(model, config, check_backward=True)
        loaders = make_loaders(name, args.repositories, {"train": (x, y), "validation": (x, y)}, count, 0, device)
        inputs, targets = next(iter(loaders["train"]))
        model.train()
        criterion = nn.CrossEntropyLoss() if name == "benchmd" else nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=name == "benchmd" and device.type == "cuda")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with amp_context(device) if name == "benchmd" else contextlib.nullcontext():
            logits = model(inputs.to(device))
            loss = criterion(logits, targets.to(device))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        require(torch.isfinite(loss).item() and all(torch.isfinite(p.grad).all().item()
                for p in model.parameters() if p.grad is not None), "Synthetic loss/gradients not finite")
        scaler.step(optimizer)
        scaler.update()
        model.zero_grad(set_to_none=True)
        report, before = evaluate(name, model, loaders["validation"], y, device, args.repositories)
        checkpoint = args.output / (name + "_selftest.pt")
        common.save_checkpoint(checkpoint, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "rng": common.rng_state(loaders["train"].generator)})
        def next_update(target_model, target_optimizer, target_scaler, target_loader):
            target_model.train()
            batch_x, batch_y = next(iter(target_loader))
            target_optimizer.zero_grad(set_to_none=True)
            with amp_context(device) if name == "benchmd" else contextlib.nullcontext():
                value = criterion(target_model(batch_x.to(device)), batch_y.to(device))
            target_scaler.scale(value).backward()
            if name == "lstm":
                target_scaler.unscale_(target_optimizer)
                torch.nn.utils.clip_grad_norm_(target_model.parameters(), 0.25)
            target_scaler.step(target_optimizer)
            target_scaler.update()
        next_update(model, optimizer, scaler, loaders["train"])
        uninterrupted = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        restored, _ = model_factory(name, args.repositories)
        restored.to(device)
        restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
        restored_scaler = torch.amp.GradScaler("cuda", enabled=name == "benchmd" and device.type == "cuda")
        restored_loaders = make_loaders(name, args.repositories,
            {"train": (x, y), "validation": (x, y)}, count, 0, device)
        saved = common.load_checkpoint(checkpoint, "cpu")
        restored.load_state_dict(saved["model"], strict=True)
        restored_optimizer.load_state_dict(saved["optimizer"])
        restored_scaler.load_state_dict(saved["scaler"])
        _, after = evaluate(name, restored, restored_loaders["validation"], y, device, args.repositories)
        require(np.array_equal(before, after), "Checkpoint prediction roundtrip differs")
        common.restore_rng(saved["rng"], restored_loaders["train"].generator)
        next_update(restored, restored_optimizer, restored_scaler, restored_loaders["train"])
        difference = 0.0
        for key, value in restored.state_dict().items():
            actual, expected = value.detach().cpu(), uninterrupted[key]
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            if actual.is_floating_point():
                difference = max(difference, float((actual - expected).abs().max()))
        tests.append({"model": name, "parameters": sum(p.numel() for p in model.parameters()),
            "loss": float(loss.item()), "prediction_roundtrip_exact": True,
            "next_update_restore_max_abs_difference": difference,
            "training_batch": count, "amp_training": name == "benchmd" and device.type == "cuda",
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
            "evaluation_crops": len(loaders["validation"].dataset), "passed": True})
        LOG.info("SELFTEST_PASS %s", tests[-1])
    write_json(args.output / "selftest.json", {"complete": True, "device": str(device), "tests": tests,
                                               "environment": environment(), "program_sha256": sha256(__file__)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("setup", "stage", "selftest", "train"))
    parser.add_argument("--data", type=Path, default=ROOT / "data_normalized_500hz")
    parser.add_argument("--repositories", type=Path, default=ROOT / "3_benchmarking/reference_repositories")
    parser.add_argument("--output", type=Path, default=ROOT / "3_benchmarking/results/colab_reference")
    parser.add_argument("--models", nargs="+", choices=("benchmd", "resnet", "lstm"), default=["benchmd", "resnet", "lstm"])
    parser.add_argument("--external", choices=("val", "all", "none"), default="val")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--username", default="jiafeng24")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    attempt = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_path = args.output / (args.action + "_" + attempt + ".log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)], force=True)
    logging.getLogger("paramiko").setLevel(logging.WARNING)
    torch.set_num_threads(args.threads)
    status = {"started_utc": utcnow(), "action": args.action, "run_id": attempt,
              "command": shlex.join(sys.argv), "program_sha256": sha256(__file__),
              "job_id": os.environ.get("SLURM_JOB_ID", "Colab/local:" + attempt), "log": str(log_path)}
    write_json(args.output / (args.action + "_" + attempt + "_environment.json"), environment())
    LOG.info("START %s", json.dumps(status))
    exit_code = 1
    try:
        globals()[args.action](args)
        exit_code = 0
    except BaseException:
        LOG.exception("FAILED; partial files and checkpoints retained")
        raise
    finally:
        status.update(ended_utc=utcnow(), exit_status=exit_code)
        write_json(args.output / (args.action + "_" + attempt + "_status.json"), status)
        LOG.info("END %s", json.dumps(status))


# Adapter functions are loaded before the entry point at the bottom of this file.


"""BenchMD adapter to merge into the task's single training program.

No entry point, installation, training loop, label remapping or normalization.
Input is the verified export's float32 X[N, 12, 2500]; y is already 0..3.
The parent runner owns seeding, device/AMP, optimizer, data loading and logging.
"""


import hashlib
import importlib
from pathlib import Path
import sys

import torch
from torch import nn


BENCHMD_COMMIT = "2d1fe92290c65b685ad524b2f3c42306c704e212"
BENCHMD_SOURCE_SHA256 = {
    "src/models/transformer.py": "64f59bcf8659ae30bc686006045e5e8ed30baa524f25b305ed6173fee14fa95d",
    "src/models/base_model.py": "fc9413745c70a2b4ccaf0d9016e67a5185b3034a6d1dac865df8c6bd576b69ad",
    "src/models/embedding_modules.py": "ec76e2ab2838df72a9c760a22ff91ebd7550aa40cef85dc8ee2fec5bd88e10ff",
    "src/datasets/specs.py": "325cfdf0d97db5f0c2f701558cce94e1764f2f93900b4f72eb295b005a5232f4",
    "conf/model/transformer.yaml": "fbe7e5be38f1430b11f5e5d29a6341dd255535dde5c11829c1a454fbdeb5896d",
    "conf/transfer.yaml": "02f82afb4a8995c988ee53b3302b8a1aab0f453a0443af309f6eadf082795bb2",
    "conf/dataset/ptbxl.yaml": "73c9e5abe3d6c4028b32051acba79059ea2e48fcaf553a2cc0b4f3cf834291fa",
}

# Descriptive provenance copied from the existing exporter, not applied to y.
# 1_data_check/3_export_training_npz.py:24-29; training_npz_manifest.json.
BENCHMD_EXPORT_CLASS_NAMES = ("Normal", "CD", "STTC", "HYP")
BENCHMD_EXPORT_SOURCE_LABELS = (0, 1, 3, 6)
BENCHMD_EXPORT_STATS_ID = "3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5"


class BenchMDFourClass(nn.Module):
    """Original BenchMD encoder/prehead plus its supervised linear-head recipe."""

    def __init__(self, encoder):
        super().__init__()
        self.model = encoder
        self.linear = nn.Linear(encoder.emb_dim, 4)

    @staticmethod
    def prepare_input(x):
        """Only transpose NCT to NTC; never renormalize, crop or reorder leads."""
        if x.ndim != 3 or tuple(x.shape[1:]) != (12, 2500):
            raise ValueError("BenchMD expects exported X with shape [batch, 12, 2500]")
        if x.dtype != torch.float32:
            raise TypeError("BenchMD expects the exported float32 X; AMP is handled by the runner")
        return x.transpose(1, 2).contiguous()

    def forward(self, x):
        features = self.model([self.prepare_input(x)], prehead=True)
        return self.linear(features)


def _benchmd_import_original(repo):
    """Use the original package and refuse collision with another repo's src."""
    for name, module in list(sys.modules.items()):
        if name != "src" and not name.startswith("src."):
            continue
        origin = getattr(module, "__file__", None)
        if origin and not Path(origin).resolve().is_relative_to(repo):
            raise RuntimeError(
                "Another repository already owns module {!r} ({}). Run BenchMD "
                "in a fresh process; do not replace imported modules.".format(name, origin)
            )
        for location in getattr(module, "__path__", ()):
            if not Path(location).resolve().is_relative_to(repo):
                raise RuntimeError("Another repository already owns package {!r}".format(name))
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    importlib.invalidate_caches()
    try:
        specs = importlib.import_module("src.datasets.specs")
        models = importlib.import_module("src.models.transformer")
    except ImportError as exc:
        raise ImportError(
            "Original BenchMD model import failed. Its unchanged model path needs "
            "torch, numpy, einops and timm (with a compatible torchvision). Keep "
            "the working Colab GPU torch installation; resolve the actual missing "
            "dependency shown below. No fake modules or source patches were applied."
        ) from exc
    for name, relative in (
        ("src.datasets.specs", "src/datasets/specs.py"),
        ("src.models.transformer", "src/models/transformer.py"),
        ("src.models.base_model", "src/models/base_model.py"),
        ("src.models.embedding_modules", "src/models/embedding_modules.py"),
    ):
        if Path(sys.modules[name].__file__).resolve() != repo / relative:
            raise RuntimeError("BenchMD imported an unexpected source file: " + name)
    return specs.Input1dSpec, models.DomainAgnosticTransformer


def build_benchmd(repo_path):
    """Return (model, JSON-serializable resolved configuration).

    This intentionally retains all 12 original layers and the original embedding.
    Seed the runner before calling. All parameters remain trainable. Resource
    overrides belong in the runner's saved configuration, not silently here.
    """
    import yaml

    repo = Path(repo_path).expanduser().resolve(strict=True)
    observed_hashes = {}
    for relative, expected in BENCHMD_SOURCE_SHA256.items():
        actual = hashlib.sha256((repo / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(
                "BenchMD source/config differs from the audited commit: {}. "
                "Review and record the change before altering the expected hash.".format(relative)
            )
        observed_hashes[relative] = actual

    def read_yaml(relative):
        with (repo / relative).open(encoding="utf-8") as stream:
            value = yaml.safe_load(stream)
        if not isinstance(value, dict):
            raise ValueError("Expected a YAML mapping in " + relative)
        return value

    model_config = read_yaml("conf/model/transformer.yaml")
    transfer_config = read_yaml("conf/transfer.yaml")
    dataset_config = read_yaml("conf/dataset/ptbxl.yaml")
    Input1dSpec, DomainAgnosticTransformer = _benchmd_import_original(repo)
    input_spec = {"seq_len": 2500, "segment_size": 25, "in_channels": 12}
    encoder = DomainAgnosticTransformer(
        input_specs=[Input1dSpec(**input_spec)], **model_config["kwargs"]
    )
    model = BenchMDFourClass(encoder)
    # Do not present upstream /home/ubuntu paths or chexpert defaults as resolved
    # runtime values. The parent runner binds the actual NPZ and output paths.
    effective_transfer = {"ckpt": None, "finetune_size": "full", "test": False}
    config = {
        "name": "benchmd_four_class_supervised_from_scratch",
        "upstream_commit": BENCHMD_COMMIT,
        "upstream_repo": str(repo),
        "upstream_source_sha256": observed_hashes,
        "upstream_source_patches": [],
        "upstream_configs": {
            "model": model_config,
            "transfer": transfer_config,
            "dataset": dataset_config,
        },
        "effective": {
            "model": model_config,
            "transfer": effective_transfer,
            "input_spec": input_spec,
            "input_layout": "NCT -> NTC by transpose only",
            "signal_tokens": 100,
            "attention_tokens_including_cls": 101,
            "classifier": {"in_features": encoder.emb_dim, "out_features": 4},
            "optimizer_class": "torch.optim.AdamW",
            "optimizer": transfer_config["optim"],
            "trainer": transfer_config["trainer"],
            "dataset_defaults": dataset_config,
            "loss": dataset_config["loss"],
            "selection_metric": dataset_config["metric"],
            "auroc_score_transform": "sigmoid per class; retain original one-vs-rest ranking",
            "class_names": list(BENCHMD_EXPORT_CLASS_NAMES),
            "source_labels_in_class_order": list(BENCHMD_EXPORT_SOURCE_LABELS),
            "labels_remapped_by_model": False,
            "normalization_applied_by_model": False,
            "normalization_stats_id": BENCHMD_EXPORT_STATS_ID,
            "split_folds": {"train": list(range(1, 9)), "validation": [9], "test": [10]},
        },
        "adaptations": [
            "Use the verified existing four-class export; retain its y values unchanged.",
            "Input length 5000 -> 2500: first-five-second crop already done by the exporter.",
            "Use stored per-lead training-statistic z-scores without BenchMD range normalization.",
            "Use existing patient-disjoint fold 1-8/9/10 splits rather than upstream CSV splits.",
            "Use the original supervised prehead recipe with a four-output linear classifier.",
            "Original model/embedding/YAML files are unchanged; training orchestration is adapted.",
        ],
        "parameter_counts": {
            "total": sum(parameter.numel() for parameter in model.parameters()),
            "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            "classifier": sum(parameter.numel() for parameter in model.linear.parameters()),
        },
    }
    return model, config


def fixture_benchmd(model, config, *, check_backward=True):
    """Check a fresh model before training; no optimizer step or random draws.

    Checks axis/value preservation, token count, the exact original supervised
    forward path, and finite gradients. Uses the model's existing device. Clears
    gradients; do not invoke midway through gradient accumulation. Returns a
    JSON-serializable report for the main runner's log. Not executed on import.
    """
    if next(model.parameters()).dtype != torch.float32:
        raise TypeError("Run this float32 fixture before any manual model dtype conversion")
    device = next(model.parameters()).device
    training_modes = [(module, module.training) for module in model.modules()]
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        x = torch.linspace(-2.0, 2.0, 2 * 12 * 2500, device=device).reshape(2, 12, 2500)
        original = x.clone()
        prepared = model.prepare_input(x)
        if prepared.shape != (2, 2500, 12) or not torch.equal(prepared.transpose(1, 2), original):
            raise AssertionError("The adapter changed values or failed to transpose NCT to NTC")
        if len(model.model.transformer.layers) != 12:
            raise AssertionError("The original 12-layer architecture was not preserved")
        with torch.no_grad():
            tokens = model.model.embed([prepared])
            expected = model.linear(model.model([prepared], prehead=True))
            logits = model(x)
        if tokens.shape != (2, 100, 256) or model.model.pos_embedding.shape != (1, 101, 256):
            raise AssertionError("Incorrect signal token or positional embedding shape")
        if logits.shape != (2, 4) or not torch.isfinite(logits).all().item():
            raise AssertionError("The four-class logits have an incorrect shape or nonfinite values")
        torch.testing.assert_close(logits, expected, rtol=1e-6, atol=1e-6)
        if not torch.equal(x, original):
            raise AssertionError("Forward modified the original exported values")
        checked_gradients = 0
        if check_backward:
            with torch.enable_grad():
                labels = torch.tensor([0, 3], dtype=torch.long, device=device)
                loss = torch.nn.functional.cross_entropy(model(x), labels)
                loss.backward()
            for name, parameter in model.named_parameters():
                if name.startswith("model.mlp_head."):
                    if parameter.grad is not None:
                        raise AssertionError("The pretraining projection was unexpectedly used")
                    continue
                if not parameter.requires_grad or parameter.grad is None:
                    raise AssertionError("Missing trainable encoder/classifier gradient: " + name)
                if not torch.isfinite(parameter.grad).all().item():
                    raise AssertionError("Nonfinite gradient: " + name)
                checked_gradients += 1
        return {
            "passed": True,
            "device": str(device),
            "torch_version": torch.__version__,
            "input_shape": list(x.shape),
            "token_shape": list(tokens.shape),
            "logit_shape": list(logits.shape),
            "normalization_reapplied": False,
            "gradient_tensors_checked": checked_gradients,
            "optimizer_steps": 0,
            "parameter_counts": config["parameter_counts"],
        }
    finally:
        model.zero_grad(set_to_none=True)
        for module, training in training_modes:
            module.training = training


"""PTB-XL source adapter to merge into the single Colab benchmark main program.

This is an adaptation to the user's EXISTING four-class, first-5-second,
500 Hz, per-lead train-normalized export. It never normalizes, resamples,
changes the class map, or re-splits records. Class order: Normal, CD, STTC, HYP.

The untouched upstream architecture, initialization, crop implementation,
aggregation, configs and macro-AUC evaluator are imported after SHA256 checks.
Only four small fastai-v1 helper interfaces are supplied locally; no fastai
Learner is imitated. These interfaces follow fastai 1.0.61 core.py/layers.py,
Apache-2.0; the final distributable should retain the fastai license/notice.
https://github.com/fastai/fastai1/tree/1.0.61

build_ptbxl(repo_path, name) -> (torch_model, JSON-serializable settings)
make_crop_loaders(repo_path, {split: (X_NCT, integer_y)}, ...) -> {split: loader}
aggregate_ptbxl_predictions(repo_path, evaluation_loader, sigmoid_crop_scores)
evaluate_ptbxl(repo_path, integer_y, record_scores) -> original result DataFrame
ptbxl_onecycle(step, total_steps, max_lr) -> (lr, beta1), BEFORE optimizer.step

Caller responsibilities: input manifests/fold/patient/normalization validation,
all RNG seeds, logging/checkpoints, training and sigmoid conversion. Defaults
are original batch 128 and FP32. num_workers=0 avoids multiprocessing import
and reproducibility differences on notebook runtimes. A main-process Python
random seed is required for official random training crops.
"""

import ast
import copy
import hashlib
import importlib.util
import math
import random
import sys
import types
import typing
from contextlib import contextmanager
from pathlib import Path


PTBXL_REFERENCE_COMMIT = "cdbf4e66d7e57d9b6a2657b6024716212b8d0afa"
PTBXL_CLASSES = ("Normal", "CD", "STTC", "HYP")
PTBXL_REFERENCE_HASHES = {
    "code/models/basic_conv1d.py": "c802ee9aedf00ae7f4f2395d60ad8b5177fde5647d976538c49b7936275561ef",
    "code/models/resnet1d.py": "f7daf632caed66a7d2f4ebcf5773828a3b92fbc2701d57a685c04d8eac21e659",
    "code/models/rnn1d.py": "a2cf77b43db17155c8f595616e8952d6d182da632099fd3e602a2e20d08518a9",
    "code/models/timeseries_utils.py": "f7f960780f529eadace7947370e7c9aa7d90297cf4688c6ca888523d610f0ba2",
    "code/models/fastai_model.py": "134ac943236d07ada5cebab649dfe125c7f45b497e6278915a1fbcc1757f2420",
    "code/configs/fastai_configs.py": "d85026c7c7f8a7be7faa3dd967d06bc11e37cce49495297716b003cb219cf8ac",
    "code/utils/utils.py": "8a9ae12ee735af76497511db07f9414ef5ef7e6cdff96eb13b878e024115fa09",
}
_PTBXL_CACHE = {}


def verify_ptbxl_sources(repo_path):
    """Fail closed on source drift; works with a clone or an unpacked source tree."""
    root = Path(repo_path).expanduser().resolve()
    for relative, expected in PTBXL_REFERENCE_HASHES.items():
        path = root / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"PTB-XL source mismatch: {path}: {actual} != {expected}")
    return root


@contextmanager
def _ptbxl_temporary_modules(replacements):
    """Scope old absolute import names to importing the verified source only."""
    absent = object()
    previous = {name: sys.modules.get(name, absent) for name in replacements}
    try:
        sys.modules.update(replacements)
        yield
    finally:
        for name, original in previous.items():
            if original is absent:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


def _ptbxl_fastai_helpers():
    """Minimal process-local fastai-v1 imports; no architecture is implemented here."""
    import torch
    from torch import nn
    from collections.abc import Iterable

    # v1 supplied nn.Module initialization via a metaclass. Explicit super()
    # preserves these parameter-free layers without importing that framework.
    class Flatten(nn.Module):
        def __init__(self, full=False):
            super().__init__()
            self.full = full

        def forward(self, value):
            shape = (-1,) if self.full else (value.size(0), -1)
            return value.view(*shape)

    class Lambda(nn.Module):
        def __init__(self, func):
            super().__init__()
            self.func = func

        def forward(self, value):
            return self.func(value)

    def bn_drop_lin(n_in, n_out, bn=True, p=0.0, actn=None):
        sequence = []
        if bn:
            sequence.append(nn.BatchNorm1d(n_in))
        if p != 0:
            sequence.append(nn.Dropout(p))
        sequence.append(nn.Linear(n_in, n_out))
        if actn is not None:
            sequence.append(actn)
        return sequence

    def listify(value=None, target=None):
        if value is None:
            value = []
        elif isinstance(value, str) or not isinstance(value, Iterable):
            value = [value]
        else:
            try:
                len(value)
            except TypeError:
                value = [value]
        count = target if type(target) is int else len(value) if target is None else len(target)
        if len(value) == 1:
            value = value * count
        if len(value) != count:
            raise AssertionError(f"listify length {len(value)} != {count}")
        return list(value)

    root = types.ModuleType("fastai")
    root.__path__ = []
    root.__version__ = "compat-interfaces-from-1.0.61"
    layers = types.ModuleType("fastai.layers")
    layers.Flatten, layers.Lambda, layers.bn_drop_lin = Flatten, Lambda, bn_drop_lin
    layers.__all__ = ["Flatten", "Lambda", "bn_drop_lin"]
    core = types.ModuleType("fastai.core")
    core.Optional, core.Collection = typing.Optional, typing.Collection
    core.Floats = typing.Union[float, typing.Collection[float]]
    core.listify = listify
    core.__all__ = ["Optional", "Collection", "Floats", "listify"]
    root.layers, root.core = layers, core
    return {"fastai": root, "fastai.layers": layers, "fastai.core": core}


def _ptbxl_load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load verified source {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _ptbxl_imports(repo_path):
    root = verify_ptbxl_sources(repo_path)
    key = str(root)
    if key in _PTBXL_CACHE:
        return _PTBXL_CACHE[key]
    if any(name == "fastai" or name.startswith("fastai.") for name in sys.modules):
        raise RuntimeError("Use a fresh process: fastai is already imported; do not mix a real fastai runtime with this adapter.")
    suffix = hashlib.sha256(key.encode()).hexdigest()[:12]
    namespace = f"_ptbxl_reference_{suffix}"
    package = types.ModuleType(namespace)
    package.__path__ = []
    sys.modules[namespace] = package
    model_package = types.ModuleType(namespace + ".models")
    model_package.__path__ = []
    sys.modules[model_package.__name__] = model_package
    package.models = model_package
    with _ptbxl_temporary_modules(_ptbxl_fastai_helpers()):
        basic = _ptbxl_load_module(model_package.__name__ + ".basic_conv1d", root / "code/models/basic_conv1d.py")
        model_package.basic_conv1d = basic
        # Only ResNet's historical absolute import needs these temporary aliases.
        # Existing unrelated `models` modules are restored immediately afterward.
        with _ptbxl_temporary_modules({"models": model_package, "models.basic_conv1d": basic}):
            resnet = _ptbxl_load_module(model_package.__name__ + ".resnet1d", root / "code/models/resnet1d.py")
        rnn = _ptbxl_load_module(model_package.__name__ + ".rnn1d", root / "code/models/rnn1d.py")
    crop = _ptbxl_load_module(namespace + ".timeseries_utils", root / "code/models/timeseries_utils.py")
    config = _ptbxl_load_module(namespace + ".fastai_configs", root / "code/configs/fastai_configs.py")
    utils = _ptbxl_load_module(namespace + ".utils", root / "code/utils/utils.py")
    # Most official configs are empty: recover the actual wrapper's literal
    # constructor defaults from checked source without importing the v1 trainer.
    tree = ast.parse((root / "code/models/fastai_model.py").read_text())
    klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "fastai_model")
    constructor = next(node for node in klass.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    args = constructor.args
    defaults = {arg.arg: ast.literal_eval(value) for arg, value in zip(args.args[-len(args.defaults):], args.defaults)}
    result = dict(root=root, basic=basic, resnet=resnet, rnn=rnn, crop=crop, config=config, utils=utils, defaults=defaults)
    _PTBXL_CACHE[key] = result
    return result


def build_ptbxl(repo_path, modelname):
    """Return the untouched original model and its effective four-class recipe."""
    upstream = _ptbxl_imports(repo_path)
    name = {"resnet": "fastai_resnet1d_wang", "resnet1d_wang": "fastai_resnet1d_wang", "lstm": "fastai_lstm"}.get(modelname, modelname)
    if name not in {"fastai_resnet1d_wang", "fastai_lstm"}:
        raise ValueError("Supported starting architectures: fastai_resnet1d_wang, fastai_lstm")
    config = copy.deepcopy(getattr(upstream["config"], "conf_" + name))
    effective = copy.deepcopy(upstream["defaults"])
    effective.update(config["parameters"])
    common = dict(input_channels=12, num_classes=4, ps_head=effective["ps_head"], lin_ftrs_head=effective["lin_ftrs_head"])
    if name == "fastai_resnet1d_wang":
        model = upstream["resnet"].resnet1d_wang(kernel_size=effective["kernel_size"], **common)
    else:
        model = upstream["rnn"].RNN1d(lstm=True, bidirectional=False, **common)
    model.apply(upstream["basic"].weight_init)
    settings = {
        "modelname": name, "official_config": config, "official_wrapper_defaults": effective,
        "reference_commit": PTBXL_REFERENCE_COMMIT, "reference_sha256": dict(PTBXL_REFERENCE_HASHES),
        "compatibility": "four fastai-v1 helper interfaces; original model modules imported unchanged",
        "class_names": list(PTBXL_CLASSES), "sampling_rate": 500, "channels": 12,
        "record_samples": 2500, "crop_samples": 1250, "evaluation_stride": 625,
        "evaluation_crops_per_record": 3, "loss": "binary_cross_entropy_with_logits",
        "prediction_activation": "sigmoid", "record_aggregation": "max",
        "batch_size": effective["bs"], "epochs": effective["epochs"], "lr": effective["lr"],
        "weight_decay": effective["wd"], "adam_beta2": 0.99, "adam_eps": 1e-8,
        "gradient_clip_norm": 0.25 if name == "fastai_lstm" else None,
        "normalization_reapplied": False, "existing_labels_preserved": True,
        "protocol_changes": ["four existing mutually exclusive classes encoded one-hot for original BCE",
                             "existing 500 Hz first-5-second per-lead-normalized NPZ input",
                             "modern PyTorch training adapter replaces the fastai1 Learner"],
    }
    return model, settings


def _ptbxl_one_hot(y):
    import numpy as np
    y = np.asarray(y)
    if y.ndim != 1 or y.dtype != np.int64 or len(y) == 0:
        raise ValueError("Expected nonempty existing int64 class indices with shape [N].")
    if (y < 0).any() or (y > 3).any():
        raise ValueError("Existing class indices must remain in [0, 3].")
    return np.eye(4, dtype=np.float32)[y]


def _ptbxl_seed_worker(worker_id):
    import numpy as np
    import torch
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_crop_loaders(repo_path, splits, *, batch_size=128, seed=42, num_workers=0, pin_memory=True):
    """Use original crop source on {train/validation/test/train_eval: (X, y)}.

    X must be validated float32 [N,12,2500], y int64 [N]. Only the key
    'train' produces random training crops; other keys use all three fixed
    evaluation windows. Call later with {'test': (...)} for held-out evaluation.
    The official dataset creates an internal waveform copy; this is not a
    streaming/mmap loader. Do not load NPZ X again in each batch.
    """
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    upstream = _ptbxl_imports(repo_path)
    if batch_size < 2 or num_workers < 0:
        raise ValueError("Batch size must be >=2 for the original BatchNorm head; workers must be >=0.")
    loaders = {}
    offsets = {"train": 0, "validation": 1, "test": 2, "train_eval": 3}
    for split, (X, y) in splits.items():
        if split not in offsets:
            raise ValueError(f"Unknown split {split}")
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 3 or X.shape[1:] != (12, 2500) or X.dtype != np.float32 or len(X) != len(y):
            raise ValueError(f"{split}: expected float32 X [N,12,2500] aligned with y.")
        targets = _ptbxl_one_hot(y)
        training = split == "train"
        frame = pd.DataFrame({"data": np.arange(len(X), dtype=np.int64), "label": list(targets)})
        dataset = upstream["crop"].TimeseriesDatasetCrops(
            frame, output_size=1250, chunk_length=0 if training else 1250,
            min_chunk_length=1250, stride=1250 if training else 625,
            num_classes=4, transforms=[upstream["crop"].ToTensor()], annotation=False,
            col_lbl="label", npy_data=X.transpose(0, 2, 1),
        )
        dataset._ptbxl_evaluation = not training
        dataset._ptbxl_integer_targets = y.copy()
        expected = len(X) if training else 3 * len(X)
        if len(dataset) != expected:
            raise RuntimeError(f"Official crop count {len(dataset)} != expected {expected}")
        generator = torch.Generator().manual_seed(int(seed) + offsets[split])
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=training, drop_last=training,
                            num_workers=num_workers, pin_memory=pin_memory,
                            worker_init_fn=_ptbxl_seed_worker, generator=generator)
        if len(loader) == 0:
            raise ValueError(f"{split}: no batches; original drop_last=True requires batch_size <= records.")
        loaders[split] = loader
    return loaders


def aggregate_ptbxl_predictions(repo_path, evaluation_loader, sigmoid_crop_scores):
    """Original record-level max of sigmoid scores; do NOT renormalize rows."""
    import numpy as np
    upstream = _ptbxl_imports(repo_path)
    dataset = evaluation_loader.dataset
    if not getattr(dataset, "_ptbxl_evaluation", False):
        raise ValueError("Aggregation requires a nonshuffled evaluation crop loader.")
    scores = np.asarray(sigmoid_crop_scores)
    if scores.shape != (len(dataset), 4) or not np.isfinite(scores).all():
        raise ValueError("Expected finite sigmoid crop scores [all evaluation crops,4] in loader order.")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("Apply sigmoid to logits before original max aggregation.")
    idmap = np.asarray(dataset.get_id_mapping(), dtype=np.int64)
    # Upstream's aggregation body is accidentally nested under `if verbose`.
    # Keep its original default True; False is not a safe silence option.
    records = upstream["crop"].aggregate_predictions(scores, idmap=idmap, aggregate_fn=np.amax, verbose=True)
    if records.shape != (len(dataset._ptbxl_integer_targets), 4):
        raise RuntimeError("Record-level prediction shape mismatch.")
    return records


def evaluate_ptbxl(repo_path, integer_y, record_scores):
    """Invoke the original macro-AUC evaluator; multiclass reporting is separate."""
    import numpy as np
    upstream = _ptbxl_imports(repo_path)
    labels = _ptbxl_one_hot(integer_y)
    scores = np.asarray(record_scores)
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Expected finite aligned [N,4] record scores.")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("Expected sigmoid probabilities, not logits.")
    positives = labels.sum(axis=0)
    if (positives == 0).any() or (positives == len(labels)).any():
        raise ValueError("Official four-column macro-AUC requires positives and negatives for every class.")
    return upstream["utils"].evaluate_experiment(labels, scores)


def ptbxl_onecycle(step, total_steps, max_lr):
    """Exact fastai1 phase indexing: value used BEFORE update number `step`.

    zero-based step in [0,total_steps]; step==total_steps is the final endpoint,
    not an extra optimizer update. Set AdamW group lr and betas=(beta1,0.99).
    This is stateless so saved global_step is sufficient to resume the schedule.
    A full run needs >=4 steps; tiny smoke tests may use a fixed LR explicitly.
    """
    if not isinstance(step, int) or not isinstance(total_steps, int):
        raise TypeError("step and total_steps must be integers")
    rise = int(0.3 * total_steps)
    fall = total_steps - rise
    if rise < 1 or fall < 1 or not 0 <= step <= total_steps or max_lr <= 0:
        raise ValueError("Require total_steps>=4, 0<=step<=total_steps, and positive max_lr.")
    if step <= rise:
        fraction = step / rise
        lr_start, lr_end = max_lr / 25.0, max_lr
        mom_start, mom_end = 0.95, 0.85
    else:
        fraction = (step - rise) / fall
        lr_start, lr_end = max_lr, max_lr / 250000.0
        mom_start, mom_end = 0.85, 0.95
    blend = (1.0 - math.cos(math.pi * fraction)) / 2.0
    return lr_start + (lr_end - lr_start) * blend, mom_start + (mom_end - mom_start) * blend


"""Mergeable external-record selector; no waveform reads or label regeneration.

Use the project's already-established four-class map. Frozen upstream CSV labels
are authoritative, including the flagged all-zero-indicator Georgia rows.
The returned original_index selects rows in the existing offsets.npy layout.
Read normalized waveforms [:2500], transpose to [12,2500], and never normalize
again. Primary external evaluation uses the frozen CSV val partition; an
explicit secondary 'all' option evaluates all covered four-class records.
Neither partition is used for tuning, threshold fitting, or checkpoint choice.
"""
import collections
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

CLASS_NAMES = ("Normal", "CD", "STTC", "HYP")
CLASS_MAP = {0: 0, 1: 1, 3: 2, 6: 3}
BENCHMD_COMMIT = "2d1fe92290c65b685ad524b2f3c42306c704e212"
INDICATORS = ("normal", "cd", "mi", "sttc", "other", "afib", "hyp")
EXPECTED_STATS_ID = "3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5"
EXTERNAL_LABEL_CONFIG = {
    "external1_ecg_arrhythmia": {
        "csv": "ChapmanShaoxing_splits.csv", "source": "ecg-arrhythmia",
        "role": "external_test_1", "id_pattern": r"JS\d{5}",
        "csv_sha256": "b3ec97578d4f780c7f01c61383194a8780734b286523c8411e2c685795406be9",
        "records_sha256": "cabcf1b68d23cdc2b0f76341cfa5bd10a21fc025708703a8c807308e9fd5c116",
        "n_records": 45055, "n_reference": 10247,
    },
    "external2_georgia": {
        "csv": "Ga_splits.csv", "source": "georgia",
        "role": "external_test_2", "id_pattern": r"E\d{5}",
        "csv_sha256": "6e47ca14de188d0a5086e2759f8019d5560a529516c39f1ad3183722c3ec306a",
        "records_sha256": "6f8ae04bd3559338cbe522d1ac2b517945581fe67289ed388f3e8913c572fc01",
        "n_records": 10338, "n_reference": 10344,
    },
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_external_records(data_root, split, benchmd_ecg_directory, reference_partition="val"):
    """Return selected, excluded, aggregate audit; preserve source record order.

    Every usable record has exactly one disposition. Unmapped ECG-arrhythmia
    records receive no inferred label. Exclusions should be saved as an audit
    manifest; they must not disappear silently from a reported denominator.
    """
    _require(reference_partition in ("val", "all"), "External protocol must be val or all")
    config = EXTERNAL_LABEL_CONFIG[split]
    directory = Path(data_root) / split
    csv_path = Path(benchmd_ecg_directory) / config["csv"]
    records_path = directory / "records.jsonl"
    manifest = json.loads((directory / "manifest.json").read_text())
    _require(manifest.get("complete") is True, "Incomplete normalized dataset")
    _require(manifest.get("stats_id") == EXPECTED_STATS_ID, "Normalization statistics differ")
    _require(manifest.get("sampling_rate") == 500 and manifest.get("n_records") == config["n_records"],
             "Unexpected sampling rate or record count")
    _require(manifest.get("role") == config["role"] and manifest.get("split") == split,
             "External split/role mismatch")
    _require(_sha256(csv_path) == config["csv_sha256"], "Frozen BenchMD CSV SHA256 mismatch")
    _require(_sha256(records_path) == manifest["sha256"]["records.jsonl"] == config["records_sha256"],
             "External metadata SHA256 mismatch")
    references = {}
    with csv_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["patient"]  # Upstream column name denotes record ID here.
            _require(re.fullmatch(config["id_pattern"], key) is not None, "Invalid reference record ID")
            _require(key not in references, "Duplicate reference record ID")
            _require(PurePosixPath(row["file_name"]).name == key + ".hea", "Reference filename/ID mismatch")
            label = int(row["label"])
            _require(str(label) == row["label"] and label in range(7), "Invalid stored source label")
            indicators = tuple(int(row[name]) for name in INDICATORS)
            _require(all(value in (0, 1) for value in indicators), "Invalid indicator values")
            _require(sum(indicators) == 0 or indicators[label] == 1, "Stored label/positive indicator mismatch")
            _require(row["split"] in ("train", "val"), "Unexpected frozen CSV partition")
            references[key] = (label, indicators, row["split"])
    _require(len(references) == config["n_reference"], "Unexpected reference row count")

    selected, excluded, seen, matched = [], [], set(), set()
    with records_path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            record = json.loads(line)
            record_id = record["record_id"]
            key = PurePosixPath(record_id).name
            _require(record_id.startswith(config["source"] + "/")
                     and re.fullmatch(config["id_pattern"], key) is not None,
                     "Invalid normalized record ID")
            _require(key not in seen, "Duplicate normalized record ID")
            seen.add(key)
            _require(record["source"] == config["source"] and record["role"] == config["role"],
                     "Source/role mismatch")
            _require(PurePosixPath(record["source_header"]).stem == key
                     and PurePosixPath(record["source_signal"]).stem == key, "Source filename/ID mismatch")
            _require(record["sampling_rate"] == 500, "Record sampling rate mismatch")
            item = {"record_id": record_id, "original_index": index, "n_samples": record["n_samples"]}
            if key not in references:
                excluded.append(dict(item, exclusion_reason="no_frozen_benchmd_reference"))
                continue
            matched.add(key)
            label, indicators, partition = references[key]
            item.update(source_label=label, indicator_count=sum(indicators),
                        reference_partition=partition,
                        all_indicators_zero=not any(indicators),
                        multiple_target_indicators=sum(indicators[c] for c in CLASS_MAP) > 1,
                        target_and_outside_indicators=any(indicators[c] for c in CLASS_MAP)
                        and any(indicators[c] for c in (2, 4, 5)))
            if label not in CLASS_MAP:
                excluded.append(dict(item, exclusion_reason="source_label_outside_0_1_3_6"))
            elif record["n_samples"] < 2500:
                excluded.append(dict(item, exclusion_reason="shorter_than_2500_samples"))
            elif reference_partition != "all" and partition != reference_partition:
                excluded.append(dict(item, exclusion_reason="outside_frozen_reference_partition"))
            else:
                selected.append(dict(item, y=CLASS_MAP[label]))
    _require(len(seen) == config["n_records"], "Metadata row count mismatch")
    audit = {
        "split": split, "benchmd_commit": BENCHMD_COMMIT,
        "csv_sha256": config["csv_sha256"], "records_sha256": config["records_sha256"],
        "stats_id": EXPECTED_STATS_ID, "class_names": CLASS_NAMES, "crop": "first_2500_samples",
        "reference_partition": reference_partition,
        "usable_records": len(seen), "matched_reference_records": len(matched),
        "reference_without_usable_record": len(references.keys() - seen),
        "selected_records": len(selected), "excluded_records": len(excluded),
        "exclusion_counts": dict(collections.Counter(r["exclusion_reason"] for r in excluded)),
        "class_counts": dict(collections.Counter(r["y"] for r in selected)),
        "selected_all_indicators_zero": sum(r["all_indicators_zero"] for r in selected),
        "selected_multilabel": sum(r["indicator_count"] > 1 for r in selected),
        "selected_multiple_target_indicators": sum(r["multiple_target_indicators"] for r in selected),
        "selected_target_and_outside_indicators": sum(r["target_and_outside_indicators"] for r in selected),
        "selected_length_counts": dict(collections.Counter(r["n_samples"] for r in selected)),
    }
    _require(audit["selected_records"] + audit["excluded_records"] == audit["usable_records"],
             "Disposition counts do not reconcile")
    return selected, excluded, audit


def open_external_waveforms(data_root, split, verify_waveform_hashes=True):
    """Open existing NPYs read-only; main can set False after full hash validation.

    SHA256 scans of large waveforms must be run on a compute node or Colab,
    never a TACC login node. This helper is not called by metadata-only audit.
    """
    import numpy as np
    directory = Path(data_root) / split
    manifest = json.loads((directory / "manifest.json").read_text())
    _require(manifest.get("complete") is True and manifest.get("stats_id") == EXPECTED_STATS_ID,
             "Unverified normalized source manifest")
    if verify_waveform_hashes:
        for name in ("signals.npy", "offsets.npy"):
            _require(_sha256(directory / name) == manifest["sha256"][name], name + " SHA256 mismatch")
    signals = np.load(directory / "signals.npy", mmap_mode="r", allow_pickle=False)
    offsets = np.load(directory / "offsets.npy", mmap_mode="r", allow_pickle=False)
    _require(signals.dtype == np.float32 and signals.shape == tuple(manifest["shape"])
             and signals.ndim == 2 and signals.shape[1] == 12, "Signal array layout mismatch")
    _require(offsets.dtype == np.int64 and offsets.shape == (manifest["n_records"] + 1,),
             "Offsets shape/dtype mismatch")
    _require(offsets[0] == 0 and offsets[-1] == len(signals) and np.all(np.diff(offsets) > 0),
             "Offsets boundaries invalid")
    return signals, offsets


def read_external_crop(signals, offsets, selected_record):
    """Copy one normalized [12,2500] float32 crop for torch.from_numpy.

    Copying prevents a training framework from writing through the read-only
    mmap view. Check every crop's finite values without re-normalizing it.
    """
    import numpy as np
    index = selected_record["original_index"]
    start, end = int(offsets[index]), int(offsets[index + 1])
    _require(end - start == selected_record["n_samples"] and end - start >= 2500,
             "Record length/offset mismatch")
    crop = np.array(signals[start:start + 2500].T, dtype=np.float32, order="C", copy=True)
    _require(crop.shape == (12, 2500) and np.isfinite(crop).all(), "Invalid waveform crop")
    return crop, selected_record["y"], selected_record["record_id"]


if __name__ == "__main__":
    main()
