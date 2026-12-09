#!/usr/bin/env python3
"""Search 18 class-loss weight vectors on fold 9 with a fixed D256 W2 model.

Normal=1; CD={2,5,train ratio}; STTC={2,5,train ratio}; HYP={2,train ratio}.
Reuse the frozen original-weight baseline for seeds42/43/44, train 17 new
seed42 vectors, then add missing seeds43/44 for the top two seed42 vectors.
Compare those finalists and the original baseline by their three-seed means.
No test/external data is accessed; no abnormal weight of 1 is permitted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import itertools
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

SEARCH_SHA = "ccdf8bbabb35a392c19c3962f91d005a4f181fc23d1e42dba631753bd0c04185"
MODEL_SHA = "4c067cb7eff68b72f1048698de83f7ebeb381182d7ae55f0242da56119cc48b6"
HELPER_SHA = "782d5883e97b508610cead7995b5464e5eb6900a1f8aec757cf4b100bc975441"
HELPER_MODEL_SHA = "7610181cb907178f07864d37a8b07abb597567281083608cfb8970c2cfb8bb29"
WEIGHTED_PROTOCOL_SHA = "0ea304d8342ad11d2fffaf3aefedd91e3b4ed830eaf40fc387cdb546f950c82a"
REFERENCE_SEARCH_ID = "cc22c216268022f041dd2d1672e8bc6c1e59eba8f38dbd4204ab8dbba4aa06e4"
REFERENCE_CONFIG_ID = "cfg_8297a439ab5f4435"
CLASSES = ("Normal", "CD", "STTC", "HYP")
SEEDS = (42, 43, 44)
FIXED_HP = {"lr": 3e-4, "weight_decay": .01, "dropout": .3, "feedforward": 2048}
RANKING_RULE = "descending best fold-9 Macro-F1, then ascending weight-vector SHA256"
FINAL_RULE = "descending mean fold-9 Macro-F1 over seeds42/43/44, then ascending weight-vector SHA256; never select a best seed"
LOG = logging.getLogger("search_patch25_v10_w2_loss_weights")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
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


def weight_id(weights):
    return "weights_" + fingerprint({"class_names": list(CLASSES), "weights": weights})[:16]


def trial_directory(args, weights, seed):
    return args.output_dir / "trials" / (weight_id(weights) + "_seed" + str(seed))


def candidates(raw_weights):
    require(raw_weights == [1., 9249 / 1383, 9249 / 1630, 9249 / 1942], "Raw train-frequency ratios changed")
    vectors = [[1., cd, sttc, hyp] for cd, sttc, hyp in itertools.product((2., 5., raw_weights[1]),
                (2., 5., raw_weights[2]), (2., raw_weights[3]))]
    require(len(vectors) == len({weight_id(v) for v in vectors}) == 18 and raw_weights in vectors,
            "Exactly 18 unique weight vectors including the baseline are required")
    require(all(v[0] == 1. and all(w > 1. for w in v[1:]) for v in vectors), "Abnormal weights must be >1; all-one control is forbidden")
    return vectors


REFERENCE_SHA256 = {'check.json': '0ecfd3748387523c3aad046f09b44e7ff4e246199d0f2cc7c016aa712c882fec',
 'search_plan.json': '3fb59874496942534c23b39e3576a00a790d0059bd87ea977e80288427eab77d',
 'selection.json': 'faa84fe5e4d40fd58b90c8b4d325a5aee666658bcf7795b899d9934e8c99e71a',
 'trials/cfg_8297a439ab5f4435_seed42/config.json': '2e0c0d6d88f6ccefa1928856dbcbb5a9a9a2604d6aadcec736c1b157cf206e01',
 'trials/cfg_8297a439ab5f4435_seed42/history.csv': '15bd0e1dad10178586b5970faedacfa5bd539e4f5465c3b3727eb250702faabc',
 'trials/cfg_8297a439ab5f4435_seed42/initialization.json': '982d6964c621463e9fe41154a16b4b4b3f91084a73b1d35ea5442fec06c158aa',
 'trials/cfg_8297a439ab5f4435_seed42/selection.json': '70cc5da03c0411c4be026091d619b7d20a9f670f814cdde9c6d710b17defd9e6',
 'trials/cfg_8297a439ab5f4435_seed43/config.json': '915a9f0e2430c346aa50fa7f521a62cb518ab011989a596b800ad7fc8f9d0e6e',
 'trials/cfg_8297a439ab5f4435_seed43/history.csv': 'd239bc41acb06711b0254b4f30a380b95ab7f0b7ee0b28c140a266fcf8586dce',
 'trials/cfg_8297a439ab5f4435_seed43/initialization.json': 'f16fd46a7db993fe58a8dd64cf45a3cec446dd27a8e1ce41a75c4bf0759c80ce',
 'trials/cfg_8297a439ab5f4435_seed43/selection.json': 'eebca0c1505fc2d4fb06cd1ad13e0c7edf202afd9020e1061b179277b1dd8839',
 'trials/cfg_8297a439ab5f4435_seed44/config.json': '9f08b33033226851fc417c967b8a36bd3020624e59a5c350a597bd9545e09a5a',
 'trials/cfg_8297a439ab5f4435_seed44/history.csv': 'ff9dc07eb7247ffcb4abd220182f613d1a3791d9343f7358fc9c01557b238f23',
 'trials/cfg_8297a439ab5f4435_seed44/initialization.json': 'f412564e0ca7a19accb108fd01c74c3bdeb694e614a872950cd0d7e11cb667f1',
 'trials/cfg_8297a439ab5f4435_seed44/selection.json': 'aa88670412e44110e5f3e5a299075cae0473e3c2909acad3a407777f212d82a9'}


def read_reference(args, context):
    """Verify only frozen validation artifacts; never open old test metrics."""
    root = args.reference_dir
    for relative, expected in REFERENCE_SHA256.items():
        require(sha256(root / relative) == expected, "Frozen baseline artifact changed: " + relative)
    plan = helpers.read_json(root / "search_plan.json")
    final = helpers.read_json(root / "selection.json")
    require(plan["search_fingerprint"] == final["search_fingerprint"] == REFERENCE_SEARCH_ID and final.get("complete")
            and final["selected_hyperparameters"] == FIXED_HP and final["selected_config_id"] == REFERENCE_CONFIG_ID
            and final["selected_seed_set"] == list(SEEDS) and final["selected_seed"] is None, "Completed baseline search selection changed")
    require(plan["identity"]["data"] == context["data"] and plan["identity"]["class_weights"] == context["class_weights"],
            "Data provenance or raw training-weight audit differs from baseline")
    for key in ("device", "precision", "epochs", "batch_size", "patience", "min_delta", "workers", "threads"):
        require(plan["identity"]["training"][key] == getattr(args, key), "Fixed baseline training setting changed: " + key)
    source = plan["identity"]["sources"]
    require(source["search_program"]["sha256"] == SEARCH_SHA and source["frozen_v10_model"]["sha256"] == MODEL_SHA
            and source["frozen_training_helpers"]["sha256"] == HELPER_SHA, "Baseline frozen source identity changed")
    results, initializations, hashes = {}, {}, dict(REFERENCE_SHA256)
    raw = context["class_weights"]["weights"]
    for seed in SEEDS:
        directory = root / "trials" / (REFERENCE_CONFIG_ID + "_seed" + str(seed))
        config, selection, initialization = (helpers.read_json(directory / name) for name in ("config.json", "selection.json", "initialization.json"))
        identity = config["identity"]
        require(config["run_fingerprint"] == selection["run_fingerprint"] == fingerprint(identity) and identity["search_fingerprint"] == REFERENCE_SEARCH_ID,
                "Baseline trial configuration fingerprint mismatch")
        require(identity["hyperparameters"] == selection["hyperparameters"] == FIXED_HP and identity["seed"] == selection["seed"] == seed
                and identity["class_weights"] == context["class_weights"] and identity["data"] == context["data"]
                and identity["source_sha256"] == SEARCH_SHA and identity["frozen_model_sha256"] == MODEL_SHA
                and identity["architecture"] == frozen.architecture(FIXED_HP), "Baseline trial protocol changed")
        checkpoint = next(item for item in final["selected_checkpoints"] if item["seed"] == seed)
        digest = sha256(directory / "best.pt")
        require(digest == selection["best_checkpoint_sha256"] == checkpoint["sha256"], "Baseline checkpoint hash mismatch")
        hashes[str((directory / "best.pt").relative_to(root))] = digest
        with (directory / "history.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        require(len(history) == selection["epochs_completed"] and [int(r["epoch"]) for r in history] == list(range(1, len(history) + 1)),
                "Baseline history is incomplete")
        best_row = max(history, key=lambda row: float(row["validation_macro_f1"]))
        require(int(best_row["epoch"]) == selection["best_epoch"] and
                float(best_row["validation_macro_f1"]) == selection["best_validation_macro_f1"], "Baseline history/selection disagree")
        require(initialization["seed"] == seed and initialization["from_scratch"] and initialization["parameter_count"] == 2868773,
                "Baseline initialization changed")
        initializations[seed] = initialization
        results[(weight_id(raw), seed)] = {"weight_id": weight_id(raw), "loss_weights": raw, "seed": seed,
            "best_validation_macro_f1": selection["best_validation_macro_f1"], "best_epoch": selection["best_epoch"],
            "epochs_completed": selection["epochs_completed"], "best_checkpoint_sha256": digest,
            "run_fingerprint": selection["run_fingerprint"], "selection_path": str(directory / "selection.json"),
            "selection_sha256": sha256(directory / "selection.json"), "checkpoint_path": str(directory / "best.pt"),
            "origin": "frozen_reference", "trained_in_this_search": False}
    reference = {"directory": str(root), "search_fingerprint": REFERENCE_SEARCH_ID, "read_only": True,
                 "fixed_hyperparameters": FIXED_HP, "baseline_weights": raw, "artifact_sha256": hashes,
                 "trials": [results[(weight_id(raw), seed)] for seed in SEEDS]}
    frozen.immutable_json(args.output_dir / "baseline_reference.json", reference)
    context.update(reference=reference, reference_plan=plan, initializations=initializations, results=results)
    LOG.info("REFERENCE_REUSED seeds=%s weights=%s validation_only=True no_training=True", SEEDS, raw)
    return context


def check_loss_grid(args, context, device):
    """Reuse the frozen model check and verify native CE for all 18 weight sets."""
    previous = helpers.read_json(args.reference_dir / "check.json")
    environment = helpers.environment(device)
    require(previous.get("passed") and previous["identity"]["source_sha256"] == SEARCH_SHA
            and previous["identity"]["model_sha256"] == MODEL_SHA
            and all(previous["identity"]["environment"].get(k) == environment.get(k) for k in ("torch", "cuda_runtime", "cudnn", "gpu")),
            "Frozen architecture check software/GPU differs")
    identity = {"source_sha256": sha256(__file__), "frozen_search_sha256": SEARCH_SHA,
                "model_check_path": str(args.reference_dir / "check.json"), "model_check_sha256": REFERENCE_SHA256["check.json"],
                "weight_vectors": context["vectors"], "environment": previous["identity"]["environment"]}
    path = args.output_dir / "check.json"
    if path.exists():
        saved = helpers.read_json(path)
        require(saved.get("passed") and saved["identity"] == identity, "Loss-grid check identity changed")
        LOG.info("CHECK_REUSED source=%s", path)
        return saved
    target = torch.tensor([0, 1, 2, 3, 0, 3], dtype=torch.long, device=device)
    rows = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for values in context["vectors"]:
            logits = torch.tensor([[.2, -.3, .5, .8], [.6, -.4, .9, .3], [.1, .2, -.8, .7],
                                   [.3, .4, .2, -.5], [.9, .2, .3, -.2], [.5, -.4, .8, .1]],
                                  dtype=torch.bfloat16, device=device, requires_grad=True)
            weights = torch.tensor(values, dtype=torch.float32, device=device)
            with helpers.autocast_context(device, args.precision):
                loss = torch.nn.functional.cross_entropy(logits, target, weight=weights)
                native = logits.log_softmax(1, dtype=logits.dtype).float()
                nll = -native.gather(1, target[:, None]).squeeze(1)
                expected = (weights[target] * nll).sum() / weights[target].sum()
            require(torch.allclose(loss, expected, atol=1e-5, rtol=1e-5), "Native weighted CE formula check failed")
            loss.backward()
            require(bool(torch.isfinite(loss)) and logits.grad is not None and bool(torch.isfinite(logits.grad).all())
                    and bool((logits.grad.abs().sum(1) > 0).all()), "Weighted CE gradients must be finite/nonzero for all four classes")
            rows.append({"weight_id": weight_id(values), "loss_weights": values, "native_ce": float(loss.detach()),
                         "manual_ce": float(expected.detach()), "absolute_error": abs(float(loss.detach()) - float(expected.detach())),
                         "finite_backward": True, "log_softmax_precision": str(logits.dtype), "ce_output_precision": str(loss.dtype)})
    result = {"identity": identity, "passed": True, "completed_at_utc": helpers.utcnow(), "n_weight_vectors": len(rows),
              "target_classes_checked": list(CLASSES), "model_synthetic_check_repeated": False, "rng_restored": True,
              "loss_precision_policy": "PyTorch 2.8 BF16 log_softmax then FP32 weighted NLL reduction", "rows": rows}
    helpers.write_json(path, result)
    LOG.info("LOSS_GRID_CHECK_PASSED vectors=%d max_native_manual_error=%g model_check_reused=True", len(rows), max(r["absolute_error"] for r in rows))
    return result


def establish_search(args, context, check, device):
    here = Path(__file__).resolve().parent
    paths = {"loss_search_program": Path(__file__).resolve(), "launcher": Path(__file__).with_suffix(".slurm"),
             "frozen_validation_search": here / "search_patch25_v10_w2_weighted.py", "frozen_model": here / "patch25_transformer_v10.py",
             "frozen_weighted_protocol": here / "train_patch25_transformer_v10_w2_weighted.py",
             "frozen_helpers": here / "train_cnn_transformer_nope.py", "helper_model": here / "cnn_transformer_nope.py"}
    sources = {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()}
    training = {**context["reference_plan"]["identity"]["training"], **FIXED_HP,
                "training_loss": "per-trial weighted CE mean: sum(w[y]*NLL)/sum(w[y]); explicit searched weight vector"}
    identity = {"experiment": "patch25_v10_w2_loss_weight_search", "sources": sources, "data": context["data"],
                "raw_training_frequency_audit": context["class_weights"],
                "raw_audit_file_semantics": "class_weights.json contains training counts and original uncapped ratios only; actual searched weights are in each trial config",
                "training": training, "fixed_hyperparameters": FIXED_HP, "architecture": frozen.architecture(FIXED_HP),
                "class_names": list(CLASSES), "loss_weight_vectors": context["vectors"], "n_unique_vectors": 18,
                "weight_axis_values": {"Normal": [1.], "CD": [2., 5., context["raw_weights"][1]],
                                       "STTC": [2., 5., context["raw_weights"][2]], "HYP": [2., context["raw_weights"][3]]},
                "seed42_policy": "18 vectors: 17 fresh training runs plus one frozen baseline seed42 reference",
                "finalist_policy": "top two of all 18 seed42 vectors; add missing seeds43/44; final mean candidates are top2 union original baseline",
                "seeds": list(SEEDS), "ranking_rule": RANKING_RULE, "final_rule": FINAL_RULE,
                "new_training_runs_min": 19, "new_training_runs_max": 21, "reused_baseline_runs": 3,
                "abnormal_weights_must_exceed_one": True, "all_one_control_included": False,
                "baseline_reference": context["reference"], "check_identity": check["identity"],
                "test_policy": "training folds1-8 and validation fold9 only; no test/external files or metrics",
                "limitations": ["Fold 9 is reused adaptively for hyperparameters and weight selection; estimates have selection optimism.",
                                "Three seeds summarize training variability, not independent test performance."]}
    search_id = fingerprint(identity)
    path = args.output_dir / "search_plan.json"
    if path.exists():
        require(args.resume, "Existing loss search requires --resume")
        saved = helpers.read_json(path)
        require(saved["search_fingerprint"] == search_id and saved["identity"] == identity, "Frozen loss-search plan changed")
    else:
        require(not args.resume, "Cannot resume without search_plan.json")
        require(all(p.name in {"logs", "class_weights.json", "class_weights.csv", "baseline_reference.json", "check.json"}
                    for p in args.output_dir.iterdir()), "New loss-search output contains unrelated artifacts")
        helpers.write_json(path, {"search_fingerprint": search_id, "identity": identity, "started_at_utc": helpers.utcnow(),
                                 "command": shlex.join(sys.argv), "environment": helpers.environment(device)})
    snapshot = args.output_dir / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for item in sources.values():
        source, target = Path(item["path"]), snapshot / Path(item["path"]).name
        if not target.exists():
            helpers.atomic_write(target, lambda stream, source=source: stream.write(source.read_bytes()))
        require(sha256(target) == item["sha256"], "Source snapshot changed")
    (args.output_dir / "trials").mkdir(exist_ok=True)
    context.update(search_id=search_id, plan=identity, plan_sha256=sha256(path), planned_new_runs=None)
    LOG.info("SEARCH_PLAN fingerprint=%s vectors=18 fresh_seed42=17 reused_baseline_seeds=3 new_runs=19_or_21", search_id)
    return context


def progress(args, context, **updates):
    path = args.output_dir / "progress.json"
    item = helpers.read_json(path) if path.exists() else {}
    results = list(context["results"].values())
    item.update(search_fingerprint=context["search_id"], updated_at_utc=helpers.utcnow(),
                completed_new_training_runs=sum(r["trained_in_this_search"] for r in results), reused_baseline_runs=3,
                available_result_records=len(results), completed_seed42_records=sum(r["seed"] == 42 for r in results),
                planned_new_training_runs=context["planned_new_runs"], minimum_new_training_runs=19, maximum_new_training_runs=21,
                job_id=os.environ.get("SLURM_JOB_ID"), step_id=os.environ.get("SLURM_STEP_ID"), **updates)
    helpers.write_json(path, item)


def trial_config(args, context, weights, seed, device):
    require(weights in context["vectors"] and weights != context["raw_weights"] and seed in SEEDS,
            "Only authorized non-baseline vectors may be trained")
    output = trial_directory(args, weights, seed)
    output.mkdir(exist_ok=True)
    identity = {"search_fingerprint": context["search_id"], "search_plan_sha256": context["plan_sha256"],
                "weight_id": weight_id(weights), "weight_vector_sha256": fingerprint(weights), "loss_weights": weights,
                "class_names": list(CLASSES), "seed": seed, "fixed_hyperparameters": FIXED_HP,
                "architecture": context["plan"]["architecture"], "training": {**context["plan"]["training"], "seed": seed, "loss_weights": weights},
                "raw_training_frequency_audit_sha256": sha256(args.output_dir / "class_weights.json"), "data": context["data"],
                "source_sha256": sha256(__file__), "frozen_model_sha256": MODEL_SHA, "frozen_search_sha256": SEARCH_SHA,
                "initialization": "same seed-specific initial tensors as frozen baseline; no pretrained/warm-start weights",
                "test_access": False}
    run_id = fingerprint(identity)
    path = output / "config.json"
    if path.exists():
        saved = helpers.read_json(path)
        require(saved["run_fingerprint"] == run_id and saved["identity"] == identity, "Frozen loss trial changed")
    else:
        require(not any(output.iterdir()), "Uncommitted loss-trial directory is not empty")
        helpers.write_json(path, {"run_fingerprint": run_id, "identity": identity, "started_at_utc": helpers.utcnow(),
                                 "command": shlex.join(sys.argv), "environment": helpers.environment(device)})
    return output, run_id


def register_result(context, output, selection):
    result = {"weight_id": selection["weight_id"], "loss_weights": selection["loss_weights"], "seed": selection["seed"],
              "best_validation_macro_f1": selection["best_validation_macro_f1"], "best_epoch": selection["best_epoch"],
              "epochs_completed": selection["epochs_completed"], "best_checkpoint_sha256": selection["best_checkpoint_sha256"],
              "run_fingerprint": selection["run_fingerprint"], "selection_path": str(output / "selection.json"),
              "selection_sha256": sha256(output / "selection.json"), "checkpoint_path": str(output / "best.pt"),
              "origin": "this_loss_search", "trained_in_this_search": True}
    context["results"][(selection["weight_id"], selection["seed"])] = result
    return result


def train_trial(args, context, values, seed, device, stage):
    key = (weight_id(values), seed)
    if values == context["raw_weights"]:
        require(key in context["results"] and context["results"][key]["origin"] == "frozen_reference", "Missing read-only baseline")
        LOG.info("BASELINE_REUSED weight_id=%s seed=%d validation_macro_f1=%.6f no_training=True", key[0], seed,
                 context["results"][key]["best_validation_macro_f1"])
        return context["results"][key]
    output, run_id = trial_config(args, context, values, seed, device)
    trial = output.name
    if (output / "selection.json").exists():
        selection = helpers.read_json(output / "selection.json")
        require(selection["run_fingerprint"] == run_id and selection["seed"] == seed and selection["loss_weights"] == values
                and sha256(output / "best.pt") == selection["best_checkpoint_sha256"], "Completed loss trial changed")
        result = register_result(context, output, selection)
        LOG.info("TRIAL_REUSED stage=%s trial=%s best_validation_macro_f1=%.6f", stage, trial, selection["best_validation_macro_f1"])
        progress(args, context, status="running", current_stage=stage, current_trial=trial, current_epoch=selection["epochs_completed"])
        return result
    state = {"epoch": 0, "history": [], "best_f1": -1., "best_epoch": 0, "patience_reference": -1., "bad_epochs": 0, "training_finished": False}
    saved = None
    if (output / "last.pt").exists():
        require(args.resume, "Checkpoint recovery requires --resume")
        saved = helpers.load_checkpoint(output / "last.pt", "cpu")
        require(saved["run_fingerprint"] == run_id, "Loss-trial checkpoint identity changed")
        state = saved["training_state"]
        helpers.rebuild_history(output, state["history"])
        LOG.info("TRIAL_RESUME stage=%s trial=%s epoch=%d finished=%s", stage, trial, state["epoch"], state["training_finished"])
    elif args.resume:
        helpers.rebuild_history(output, [])
    helpers.seed_all(seed)
    if not state["training_finished"]:
        require(set(context["datasets"]) == {"train", "validation"}, "Cached train/validation waveforms required")
        model = frozen.build_model(FIXED_HP).to(device)
        initial_sha = frozen.state_digest(model)
        require(initial_sha == context["initializations"][seed]["initial_state_sha256"], "Initial tensors differ from same-seed baseline")
        frozen.immutable_json(output / "initialization.json", {"seed": seed, "initial_state_sha256": initial_sha,
            "parameter_count": sum(p.numel() for p in model.parameters()), "matches_frozen_same_seed_baseline": True, "from_scratch": True})
        optimizer = torch.optim.AdamW(model.parameters(), lr=FIXED_HP["lr"], weight_decay=FIXED_HP["weight_decay"])
        generator = torch.Generator().manual_seed(seed)
        if saved is not None:
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            helpers.restore_rng(saved["rng"], generator)
            if saved.get("best_model") is not None:
                helpers.save_checkpoint(output / "best.pt", {"model": saved["best_model"], "epoch": state["best_epoch"],
                    "validation_macro_f1": state["best_f1"], "run_fingerprint": run_id})
        weights = torch.tensor(values, dtype=torch.float32, device=device)
        common = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": True, "persistent_workers": False}
        train_loader = DataLoader(context["datasets"]["train"], shuffle=True, generator=generator, **common)
        val_loader = DataLoader(context["datasets"]["validation"], shuffle=False, **common)
        best_model = helpers.load_checkpoint(output / "best.pt", "cpu")["model"] if state["best_epoch"] else None
        LOG.info("TRIAL_START stage=%s trial=%s seed=%d loss_weights=%s initial_state_sha256=%s", stage, trial, seed, values, initial_sha)
        progress(args, context, status="running", current_stage=stage, current_trial=trial, current_epoch=state["epoch"])
        while state["epoch"] < args.epochs and not state["training_finished"]:
            epoch = state["epoch"] + 1
            tm, _, _ = frozen.weighted_training_epoch(model, train_loader, device, args.precision, optimizer, weights)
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
            progress(args, context, status="running", current_stage=stage, current_trial=trial, current_epoch=epoch,
                     current_validation_macro_f1=vm["macro_f1"], current_best_validation_macro_f1=state["best_f1"],
                     current_best_epoch=state["best_epoch"], current_bad_epochs=state["bad_epochs"])
            LOG.info("EPOCH stage=%s trial=%s epoch=%d train_weighted_loss=%.6f validation_loss=%.6f validation_macro_f1=%.6f seconds=%.1f best_epoch=%d patience=%d/%d",
                     stage, trial, epoch, tm["loss"], vm["loss"], vm["macro_f1"], tm["seconds"] + vm["seconds"],
                     state["best_epoch"], state["bad_epochs"], args.patience)
        del model, optimizer, generator, weights, train_loader, val_loader, best_model
        torch.cuda.empty_cache()
    require(state["training_finished"] and state["best_epoch"] > 0, "Loss-trial training is not complete")
    selection = {"weight_id": weight_id(values), "loss_weights": values, "seed": seed, "best_epoch": state["best_epoch"],
                 "best_validation_macro_f1": state["best_f1"], "best_checkpoint_sha256": sha256(output / "best.pt"),
                 "run_fingerprint": run_id, "epochs_completed": state["epoch"], "completed_at_utc": helpers.utcnow(),
                 "stopping_reason": "patience" if state["bad_epochs"] >= args.patience else "epoch_limit",
                 "selection_data": "PTB-XL fold9 only", "test_access": False, "trained_in_this_search": True}
    helpers.write_json(output / "selection.json", selection)
    result = register_result(context, output, selection)
    progress(args, context, status="running", current_stage=stage, current_trial=trial, current_epoch=state["epoch"])
    LOG.info("TRIAL_COMPLETE stage=%s trial=%s selection=%s", stage, trial, helpers.canonical(selection))
    return result


def write_leaderboard(args, context):
    results = sorted(context["results"].values(), key=lambda row: (
        row["seed"], -row["best_validation_macro_f1"], fingerprint(row["loss_weights"])))
    rows = [{"weight_id": row["weight_id"], **dict(zip(("weight_" + name for name in CLASSES), row["loss_weights"])),
             **{key: row[key] for key in ("seed", "best_validation_macro_f1", "best_epoch", "epochs_completed", "origin",
                 "trained_in_this_search", "run_fingerprint", "selection_path", "selection_sha256", "checkpoint_path", "best_checkpoint_sha256")}}
            for row in results]
    frozen.write_csv(args.output_dir / "leaderboard.csv", rows)
    helpers.write_json(args.output_dir / "leaderboard.json", {"search_fingerprint": context["search_id"],
                       "ranking_rule": RANKING_RULE, "validation_only": True, "rows": results,
                       "completed_new_training_runs": sum(row["trained_in_this_search"] for row in results),
                       "reused_baseline_runs": 3, "available_result_records": len(results)})


def run_search(args, context, device):
    for values in context["vectors"]:
        train_trial(args, context, values, 42, device, "weight_grid_seed42")
        write_leaderboard(args, context)
    seed42 = [context["results"][(weight_id(values), 42)] for values in context["vectors"]]
    require(len(seed42) == 18 and sum(row["trained_in_this_search"] for row in seed42) == 17,
            "Seed42 must contain 17 new trials and one reused baseline")
    seed42.sort(key=lambda row: (-row["best_validation_macro_f1"], fingerprint(row["loss_weights"])))
    frozen.immutable_json(args.output_dir / "seed42_selection.json", {"search_fingerprint": context["search_id"],
        "ranking_rule": RANKING_RULE, "rows": seed42, "top_two_weight_ids": [row["weight_id"] for row in seed42[:2]],
        "new_training_runs": 17, "reused_runs": 1, "validation_only": True})
    top_two = [row["loss_weights"] for row in seed42[:2]]
    baseline_in_top_two = context["raw_weights"] in top_two
    mean_candidates = top_two if baseline_in_top_two else top_two + [context["raw_weights"]]
    planned_new = 19 if baseline_in_top_two else 21
    # Missing relative to the frozen baseline, not relative to transient resume progress.
    additions = [{"weight_id": weight_id(values), "loss_weights": values, "seed": seed}
                 for values in top_two if values != context["raw_weights"] for seed in (43, 44)]
    final_plan = {"search_fingerprint": context["search_id"], "seed42_selection_sha256": sha256(args.output_dir / "seed42_selection.json"),
                  "top_two": [{"weight_id": weight_id(values), "loss_weights": values} for values in top_two],
                  "mean_candidates": [{"weight_id": weight_id(values), "loss_weights": values} for values in mean_candidates],
                  "additional_training_runs": additions, "seeds": list(SEEDS), "selection_rule": FINAL_RULE,
                  "baseline_in_top_two": baseline_in_top_two, "baseline_always_in_mean_comparison": True,
                  "planned_new_training_runs": planned_new, "reused_baseline_runs": 3,
                  "planned_total_result_records": planned_new + 3, "validation_only": True}
    frozen.immutable_json(args.output_dir / "finalist_plan.json", final_plan)
    context["planned_new_runs"] = planned_new
    progress(args, context, status="running", current_stage="final_seeds", current_trial=None, current_epoch=None)
    LOG.info("FINALISTS_FROZEN top_two=%s mean_candidates=%s new_runs=%d reused_runs=3", helpers.canonical(top_two),
             helpers.canonical(mean_candidates), planned_new)
    for values in top_two:
        for seed in (43, 44):
            train_trial(args, context, values, seed, device, "final_seeds")
            write_leaderboard(args, context)
    results = list(context["results"].values())
    require(sum(row["trained_in_this_search"] for row in results) == planned_new and len(results) == planned_new + 3,
            "Final new/reused result counts differ from the frozen plan")
    baseline_values = [context["results"][(weight_id(context["raw_weights"]), seed)]["best_validation_macro_f1"] for seed in SEEDS]
    baseline_mean = float(np.mean(baseline_values))
    summary = []
    for values in mean_candidates:
        runs = [context["results"][(weight_id(values), seed)] for seed in SEEDS]
        scores = [row["best_validation_macro_f1"] for row in runs]
        mean = float(np.mean(scores))
        summary.append({"weight_id": weight_id(values), **dict(zip(("weight_" + name for name in CLASSES), values)),
                        "seed42_validation_macro_f1": scores[0], "seed43_validation_macro_f1": scores[1],
                        "seed44_validation_macro_f1": scores[2], "mean_validation_macro_f1": mean,
                        "std_validation_macro_f1": float(np.std(scores, ddof=1)), "n_seeds": 3,
                        "mean_difference_vs_original_baseline": mean - baseline_mean,
                        "original_ratio_baseline": values == context["raw_weights"],
                        "origin": "frozen_reference" if values == context["raw_weights"] else "this_loss_search"})
    by_id = {weight_id(values): values for values in mean_candidates}
    summary.sort(key=lambda row: (-row["mean_validation_macro_f1"], fingerprint(by_id[row["weight_id"]])))
    frozen.write_csv(args.output_dir / "finalist_seed_summary.csv", summary)
    frozen.immutable_json(args.output_dir / "finalist_seed_summary.json", {"search_fingerprint": context["search_id"],
        "selection_rule": FINAL_RULE, "std_definition": "sample standard deviation, ddof=1 across seeds42/43/44",
        "comparison_pool": "seed42 top two union frozen original-ratio baseline", "rows": summary})
    chosen = summary[0]
    chosen_weights = by_id[chosen["weight_id"]]
    selected = [context["results"][(chosen["weight_id"], seed)] for seed in SEEDS]
    selection = {"complete": True, "search_fingerprint": context["search_id"], "selected_weight_id": chosen["weight_id"],
                 "selected_loss_weights": chosen_weights, "class_names": list(CLASSES), "fixed_hyperparameters": FIXED_HP,
                 "selection_rule": FINAL_RULE, "selected_seed": None, "selected_seed_set": list(SEEDS),
                 "selected_checkpoints": [{"seed": row["seed"], "path": row["checkpoint_path"], "sha256": row["best_checkpoint_sha256"],
                     "selection_path": row["selection_path"], "selection_sha256": row["selection_sha256"],
                     "origin": row["origin"], "trained_in_this_search": row["trained_in_this_search"]} for row in selected],
                 "mean_validation_macro_f1": chosen["mean_validation_macro_f1"], "std_validation_macro_f1": chosen["std_validation_macro_f1"],
                 "mean_difference_vs_original_baseline": chosen["mean_difference_vs_original_baseline"],
                 "original_baseline_retained_as_winner": chosen_weights == context["raw_weights"],
                 "original_baseline_always_in_mean_comparison": True, "finalist_summary": summary, "seed42_leader": seed42[0],
                 "finalist_plan_sha256": sha256(args.output_dir / "finalist_plan.json"),
                 "unique_loss_weight_vectors": 18, "seed42_result_records": 18, "new_seed42_training_runs": 17,
                 "completed_new_training_runs": planned_new, "reused_baseline_runs": 3, "available_result_records": len(results),
                 "all_one_control_included": False, "test_access": False, "test_evaluation_performed": False, "validation_only": True,
                 "interpretation": "Freeze one weight vector and all three seed checkpoints; no best-seed selection or test evaluation.",
                 "artifacts_sha256": {name: sha256(args.output_dir / name) for name in
                     ("leaderboard.csv", "leaderboard.json", "seed42_selection.json", "finalist_seed_summary.csv", "finalist_seed_summary.json")}}
    frozen.immutable_json(args.output_dir / "selection.json", selection)
    progress(args, context, status="complete", current_stage="complete", current_trial=None, current_epoch=None,
             completed_at_utc=helpers.utcnow(), selected_weight_id=chosen["weight_id"], selected_loss_weights=chosen_weights,
             mean_validation_macro_f1=chosen["mean_validation_macro_f1"], std_validation_macro_f1=chosen["std_validation_macro_f1"])
    LOG.info("SEARCH_COMPLETE weights=%s mean_fold9_macro_f1=%.6f sample_std=%.6f new_runs=%d reused_runs=3 tests_evaluated=0",
             chosen_weights, chosen["mean_validation_macro_f1"], chosen["std_validation_macro_f1"], planned_new)


def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=here.parent / "data_normalized_500hz")
    parser.add_argument("--output-dir", type=Path, default=here / "results/patch25_v10_w2_loss_weight_search")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--precision", choices=("bf16",), default="bf16")
    for name, value in (("epochs", 100), ("batch-size", 64), ("patience", 12), ("workers", 0), ("threads", 8)):
        parser.add_argument("--" + name, type=int, default=value)
    parser.add_argument("--min-delta", type=float, default=.0001)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Check all loss vectors and split labels without loading ECG waveforms")
    args = parser.parse_args()
    args.data_dir, args.output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    args.reference_dir = (here / "results/patch25_v10_w2_weighted_search").resolve()
    require(args.output_dir == (here / "results/patch25_v10_w2_loss_weight_search").resolve(), "Write only the dedicated loss-search output")
    require(args.data_dir == (here.parent / "data_normalized_500hz").resolve(), "Reuse the existing normalized dataset")
    expected = {"epochs": 100, "batch_size": 64, "patience": 12, "min_delta": .0001, "workers": 0, "threads": 8}
    require(all(getattr(args, key) == value for key, value in expected.items()), "Retain the authorized fixed training protocol")
    require(os.environ.get("SLURM_JOB_ID"), "Use a real Slurm GPU allocation, never the login node")
    return args


def main():
    global helpers, frozen
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "logs").mkdir(exist_ok=True)
    logging.Formatter.converter = time.gmtime
    name = time.strftime("execution_%Y%m%dT%H%M%SZ_", time.gmtime()) + str(os.getpid()) + ".log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.output_dir / "logs" / name)])
    LOG.info("START command=%s job=%s step=%s source_sha256=%s test_access=disabled", shlex.join(sys.argv),
             os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_STEP_ID"), sha256(__file__))
    context = {}
    try:
        here = Path(__file__).resolve().parent
        require(sha256(here / "cnn_transformer_nope.py") == HELPER_MODEL_SHA, "Frozen helper dependency changed")
        require(sha256(here / "train_patch25_transformer_v10_w2_weighted.py") == WEIGHTED_PROTOCOL_SHA, "Frozen weighted protocol changed")
        helpers = load_module(here / "train_cnn_transformer_nope.py", "loss_search_frozen_helpers", HELPER_SHA)
        definition = load_module(here / "patch25_transformer_v10.py", "loss_search_frozen_v10_model", MODEL_SHA)
        frozen = load_module(here / "search_patch25_v10_w2_weighted.py", "loss_search_frozen_validation_search", SEARCH_SHA)
        # Initialize the frozen module's declared dependencies once, as its own main does.
        frozen.helpers, frozen.model_definition = helpers, definition
        torch.set_num_threads(args.threads)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        device = torch.device(args.device)
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), "A CUDA GPU with hardware BF16 is required")
        LOG.info("ENVIRONMENT %s", helpers.canonical(helpers.environment(device)))
        completed_at_entry = (args.output_dir / "selection.json").exists()
        require(not completed_at_entry or args.resume, "Existing completed loss search requires --resume")
        context = frozen.load_training_data(args, load_waveforms=not (args.check_only or completed_at_entry))
        context["raw_weights"] = context["class_weights"]["weights"]
        context["vectors"] = candidates(context["raw_weights"])
        read_reference(args, context)
        check = check_loss_grid(args, context, device)
        if not args.check_only:
            establish_search(args, context, check, device)
            progress(args, context, status="running", current_stage="initializing", current_trial=None, current_epoch=None)
            run_search(args, context, device)
    except BaseException as error:
        LOG.exception("FAILED time=%s exit_status=1", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if context.get("search_id"):
            progress(args, context, status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error_type=type(error).__name__, error=str(error), failed_at_utc=helpers.utcnow())
        raise
    LOG.info("END time=%s exit_status=0", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


if __name__ == "__main__":
    main()
