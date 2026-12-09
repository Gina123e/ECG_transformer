#!/usr/bin/env python3
"""Validation-only staged search for the D256 W2 uncapped weighted-CE model.

R1: 3 learning rates x 3 weight decays. R2: top two R1 settings x 4 dropouts.
R3: top two R2 settings x 3 FFN widths. Deduplicate completed configurations.
Take the best two of ALL 19 seed-42 configurations and add seeds 43 and 44;
select by mean fold-9 Macro-F1 across all three seeds, never by the best seed.
No test or external dataset is opened and no test evaluation is implemented.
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
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ("Normal", "CD", "STTC", "HYP")
SPLITS = ("train", "validation")
COUNTS = {"train": 14204, "validation": 1787}
FOLDS = {"train": set(range(1, 9)), "validation": {9}}
MODEL_SHA = "4c067cb7eff68b72f1048698de83f7ebeb381182d7ae55f0242da56119cc48b6"
HELPER_SHA = "782d5883e97b508610cead7995b5464e5eb6900a1f8aec757cf4b100bc975441"
HELPER_MODEL_SHA = "7610181cb907178f07864d37a8b07abb597567281083608cfb8970c2cfb8bb29"
WEIGHTED_PROTOCOL_SHA = "0ea304d8342ad11d2fffaf3aefedd91e3b4ed830eaf40fc387cdb546f950c82a"
MANIFEST_SHA = "63a4089b714c371cb4a2899f60b59b3b7d80db044a451b618606639ce8d380e9"
STATS_ID = "3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5"
SPLIT_SHA = {"train": "8e0a57af1f33c1ecba6f27128c24db8072d83104d037369c1f53c24f8184563a",
             "validation": "65879164b1a3ce88ca3afb208b2739e7146aed2730063132d9598792f8c8e54a"}
LEARNING_RATES = (1e-4, 3e-4, 1e-3)
WEIGHT_DECAYS = (.001, .01, .05)
DROPOUTS = (.1, .2, .3, .4)
FEEDFORWARDS = (512, 1024, 2048)
SEEDS = (42, 43, 44)
BASELINE = {"lr": 3e-4, "weight_decay": .01, "dropout": .3, "feedforward": 2048}
RANKING_RULE = "descending best fold-9 Macro-F1; ascending full configuration SHA256 breaks exact ties"
FINAL_RULE = "descending mean of best fold-9 Macro-F1 over seeds 42,43,44; configuration SHA256 breaks exact ties; no seed selected"
LOG = logging.getLogger("search_patch25_v10_w2_weighted")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    """Hash source/metadata/checkpoint artifacts, never full waveform archives."""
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


def immutable_json(path, value):
    if path.exists():
        require(helpers.read_json(path) == value, "Frozen artifact changed: " + str(path))
    else:
        helpers.write_json(path, value)
    return value


def write_csv(path, rows, columns=None):
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=columns or list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    helpers.atomic_write(path, lambda stream: stream.write(text.getvalue().encode()))


def config_id(hyperparameters):
    return "cfg_" + fingerprint(hyperparameters)[:16]


def trial_directory(args, hyperparameters, seed):
    return args.output_dir / "trials" / (config_id(hyperparameters) + "_seed" + str(seed))


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def build_model(hyperparameters):
    """Same V10 construction order, with only FFN and dropout configurable."""
    dropout, feedforward = hyperparameters["dropout"], hyperparameters["feedforward"]
    require(dropout in DROPOUTS and feedforward in FEEDFORWARDS, "Unplanned model configuration")

    class SearchTransformer(model_definition.Patch25TransformerV10):
        def __init__(self):
            torch.nn.Module.__init__(self)
            nn = torch.nn
            self.window = 2
            self.window_label = "2"
            self.d_model = 256
            self.num_classes = 4
            self.patch = nn.Sequential(
                nn.Conv1d(12, 64, kernel_size=51, stride=25, padding=25, bias=False),
                nn.BatchNorm1d(64), nn.GELU(),
                nn.Conv1d(64, 256, kernel_size=7, stride=1, padding=3, bias=False),
                nn.BatchNorm1d(256), nn.GELU(), model_definition.SE1D(256, r=8),
            )
            self.cls = nn.Parameter(torch.zeros(1, 1, 256))
            self.posenc = model_definition.SinusoidalPositionalEncoding(256, max_len=101)
            layer = nn.TransformerEncoderLayer(
                d_model=256, nhead=4, dim_feedforward=feedforward, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 128), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(128, 4))
            self.register_buffer("attn_mask", model_definition.attention_mask(2), persistent=False)
            nn.init.trunc_normal_(self.cls, std=0.02)
    return SearchTransformer()


def architecture(hyperparameters):
    result = model_definition.architecture(2)
    result.update(variant="patch25_v10_w2_weighted_search", dropout=hyperparameters["dropout"],
                  feedforward=hyperparameters["feedforward"], feedforward_expansion=hyperparameters["feedforward"] // 256,
                  parameter_count_expected=2868773 + 2 * (hyperparameters["feedforward"] - 2048) * (2 * 256 + 1),
                  dropout_scope="same probability for encoder attention/residual/FFN dropout and classification-head dropout")
    return result


def load_training_data(args, load_waveforms):
    """Open only train/validation NPZ once each; cache waveforms for all trials."""
    manifest_path = args.data_dir / "training_npz_manifest.json"
    require(sha256(manifest_path) == MANIFEST_SHA, "Frozen normalization/export manifest changed")
    manifest = helpers.read_json(manifest_path)
    require(manifest.get("complete") is True and manifest["stats_id"] == STATS_ID, "Normalization provenance changed")
    entries = {entry["split"]: entry for entry in manifest["splits"]}
    metadata, datasets, labels, patients, records = {}, {}, {}, {}, {}
    for split in SPLITS:
        entry = entries[split]
        count = COUNTS[split]
        path = args.data_dir / (split + ".npz")
        require(entry.get("complete") is True and entry["n_records"] == count and entry["shape"] == [count, 12, 2500]
                and entry["dtype"] == "float32" and entry["npz_sha256"] == SPLIT_SHA[split] and path.stat().st_size == entry["bytes"],
                "Unexpected normalized split manifest: " + split)
        LOG.info("DATA_OPEN split=%s waveform_access=%s path=%s recorded_manifest_sha256=%s no_full_archive_hash", split, load_waveforms, path, SPLIT_SHA[split])
        with np.load(path, allow_pickle=False) as archive:
            meta = {key: archive[key] for key in ("record_id", "patient_id", "strat_fold", "class_names", "stats_id",
                                                 "sampling_rate", "normalization_applied", "split")}
            y = archive["y"]
            x = archive["X"] if load_waveforms else None
        require(meta["class_names"].tolist() == list(CLASSES) and meta["stats_id"].item() == STATS_ID and
                meta["split"].item() == split and meta["sampling_rate"].item() == 500 and bool(meta["normalization_applied"].item()),
                "Split/class/normalization provenance mismatch")
        require(all(meta[k].shape == (count,) for k in ("record_id", "patient_id", "strat_fold")) and
                set(meta["strat_fold"].tolist()) == FOLDS[split], "Official training/validation fold mismatch")
        require(y.shape == (count,) and y.dtype == np.int64 and np.isin(y, range(4)).all(), "Invalid normalized target labels")
        if load_waveforms:
            require(x.shape == (count, 12, 2500) and x.dtype == np.float32, "Expected normalized float32 ECG[B,12,2500]")
            datasets[split] = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
        labels[split], metadata[split] = y, meta
        patients[split], records[split] = set(map(str, meta["patient_id"])), set(map(str, meta["record_id"]))
        require("" not in patients[split] and len(records[split]) == count, "Missing/duplicate identifiers")
    require(not patients["train"] & patients["validation"] and not records["train"] & records["validation"], "Training/validation patient or record leakage")
    require(len(patients["train"]) == 12685 and len(patients["validation"]) == 1632, "Training/validation patient counts changed")
    counts = np.bincount(labels["train"], minlength=4)
    require(counts.tolist() == [9249, 1383, 1630, 1942], "Training class counts changed")
    weights = counts[0] / counts.astype(np.float64)
    rows = [{"class": name, "count": int(counts[c]), "proportion": float(counts[c] / COUNTS["train"]),
             "normal_minus_class_count": int(counts[0] - counts[c]), "class_count_over_normal": float(counts[c] / counts[0]),
             "normal_count_over_class": float(weights[c]), "training_loss_weight": float(weights[c]), "weight_capped": False}
            for c, name in enumerate(CLASSES)]
    label_sha = hashlib.sha256(labels["train"].astype("<i8", copy=False).tobytes()).hexdigest()
    require(label_sha == "e69d607fbf90ebc46c8fb0978113c441ecad0f1cdb2e5e3860bb949ac73b4e2f", "Training label values/order differ from frozen weighted baseline")
    audit = {"class_names": list(CLASSES), "counts": counts.tolist(), "weights": weights.tolist(), "rows": rows,
             "weight_formula": "w_c=N_Normal/N_c, uncapped; computed only from folds 1-8 training labels",
             "training_labels_sha256": label_sha,
             "training_label_hash_encoding": "int64 little-endian, C-order, original record order",
             "fold_class_counts": {str(f): np.bincount(labels["train"][metadata["train"]["strat_fold"] == f], minlength=4).tolist() for f in range(1, 9)},
             "weight_scope": "training CE only; fold-9 loss and Macro-F1 unweighted", "balanced_sampling": False}
    immutable_json(args.output_dir / "class_weights.json", audit)
    write_csv(args.output_dir / "class_weights.csv", rows)
    data = {"directory": str(args.data_dir), "manifest_sha256": MANIFEST_SHA, "stats_id": STATS_ID,
            "recorded_split_sha256": SPLIT_SHA, "split_counts": COUNTS,
            "patient_counts": {s: len(patients[s]) for s in SPLITS}, "patient_splits_disjoint": True,
            "folds": {s: sorted(FOLDS[s]) for s in SPLITS}, "class_names": list(CLASSES),
            "validation_labels_sha256": hashlib.sha256(labels["validation"].astype("<i8", copy=False).tobytes()).hexdigest(),
            "test_and_external_access": "none: no test NPZ, external labels, prior model metrics or test prediction cache opened",
            "waveform_policy": "training/validation arrays cached once per invocation; no re-normalization or full-file hashing"}
    LOG.info("DATA_READY counts=%s weights=%s cached_waveforms=%s", counts.tolist(), weights.tolist(), load_waveforms)
    return {"datasets": datasets, "data": data, "class_weights": audit}


def synthetic_check(args, context, device):
    identity = {"source_sha256": sha256(__file__), "model_sha256": MODEL_SHA, "class_weight_fingerprint": fingerprint(context["class_weights"]),
                "environment": {k: helpers.environment(device).get(k) for k in ("torch", "cuda_runtime", "cudnn", "gpu")}}
    path = args.output_dir / "check.json"
    if path.exists():
        previous = helpers.read_json(path)
        require(previous.get("passed") and previous.get("identity") == identity, "Synthetic-check identity changed")
        LOG.info("CHECK_REUSED source=%s", path)
        return previous
    weights = torch.tensor(context["class_weights"]["weights"], dtype=torch.float32, device=device)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(42)
        frozen = model_definition.build_model(2).to(device).eval()
        torch.manual_seed(42)
        baseline = build_model(BASELINE).to(device).eval()
        require(frozen.state_dict().keys() == baseline.state_dict().keys() and
                all(torch.equal(a, baseline.state_dict()[name]) for name, a in frozen.state_dict().items()),
                "Search baseline initial tensors differ from frozen V10")
        initial_sha = state_digest(baseline)
        require(initial_sha == state_digest(frozen), "Baseline initial state digest differs")
        x = torch.randn(2, 12, 2500, device=device)
        tokens = torch.randn(2, 100, 256, device=device)
        changed = tokens.clone()
        changed[:, -1] += torch.linspace(-2, 2, 256, device=device)
        with torch.no_grad():
            original_logits, new_logits = frozen(x), baseline(x)
            require(torch.equal(original_logits, new_logits), "Search baseline logits differ from frozen V10")
            baseline_logit_error = float((original_logits - new_logits).abs().max())
        reports = []
        for ffn, dropout in ((2048, .3), (512, .1), (1024, .4)):
            model = baseline if ffn == 2048 else build_model({**BASELINE, "feedforward": ffn, "dropout": dropout}).to(device).eval()
            hp = {**BASELINE, "feedforward": ffn, "dropout": dropout}
            require(sum(p.numel() for p in model.parameters()) == architecture(hp)["parameter_count_expected"], "Parameter count disagrees with configurable FFN")
            mask = model.attn_mask
            require(mask.shape == (101, 101) and mask.dtype == torch.bool and not bool(mask[0].any()) and bool(mask[1:, 0].all())
                    and bool((~mask[1:]).sum(1).eq(2).all()), "W2/one-way CLS connectivity changed")
            groups = torch.arange(100, device=device) // 2
            require(torch.equal(mask[1:, 1:], groups[:, None] != groups[None, :]), "W2 boundaries changed")
            for layer in model.transformer_encoder.layers:
                require(layer.linear1.out_features == ffn and layer.linear2.in_features == ffn and
                        layer.self_attn.dropout == dropout and layer.dropout.p == layer.dropout1.p == layer.dropout2.p == dropout,
                        "Encoder FFN/dropout parameters differ from search configuration")
            require(model.head[3].p == dropout, "Head dropout must track encoder dropout")
            with torch.no_grad():
                patches, features, logits = model.patch(x).transpose(1, 2), model.forward_features(x), model(x)
                require(patches.shape == (2, 100, 256) and features.shape == (2, 101, 256) and logits.shape == (2, 4), "Model shapes changed")
                expected = model.head(torch.cat([features[:, 0], features[:, 1:].amax(1)], dim=1))
                require(torch.allclose(logits, expected, atol=1e-6, rtol=1e-6), "CLS plus patch-max pooling changed")
                encoded, perturbed = model.encode_tokens(tokens), model.encode_tokens(changed)
                isolation = float((encoded[:, 1:3] - perturbed[:, 1:3]).abs().max())
                cls_change = float((encoded[:, 0] - perturbed[:, 0]).abs().max())
                require(isolation < 1e-5 and cls_change > 1e-7, "Window isolation/global CLS check failed")
            model.train()
            model.zero_grad(set_to_none=True)
            target = torch.tensor([0, 3], device=device)
            with helpers.autocast_context(device, args.precision):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits, target, weight=weights)
                # PyTorch 2.8 integer-target CE explicitly computes log_softmax
                # in the logits dtype, then autocast promotes NLL reduction.
                # Match that native path; casting logits first changes rounding.
                native_log_probabilities = logits.log_softmax(1, dtype=logits.dtype)
                nll = -native_log_probabilities.float().gather(1, target[:, None]).squeeze(1)
                expected_loss = (weights[target] * nll).sum() / weights[target].sum()
            # Diagnose the same synthetic logits without changing the original
            # assertion, training objective, model graph, random state or tolerance.
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                reference_logits = logits.detach().float()
                reference_weights = weights.detach().float()
                fp32_ce = torch.nn.functional.cross_entropy(reference_logits, target, weight=reference_weights)
                fp32_nll = -reference_logits.log_softmax(1).gather(1, target[:, None]).squeeze(1)
                fp32_numerator = (reference_weights[target] * fp32_nll).sum()
                fp32_denominator = reference_weights[target].sum()
                fp32_manual = fp32_numerator / fp32_denominator
                cpu_logits, cpu_weights, cpu_target = reference_logits.cpu().double(), reference_weights.cpu().double(), target.cpu()
                fp64_ce = torch.nn.functional.cross_entropy(cpu_logits, cpu_target, weight=cpu_weights)
                fp64_nll = -cpu_logits.log_softmax(1).gather(1, cpu_target[:, None]).squeeze(1)
                fp64_manual = (cpu_weights[cpu_target] * fp64_nll).sum() / cpu_weights[cpu_target].sum()
            diagnostic = {"ffn": ffn, "dropout": dropout, "logits": reference_logits.cpu().tolist(),
                          "weights": reference_weights.cpu().tolist(), "target": cpu_target.tolist(),
                          "autocast_ce": float(loss.detach()), "autocast_manual": float(expected_loss.detach()),
                          "autocast_nll": nll.detach().cpu().tolist(), "autocast_target_weights": weights[target].detach().cpu().tolist(),
                          "autocast_manual_numerator": float((weights[target] * nll).sum().detach()),
                          "autocast_manual_denominator": float(weights[target].sum().detach()),
                          "dtype_logits": str(logits.dtype), "dtype_weights": str(weights.dtype), "dtype_target": str(target.dtype),
                          "dtype_native_log_softmax": str(native_log_probabilities.dtype),
                          "dtype_autocast_ce": str(loss.dtype), "dtype_autocast_manual": str(expected_loss.dtype), "dtype_autocast_nll": str(nll.dtype),
                          "disabled_fp32_ce": float(fp32_ce), "disabled_fp32_manual": float(fp32_manual),
                          "disabled_fp32_nll": fp32_nll.cpu().tolist(), "disabled_fp32_numerator": float(fp32_numerator),
                          "disabled_fp32_denominator": float(fp32_denominator), "cpu_fp64_ce": float(fp64_ce),
                          "cpu_fp64_manual": float(fp64_manual)}
            LOG.info("LOSS_DIAGNOSTIC %s", diagnostic)
            require(torch.allclose(loss, expected_loss, atol=1e-5, rtol=1e-5), "Weighted CE differs from manual formula")
            loss.backward()
            require(bool(torch.isfinite(loss)) and all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
                    "Synthetic BF16 loss/backpropagation is not finite")
            norms = {"conv1": float(model.patch[0].weight.grad.norm()), "cls": float(model.cls.grad.norm()),
                     "attention": float(model.transformer_encoder.layers[0].self_attn.in_proj_weight.grad.norm())}
            require(all(n > 0 for n in norms.values()), "Synthetic CNN/CLS/attention gradients must be nonzero")
            reports.append({"ffn": ffn, "dropout": dropout, "parameters": sum(p.numel() for p in model.parameters()),
                            "cross_window_max_abs_error": isolation, "cls_max_abs_change": cls_change,
                            "finite_bf16_backward": True, "gradient_norms": norms, "patch_shape": list(patches.shape),
                            "encoder_shape": list(features.shape), "logit_shape": list(logits.shape), "ce_output_precision": str(loss.dtype),
                            "native_log_softmax_precision": str(native_log_probabilities.dtype),
                            "native_manual_abs_error": abs(float(loss.detach()) - float(expected_loss.detach())),
                            "fp32_oracle_delta": float(loss.detach()) - float(fp32_ce),
                            "cpu_fp64_oracle_delta": float(loss.detach()) - float(fp64_ce), "loss_diagnostic": diagnostic})
        del model, frozen, baseline
    result = {"identity": identity, "passed": True, "completed_at_utc": helpers.utcnow(),
              "baseline_config": BASELINE, "baseline_initial_state_sha256": initial_sha,
              "baseline_initial_tensors_equal": True, "baseline_logits_max_abs_error": baseline_logit_error,
              "baseline_parameter_count": 2868773, "parameterized_variants": reports,
              "loss_precision_policy": "PyTorch 2.8 integer-target CE: BF16 log_softmax, then FP32 weighted NLL reduction; FP32/FP64 oracles recorded separately",
              "native_loss_source": "https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/LossNLL.cpp#L604-L610",
              "rng_restored": True, "locality_scope": "encoder input; excludes CNN/SE/training-BatchNorm dependencies",
              "test_access": False, "synthetic_input_only": True}
    helpers.write_json(path, result)
    torch.cuda.empty_cache()
    LOG.info("CHECK_COMPLETE %s", helpers.canonical(result))
    return result


def establish_search(args, context, check, device):
    here = Path(__file__).resolve().parent
    paths = {"search_program": Path(__file__).resolve(), "launcher": Path(__file__).with_suffix(".slurm"),
             "frozen_v10_model": here / "patch25_transformer_v10.py",
             "frozen_weighted_training_protocol": here / "train_patch25_transformer_v10_w2_weighted.py",
             "frozen_training_helpers": here / "train_cnn_transformer_nope.py", "helper_model_dependency": here / "cnn_transformer_nope.py"}
    sources = {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()}
    training = {key: getattr(args, key) for key in ("device", "precision", "epochs", "batch_size", "patience", "min_delta", "workers", "threads")}
    training.update(optimizer="AdamW", betas=[.9, .999], scheduler=None, grad_clip=None, augmentation=None,
                    sampling="ordinary shuffle", shuffle=True, drop_last=False,
                    training_loss="weighted CE mean: sum(w[y]*NLL)/sum(w[y]); uncapped train-fold weights",
                    validation_loss="ordinary unweighted CE", metric="Macro-F1 over four fixed classes; argmax; zero division=0",
                    checkpoint_selection="strictly highest fold-9 Macro-F1; keep earlier epoch on ties",
                    patience_rule="reset only when fold-9 Macro-F1 > patience_reference + min_delta, else increment",
                    initialization="from scratch for every configuration/seed; reset all RNGs; no warm start between trials")
    identity = {"experiment": "patch25_v10_w2_weighted_validation_search", "sources": sources, "data": context["data"],
                "class_weights": context["class_weights"], "training": training, "baseline": BASELINE, "seeds": list(SEEDS),
                "search_space": {"learning_rates": list(LEARNING_RATES), "weight_decays": list(WEIGHT_DECAYS),
                                 "dropouts": list(DROPOUTS), "feedforwards": list(FEEDFORWARDS)},
                "stages": ["R1: all nine LR x WD combinations at dropout .3, FFN 2048",
                           "R2: two best R1 configs x dropout .1/.2/.3/.4; reuse two completed .3 trials; six new",
                           "R3: two best R2 configs x FFN 512/1024/2048; reuse two completed FFN2048 trials; four new",
                           "Final: two best of all 19 seed42 configs, add seeds43/44 each; rank by three-seed mean"],
                "ranking_rule": RANKING_RULE, "final_rule": FINAL_RULE, "unique_seed42_configurations": 19,
                "additional_seed_runs": 4, "total_training_runs": 23, "baseline_rerun": True,
                "baseline_check_identity": check["identity"], "baseline_initial_state_sha256": check["baseline_initial_state_sha256"],
                "test_policy": "validation only; never read test NPZ, external data, old model metrics or prediction caches",
                "limitations": ["Adaptive hyperparameter selection reuses fold 9; validation estimates have selection optimism.",
                                "Three seeds summarize training variation only; no independent test claim is made.",
                                "CUDA BF16 kernels may be nondeterministic despite fixed seeds; versions/resources are logged."]}
    search_id = fingerprint(identity)
    path = args.output_dir / "search_plan.json"
    if path.exists():
        require(args.resume, "Existing search requires --resume")
        saved = helpers.read_json(path)
        require(saved["search_fingerprint"] == search_id and saved["identity"] == identity, "Frozen search plan changed")
    else:
        require(not args.resume, "Cannot resume without search_plan.json")
        require(all(p.name in {"logs", "check.json", "class_weights.json", "class_weights.csv"} for p in args.output_dir.iterdir()),
                "New search output contains unrelated artifacts")
        helpers.write_json(path, {"search_fingerprint": search_id, "identity": identity, "started_at_utc": helpers.utcnow(),
                                 "command": shlex.join(sys.argv), "environment": helpers.environment(device)})
    snapshot = args.output_dir / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for item in sources.values():
        source, target = Path(item["path"]), snapshot / Path(item["path"]).name
        if not target.exists():
            helpers.atomic_write(target, lambda stream, source=source: stream.write(source.read_bytes()))
        require(sha256(target) == item["sha256"], "Frozen source snapshot changed")
    (args.output_dir / "trials").mkdir(exist_ok=True)
    context.update(search_id=search_id, plan=identity, plan_sha256=sha256(path), completed={}, configurations={})
    LOG.info("SEARCH_PLAN fingerprint=%s total_unique_configurations=19 total_training_runs=23 plan=%s", search_id, path)
    return context


def update_progress(args, context, **updates):
    path = args.output_dir / "progress.json"
    progress = helpers.read_json(path) if path.exists() else {}
    progress.update(search_fingerprint=context["search_id"], updated_at_utc=helpers.utcnow(),
                    completed_training_runs=len(context["completed"]), planned_training_runs=23,
                    completed_trials=sorted(context["completed"]),
                    job_id=os.environ.get("SLURM_JOB_ID"), step_id=os.environ.get("SLURM_STEP_ID"), **updates)
    helpers.write_json(path, progress)


def trial_config(args, context, hyperparameters, seed, device):
    output = trial_directory(args, hyperparameters, seed)
    output.mkdir(exist_ok=True)
    identity = {"search_fingerprint": context["search_id"], "search_plan_sha256": context["plan_sha256"],
                "config_id": config_id(hyperparameters), "hyperparameter_sha256": fingerprint(hyperparameters),
                "hyperparameters": hyperparameters, "seed": seed, "architecture": architecture(hyperparameters),
                "training": {**context["plan"]["training"], **hyperparameters, "seed": seed},
                "class_weights": context["class_weights"], "data": context["data"],
                "source_sha256": sha256(__file__), "frozen_model_sha256": MODEL_SHA,
                "test_access": False, "is_fresh_baseline_rerun": hyperparameters == BASELINE and seed == 42}
    run_id = fingerprint(identity)
    path = output / "config.json"
    if path.exists():
        saved = helpers.read_json(path)
        require(saved["run_fingerprint"] == run_id and saved["identity"] == identity, "Frozen trial configuration changed")
    else:
        require(not any(output.iterdir()), "Uncommitted trial output is not empty")
        helpers.write_json(path, {"run_fingerprint": run_id, "identity": identity, "started_at_utc": helpers.utcnow(),
                                  "command": shlex.join(sys.argv), "environment": helpers.environment(device)})
    return output, run_id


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



def train_trial(args, context, hyperparameters, seed, device, stage):
    output, run_id = trial_config(args, context, hyperparameters, seed, device)
    trial = output.name
    selection_path = output / "selection.json"
    if selection_path.exists():
        selection = helpers.read_json(selection_path)
        require(selection["run_fingerprint"] == run_id and selection["seed"] == seed and
                selection["hyperparameters"] == hyperparameters and sha256(output / "best.pt") == selection["best_checkpoint_sha256"],
                "Completed trial identity/checkpoint changed")
        context["completed"][trial] = selection
        LOG.info("TRIAL_REUSED stage=%s trial=%s best_epoch=%d validation_macro_f1=%.6f", stage, trial,
                 selection["best_epoch"], selection["best_validation_macro_f1"])
        update_progress(args, context, status="running", current_stage=stage, current_trial=trial, current_epoch=selection["epochs_completed"])
        return selection
    state = {"epoch": 0, "history": [], "best_f1": -1., "best_epoch": 0, "patience_reference": -1., "bad_epochs": 0, "training_finished": False}
    saved = None
    if (output / "last.pt").exists():
        require(args.resume, "Checkpoint recovery requires --resume")
        saved = helpers.load_checkpoint(output / "last.pt", "cpu")
        require(saved["run_fingerprint"] == run_id, "Trial checkpoint identity changed")
        state = saved["training_state"]
        helpers.rebuild_history(output, state["history"])
        LOG.info("TRIAL_RESUME stage=%s trial=%s epoch=%d finished=%s", stage, trial, state["epoch"], state["training_finished"])
    elif args.resume:
        helpers.rebuild_history(output, [])
    helpers.seed_all(seed)
    if not state["training_finished"]:
        require(set(context["datasets"]) == set(SPLITS), "Training requires cached train/validation waveforms")
        model = build_model(hyperparameters).to(device)
        initial_sha = state_digest(model)
        initialization = {"seed": seed, "initial_state_sha256": initial_sha, "parameter_count": sum(p.numel() for p in model.parameters()),
                          "from_scratch": True, "frozen_baseline_equality_required": hyperparameters == BASELINE and seed == 42}
        if initialization["frozen_baseline_equality_required"]:
            require(initial_sha == context["plan"]["baseline_initial_state_sha256"], "Fresh baseline initialization differs from frozen model check")
        immutable_json(output / "initialization.json", initialization)
        optimizer = torch.optim.AdamW(model.parameters(), lr=hyperparameters["lr"], weight_decay=hyperparameters["weight_decay"])
        generator = torch.Generator().manual_seed(seed)
        if saved is not None:
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            helpers.restore_rng(saved["rng"], generator)
            if saved.get("best_model") is not None:
                helpers.save_checkpoint(output / "best.pt", {"model": saved["best_model"], "epoch": state["best_epoch"],
                    "validation_macro_f1": state["best_f1"], "run_fingerprint": run_id})
        weights = torch.tensor(context["class_weights"]["weights"], dtype=torch.float32, device=device)
        common = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": True, "persistent_workers": False}
        train_loader = DataLoader(context["datasets"]["train"], shuffle=True, generator=generator, **common)
        val_loader = DataLoader(context["datasets"]["validation"], shuffle=False, **common)
        best_model = helpers.load_checkpoint(output / "best.pt", "cpu")["model"] if state["best_epoch"] else None
        LOG.info("TRIAL_START stage=%s trial=%s seed=%d hyperparameters=%s parameters=%d initial_state_sha256=%s", stage, trial,
                 seed, helpers.canonical(hyperparameters), initialization["parameter_count"], initial_sha)
        update_progress(args, context, status="running", current_stage=stage, current_trial=trial, current_epoch=state["epoch"])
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
            update_progress(args, context, status="running", current_stage=stage, current_trial=trial, current_epoch=epoch,
                            current_validation_macro_f1=vm["macro_f1"], current_best_validation_macro_f1=state["best_f1"],
                            current_best_epoch=state["best_epoch"], current_bad_epochs=state["bad_epochs"])
            LOG.info("EPOCH stage=%s trial=%s epoch=%d train_weighted_loss=%.6f train_f1=%.5f validation_loss=%.6f validation_macro_f1=%.6f seconds=%.1f best_epoch=%d patience=%d/%d",
                     stage, trial, epoch, tm["loss"], tm["macro_f1"], vm["loss"], vm["macro_f1"],
                     tm["seconds"] + vm["seconds"], state["best_epoch"], state["bad_epochs"], args.patience)
        del train_loader, val_loader, optimizer, model, best_model, weights
        torch.cuda.empty_cache()
    require(state["training_finished"] and state["best_epoch"] > 0, "Trial training is not complete")
    selection = {"config_id": config_id(hyperparameters), "hyperparameters": hyperparameters, "seed": seed,
                 "best_epoch": state["best_epoch"], "best_validation_macro_f1": state["best_f1"],
                 "best_checkpoint_sha256": sha256(output / "best.pt"), "run_fingerprint": run_id, "epochs_completed": state["epoch"],
                 "stopping_reason": "patience" if state["bad_epochs"] >= args.patience else "epoch_limit",
                 "completed_at_utc": helpers.utcnow(), "selection_data": "PTB-XL fold 9 only", "test_access": False}
    helpers.write_json(selection_path, selection)
    context["completed"][trial] = selection
    update_progress(args, context, status="running", current_stage=stage, current_trial=trial, current_epoch=state["epoch"])
    LOG.info("TRIAL_COMPLETE stage=%s trial=%s selection=%s", stage, trial, helpers.canonical(selection))
    return selection


def ranked_seed42(args, configurations):
    rows = []
    for hp in configurations:
        root = trial_directory(args, hp, 42)
        selection = helpers.read_json(root / "selection.json")
        require(selection["hyperparameters"] == hp and selection["seed"] == 42, "Ranking configuration/seed mismatch")
        rows.append({"config_id": config_id(hp), "hyperparameters": hp,
                     "best_validation_macro_f1": selection["best_validation_macro_f1"], "best_epoch": selection["best_epoch"],
                     "epochs_completed": selection["epochs_completed"], "selection_sha256": sha256(root / "selection.json"),
                     "checkpoint_sha256": selection["best_checkpoint_sha256"]})
    return sorted(rows, key=lambda row: (-row["best_validation_macro_f1"], fingerprint(row["hyperparameters"])))


def write_leaderboard(args, context):
    rows = []
    for trial, selection in context["completed"].items():
        hp = selection["hyperparameters"]
        rows.append({"trial": trial, "config_id": selection["config_id"], "seed": selection["seed"], **hp,
                     "best_validation_macro_f1": selection["best_validation_macro_f1"], "best_epoch": selection["best_epoch"],
                     "epochs_completed": selection["epochs_completed"], "best_checkpoint_sha256": selection["best_checkpoint_sha256"],
                     "selection_path": str(trial_directory(args, hp, selection["seed"]) / "selection.json")})
    rows.sort(key=lambda row: (row["seed"], -row["best_validation_macro_f1"], row["config_id"]))
    if rows:
        write_csv(args.output_dir / "leaderboard.csv", rows)
    helpers.write_json(args.output_dir / "leaderboard.json", {"search_fingerprint": context["search_id"],
                       "metric": "best fold-9 Macro-F1", "ranking_scope": "within each seed; final configuration selection uses three-seed means",
                       "rows": rows})
    return rows


def run_round(args, context, stage, configurations, parent_path, device):
    require(len({config_id(hp) for hp in configurations}) == len(configurations), "Duplicate configuration within round")
    plan = {"search_fingerprint": context["search_id"], "stage": stage, "seed": 42,
            "configurations": [{"config_id": config_id(hp), "hyperparameters": hp} for hp in configurations],
            "parent_selection_path": str(parent_path) if parent_path else None,
            "parent_selection_sha256": sha256(parent_path) if parent_path else None,
            "selection_rule": RANKING_RULE, "reuse_policy": "reuse completed identical configuration/seed from this search only"}
    immutable_json(args.output_dir / (stage + "_plan.json"), plan)
    for hp in configurations:
        key = config_id(hp)
        require(key not in context["configurations"] or context["configurations"][key] == hp, "Configuration ID collision")
        context["configurations"][key] = hp
        train_trial(args, context, hp, 42, device, stage)
        write_leaderboard(args, context)
    ranking = ranked_seed42(args, configurations)
    selection = {"search_fingerprint": context["search_id"], "stage": stage,
                 "stage_plan_sha256": sha256(args.output_dir / (stage + "_plan.json")), "ranking_rule": RANKING_RULE,
                 "ranking": ranking, "selected_top2_config_ids": [row["config_id"] for row in ranking[:2]], "validation_only": True}
    immutable_json(args.output_dir / (stage + "_selection.json"), selection)
    LOG.info("ROUND_COMPLETE stage=%s unique_seed42_so_far=%d top2=%s", stage, len(context["configurations"]),
             helpers.canonical(ranking[:2]))
    return ranking


def run_search(args, context, device):
    first = [{"lr": lr, "weight_decay": wd, "dropout": .3, "feedforward": 2048} for lr in LEARNING_RATES for wd in WEIGHT_DECAYS]
    require(len(first) == 9 and BASELINE in first, "Round 1 must include the exact baseline and nine configurations")
    round1 = run_round(args, context, "round1", first, None, device)
    second = [{**row["hyperparameters"], "dropout": dropout} for row in round1[:2] for dropout in DROPOUTS]
    round2 = run_round(args, context, "round2", second, args.output_dir / "round1_selection.json", device)
    require(len(context["configurations"]) == 15, "Round 2 must add six unique configurations")
    third = [{**row["hyperparameters"], "feedforward": ffn} for row in round2[:2] for ffn in FEEDFORWARDS]
    run_round(args, context, "round3", third, args.output_dir / "round2_selection.json", device)
    require(len(context["configurations"]) == 19, "Expected exactly 19 unique seed-42 configurations")
    global_ranking = ranked_seed42(args, list(context["configurations"].values()))
    finalists = [row["hyperparameters"] for row in global_ranking[:2]]
    final_plan = {"search_fingerprint": context["search_id"], "all_seed42_ranking": global_ranking,
                  "finalists": [{"config_id": config_id(hp), "hyperparameters": hp} for hp in finalists],
                  "seeds": list(SEEDS), "additional_seeds": [43, 44], "selection_rule": FINAL_RULE,
                  "round3_selection_sha256": sha256(args.output_dir / "round3_selection.json"),
                  "historical_best_retained": True, "test_access": False}
    immutable_json(args.output_dir / "finalist_plan.json", final_plan)
    LOG.info("FINALISTS_FROZEN all_history_configurations=19 finalists=%s", helpers.canonical(finalists))
    for hp in finalists:
        for seed in (43, 44):
            train_trial(args, context, hp, seed, device, "final_seeds")
            write_leaderboard(args, context)
    require(len(context["completed"]) == 23, "Expected exactly 23 completed configuration/seed runs")
    seed_summary = []
    for hp in finalists:
        selections = [helpers.read_json(trial_directory(args, hp, seed) / "selection.json") for seed in SEEDS]
        values = [item["best_validation_macro_f1"] for item in selections]
        seed_summary.append({"config_id": config_id(hp), **hp, "seed42_validation_macro_f1": values[0],
                             "seed43_validation_macro_f1": values[1], "seed44_validation_macro_f1": values[2],
                             "mean_validation_macro_f1": float(np.mean(values)),
                             "std_validation_macro_f1": float(np.std(values, ddof=1)), "n_seeds": 3})
    seed_summary.sort(key=lambda row: (-row["mean_validation_macro_f1"], fingerprint(context["configurations"][row["config_id"]])))
    chosen = seed_summary[0]
    chosen_hp = context["configurations"][chosen["config_id"]]
    write_csv(args.output_dir / "finalist_seed_summary.csv", seed_summary)
    immutable_json(args.output_dir / "finalist_seed_summary.json", {"search_fingerprint": context["search_id"],
                   "selection_rule": FINAL_RULE, "std_definition": "sample standard deviation, ddof=1 across seeds 42/43/44", "rows": seed_summary})
    winner_checkpoints = [{"seed": seed, "path": str(trial_directory(args, chosen_hp, seed) / "best.pt"),
                           "sha256": helpers.read_json(trial_directory(args, chosen_hp, seed) / "selection.json")["best_checkpoint_sha256"],
                           "selection_path": str(trial_directory(args, chosen_hp, seed) / "selection.json")} for seed in SEEDS]
    selection = {"complete": True, "search_fingerprint": context["search_id"], "selected_config_id": chosen["config_id"],
                 "selected_hyperparameters": chosen_hp, "selection_rule": FINAL_RULE, "selected_seed": None,
                 "selected_seed_set": list(SEEDS), "selected_checkpoints": winner_checkpoints,
                 "mean_validation_macro_f1": chosen["mean_validation_macro_f1"], "std_validation_macro_f1": chosen["std_validation_macro_f1"],
                 "finalist_summary": seed_summary, "seed42_leader": global_ranking[0], "finalist_plan_sha256": sha256(args.output_dir / "finalist_plan.json"),
                 "completed_training_runs": 23, "unique_seed42_configurations": 19, "test_access": False,
                 "test_evaluation_performed": False, "validation_only": True,
                 "interpretation": "This freezes a configuration and all three seed checkpoints, not a selected best seed or a tested ensemble.",
                 "artifacts_sha256": {name: sha256(args.output_dir / name) for name in
                                       ("leaderboard.csv", "leaderboard.json", "finalist_seed_summary.csv", "finalist_seed_summary.json")}}
    immutable_json(args.output_dir / "selection.json", selection)
    update_progress(args, context, status="complete", current_stage="complete", current_trial=None, current_epoch=None,
                    completed_at_utc=helpers.utcnow(), selected_config_id=chosen["config_id"],
                    mean_validation_macro_f1=chosen["mean_validation_macro_f1"], std_validation_macro_f1=chosen["std_validation_macro_f1"])
    LOG.info("SEARCH_COMPLETE selected=%s mean_fold9_macro_f1=%.6f std=%.6f completed_trials=23 tests_evaluated=0",
             helpers.canonical(chosen_hp), chosen["mean_validation_macro_f1"], chosen["std_validation_macro_f1"])


def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=here.parent / "data_normalized_500hz")
    parser.add_argument("--output-dir", type=Path, default=here / "results/patch25_v10_w2_weighted_search")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--precision", choices=("bf16",), default="bf16")
    for name, value in (("epochs", 100), ("batch-size", 64), ("patience", 12), ("workers", 0), ("threads", 8)):
        parser.add_argument("--" + name, type=int, default=value)
    parser.add_argument("--min-delta", type=float, default=.0001)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Check synthetic model/weighted loss and split labels; never load ECG waveforms")
    args = parser.parse_args()
    args.data_dir, args.output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    require(args.output_dir == (here / "results/patch25_v10_w2_weighted_search").resolve(), "Write only the dedicated validation-search output")
    require(args.data_dir == (here.parent / "data_normalized_500hz").resolve(), "Reuse the existing normalized dataset")
    expected = {"epochs": 100, "batch_size": 64, "patience": 12, "min_delta": .0001, "workers": 0, "threads": 8}
    require(all(getattr(args, key) == value for key, value in expected.items()), "Retain the authorized fixed training protocol")
    require(os.environ.get("SLURM_JOB_ID"), "Use a real Slurm GPU allocation, never the login node")
    return args


def main():
    global helpers, model_definition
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
        require(sha256(here / "train_patch25_transformer_v10_w2_weighted.py") == WEIGHTED_PROTOCOL_SHA, "Frozen weighted-training protocol changed")
        helpers = load_module(here / "train_cnn_transformer_nope.py", "search_frozen_training_helpers", HELPER_SHA)
        model_definition = load_module(here / "patch25_transformer_v10.py", "search_frozen_v10_model", MODEL_SHA)
        torch.set_num_threads(args.threads)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        device = torch.device(args.device)
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), "A CUDA GPU with hardware BF16 is required")
        LOG.info("ENVIRONMENT %s", helpers.canonical(helpers.environment(device)))
        completed_at_entry = (args.output_dir / "selection.json").exists()
        require(not completed_at_entry or args.resume, "Existing completed search requires --resume")
        context = load_training_data(args, load_waveforms=not (args.check_only or completed_at_entry))
        check = synthetic_check(args, context, device)
        if not args.check_only:
            context = establish_search(args, context, check, device)
            update_progress(args, context, status="running", current_stage="initializing", current_trial=None, current_epoch=None)
            run_search(args, context, device)
    except BaseException as error:
        LOG.exception("FAILED time=%s exit_status=1", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if context.get("search_id"):
            update_progress(args, context, status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                            error_type=type(error).__name__, error=str(error), failed_at_utc=helpers.utcnow())
        raise
    LOG.info("END time=%s exit_status=0", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


if __name__ == "__main__":
    main()
