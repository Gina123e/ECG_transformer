"""File: 2.LR_ablation.py
Author: Jiafeng Liao
Lab: Seplyarskiy lab@McDermott Center and Bioinformatics
Email: Jiafeng.Liao@Utsouthwestern.edu
Date: 2026-11-10
Description: Run baseline + 10 group ablations in parallel within one job.

Input: Breast.Cancer.Project.xlsx or CSV.
Output: Per-experiment results, combined metrics, predictions and plots.
Usage: python 2.LR_ablation.py DATA --out RESULTS --workers 11

M=1, B=0; split 70:30, stratified, seed=42; binary cross-entropy.
Stop: 10 consecutive train-loss changes < 1e-7, or 10,000 epochs.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def feature_groups(columns):
    bases = (
        "radius", "texture", "perimeter", "area", "smoothness", "compactness",
        "concavity", "concave_points", "symmetry", "fractal_dimension",
    )
    lookup = {name.replace("_", ""): name for name in bases}
    groups = {}
    for column in columns:
        name = re.sub(r"[^a-z]", "", str(column).lower())
        for stat in ("standarderror", "worst", "worse", "mean", "error", "se"):
            if name.startswith(stat):
                name = name[len(stat):]
                break
            if name.endswith(stat):
                name = name[:-len(stat)]
                break
        if name in lookup:
            groups.setdefault(lookup[name], []).append(column)
    return {base: groups[base] for base in bases}


def probability(x, w):
    return np.exp(-np.logaddexp(0, -(x @ w)))


def loss(x, y, w):
    z = x @ w
    return np.mean(np.logaddexp(0, z) - y * z)


def fit(x_train, y_train, x_test, y_test):
    w = np.zeros(x_train.shape[1])
    previous_loss = loss(x_train, y_train, w)
    stable_epochs, history = 0, []
    for epoch in range(1, 10_001):
        w -= 0.01 * (x_train.T @ (probability(x_train, w) - y_train) / len(y_train))
        train_loss, test_loss = loss(x_train, y_train, w), loss(x_test, y_test, w)
        history.append((epoch, train_loss, test_loss))
        stable_epochs = stable_epochs + 1 if abs(previous_loss - train_loss) < 1e-7 else 0
        previous_loss = train_loss
        if stable_epochs >= 10:
            break
    reason = "train_loss_converged" if stable_epochs >= 10 else "max_epochs"
    return w, pd.DataFrame(history, columns=["epoch", "train_loss", "test_loss"]), reason


def performance(y, p):
    predicted = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "accuracy": (tp + tn) / len(y),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "ROC_AUC": roc_auc_score(y, p),
    }


def run_experiment(task_id, removed_group, removed_columns, features,
                   x_train, y_train, x_test, y_test, test_rows, out):
    keep = ~features.isin(removed_columns)
    a_train = np.column_stack((np.ones(len(y_train)), x_train[:, keep]))
    a_test = np.column_stack((np.ones(len(y_test)), x_test[:, keep]))
    task_out = out / f"task_{task_id:02d}"
    task_out.mkdir(parents=True, exist_ok=True)
    print(f"START {task_id:02d}: {removed_group}, features={keep.sum()}", flush=True)

    w, history, reason = fit(a_train, y_train, a_test, y_test)
    p = probability(a_test, w)
    scores = performance(y_test, p)
    pd.DataFrame([{
        "removed_group": removed_group, "removed_columns": ";".join(removed_columns),
        "n_features": int(keep.sum()), "epochs": len(history), "stop_reason": reason,
        "train_loss": history["train_loss"].iloc[-1],
        "test_loss": history["test_loss"].iloc[-1], **scores,
    }]).to_csv(task_out / "metrics.csv", index=False)
    history.insert(0, "removed_group", removed_group)
    history.to_csv(task_out / "loss_history.csv", index=False)
    predicted = test_rows.copy()
    predicted.insert(0, "removed_group", removed_group)
    predicted["probability_M"] = p
    predicted["predicted_label"] = np.where(p >= 0.5, "M", "B")
    predicted.to_csv(task_out / "test_predictions.csv", index=False)
    return (f"DONE {task_id:02d}: {removed_group}, epochs={len(history)}, "
            f"stop={reason}, accuracy={scores['accuracy']:.4f}, AUC={scores['ROC_AUC']:.4f}")


def summarize(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folders = [out / f"task_{i:02d}" for i in range(11)]
    results = pd.concat(
        [pd.read_csv(folder / "metrics.csv") for folder in folders], ignore_index=True
    ).set_index("removed_group")
    histories = [pd.read_csv(folder / "loss_history.csv") for folder in folders]
    predictions = [pd.read_csv(folder / "test_predictions.csv") for folder in folders]
    score_names = ["accuracy", "sensitivity", "specificity", "precision", "F1", "ROC_AUC"]
    for metric in score_names:
        results[f"{metric}_drop"] = results.loc["baseline", metric] - results[metric]
    results["test_loss_increase"] = results["test_loss"] - results.loc["baseline", "test_loss"]
    results.to_csv(out / "ablation_metrics.csv")
    pd.concat(histories, ignore_index=True).to_csv(out / "loss_history.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "test_predictions.csv", index=False)

    drop_columns = [f"{m}_drop" for m in ["accuracy", "sensitivity", "specificity", "F1", "ROC_AUC"]]
    results.drop(index="baseline")[drop_columns].plot.barh(figsize=(11, 7))
    plt.axvline(0, color="black", linewidth=0.7)
    plt.xlabel("Baseline score - ablated score (positive = performance decreased)")
    plt.tight_layout()
    plt.savefig(out / "ablation_comparison.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    for history in histories:
        plt.plot(history["epoch"], history["test_loss"], label=history["removed_group"].iloc[0])
    plt.xlabel("Epoch")
    plt.ylabel("Test binary cross-entropy")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(out / "test_loss_curves.png", dpi=150)
    plt.close()
    print(results[["n_features", *score_names, "ROC_AUC_drop"]].to_string(), flush=True)
    print(f"All experiments finished. Results: {out.resolve()}", flush=True)


def main():
    print(f"Starting script: {Path(__file__).resolve()}", flush=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("ablation_results"))
    parser.add_argument("--workers", type=int, default=11)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = (pd.read_csv(args.data) if args.data.suffix.lower() == ".csv"
          else pd.read_excel(args.data))
    df.columns = df.columns.str.strip()
    features = df.columns.drop(["ID number", "Diagnosis"])
    experiments = [("baseline", [])] + list(feature_groups(features).items())
    x = df[features].to_numpy(dtype=float)
    y = df["Diagnosis"].str.strip().map({"M": 1, "B": 0}).to_numpy()
    train, test = train_test_split(
        np.arange(len(df)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    x_train, x_test = scaler.fit_transform(x[train]), scaler.transform(x[test])
    y_train, y_test = y[train], y[test]
    df.iloc[train].to_csv(args.out / "train.csv", index=False)
    df.iloc[test].to_csv(args.out / "test.csv", index=False)
    test_rows = df.iloc[test][["ID number", "Diagnosis"]].rename(
        columns={"Diagnosis": "true_label"}
    )
    for name, idx in [("Train", train), ("Test", test)]:
        print(f"{name}: B={(y[idx] == 0).sum()}, M={(y[idx] == 1).sum()}, "
              f"total={len(idx)}", flush=True)

    workers = min(args.workers, len(experiments))
    print(f"Running {len(experiments)} experiments with {workers} worker processes", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = [
            pool.submit(run_experiment, i, group, columns, features,
                        x_train, y_train, x_test, y_test, test_rows, args.out)
            for i, (group, columns) in enumerate(experiments)
        ]
        for future in as_completed(futures):
            print(future.result(), flush=True)
    summarize(args.out)


if __name__ == "__main__":
    main()
