"""File: 2.abalation.py
Author: Jiafeng Liao
Lab: Seplyarskiy lab@McDermott Center and Bioinformatics
Email: Jiafeng.Liao@Utsouthwestern.edu
Date: 2026-11-10
Description: Baseline (30 features) + 10 independent group ablations (27 features).

Input: Breast.Cancer.Project.xlsx or CSV.
Output: task_00 through task_10, followed by combined metrics, predictions and plots.
Usage: python 2.abalation.py DATA --out RESULTS --task-id 0
       python 2.abalation.py DATA --out RESULTS --summarize

M=1, B=0; split 70:30, stratified, seed=42; binary cross-entropy.
Stop: 10 consecutive train-loss changes < 1e-7, or 10,000 epochs.
"""

import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def summarize(out):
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
    print(results[["n_features", *score_names, "ROC_AUC_drop"]].to_string())
    print(f"Results: {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("ablation_results"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task-id", type=int, choices=range(11))
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args.out)
        return

    df = (pd.read_csv(args.data) if args.data.suffix.lower() == ".csv"
          else pd.read_excel(args.data))
    df.columns = df.columns.str.strip()
    features = df.columns.drop(["ID number", "Diagnosis"])
    experiments = [("baseline", [])] + list(feature_groups(features).items())
    removed_group, removed_columns = experiments[args.task_id]
    used = features[~features.isin(removed_columns)]
    x = df[used].to_numpy(dtype=float)
    y = df["Diagnosis"].str.strip().map({"M": 1, "B": 0}).to_numpy()
    train, test = train_test_split(
        np.arange(len(df)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    x_train = np.column_stack((np.ones(len(train)), scaler.fit_transform(x[train])))
    x_test = np.column_stack((np.ones(len(test)), scaler.transform(x[test])))
    y_train, y_test = y[train], y[test]
    if args.task_id == 0:
        df.iloc[train].to_csv(args.out / "train.csv", index=False)
        df.iloc[test].to_csv(args.out / "test.csv", index=False)

    task_out = args.out / f"task_{args.task_id:02d}"
    task_out.mkdir(parents=True, exist_ok=True)
    w, history, reason = fit(x_train, y_train, x_test, y_test)
    p = probability(x_test, w)
    scores = performance(y_test, p)
    pd.DataFrame([{
        "removed_group": removed_group, "removed_columns": ";".join(removed_columns),
        "n_features": len(used), "epochs": len(history), "stop_reason": reason,
        "train_loss": history["train_loss"].iloc[-1],
        "test_loss": history["test_loss"].iloc[-1], **scores,
    }]).to_csv(task_out / "metrics.csv", index=False)
    history.insert(0, "removed_group", removed_group)
    history.to_csv(task_out / "loss_history.csv", index=False)
    predicted = df.iloc[test][["ID number", "Diagnosis"]].rename(
        columns={"Diagnosis": "true_label"}
    )
    predicted.insert(0, "removed_group", removed_group)
    predicted["probability_M"] = p
    predicted["predicted_label"] = np.where(p >= 0.5, "M", "B")
    predicted.to_csv(task_out / "test_predictions.csv", index=False)
    print(f"Task {args.task_id}: {removed_group}; features={len(used)}; "
          f"epochs={len(history)}; stop={reason}")
    print(pd.Series(scores).to_string())
    print(f"Results: {task_out.resolve()}")


if __name__ == "__main__":
    main()
