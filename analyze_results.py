"""Regenerate diagnostics and report figures from the trusted local fitted models.

Run capstone.py train first. This script only evaluates saved models and never fits
or selects models. Only load model.joblib created by this project's training run.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

from capstone import CLASSES, FEATURES, ROOT, SEED, errors


def collect_diagnostics(rows, saved):
    classes = np.asarray(CLASSES)
    diagnostics = {
        "models": {},
        "calibration": [],
        "class_counts": rows.loc[rows.split.eq("test"), "outcome"].value_counts().to_dict(),
        "saved_default": saved["name"],
        "seed": SEED,
    }
    for name, model in saved["models"].items():
        if list(model.classes_) != CLASSES:
            raise ValueError(f"Unexpected class order in {name}")
        diagnostics["models"][name] = {}
        for split in ("train", "validation", "test"):
            frame = rows.loc[rows.split.eq(split)]
            probabilities = model.predict_proba(frame[FEATURES])
            actual = frame.outcome.to_numpy()
            predicted = classes[probabilities.argmax(axis=1)]
            diagnostics["models"][name][split] = {
                "n": len(frame),
                "brier": float(errors(actual, probabilities).mean()),
                "log_loss": float(log_loss(actual, probabilities, labels=classes)),
                "accuracy": float(accuracy_score(actual, predicted)),
                "macro_f1": float(f1_score(actual, predicted, labels=classes, average="macro")),
                "confusion": confusion_matrix(actual, predicted, labels=classes).tolist(),
            }

    network = saved["models"]["MLP"][-1]
    losses = network.loss_curve_
    diagnostics["training_curve"] = {
        "epochs": int(network.n_iter_),
        "initial": float(losses[0]),
        "final": float(losses[-1]),
        "minimum": float(min(losses)),
        "minimum_epoch": int(np.argmin(losses) + 1),
        "loss": [float(value) for value in losses],
        "epoch": list(range(1, len(losses) + 1)),
    }
    test = rows.loc[rows.split.eq("test")]
    probabilities = saved["models"]["MLP"].predict_proba(test[FEATURES])[:, CLASSES.index("WIN")]
    actual = test.outcome.eq("WIN").to_numpy()
    bins = np.minimum((probabilities * 5).astype(int), 4)
    for bin_number in np.unique(bins):
        mask = bins == bin_number
        diagnostics["calibration"].append({
            "bin": f"{bin_number / 5:.1f}-{(bin_number + 1) / 5:.1f}",
            "n": int(mask.sum()),
            "mean_predicted": float(probabilities[mask].mean()),
            "observed": float(actual[mask].mean()),
            "wins": int(actual[mask].sum()),
        })
    diagnostics["overall_target"] = {
        "predicted": float(probabilities.mean()),
        "observed": float(actual.mean()),
    }
    return diagnostics


def save_report_figures(diagnostics, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.linewidth": 0.7,
    })
    curve = diagnostics["training_curve"]
    fig, axis = plt.subplots(figsize=(3.25, 2.3), dpi=300)
    axis.plot(curve["epoch"], curve["loss"], color="#203e61", linewidth=1.3)
    axis.set(xlabel="Epoch", ylabel="Training objective", xlim=(1, curve["epochs"]))
    axis.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(5))
    axis.tick_params(width=0.7, length=3)
    fig.tight_layout(pad=0.6)
    fig.savefig(output / "mlp_training_report.png", dpi=300)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(3.25, 2.3), dpi=300)
    axis.plot([0, 1], [0, 1], linestyle="--", color="#858585", linewidth=0.8)
    for group in diagnostics["calibration"]:
        x, y = group["mean_predicted"], group["observed"]
        axis.scatter([x], [y], s=22, color="#203e61", zorder=3)
        axis.annotate(f"n={group['n']}", (x, y), xytext=(5, 6),
                      textcoords="offset points", fontsize=8, ha="left", va="bottom")
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_xlabel("Mean predicted probability", fontsize=9.5)
    axis.set_ylabel("Observed target-first share", fontsize=9.5)
    axis.set_xticks(np.linspace(0, 1, 6))
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.tick_params(width=0.7, length=3)
    fig.tight_layout(pad=0.6)
    fig.savefig(output / "calibration_report.png", dpi=300)
    plt.close(fig)


def main():
    output = ROOT / "results"
    rows = pd.read_csv(output / "labeled_data.csv")
    saved = joblib.load(output / "model.joblib")
    diagnostics = collect_diagnostics(rows, saved)
    (output / "training_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    save_report_figures(diagnostics, output)
    print("Saved training_diagnostics.json and both report figures in results.")


if __name__ == "__main__":
    main()
