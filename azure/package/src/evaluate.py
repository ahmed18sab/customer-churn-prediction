"""Metrics and evaluation plots.

Precision = of the customers we FLAGGED as churners, how many really churned?
            (high precision = retention team does not waste effort)
Recall    = of the customers who REALLY churned, how many did we catch?
            (high recall = few churners slip away unnoticed)
F1        = harmonic mean of precision and recall (one number that balances both)
Accuracy  = share of all predictions that are correct
ROC-AUC   = how well the model RANKS churners above non-churners (0.5 = random, 1 = perfect)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve,
                             precision_recall_curve)

from .plots import BLUE, ORANGE, SERIES, SEQ, TEXT2, save, label_bars


def scores(model, X):
    """Continuous score for ROC (probability if available, else decision function)."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)


def compute_metrics(y_true, y_pred, y_score=None, prefix=""):
    m = {
        f"{prefix}accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}precision": precision_score(y_true, y_pred, zero_division=0),
        f"{prefix}recall": recall_score(y_true, y_pred, zero_division=0),
        f"{prefix}f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_score is not None:
        m[f"{prefix}roc_auc"] = roc_auc_score(y_true, y_score)
    return {k: round(float(v), 4) for k, v in m.items()}


def plot_confusion(y_true, y_pred, title, name):
    cm = confusion_matrix(y_true, y_pred)
    pct = cm / cm.sum()
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(pct, cmap=SEQ, vmin=0, vmax=max(pct.max(), 0.01))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({pct[i, j]:.1%})", ha="center", va="center",
                    color="white" if pct[i, j] > pct.max() * 0.55 else "#191919", fontsize=10)
    ax.set_xticks([0, 1], ["Stayed", "Churned"]); ax.set_yticks([0, 1], ["Stayed", "Churned"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title, fontsize=10)
    ax.grid(False)
    return save(fig, name)


def plot_roc(curves: dict, title, name):
    """curves = {model_name: (y_true, y_score)}"""
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    for color, (label, (y, s)) in zip(SERIES, curves.items()):
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=color, label=f"{label} (AUC {roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#b3b3b3", lw=1, label="Random guess")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
    ax.set_title(title); ax.legend(fontsize=8, loc="lower right")
    return save(fig, name)


def plot_pr(curves: dict, title, name):
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    for color, (label, (y, s)) in zip(SERIES, curves.items()):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=color, label=label)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title)
    ax.legend(fontsize=8, loc="lower left")
    return save(fig, name)


def plot_metric_comparison(df: pd.DataFrame, title, name, metrics=("accuracy", "precision", "recall", "f1")):
    """df: index = model, columns include the metrics."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    d = df[list(metrics)]
    d.plot.bar(ax=ax, color=SERIES[:len(metrics)], width=0.8, edgecolor="white", linewidth=2)
    label_bars(ax, "{:.2f}")
    ax.set_ylim(0, 1.12); ax.set_xlabel(""); ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=0); ax.set_title(title)
    ax.legend(ncols=len(metrics), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return save(fig, name)


def plot_train_vs_test(df: pd.DataFrame, title, name, metric="f1"):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    d = df[[f"train_{metric}", f"test_{metric}"]]
    d.columns = ["Training data", "Held-out test data"]
    d.plot.bar(ax=ax, color=[BLUE, ORANGE], width=0.7, edgecolor="white", linewidth=2)
    label_bars(ax, "{:.3f}")
    ax.set_ylim(0, 1.15); ax.set_xlabel(""); ax.set_ylabel(metric.upper())
    ax.tick_params(axis="x", rotation=0); ax.set_title(title)
    ax.legend(ncols=2, loc="upper center")
    return save(fig, name)
