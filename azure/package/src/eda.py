"""Step 0: Exploratory Data Analysis (EDA).

Produces the figures in reports/figures/eda_*.png and a dictionary of
numbers that is written to reports/eda_summary.json (used in the EDA report).
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp

from . import config as C
from .plots import BLUE, ORANGE, CHURN_COLORS, SEQ, TEXT2, save, label_bars


def run_eda(train_raw: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, clean_log: dict):
    s = {"cleaning": clean_log}
    s["shape_raw_train"] = list(train_raw.shape)
    s["shape_clean_train"] = list(train.shape)
    s["shape_clean_test"] = list(test.shape)
    s["missing_raw_train"] = {k: int(v) for k, v in train_raw.isna().sum().items()}
    s["churn_rate_train"] = round(float(train[C.TARGET].mean()), 4)
    s["churn_rate_test"] = round(float(test[C.TARGET].mean()), 4)
    s["describe"] = train[C.NUMERIC_RAW].describe().round(2).to_dict()

    # 1. target balance -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 3.6))
    counts = pd.DataFrame({
        "Training file": train[C.TARGET].value_counts(normalize=True),
        "Testing file": test[C.TARGET].value_counts(normalize=True)}).T[[0, 1]]
    counts.columns = ["Stayed (0)", "Churned (1)"]
    counts.plot.bar(ax=ax, color=[BLUE, ORANGE], width=0.7, edgecolor="white", linewidth=2)
    label_bars(ax, "{:.1%}")
    ax.set_title("Share of customers who churned")
    ax.set_ylabel("Share of customers"); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0); ax.set_ylim(0, 0.8)
    ax.legend(loc="upper right", ncols=2)
    save(fig, "eda_01_target_balance")

    # 2. numeric distributions by churn ---------------------------------------
    sample = train.sample(min(60_000, len(train)), random_state=C.RANDOM_STATE)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, col in zip(axes.flat, C.NUMERIC_RAW):
        discrete = sample[col].nunique() <= 70          # whole-number columns: one bar per value
        sns.histplot(data=sample, x=col, hue=C.TARGET, palette=CHURN_COLORS,
                     **({"discrete": True} if discrete else {"bins": 30}),
                     element="step", stat="density", common_norm=False, ax=ax, fill=False)
        ax.set_title(col.replace("_", " ").title()); ax.set_xlabel(""); ax.set_ylabel("")
        leg = ax.get_legend()
        if leg:
            leg.set_title(""); [t.set_text(l) for t, l in zip(leg.texts, ["Stayed", "Churned"])]
    axes.flat[-1].axis("off")
    fig.suptitle("Numeric features: distribution for stayed vs churned customers "
                 "(60k-row random sample, densities)", fontweight="bold")
    fig.tight_layout()
    save(fig, "eda_02_numeric_by_churn")

    # 3. churn rate by category -----------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    s["churn_rate_by_category"] = {}
    for ax, col in zip(axes, C.CATEGORICAL_RAW):
        rate = train.groupby(col)[C.TARGET].mean().sort_values()
        s["churn_rate_by_category"][col] = rate.round(4).to_dict()
        rate.plot.bar(ax=ax, color=BLUE, width=0.6)
        label_bars(ax, "{:.1%}")
        ax.set_title(col.replace("_", " ").title()); ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
    axes[0].set_ylabel("Churn rate"); axes[0].set_ylim(0, 1.1)
    fig.suptitle("Churn rate by category (training file)", fontweight="bold")
    fig.tight_layout()
    save(fig, "eda_03_churn_rate_by_category")

    # 4. churn rate vs. key numeric features (binned) -------------------------
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharey=True)
    s["churn_rate_by_bin"] = {}
    for ax, col in zip(axes.flat, C.NUMERIC_RAW):
        bins = pd.cut(train[col], 10)
        rate = train.groupby(bins, observed=True)[C.TARGET].mean()
        s["churn_rate_by_bin"][col] = {str(k): round(float(v), 3) for k, v in rate.items()}
        ax.plot([i.mid for i in rate.index], rate.values, marker="o", color=ORANGE, markersize=5)
        ax.set_title(col.replace("_", " ").title()); ax.set_ylim(0, 1.05)
    axes[0, 0].set_ylabel("Churn rate"); axes[1, 0].set_ylabel("Churn rate")
    axes.flat[-1].axis("off")
    fig.suptitle("Churn rate across the range of each numeric feature (10 equal-width bins)",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "eda_04_churn_rate_by_bins")

    # 5. correlation heatmap ---------------------------------------------------
    corr = train[C.NUMERIC_RAW + [C.TARGET]].corr()
    s["corr_with_churn"] = corr[C.TARGET].drop(C.TARGET).round(3).sort_values().to_dict()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=sns.diverging_palette(250, 25, as_cmap=True),
                vmin=-1, vmax=1, center=0, linewidths=1, linecolor="white",
                cbar_kws={"shrink": .8}, ax=ax)
    ax.set_title("Correlation between numeric features and churn (Pearson)")
    ax.grid(False)
    save(fig, "eda_05_correlation")

    # 6. box plots of the strongest signals -----------------------------------
    top = list(corr[C.TARGET].drop(C.TARGET).abs().sort_values(ascending=False).index[:4])
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, col in zip(axes, top):
        sns.boxplot(data=sample, x=C.TARGET, y=col, hue=C.TARGET, palette=CHURN_COLORS,
                    legend=False, ax=ax, width=0.5, fliersize=1)
        ax.set_xticks([0, 1], ["Stayed", "Churned"]); ax.set_xlabel("")
        ax.set_title(col.replace("_", " ").title()); ax.set_ylabel("")
    fig.suptitle("Strongest numeric signals (by |correlation|)", fontweight="bold")
    fig.tight_layout()
    save(fig, "eda_06_boxplots_top_features")

    # 7. training vs testing file: are they the same population? (drift) ------
    drift = {}
    for col in C.NUMERIC_RAW:
        stat, p = ks_2samp(train[col].dropna(), test[col].dropna())
        drift[col] = {"ks_stat": round(float(stat), 3), "p_value": float(p),
                      "train_mean": round(float(train[col].mean()), 2),
                      "test_mean": round(float(test[col].mean()), 2)}
    s["train_vs_test_drift"] = drift
    s["churn_rate_by_category_test"] = {
        col: test.groupby(col)[C.TARGET].mean().round(4).to_dict() for col in C.CATEGORICAL_RAW}
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, col in zip(axes.flat, C.NUMERIC_RAW):
        sns.kdeplot(train[col].sample(min(30_000, len(train)), random_state=1), ax=ax,
                    color=BLUE, label="Training file", bw_adjust=1.2, cut=0)
        sns.kdeplot(test[col].sample(min(30_000, len(test)), random_state=1), ax=ax,
                    color=ORANGE, label="Testing file", bw_adjust=1.2, cut=0)
        ax.set_title(f"{col.replace('_', ' ').title()}  (KS={drift[col]['ks_stat']})")
        ax.set_xlabel(""); ax.set_ylabel("")
    axes.flat[0].legend()
    axes.flat[-1].axis("off")
    fig.suptitle("Training file vs testing file: feature distributions (KS = Kolmogorov-Smirnov "
                 "distance, 0 = identical)", fontweight="bold")
    fig.tight_layout()
    save(fig, "eda_07_train_vs_test_drift")

    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(C.REPORTS_DIR / "eda_summary.json", "w") as f:
        json.dump(s, f, indent=2, default=str)
    return s
