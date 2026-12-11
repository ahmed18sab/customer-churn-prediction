"""Steps 3-7: all modelling experiments, each one tracked in MLflow.

Stage names (you will see them as the run-name prefix in the MLflow UI):
  baseline         5 models with sensible default settings
  imbalance        same models with class_weight="balanced"
  overfitting      complexity sweeps (tree depth, KNN k) + learning curve
  feature_select   keep only the K most informative features
  pca              compress the features with PCA (95% of variance kept)
  tuning           randomized hyper-parameter search for Gradient Boosting
  final            best model refit, evaluated, saved and registered
"""
from __future__ import annotations
import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score

from . import config as C
from . import tracking as T
from .evaluate import (compute_metrics, scores, plot_confusion, plot_roc, plot_pr,
                       plot_metric_comparison, plot_train_vs_test)
from .features import make_preprocessor, split_xy
from .models import MODEL_SPECS, build_pipeline, train_sample_size
from .plots import BLUE, ORANGE, SERIES, TEXT2, save, label_bars

RS = C.RANDOM_STATE


def stratified_sample(X, y, n, seed=RS):
    if n is None or n >= len(X):
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return Xs, ys


def fit_and_score(name, pipe, X_tr, y_tr, X_te, y_te, stage, params=None,
                  sample=None, cm=False, extra_metrics=None):
    """Fit one pipeline, compute train+test metrics, log to MLflow. Returns (pipe, metrics)."""
    Xf, yf = stratified_sample(X_tr, y_tr, sample)
    with T.run(name, stage, {**(params or {}), "train_rows": len(Xf)}) as r:
        t0 = time.time(); pipe.fit(Xf, yf); fit_s = time.time() - t0
        # training score on (at most) 30k rows of the data it was trained on
        Xtr_eval, ytr_eval = stratified_sample(Xf, yf, 30_000, seed=7)
        r.metrics.update(compute_metrics(ytr_eval, pipe.predict(Xtr_eval), prefix="train_"))
        t0 = time.time(); pred = pipe.predict(X_te); pred_s = time.time() - t0
        r.metrics.update(compute_metrics(y_te, pred, scores(pipe, X_te), prefix="test_"))
        r.metrics["f1_gap_train_minus_test"] = round(r.metrics["train_f1"] - r.metrics["test_f1"], 4)
        r.metrics["fit_seconds"] = round(fit_s, 2)
        r.metrics["predict_seconds"] = round(pred_s, 2)
        r.metrics.update(extra_metrics or {})
        if cm:
            r.artifacts.append(plot_confusion(y_te, pred, f"{name} ({stage})",
                                              f"cm_{stage}_{name}"))
        print(f"  [{stage:>14}] {name:<28} test F1={r.metrics['test_f1']:.4f} "
              f"acc={r.metrics['test_accuracy']:.4f} AUC={r.metrics.get('test_roc_auc', 0):.4f} "
              f"gap={r.metrics['f1_gap_train_minus_test']:+.4f} ({fit_s:.1f}s)")
        return pipe, dict(r.metrics)


def run_all_experiments(train_df: pd.DataFrame, ext_df: pd.DataFrame):
    T.setup()
    X, y = split_xy(train_df)
    X_ext, y_ext = split_xy(ext_df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=C.VALID_SIZE,
                                              stratify=y, random_state=RS)
    print(f"train rows={len(X_tr):,}  held-out test rows={len(X_te):,}  external test rows={len(X_ext):,}")
    results = {"split": {"train_rows": len(X_tr), "test_rows": len(X_te), "external_rows": len(X_ext)}}

    # ------------------------------------------------------------------ baseline
    print("\n== Stage 1: baseline models ==")
    base_rows, curves, fitted = {}, {}, {}
    for name in MODEL_SPECS:
        pipe = build_pipeline(name)
        pipe, m = fit_and_score(name, pipe, X_tr, y_tr, X_te, y_te, "baseline",
                                {"model": name, "settings": "default"},
                                sample=train_sample_size(name), cm=True)
        m.update(compute_metrics(y_ext, pipe.predict(X_ext), scores(pipe, X_ext), prefix="external_"))
        base_rows[name] = m; fitted[name] = pipe
        curves[name] = (y_te, scores(pipe, X_te))
    base = pd.DataFrame(base_rows).T
    base.columns = [c.replace("test_", "") if c.startswith("test_") else c for c in base.columns]
    plot_metric_comparison(base, f"Baseline models: scores on the held-out test set ({len(y_te):,} customers)",
                           "model_01_baseline_comparison")
    plot_roc(curves, "ROC curves: baseline models", "model_02_baseline_roc")
    plot_pr(curves, "Precision-recall curves: baseline models", "model_03_baseline_pr")
    results["baseline"] = base_rows
    fig, ax = plt.subplots(figsize=(8, 3.9))
    sh = pd.DataFrame({"Held-out part of training file": base["f1"],
                       "Separate testing file": [base_rows[n]["external_f1"] for n in base.index]})
    sh.plot.bar(ax=ax, color=[BLUE, ORANGE], width=0.7, edgecolor="white", linewidth=2)
    label_bars(ax, "{:.2f}")
    ax.set_ylim(0, 1.12); ax.set_ylabel("F1"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=0)
    ax.set_title("Distribution shift: same models, two different test sets")
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, "model_04_shift_same_file_vs_external")

    # ------------------------------------------------------------------ class imbalance
    print("\n== Stage 2: class imbalance ==")
    counts = y_tr.value_counts().to_dict()
    results["class_counts_train"] = {int(k): int(v) for k, v in counts.items()}
    imb_rows = {}
    for name, kw in [("LogisticRegression", {}), ("DecisionTree", {"max_depth": 10}),
                     ("SVM", {}), ("GradientBoosting", {})]:
        pipe = build_pipeline(name, class_weight="balanced", **kw)
        _, m = fit_and_score(name, pipe, X_tr, y_tr, X_te, y_te, "imbalance",
                             {"class_weight": "balanced", **kw}, sample=train_sample_size(name))
        imb_rows[name] = m
    results["imbalance"] = imb_rows

    # ------------------------------------------------------------------ over/under-fitting
    print("\n== Stage 3: overfitting / underfitting ==")
    depth_rows = []
    for d in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, None]:
        pipe = build_pipeline("DecisionTree", max_depth=d)
        _, m = fit_and_score(f"DecisionTree_depth={d}", pipe, X_tr, y_tr, X_te, y_te,
                             "overfitting", {"max_depth": d})
        depth_rows.append({"max_depth": d if d else 40, "label": str(d) if d else "None",
                           "train_f1": m["train_f1"], "test_f1": m["test_f1"]})
    depth = pd.DataFrame(depth_rows)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(depth["label"], depth["train_f1"], marker="o", color=BLUE, label="Training data")
    ax.plot(depth["label"], depth["test_f1"], marker="o", color=ORANGE, label="Held-out test data")
    best_i = depth["test_f1"].idxmax()
    ax.axvline(best_i, color="#b3b3b3", ls="--", lw=1)
    ax.annotate(f"best depth = {depth.loc[best_i, 'label']}", (best_i, depth['test_f1'].min()),
                xytext=(5, 0), textcoords="offset points", color=TEXT2, fontsize=9)
    ax.set_xlabel("Decision tree max_depth (None = unlimited)"); ax.set_ylabel("F1")
    ax.set_title("Decision tree: underfitting (left) vs overfitting (right)")
    ax.legend()
    save(fig, "fit_01_tree_depth_curve")
    results["tree_depth_sweep"] = depth_rows

    # KNN: small k = overfit, large k = underfit (on a 20k sample for speed)
    knn_rows = []
    Xs, ys = stratified_sample(X_tr, y_tr, 20_000)
    Xv, yv = stratified_sample(X_te, y_te, 10_000)
    for k in [1, 3, 5, 9, 15, 25, 51, 101]:
        pipe = build_pipeline("KNN", n_neighbors=k).fit(Xs, ys)
        knn_rows.append({"k": k, "train_f1": f1_score(ys, pipe.predict(Xs)),
                         "test_f1": f1_score(yv, pipe.predict(Xv))})
    knn = pd.DataFrame(knn_rows)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(knn["k"].astype(str), knn["train_f1"], marker="o", color=BLUE, label="Training data")
    ax.plot(knn["k"].astype(str), knn["test_f1"], marker="o", color=ORANGE, label="Held-out test data")
    ax.set_xlabel("Number of neighbours k"); ax.set_ylabel("F1")
    ax.set_title("KNN: k=1 memorises the training data (overfits); large k smooths it")
    ax.legend()
    save(fig, "fit_02_knn_k_curve")
    results["knn_k_sweep"] = knn.round(4).to_dict("records")

    # learning curve of gradient boosting: does more data help?
    lc_rows = []
    for n in [2_000, 10_000, 50_000, 150_000, len(X_tr)]:
        Xs, ys = stratified_sample(X_tr, y_tr, n)
        pipe = build_pipeline("GradientBoosting").fit(Xs, ys)
        Xe, ye = stratified_sample(Xs, ys, 30_000, seed=7)
        lc_rows.append({"train_rows": n, "train_f1": f1_score(ye, pipe.predict(Xe)),
                        "test_f1": f1_score(y_te, pipe.predict(X_te))})
    lc = pd.DataFrame(lc_rows)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(lc["train_rows"], lc["train_f1"], marker="o", color=BLUE, label="Training data")
    ax.plot(lc["train_rows"], lc["test_f1"], marker="o", color=ORANGE, label="Held-out test data")
    ax.set_xscale("log"); ax.set_xlabel("Training rows (log scale)"); ax.set_ylabel("F1")
    ax.set_title("Learning curve: Gradient Boosting")
    ax.legend()
    save(fig, "fit_03_learning_curve_gb")
    results["learning_curve"] = lc.round(4).to_dict("records")

    # ------------------------------------------------------------------ feature selection
    print("\n== Stage 4: feature selection ==")
    prep = make_preprocessor(scale=True)
    Xs, ys = stratified_sample(X_tr, y_tr, 30_000)
    Z = prep.fit_transform(Xs)
    names = prep.named_steps["columns"].get_feature_names_out()
    fs = pd.DataFrame({"feature": names,
                       "anova_f": f_classif(Z, ys)[0],
                       "mutual_info": mutual_info_classif(Z, ys, random_state=RS)})
    fs = fs.sort_values("mutual_info", ascending=True)
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(fs) + 1))
    ax.barh(fs["feature"], fs["mutual_info"], color=BLUE, height=0.7)
    ax.set_xlabel("Mutual information with churn (higher = more informative)")
    ax.set_title("Feature ranking (after encoding, 30k-row sample)")
    save(fig, "fs_01_mutual_information")
    results["feature_scores"] = fs.sort_values("mutual_info", ascending=False).round(4).to_dict("records")
    n_feat = len(names)
    fs_rows = []
    for k in [3, 5, 8, 12, n_feat]:
        for name in ["LogisticRegression", "GradientBoosting"]:
            steps = [("select", SelectKBest(f_classif, k=k))]
            pipe = build_pipeline(name, extra_steps=steps)
            _, m = fit_and_score(f"{name}_k={k}", pipe, X_tr, y_tr, X_te, y_te,
                                 "feature_select", {"k_features": k, "of": n_feat, "model": name})
            fs_rows.append({"model": name, "k": k, "test_f1": m["test_f1"], "test_auc": m["test_roc_auc"]})
    fsr = pd.DataFrame(fs_rows)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for color, (name, g) in zip([BLUE, ORANGE], fsr.groupby("model")):
        ax.plot(g["k"].astype(str), g["test_f1"], marker="o", color=color, label=name)
    ax.set_xlabel(f"Number of features kept (SelectKBest, ANOVA F; {n_feat} = all)")
    ax.set_ylabel("Test F1"); ax.set_title("Feature selection: how many features do we need?")
    ax.legend()
    save(fig, "fs_02_k_vs_f1")
    results["feature_selection"] = fs_rows

    # ------------------------------------------------------------------ PCA
    print("\n== Stage 5: PCA ==")
    pca_full = PCA().fit(Z)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(range(1, len(cum) + 1), cum, marker="o", markersize=4, color=BLUE)
    ax.axhline(0.95, color="#b3b3b3", ls="--", lw=1)
    ax.axvline(n95, color="#b3b3b3", ls="--", lw=1)
    ax.annotate(f"{n95} components keep 95% of the variance", (n95, 0.5), xytext=(6, 0),
                textcoords="offset points", color=TEXT2, fontsize=9)
    ax.set_xlabel("Number of principal components"); ax.set_ylabel("Cumulative explained variance")
    ax.set_title(f"PCA on the {n_feat} encoded features"); ax.set_ylim(0, 1.03)
    save(fig, "pca_01_explained_variance")
    pca_rows = []
    for name in ["LogisticRegression", "KNN", "SVM"]:
        pipe = build_pipeline(name, extra_steps=[("pca", PCA(n_components=0.95, random_state=RS))])
        _, m = fit_and_score(f"{name}+PCA", pipe, X_tr, y_tr, X_te, y_te, "pca",
                             {"pca_variance": 0.95, "components": n95, "model": name},
                             sample=train_sample_size(name))
        b = base_rows[name]
        pca_rows.append({"model": name, "f1_without_pca": b["test_f1"], "f1_with_pca": m["test_f1"],
                         "fit_s_without": b["fit_seconds"], "fit_s_with": m["fit_seconds"],
                         "predict_s_without": b["predict_seconds"], "predict_s_with": m["predict_seconds"]})
    results["pca"] = {"n_components_95": n95, "n_features": int(n_feat), "rows": pca_rows}

    # ------------------------------------------------------------------ tuning
    print("\n== Stage 6: hyper-parameter tuning (Gradient Boosting) ==")
    Xs, ys = stratified_sample(X_tr, y_tr, 60_000)
    search = RandomizedSearchCV(
        build_pipeline("GradientBoosting"),
        {"model__learning_rate": [0.03, 0.05, 0.1, 0.2],
         "model__max_iter": [100, 200, 400],
         "model__max_depth": [None, 3, 5, 8],
         "model__min_samples_leaf": [20, 50, 100],
         "model__l2_regularization": [0.0, 0.1, 1.0]},
        n_iter=12, scoring="f1", cv=StratifiedKFold(3, shuffle=True, random_state=RS),
        random_state=RS, n_jobs=-1)
    search.fit(Xs, ys)
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    print("  best params:", best_params, "CV F1=", round(search.best_score_, 4))
    tuned, tuned_m = fit_and_score("GradientBoosting_tuned", build_pipeline("GradientBoosting", **best_params),
                                   X_tr, y_tr, X_te, y_te, "tuning", best_params,
                                   extra_metrics={"cv_f1": round(search.best_score_, 4)})
    results["tuning"] = {"best_params": best_params, "cv_f1": round(search.best_score_, 4),
                         "test": tuned_m}

    # ------------------------------------------------------------------ choose + final model
    print("\n== Stage 7: final model ==")
    candidates = {f"{k} (baseline)": (v["test_f1"], fitted[k]) for k, v in base_rows.items()}
    candidates["GradientBoosting (tuned)"] = (tuned_m["test_f1"], tuned)
    top_f1 = max(v[0] for v in candidates.values())
    near_best = [k for k, v in candidates.items() if v[0] >= top_f1 - 0.001]
    # tie-break: prefer boosting (smooth, well-calibrated probabilities for ranking customers)
    best_name = next((k for k in near_best if "GradientBoosting" in k), max(near_best, key=lambda k: candidates[k][0]))
    final = candidates[best_name][1]
    print("  selected:", best_name)

    with T.run(best_name, "final", {"selected_from": list(candidates)}) as r:
        pred = final.predict(X_te); sc = scores(final, X_te)
        r.metrics.update(compute_metrics(y_te, pred, sc, prefix="test_"))
        pred_ext = final.predict(X_ext); sc_ext = scores(final, X_ext)
        r.metrics.update(compute_metrics(y_ext, pred_ext, sc_ext, prefix="external_"))
        r.artifacts.append(plot_confusion(y_te, pred, f"Final model: held-out test ({len(y_te):,})",
                                          "final_01_confusion_test"))
        r.artifacts.append(plot_confusion(y_ext, pred_ext, f"Final model: external test file ({len(y_ext):,})",
                                          "final_02_confusion_external"))
        r.artifacts.append(plot_roc({"Held-out test (same file)": (y_te, sc),
                                     "External testing file": (y_ext, sc_ext)},
                                    "Final model ROC: same-file test vs external file",
                                    "final_03_roc_test_vs_external"))

        # threshold analysis: trade precision for recall
        thr_rows = []
        if hasattr(final, "predict_proba"):
            p = final.predict_proba(X_te)[:, 1]
            for t in np.round(np.arange(0.1, 0.91, 0.05), 2):
                yp = (p >= t).astype(int)
                thr_rows.append({"threshold": float(t), "precision": precision_score(y_te, yp, zero_division=0),
                                 "recall": recall_score(y_te, yp), "f1": f1_score(y_te, yp)})
            thr = pd.DataFrame(thr_rows)
            fig, ax = plt.subplots(figsize=(7.5, 4))
            for col, color in [("precision", BLUE), ("recall", ORANGE), ("f1", SERIES[2])]:
                ax.plot(thr["threshold"], thr[col], color=color, label=col.title())
            ax.axvline(0.5, color="#b3b3b3", ls="--", lw=1)
            ax.set_xlabel("Decision threshold (predict churn if probability >= threshold)")
            ax.set_ylabel("Score"); ax.set_title("Final model: choosing the decision threshold")
            ax.legend()
            r.artifacts.append(save(fig, "final_04_threshold"))

        # interpretability: permutation importance on raw columns
        Xi, yi = stratified_sample(X_te, y_te, 20_000)
        pi = permutation_importance(final, Xi, yi, scoring="f1", n_repeats=5, random_state=RS, n_jobs=-1)
        imp = pd.Series(pi.importances_mean, index=Xi.columns).sort_values()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(imp.index, imp.values, color=BLUE, height=0.65,
                xerr=pd.Series(pi.importances_std, index=Xi.columns)[imp.index], ecolor="#b3b3b3")
        ax.set_xlabel("Drop in F1 when the column is shuffled")
        ax.set_title("Which inputs drive the final model? (permutation importance)")
        r.artifacts.append(save(fig, "final_05_permutation_importance"))

        top4 = list(imp.sort_values(ascending=False).index[:4])
        num_top = [c for c in top4 if c in C.NUMERIC_RAW][:4]
        if num_top:
            fig, axes = plt.subplots(1, len(num_top), figsize=(3.6 * len(num_top), 3.4), sharey=True)
            PartialDependenceDisplay.from_estimator(final, X_te.sample(5000, random_state=RS), num_top,
                                                    ax=np.atleast_1d(axes), line_kw={"color": ORANGE})
            fig.suptitle("How churn probability changes with each top feature (partial dependence)",
                         fontweight="bold")
            fig.tight_layout()
            r.artifacts.append(save(fig, "final_06_partial_dependence"))

        r.model = final
        r.input_example = X_te.head(3)
        r.register_as = "churn-classifier"
        results["final"] = {"name": best_name, "metrics": dict(r.metrics),
                            "threshold_table": [{k: round(v, 4) for k, v in d.items()} for d in thr_rows],
                            "permutation_importance": imp.sort_values(ascending=False).round(4).to_dict()}

    # Logistic regression coefficients = an easy-to-explain view of the drivers
    lr = fitted["LogisticRegression"]
    coef = pd.Series(lr.named_steps["model"].coef_[0],
                     index=lr.named_steps["prep"].named_steps["columns"].get_feature_names_out()).sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(coef) + 1))
    ax.barh(coef.index, coef.values, color=[ORANGE if v > 0 else BLUE for v in coef.values], height=0.7)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_xlabel("Coefficient (orange = raises churn risk, blue = lowers it)")
    ax.set_title("Logistic regression: direction of each factor (scaled features)")
    save(fig, "final_07_logreg_coefficients")
    results["logreg_coefficients"] = coef.round(4).to_dict()

    # save the final model (one file: preprocessing + model)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, C.MODELS_DIR / "final_model.joblib")
    with open(C.MODELS_DIR / "final_model_info.json", "w") as f:
        json.dump({"name": best_name, "features_expected": list(X.columns),
                   "metrics": results["final"]["metrics"]}, f, indent=2)

    log = T.save_log()
    with open(C.REPORTS_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    return results, log
