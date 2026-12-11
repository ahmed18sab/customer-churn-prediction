# Model Comparison Report

Setup: 440,832 cleaned training rows split 80/20 (stratified): 352,665 to train, **88,167 held-out**. A second, separate file (64,374 rows) is used as an external test. Metrics are for the positive class (churn = 1). All numbers come from `reports/results.json` and `reports/runs_log.csv`.

## 1. Baseline: five models, default settings

Held-out part of the training file (88,167 customers):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9261 | 0.9548 | 0.9130 | 0.9334 | 0.9753 |
| Decision Tree | 0.9999 | 0.9999 | 0.9999 | 0.9999 | 0.9999 |
| KNN (k=15, 50k-row sample) | 0.9165 | 0.9923 | 0.8595 | 0.9211 | 0.9859 |
| SVM (RBF, 15k-row sample) | 0.9659 | 0.9902 | 0.9494 | 0.9693 | 0.9950 |
| **Gradient Boosting** | **0.9999** | **1.0000** | **0.9998** | **0.9999** | **1.0000** |

Figures: `model_01_baseline_comparison.png`, `model_02_baseline_roc.png`, `model_03_baseline_pr.png`, confusion matrices `cm_baseline_*.png`.

- Tree-based models win because the data contains sharp thresholds (age 50, support calls 5, payment delay 20, spend 500) that trees split on exactly; Logistic Regression can only draw straight lines, KNN and SVM blur the thresholds.
- KNN has the highest precision but the lowest recall: it misses about 14% of churners.
- Scaling was applied for Logistic Regression, KNN and SVM (they depend on feature units); not for trees and boosting (they do not).
- KNN and SVM were trained on samples because they are slow on 350k rows (KNN prediction compares each customer with all training points; SVM training grows roughly with n squared).

## 2. Class imbalance

Churn ratio is 1.31 to 1 (mild). Retrained with `class_weight="balanced"` (held-out F1):

| Model | Normal | Balanced |
|---|---|---|
| Logistic Regression | 0.9334 | 0.9319 |
| Decision Tree (depth 10) | n/a | 0.9982 |
| SVM | 0.9693 | 0.9676 |
| Gradient Boosting | 0.9999 | 1.0000 |

No meaningful gain: the classes are balanced enough, so we keep default weights.

## 3. Overfitting and underfitting

- **Decision tree depth** (`fit_01_tree_depth_curve.png`): depth 1 gives F1 0.722 on both train and test (**underfitting**: too simple). F1 rises to 0.9999 at depth 15. Train and test F1 stay within 0.001 at every depth, so there is **no overfitting**: the rules are exact, so a deeper tree simply learns them.
- **KNN k** (`fit_02_knn_k_curve.png`): k=1 has train F1 1.000 but test 0.907 (memorising = **overfitting**). Test F1 peaks near k=5 (0.918). At k=101 train 0.890 / test 0.886 (**underfitting**, too smooth).
- **Learning curve, Gradient Boosting** (`fit_03_learning_curve_gb.png`): with 2,000 rows test F1 is 0.984, with 10,000 rows 0.999, from 50,000 rows it is flat at 0.9997 to 0.9999. More data no longer helps.
- Train-minus-test F1 gap for the final model: 0.0001.

## 4. Feature selection

Ranking by mutual information (`fs_01_mutual_information.png`): total_spend (0.42), support_calls (0.25), support_calls_per_month (0.18, engineered), contract_length_Monthly (0.13), age (0.13), payment_delay (0.12). Three engineered features (support_calls_per_month, usage_per_spend, avg_monthly_spend) are in the top 8, so the feature engineering added information.

Test F1 when keeping only the K best features (`fs_02_k_vs_f1.png`; SelectKBest with ANOVA F; 29 features in total):

| K | Gradient Boosting | Logistic Regression |
|---|---|---|
| 3 | 0.9257 | 0.8883 |
| 5 | 0.9578 | 0.8981 |
| 8 | 0.9891 | 0.9215 |
| 12 | 0.9902 | 0.9217 |
| 29 (all) | 0.9999 | 0.9334 |

Dropping features always lowers accuracy here, because the churn rules use several columns at once (support calls, payment delay, age, spend, contract), so removing any of them removes part of the rule. Using 12 of 29 features keeps 99% F1, which is a reasonable choice if a simpler model is wanted.

## 5. PCA

18 of 29 components keep 95% of the variance (`pca_01_explained_variance.png`). Results:

| Model | F1 without PCA | F1 with PCA | Fit time (s) |
|---|---|---|---|
| Logistic Regression | 0.9334 | 0.9257 | 1.87 to 1.30 |
| KNN | 0.9211 | 0.9201 | 0.15 to 0.13 |
| SVM | 0.9693 | 0.9656 | 1.34 to 1.09 |

PCA costs a little accuracy and saves little time. It also makes the model harder to explain (components mix features), so we do not use PCA in the final model. It is applied only to the models where it makes sense (distance-based and linear), not to trees.

## 6. Tuning and final model

Randomized search (12 combinations, 3-fold CV, 60k rows, scoring F1) for Gradient Boosting: best `learning_rate=0.2, max_iter=200, max_depth=5, min_samples_leaf=100, l2_regularization=0.1`; CV F1 0.9997, held-out F1 0.9999, the same as the default model. Tuning adds nothing because the default is already at the ceiling.

**Selected: Gradient Boosting (defaults).** Decision Tree ties on F1 (0.9999), but a fully grown tree outputs only 0 or 1 as probability, which is useless for ranking customers; boosting gives smooth probabilities. Probability thresholds from 0.1 to 0.9 all give F1 of 0.9998 to 0.9999 (`final_04_threshold.png`).

Drivers (permutation importance, drop in F1 when a column is shuffled; `final_05_permutation_importance.png`): support_calls 0.156, age 0.108, total_spend 0.102, contract_length 0.081, payment_delay 0.076, last_interaction 0.057, gender 0.056, tenure 0.029, usage_frequency 0.020, subscription_type 0.008. Logistic Regression coefficients: `final_07_logreg_coefficients.png`; partial dependence: `final_06_partial_dependence.png`.

## 7. Distribution shift: the separate testing file

Same models, evaluated on the 64,374-row testing file:

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.552 | 0.677 | 0.657 |
| Decision Tree | 0.503 | 0.656 | 0.528 |
| KNN | 0.578 | 0.685 | 0.670 |
| SVM | 0.533 | 0.669 | 0.677 |
| Gradient Boosting (final) | 0.503 | 0.656 | 0.685 |

(`model_04_shift_same_file_vs_external.png`, `final_02_confusion_external.png`, `final_03_roc_test_vs_external.png`.)

Why: the models predict churn for almost everyone on this file (final model recall 0.999, precision 0.488), because the strict rules they learned (for example "Monthly means churn") do not hold there. We checked that the testing file itself is learnable: Gradient Boosting reaches cross-validated AUC 1.0 when trained **on** it. So the two files simply follow different rules.

Meaning for the business: a churn model is only as good as the match between its training data and the customers it will score. We would (a) monitor feature drift, (b) retrain on recent data, (c) measure performance on a time-based hold-out, not only a random split.

## 8. Conclusions

1. Gradient Boosting is the final model: best held-out scores, smooth probabilities.
2. The drivers are support calls, payment delay, age, spend and contract type, consistent between EDA, feature ranking, and permutation importance.
3. Near-perfect held-out scores come from a synthetic, rule-based training file, not from a miracle model. The honest estimate of real-world performance is the external-file result, which shows how fragile such models are under shift.
