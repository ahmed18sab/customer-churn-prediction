# Code Tour (English)

Open the project in VS Code (File → Open Folder → the `Churn_Project` folder that contains `run_all.py`). Use **Ctrl + P** to open any file by name and **Ctrl + F** to search inside a file.

**Big picture:** `run_all.py` calls the other files in order:
`data_prep` (cleaning) → `eda` (charts) → `train` (all experiments and the comparison) → saves the final model.
The other files (`features`, `models`, `evaluate`, `tracking`, `plots`, `config`) are tools that `train.py` uses.

---

## 1) `src/config.py`: settings in one place
```python
RANDOM_STATE = 42
VALID_SIZE = 0.20
KNN_TRAIN_SAMPLE = 50_000
SVM_TRAIN_SAMPLE = 15_000
```
- `RANDOM_STATE = 42`: a fixed number so results repeat exactly every run.
- `VALID_SIZE = 0.20`: 20% of the training file is hidden for testing.
- `KNN_TRAIN_SAMPLE` and `SVM_TRAIN_SAMPLE`: KNN and SVM are slow on 350,000 rows, so they train on a random sample. (Say this openly in the presentation.)
- It also holds the column names and folder paths.

## 2) `src/data_prep.py`: cleaning
The function `clean(df)` does, in order:
1. Renames columns (`Usage Frequency` → `usage_frequency`).
2. Drops completely empty rows (there is one in the training file).
3. Drops rows with no Churn value (we cannot learn from them).
4. Drops duplicates.
5. Tidies text (spaces, upper/lower case).
6. Converts columns to numbers; impossible values (for example age under 10) become NaN.
7. Drops `customer_id`, because it is only a label for the customer.

It also returns a log with the number of rows removed (this is what ends up in `eda_summary.json`).

## 3) `src/eda.py`: exploration
Draws 7 charts with Matplotlib and Seaborn: churn share, distributions, churn rate per category, correlation, boxplots, and training file vs testing file.
The function `run_eda` saves them in `reports/figures/eda_*.png`.

## 4) `src/features.py`: new features and the pipeline
**A) New columns** (class `FeatureEngineer`):
```python
X["avg_monthly_spend"]       = X["total_spend"] / tenure
X["support_calls_per_month"] = X["support_calls"] / tenure
X["usage_per_spend"]         = X["usage_frequency"] / spend * 100
X["engagement_score"]        = X["usage_frequency"] / (X["last_interaction"] + 1)
```
plus `tenure_group` and `age_group` (numbers cut into groups with `pd.cut`).
**Why?** Ratios often say more than raw numbers.

**B) The pipeline** (function `make_preprocessor`):
- Numbers: `SimpleImputer(strategy="median")` fills gaps with the median, then `StandardScaler()` puts them on one scale (when `scale=True`).
- Categories: fill gaps with the most frequent value, then `OneHotEncoder(handle_unknown="ignore")` turns text into 0/1 columns.
- `ColumnTransformer` applies each group of steps to its own columns, and `Pipeline` chains everything.

**Why a pipeline?** (1) The scaler learns only from the training data, so there is no data leakage. (2) The same steps run when the model is used for real.

## 5) `src/models.py`: the five models
A short file with the dictionary `MODEL_SPECS`:
```python
"LogisticRegression": LogisticRegression(max_iter=2000, ...)
"DecisionTree":       DecisionTreeClassifier(...)
"KNN":                KNeighborsClassifier(n_neighbors=15, ...)
"SVM":                SVC(kernel="rbf", ...)
"GradientBoosting":   HistGradientBoostingClassifier(...)
```
- `needs_scaling=True` for models affected by the size of numbers (Logistic, KNN, SVM), `False` for the tree and boosting.
- `build_pipeline(name)` assembles: [preprocessing] → [model].
- **Gradient Boosting** here is `HistGradientBoostingClassifier`, scikit-learn's fast version (same idea as XGBoost).

## 6) `src/evaluate.py`: the metrics
```python
accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
```
`compute_metrics(y_true, y_pred, y_score, prefix)` computes the five and returns them in a dictionary.
The `prefix` (`"train_"`, `"test_"` or `"external_"`) is what separates the column names in the log.
The file also holds the plotting functions: confusion matrix, ROC and precision-recall.

## 7) `src/train.py`: the heart of the project
**Function `fit_and_score`** (find it with Ctrl+F). For every experiment it:
1. Trains the pipeline (`pipe.fit`).
2. Computes metrics on the **training data** (`train_`) and on the **hidden part** (`test_`).
3. Computes `f1_gap_train_minus_test` (the overfitting signal).
4. Logs everything to MLflow.

**Function `run_all_experiments`** first splits the data:
```python
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=C.VALID_SIZE,
                                          stratify=y, random_state=RS)
```
`stratify=y` means both parts keep the same churn percentage. Then 7 stages (search for `== Stage`):

| Stage | What it does | Key code |
|---|---|---|
| 1 baseline | Trains the five models with default settings and compares them | `for name in MODEL_SPECS:` then `fit_and_score(...)` |
| 2 imbalance | Same models with `class_weight="balanced"` | `build_pipeline(name, class_weight="balanced")` |
| 3 overfitting | Varies tree depth, KNN neighbours and data size | `for d in [1, 2, 3, ... None]` and `for k in [1, 3, 5, ...]` |
| 4 feature selection | Keeps the best K columns | `SelectKBest(f_classif, k=k)` |
| 5 PCA | Compresses columns, keeping 95% of the information | `PCA(n_components=0.95)` |
| 6 tuning | Tries settings for Gradient Boosting | `RandomizedSearchCV(n_iter=12, cv=3, scoring="f1")` |
| 7 final | Picks the best model and saves it | `joblib.dump(final, ".../final_model.joblib")` |

**Choosing the final model:** the highest F1 on the hidden part wins. If models tie (difference below 0.001), I prefer Gradient Boosting because it gives smooth probabilities for ranking customers. After the choice, the model is tested on the **separate file** (`external_`), which is never used for any selection.

Stage 7 also runs `permutation_importance`, which shows the most important columns.

## 8) `src/tracking.py`: MLflow
The function `run(name, stage, params)` opens an MLflow run, and inside it:
- `mlflow.log_params(...)`: the settings.
- `mlflow.log_metrics(...)`: the results.
- `mlflow.log_artifact(...)`: the charts.
- `_log_model(...)`: saves the model and registers it as `churn-classifier`.

It also saves everything to `reports/runs_log.csv`.

## 9) Other files
- `predict.py`: loads the model and gives each customer a churn probability and a tier (High/Medium/Low).
- `azure/score.py`: the endpoint script (`init` loads the model, `run` answers each request).
- `azure/deploy_azureml.py`: publishes the model on Azure (not tested yet).
- `log_final_model.py`: registers the saved model in MLflow without retraining.

---

## A 3-minute code demo
1. Open `run_all.py`: "This is the main file. It runs the steps in order."
2. Open `src/models.py`: "These are the five models, and whether each one needs scaling."
3. Open `src/train.py` and search `Stage 1`: "This loop trains the five models and compares them. It calls `fit_and_score`, which computes the metrics and logs to MLflow."
4. Open `reports/figures/model_01_baseline_comparison.png`: "And this is the result of the comparison."
5. Show MLflow on screen: "And this is the history of all the experiments."

## If the instructor asks
- **"Where is overfitting checked?"** → `train.py`, Stage 3, and the chart `fit_01_tree_depth_curve.png`.
- **"Where is class imbalance handled?"** → Stage 2, and the churn percentages in `EDA_Report.md`.
- **"Where are scaling and encoding?"** → `features.py`, function `make_preprocessor`.
- **"Where is the feature engineering?"** → `features.py`, class `FeatureEngineer`.
- **"How do you validate your results?"** → the hidden part (`test_`) and the separate file (`external_`).
- **"Where is the final model?"** → `models/final_model.joblib`, and the Models tab in MLflow.
