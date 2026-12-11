"""Central settings for the whole project (paths, column names, sizes).

Change values here instead of editing the other files.
"""
from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

TRAIN_FILE = "customer_churn_dataset-training-master.csv"
TEST_FILE = "customer_churn_dataset-testing-master.csv"

# ---------- Reproducibility ----------
RANDOM_STATE = 42
VALID_SIZE = 0.20          # 20% of the training file is held out as our test set

# ---------- Columns (after renaming to snake_case) ----------
ID_COL = "customer_id"
TARGET = "churn"
NUMERIC_RAW = ["age", "tenure", "usage_frequency", "support_calls",
               "payment_delay", "total_spend", "last_interaction"]
CATEGORICAL_RAW = ["gender", "subscription_type", "contract_length"]

# Features created by features.py
ENGINEERED_NUMERIC = ["avg_monthly_spend", "support_calls_per_month",
                      "usage_per_spend", "engagement_score"]
ENGINEERED_CATEGORICAL = ["tenure_group", "age_group"]

NUMERIC_FEATURES = NUMERIC_RAW + ENGINEERED_NUMERIC
CATEGORICAL_FEATURES = CATEGORICAL_RAW + ENGINEERED_CATEGORICAL

# ---------- Training sizes ----------
# KNN and SVM get slow on big data (KNN compares every test point with every
# training point; kernel SVM training grows roughly with n^2), so they are
# trained on a random stratified sample. The other models use all the data.
KNN_TRAIN_SAMPLE = 50_000
SVM_TRAIN_SAMPLE = 15_000

# ---------- MLflow ----------
MLFLOW_EXPERIMENT = "customer-churn-505k"
