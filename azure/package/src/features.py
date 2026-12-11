"""Step 2: feature engineering + preprocessing pipeline.

Everything is wrapped in a scikit-learn Pipeline, so the SAME steps run
during training, evaluation and in production (Azure endpoint).
That prevents "training/serving skew" and data leakage (the imputer and
scaler learn their numbers from the training data only).

Engineered customer-behaviour features:
  avg_monthly_spend       = total_spend / tenure        (value of the customer per month)
  support_calls_per_month = support_calls / tenure      (how often they complain)
  usage_per_spend         = usage_frequency / total_spend * 100  (usage you get per $)
  engagement_score        = usage_frequency / (last_interaction + 1)
                            (uses the product a lot AND contacted recently = engaged)
  tenure_group            = 0-12, 13-24, 25-36, 37-48, 49+ months
  age_group               = 18-29, 30-39, 40-49, 50-59, 60+
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds the behaviour features. Stateless, so fit() does nothing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        tenure = X["tenure"].replace(0, np.nan)
        spend = X["total_spend"].replace(0, np.nan)
        X["avg_monthly_spend"] = X["total_spend"] / tenure
        X["support_calls_per_month"] = X["support_calls"] / tenure
        X["usage_per_spend"] = X["usage_frequency"] / spend * 100
        X["engagement_score"] = X["usage_frequency"] / (X["last_interaction"] + 1)
        X["tenure_group"] = pd.cut(X["tenure"], [0, 12, 24, 36, 48, np.inf],
                                   labels=["0-12", "13-24", "25-36", "37-48", "49+"]).astype(str)
        X["age_group"] = pd.cut(X["age"], [0, 29, 39, 49, 59, np.inf],
                                labels=["18-29", "30-39", "40-49", "50-59", "60+"]).astype(str)
        for col in C.CATEGORICAL_FEATURES:            # make categories plain python strings
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
        X = X.replace({"nan": np.nan})
        return X[C.NUMERIC_FEATURES + C.CATEGORICAL_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(C.NUMERIC_FEATURES + C.CATEGORICAL_FEATURES)


def make_preprocessor(scale: bool = True) -> Pipeline:
    """Feature engineering -> impute -> (scale) numbers, one-hot encode categories.

    scale=False is used for tree models: trees split on thresholds, so
    the units of a feature do not matter. Distance/gradient models (KNN,
    SVM, Logistic Regression) need scaling.
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    numeric = Pipeline(num_steps)
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("num", numeric, C.NUMERIC_FEATURES),
        ("cat", categorical, C.CATEGORICAL_FEATURES),
    ], verbose_feature_names_out=False)
    return Pipeline([("engineer", FeatureEngineer()), ("columns", columns)])


def split_xy(df: pd.DataFrame):
    return df.drop(columns=[C.TARGET]), df[C.TARGET]
