"""The five required models, each wrapped in a full pipeline:
    raw dataframe -> feature engineering -> impute/scale/encode -> [optional step] -> model
"""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .features import make_preprocessor

# needs_scaling: distance / margin / gradient-based models are sensitive to units
MODEL_SPECS = {
    "LogisticRegression": dict(
        needs_scaling=True,
        make=lambda **kw: LogisticRegression(max_iter=2000, random_state=C.RANDOM_STATE, **kw)),
    "DecisionTree": dict(
        needs_scaling=False,
        make=lambda **kw: DecisionTreeClassifier(random_state=C.RANDOM_STATE, **kw)),
    "KNN": dict(
        needs_scaling=True, sample=C.KNN_TRAIN_SAMPLE,
        make=lambda **kw: KNeighborsClassifier(n_jobs=-1, **{"n_neighbors": 15, **kw})),
    "SVM": dict(
        needs_scaling=True, sample=C.SVM_TRAIN_SAMPLE,
        make=lambda **kw: SVC(kernel="rbf", probability=False, random_state=C.RANDOM_STATE, **kw)),
    # HistGradientBoosting = scikit-learn's fast Gradient Boosting (same idea as
    # LightGBM/XGBoost: many small trees, each one fixes the errors of the previous ones)
    "GradientBoosting": dict(
        needs_scaling=False,
        make=lambda **kw: HistGradientBoostingClassifier(random_state=C.RANDOM_STATE, **kw)),
}


def build_pipeline(name: str, extra_steps=None, **model_params) -> Pipeline:
    spec = MODEL_SPECS[name]
    steps = [("prep", make_preprocessor(scale=spec["needs_scaling"]))]
    steps += list(extra_steps or [])
    steps.append(("model", spec["make"](**model_params)))
    return Pipeline(steps)


def train_sample_size(name: str):
    return MODEL_SPECS[name].get("sample")
