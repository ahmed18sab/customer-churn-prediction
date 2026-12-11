"""Small wrapper around MLflow.

Every experiment run logs: parameters, metrics, plots and (optionally) the model.
If MLflow is not installed the run is still recorded in reports/runs_log.csv,
so the project never crashes because of tracking.
"""
from __future__ import annotations
import contextlib
import json
import time

import pandas as pd

from . import config as C

try:
    import mlflow
    import mlflow.sklearn
    HAS_MLFLOW = True
except ImportError:          # pragma: no cover
    HAS_MLFLOW = False

_LOG_ROWS: list[dict] = []


def setup():
    if HAS_MLFLOW:
        # history file: mlflow.db
        # SQLite store: works on every platform, supports the Model Registry.
        # View it with:  mlflow ui --backend-store-uri sqlite:///mlflow.db
        mlflow.set_tracking_uri(f"sqlite:///{(C.ROOT / 'mlflow.db').as_posix()}")
        mlflow.set_experiment(C.MLFLOW_EXPERIMENT)
    else:
        print("[tracking] MLflow not installed -> logging to reports/runs_log.csv only")


@contextlib.contextmanager
def run(name: str, stage: str, params: dict | None = None):
    """Usage:  with run("LogReg", "baseline", params) as r:  r.metrics.update(...)"""
    rec = _Record(name, stage, params or {})
    ctx = mlflow.start_run(run_name=f"{stage}:{name}") if HAS_MLFLOW else contextlib.nullcontext()
    with ctx:
        if HAS_MLFLOW:
            mlflow.set_tags({"stage": stage, "model": name})
            mlflow.log_params({k: str(v)[:250] for k, v in rec.params.items()})
        start = time.time()
        yield rec
        rec.metrics.setdefault("total_seconds", round(time.time() - start, 2))
        if HAS_MLFLOW:
            mlflow.log_metrics({k: float(v) for k, v in rec.metrics.items()})
            for path in rec.artifacts:
                mlflow.log_artifact(str(path))
            if rec.model is not None:
                _log_model(rec)
    _LOG_ROWS.append({"stage": stage, "model": name, **rec.metrics,
                      "params": json.dumps(rec.params, default=str)})


def _log_model(rec):
    """Log (and register) the model. Never let a logging problem stop the training."""
    # MLflow 3.x saves scikit-learn models with "skops" by default, which rejects our own
    # FeatureEngineer class. cloudpickle accepts it (fine for our own, trusted model).
    base = [dict(name="model"), dict(artifact_path="model")]
    attempts = ([dict(b, serialization_format="cloudpickle", registered_model_name=rec.register_as) for b in base]
                + [dict(b, serialization_format="cloudpickle") for b in base]
                + [dict(b, registered_model_name=rec.register_as) for b in base] + base)
    for kw in attempts:
        try:
            mlflow.sklearn.log_model(rec.model, input_example=rec.input_example, **kw)
            return
        except Exception as e:                      # try the next variant
            last = e
    print(f"[tracking] could not log the model to MLflow: {last}")


class _Record:
    def __init__(self, name, stage, params):
        self.name, self.stage, self.params = name, stage, params
        self.metrics: dict = {}
        self.artifacts: list = []
        self.model = None
        self.input_example = None
        self.register_as = None      # name in the MLflow Model Registry


def save_log():
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(_LOG_ROWS)
    df.to_csv(C.REPORTS_DIR / "runs_log.csv", index=False)
    return df
