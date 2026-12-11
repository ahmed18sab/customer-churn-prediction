"""Scoring script for the Azure ML managed online endpoint.

Azure calls init() once when the container starts, then run() for every request.

Request body (JSON):
{"data": [{"Age": 30, "Gender": "Female", "Tenure": 39, "Usage Frequency": 14,
           "Support Calls": 5, "Payment Delay": 18, "Subscription Type": "Standard",
           "Contract Length": "Annual", "Total Spend": 932, "Last Interaction": 17}]}

Response: [{"churn_probability": 0.97, "churn_prediction": 1, "risk_tier": "High"}]
"""
import json
import os
import sys

import joblib
import pandas as pd

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]   # find "src" in Azure package or in the project
from src.data_prep import to_snake                                   # noqa: E402
from src import config as C                                          # noqa: E402

model = None


def init():
    global model
    model_dir = os.getenv("AZUREML_MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "models"))
    path = None
    for root, _, files in os.walk(model_dir):
        if "final_model.joblib" in files:
            path = os.path.join(root, "final_model.joblib")
    model = joblib.load(path)


def run(raw_data):
    try:
        rows = json.loads(raw_data)["data"]
        X = pd.DataFrame(rows)
        X.columns = [to_snake(c) for c in X.columns]
        X = X.drop(columns=[C.ID_COL, C.TARGET], errors="ignore")
        for col in C.CATEGORICAL_RAW:
            X[col] = X[col].astype("string").str.strip().str.title()
        for col in C.NUMERIC_RAW:
            X[col] = pd.to_numeric(X[col], errors="coerce")
        proba = model.predict_proba(X)[:, 1]
        tiers = pd.cut(proba, [-0.01, 0.4, 0.7, 1.0], labels=["Low", "Medium", "High"])
        return [{"churn_probability": round(float(p), 4), "churn_prediction": int(p >= 0.5),
                 "risk_tier": str(t)} for p, t in zip(proba, tiers)]
    except Exception as e:          # return the error instead of crashing the container
        return {"error": str(e)}
