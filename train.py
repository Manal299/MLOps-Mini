import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42
MODEL_DIR = Path("models"); MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "model.joblib"
META_PATH  = MODEL_DIR / "meta.json"
SAMPLE_REQ = Path("sample-request.json")

def load_data():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    return X, y, list(X.columns)

def evaluate(y_true, y_proba, threshold=0.5):
    pr_auc = average_precision_score(y_true, y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    f1 = f1_score(y_true, y_pred)
    return {"pr_auc": pr_auc, "f1": f1}

def main():
    X, y, feature_names = load_data()
    Xtr, Xval, ytr, yval = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=RANDOM_STATE))
    ]).fit(Xtr, ytr)
    base_metrics = evaluate(yval, baseline.predict_proba(Xval)[:, 1])

    rf = RandomForestClassifier(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(Xtr, ytr)
    rf_metrics = evaluate(yval, rf.predict_proba(Xval)[:, 1])

    best_model, metrics, name = (rf, rf_metrics, "RandomForest")
    if base_metrics["pr_auc"] > rf_metrics["pr_auc"]:
        best_model, metrics, name = (baseline, base_metrics, "LogisticRegression")

    joblib.dump(best_model, MODEL_PATH)
    META_PATH.write_text(json.dumps({
        "model_name": name,
        "metrics": metrics,
        "random_state": RANDOM_STATE,
        "feature_names": feature_names
    }, indent=2))

    SAMPLE_REQ.write_text(json.dumps({"features": X.iloc[0].tolist()}, indent=2))
    print("Saved:", MODEL_PATH, "| Best:", name, "| Metrics:", metrics)

if __name__ == "__main__":
    main()