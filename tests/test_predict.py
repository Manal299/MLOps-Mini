import os, numpy as np
import train
from serve import load_assets

def test_probability_range():
    # ensure trained assets exist
    if not os.path.exists("models/model.joblib"):
        train.main()
    model, meta = load_assets()
    n = len(meta["feature_names"])
    proba = float(model.predict_proba(np.zeros((1, n)))[0, 1])
    assert 0.0 <= proba <= 1.0