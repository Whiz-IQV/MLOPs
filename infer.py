import os
import pickle
from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient
from .utils import ARTIFACTS_DIR, MLRUNS_DIR

_model_cache = None

def load_model():
    global _model_cache
    if _model_cache is not None:
        return _model_cache

    use_mlflow = os.getenv("USE_MLFLOW", "false").lower() == "true"
    if use_mlflow:
        mlflow.set_tracking_uri(MLRUNS_DIR.as_uri())
        client = MlflowClient()
        try:
            vers = client.search_model_versions("name='iris-classifier'")
            latest = sorted(vers, key=lambda v: int(v.version))[-1]
            model_uri = f"models:/iris-classifier/{latest.version}"
            _model_cache = mlflow.pyfunc.load_model(model_uri)
            return _model_cache
        except Exception:
            pass

    with open(ARTIFACTS_DIR / "best_model.pkl", "rb") as f:
        _model_cache = pickle.load(f)
    return _model_cache

def predict_one(features):
    import numpy as np
    model = load_model()
    X = np.array(features, dtype=float).reshape(1, -1)
    pred = model.predict(X)[0]
    return int(pred)
