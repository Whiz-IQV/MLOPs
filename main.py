import time
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel, Field, conlist
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
from sqlalchemy import create_engine, text
from pathlib import Path

from src.infer import predict_one
from src.utils import ARTIFACTS_DIR

app = FastAPI(title="Iris MLOps API", version="1.0")

# Prometheus
REQS = Counter("inference_requests_total", "Total prediction requests")
LAT = Histogram("inference_latency_seconds", "Prediction latency")

# SQLite
DB_PATH = ARTIFACTS_DIR / "requests.db"
engine = create_engine(f"sqlite:///{DB_PATH}", echo=False, future=True)
with engine.begin() as conn:
    conn.execute(text("""        CREATE TABLE IF NOT EXISTS requests_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL,
            sepal_length REAL,
            sepal_width REAL,
            petal_length REAL,
            petal_width REAL,
            pred INT
        );
    """))

class IrisFeatures(BaseModel):
    features: conlist(float, min_length=4, max_length=4) = Field(..., description="sepal_len, sepal_wid, petal_len, petal_wid")

@app.get("/")
def root():
    return {"status": "ok", "hint": "POST /predict"}

@app.post("/predict")
def predict(payload: IrisFeatures):
    REQS.inc()
    start = time.time()
    pred = predict_one(payload.features)
    LAT.observe(time.time() - start)

    with engine.begin() as conn:
        conn.execute(
            text("INSERT INTO requests_log (ts,sepal_length,sepal_width,petal_length,petal_width,pred) VALUES (:ts,:a,:b,:c,:d,:p)"),
            {"ts": time.time(), "a": float(payload.features[0]), "b": float(payload.features[1]),
             "c": float(payload.features[2]), "d": float(payload.features[3]), "p": pred}
        )
    return {"prediction": pred}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
