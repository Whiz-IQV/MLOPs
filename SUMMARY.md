# Assignment Summary (Iris MLOps)

## Architecture
1. **Data**: `src/get_data.py` loads Iris → `data/raw/iris.csv`.
2. **Training**: `src/train.py` trains LogisticRegression and RandomForest, tracks metrics in MLflow, saves best model to `artifacts/best_model.pkl`, and registers in MLflow registry (file-based).
3. **Serving**: FastAPI app `api/main.py` exposes `/predict` (JSON), logs each request to SQLite (`artifacts/requests.db`), and publishes Prometheus metrics at `/metrics`.
4. **Packaging**: Dockerfile builds a container with the service.
5. **CI/CD**: GitHub Actions workflow runs tests and pushes image to Docker Hub on every push to `main`.

## How to reproduce
```bash
python -m src.get_data
python -m src.train
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## Decisions
- Kept dataset as Iris for simplicity; DVC optional.
- File-based MLflow for zero external deps.
- Saved a pickle copy for lightweight API boot.

## Monitoring
- Request counter + latency histogram via Prometheus client.
- Optional: scrape `/metrics` in Prometheus and chart in Grafana.

## Next steps
- Add DVC for dataset tracking (if required).
- Add scheduled retraining (e.g., GitHub Action cron).
