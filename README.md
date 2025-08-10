# Iris MLOps (Assignment Template)

End‑to‑end MLOps pipeline for the **Iris** dataset.

**Features**
- Data load & preprocess (`src/get_data.py`)
- Train 2 models (LogReg, RandomForest) with **MLflow** tracking (`src/train.py`)
- Save **best model** to `artifacts/best_model.pkl`
- **FastAPI** service with `/predict`, SQLite logging, Prometheus `/metrics`
- **Dockerfile** and **GitHub Actions** for CI/CD (build & push to Docker Hub)

## Quickstart (Local)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Prepare data
python -m src.get_data

# 2) Train and pick best model (creates artifacts/best_model.pkl)
python -m src.train

# 3) Run API
uvicorn api.main:app --reload
# POST http://127.0.0.1:8000/predict
```

## Docker
```bash
docker build -t iris-mlops .
docker run -p 8000:8000 iris-mlops
```

## CI/CD (GitHub Actions)
1. Push this repo to GitHub (default branch: `main`).
2. Add repo secrets:
   - `DOCKERHUB_USERNAME`
   - `DOCKERHUB_TOKEN` (Docker Hub access token)
3. On push, CI will build and push image `DOCKERHUB_USERNAME/iris-mlops:latest`.

## Notes
- Put your trained model at `artifacts/best_model.pkl` before building the Docker image.
- MLflow runs are stored in `./mlruns` (ignored by git).
