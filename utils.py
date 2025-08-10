from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"

for p in (DATA_DIR, ARTIFACTS_DIR, MLRUNS_DIR):
    p.mkdir(parents=True, exist_ok=True)
