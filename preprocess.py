import pandas as pd
from pathlib import Path
from .utils import DATA_DIR

FEATURES = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
TARGET = "target"

def load_data(csv_path: Path|None=None):
    csv_path = csv_path or (DATA_DIR / "iris.csv")
    df = pd.read_csv(csv_path)
    X = df[FEATURES]
    y = df[TARGET]
    return X, y
