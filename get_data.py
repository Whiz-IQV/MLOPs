from sklearn.datasets import load_iris
import pandas as pd
from .utils import DATA_DIR

def main():
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target.rename("target")
    df = pd.concat([X, y], axis=1)
    out = DATA_DIR / "iris.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out} with shape {df.shape}")

if __name__ == "__main__":
    main()
