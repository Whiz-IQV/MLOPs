import pickle
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from .preprocess import load_data
from .utils import ARTIFACTS_DIR, MLRUNS_DIR

EXPERIMENT_NAME = "iris-mlops"

def train_and_log(model_name, model_obj, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=model_name):
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model_obj)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_macro", f1)
        mlflow.sklearn.log_model(pipe, artifact_path="model")
        return {"name": model_name, "pipeline": pipe, "metrics": {"accuracy": acc, "f1_macro": f1}}

def main():
    mlflow.set_tracking_uri(MLRUNS_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)

    X, y = load_data(None)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    results = []
    results.append(train_and_log("LogReg", LogisticRegression(max_iter=500), Xtr, Xte, ytr, yte))
    results.append(train_and_log("RandomForest", RandomForestClassifier(n_estimators=200, random_state=42), Xtr, Xte, ytr, yte))

    best = max(results, key=lambda r: r["metrics"]["f1_macro"])

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_DIR / "best_model.pkl", "wb") as f:
        pickle.dump(best["pipeline"], f)

    with mlflow.start_run(run_name=f"register-{best['name']}"):
        mlflow.sklearn.log_model(best["pipeline"], "model", registered_model_name="iris-classifier")

    print(f"Best model: {best['name']}  metrics={best['metrics']}  → artifacts/best_model.pkl")

if __name__ == "__main__":
    main()
