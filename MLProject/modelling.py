"""Training model otomatis untuk MLflow Project & GitHub Actions CI (Kriteria 3)."""

import argparse
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset_preprocessing"
TARGET_COL = "target"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_iter", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    in_mlflow_run = bool(os.environ.get("MLFLOW_RUN_ID"))
    if not in_mlflow_run:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        if not tracking_uri:
            mlruns_dir = (BASE_DIR / "mlruns").resolve()
            mlruns_dir.mkdir(parents=True, exist_ok=True)
            tracking_uri = mlruns_dir.as_uri()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("workflow_ci_fadhil_fajri_rahsb03")
    else:
        tracking_uri = mlflow.get_tracking_uri()

    mlflow.sklearn.autolog(log_models=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL]

    ctx = mlflow.start_run() if not in_mlflow_run else mlflow.start_run(run_id=os.environ["MLFLOW_RUN_ID"])
    with ctx:
        model = LogisticRegression(max_iter=args.max_iter, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred),
            "test_recall": recall_score(y_test, y_pred),
            "test_f1": f1_score(y_test, y_pred),
            "test_roc_auc": roc_auc_score(y_test, y_proba),
        }
        mlflow.log_metrics(metrics)

        print(f"Tracking URI : {tracking_uri}")
        for k, v in metrics.items():
            print(f"{k:15s}: {v:.4f}")


if __name__ == "__main__":
    main()
