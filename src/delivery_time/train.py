"""
Train several models, track them all in MLflow, save the best one.
Run: python -m delivery_time.train
"""
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from delivery_time.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, build_feature_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DATA_PATH = Path("data/processed/orders_clean.csv")
MODEL_PATH = Path("models/model.joblib")
METADATA_PATH = Path("models/model_metadata.json")
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "delivery-time-prediction"
TEST_FRACTION = 0.2

CANDIDATES = {
    "baseline_mean": DummyRegressor(strategy="mean"),
    "ridge": Ridge(alpha=1.0),
    "random_forest": RandomForestRegressor(n_estimators=200, max_depth=12, n_jobs=-1, random_state=42),
    "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42),
}


def time_split(df: pd.DataFrame):
    """Older orders -> train, newest orders -> test (like real life)."""
    df = df.sort_values("order_time").reset_index(drop=True)
    cut = int(len(df) * (1 - TEST_FRACTION))
    return df.iloc[:cut], df.iloc[cut:]


def evaluate(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    abs_err = np.abs(y_true - y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),              # avg minutes off
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),     # punishes big misses
        "r2": float(r2_score(y_true, y_pred)),                          # 1.0 = perfect
        "within_5_min_pct": float((abs_err <= 5).mean() * 100),         # business metric
    }


def log_to_mlflow(name, model, pipe, metrics, train_seconds, n_train, n_test):
    """Record one experiment run in MLflow."""
    with mlflow.start_run(run_name=name):
        mlflow.log_param("model_type", name)
        mlflow.log_params({f"model__{k}": v for k, v in model.get_params().items()})
        mlflow.log_params({"train_rows": n_train, "test_rows": n_test})
        mlflow.log_metrics({**metrics, "train_seconds": train_seconds})

        # MLflow's safe format must be told which of OUR classes to trust
        trusted_types = sio.get_untrusted_types(data=sio.dumps(pipe))
        mlflow.log_param("skops_trusted_types", ", ".join(trusted_types))
        mlflow.sklearn.log_model(pipe, name="model", skops_trusted_types=trusted_types)


def main():
    df = pd.read_csv(DATA_PATH)
    train_df, test_df = time_split(df)
    X_train, y_train = train_df.drop(columns=[TARGET]), train_df[TARGET]
    X_test, y_test = test_df.drop(columns=[TARGET]), test_df[TARGET]
    logger.info("Train: %d orders (%s -> %s)", len(train_df), train_df.order_time.min()[:10], train_df.order_time.max()[:10])
    logger.info("Test:  %d orders (%s -> %s)", len(test_df), test_df.order_time.min()[:10], test_df.order_time.max()[:10])

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    results = {}
    for name, model in CANDIDATES.items():
        pipe = Pipeline([("features", build_feature_pipeline()), ("model", model)])

        start = time.time()
        pipe.fit(X_train, y_train)
        train_seconds = time.time() - start
        metrics = evaluate(y_test, pipe.predict(X_test))

        log_to_mlflow(name, model, pipe, metrics, train_seconds, len(train_df), len(test_df))

        results[name] = (pipe, metrics)
        logger.info("%-24s MAE=%.2f  RMSE=%.2f  R2=%.3f  within5min=%.1f%%",
                    name, metrics["mae"], metrics["rmse"], metrics["r2"], metrics["within_5_min_pct"])

    best_name = min(results, key=lambda n: results[n][1]["mae"])
    best_pipe, best_metrics = results[best_name]

    baseline_mae = results["baseline_mean"][1]["mae"]
    if best_metrics["mae"] >= baseline_mae:
        raise RuntimeError("No model beat the baseline - do not ship!")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps({
        "model_name": best_name,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": best_metrics,
        "baseline_mae": baseline_mae,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
    }, indent=2))

    logger.info("BEST MODEL: %s (MAE %.2f min vs baseline %.2f min)", best_name, best_metrics["mae"], baseline_mae)
    logger.info("Saved to %s and %s", MODEL_PATH, METADATA_PATH)


if __name__ == "__main__":
    main()