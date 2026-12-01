"""
Train several models, track them all in MLflow, save the best one.
All settings come from configs/config.yaml.
Run: python -m delivery_time.train
"""
import json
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

from delivery_time.config import load_config
from delivery_time.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, build_feature_pipeline
from delivery_time.logger import get_logger

logger = get_logger("train")
CFG = load_config()

DATA_PATH = Path(CFG["paths"]["processed_data"])
MODEL_PATH = Path(CFG["paths"]["model"])
METADATA_PATH = Path(CFG["paths"]["model_metadata"])
TEST_FRACTION = CFG["split"]["test_fraction"]

# Text name in config.yaml  ->  actual Python class
MODEL_CLASSES = {
    "DummyRegressor": DummyRegressor,
    "Ridge": Ridge,
    "RandomForestRegressor": RandomForestRegressor,
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
}


def build_candidates(models_cfg: dict) -> dict:
    """Create one model object per entry in the config's 'models' section."""
    candidates = {}
    for name, spec in models_cfg.items():
        model_class = MODEL_CLASSES[spec["class"]]
        candidates[name] = model_class(**spec.get("params", {}))   # ** = pass dict as settings
    return candidates


def time_split(df: pd.DataFrame):
    """Older orders -> train, newest orders -> test (like real life)."""
    df = df.sort_values("order_time").reset_index(drop=True)
    cut = int(len(df) * (1 - TEST_FRACTION))
    return df.iloc[:cut], df.iloc[cut:]


def evaluate(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    abs_err = np.abs(y_true - y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "within_5_min_pct": float((abs_err <= 5).mean() * 100),
    }


def log_to_mlflow(name, model, pipe, metrics, train_seconds, n_train, n_test):
    """Record one experiment run in MLflow."""
    with mlflow.start_run(run_name=name):
        mlflow.log_param("model_type", name)
        mlflow.log_params({f"model__{k}": v for k, v in model.get_params().items()})
        mlflow.log_params({"train_rows": n_train, "test_rows": n_test, "test_fraction": TEST_FRACTION})
        mlflow.log_metrics({**metrics, "train_seconds": train_seconds})

        trusted_types = sio.get_untrusted_types(data=sio.dumps(pipe))
        mlflow.log_param("skops_trusted_types", ", ".join(trusted_types))
        mlflow.sklearn.log_model(pipe, name="model", skops_trusted_types=trusted_types)


def main():
    logger.info("========== TRAINING STARTED ==========")
    df = pd.read_csv(DATA_PATH)
    train_df, test_df = time_split(df)
    X_train, y_train = train_df.drop(columns=[TARGET]), train_df[TARGET]
    X_test, y_test = test_df.drop(columns=[TARGET]), test_df[TARGET]
    logger.info("Train: %d orders | Test: %d orders", len(train_df), len(test_df))

    mlflow.set_tracking_uri(CFG["mlflow"]["tracking_uri"])
    mlflow.set_experiment(CFG["mlflow"]["experiment_name"])

    candidates = build_candidates(CFG["models"])
    logger.info("Models to train (from config): %s", ", ".join(candidates))

    results = {}
    for name, model in candidates.items():
        pipe = Pipeline([("features", build_feature_pipeline()), ("model", model)])

        start = time.time()
        pipe.fit(X_train, y_train)
        train_seconds = time.time() - start
        metrics = evaluate(y_test, pipe.predict(X_test))

        log_to_mlflow(name, model, pipe, metrics, train_seconds, len(train_df), len(test_df))
        results[name] = (pipe, metrics)
        logger.info("%-24s MAE=%.2f  RMSE=%.2f  R2=%.3f  within5min=%.1f%%  (%.1fs)",
                    name, metrics["mae"], metrics["rmse"], metrics["r2"],
                    metrics["within_5_min_pct"], train_seconds)

    best_name = min(results, key=lambda n: results[n][1]["mae"])
    best_pipe, best_metrics = results[best_name]

    baseline_mae = results["baseline_mean"][1]["mae"]
    if best_metrics["mae"] >= baseline_mae:
        logger.error("No model beat the baseline - stopping!")
        raise RuntimeError("No model beat the baseline - do not ship!")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps({
        "model_name": best_name,
        "model_params": CFG["models"][best_name],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": best_metrics,
        "baseline_mae": baseline_mae,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
    }, indent=2))

    logger.info("BEST MODEL: %s (MAE %.2f min vs baseline %.2f min)", best_name, best_metrics["mae"], baseline_mae)
    logger.info("Saved model to %s", MODEL_PATH)
    logger.info("========== TRAINING FINISHED ==========")


if __name__ == "__main__":
    main()