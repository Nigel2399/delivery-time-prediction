"""
Data drift monitor: do new orders look like the data the model was trained on?
Run: python -m delivery_time.monitor data/new/orders_normal.csv
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from delivery_time.config import load_config
from delivery_time.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, FeatureEngineer
from delivery_time.logger import get_logger
from delivery_time.train import time_split

logger = get_logger("monitor")
CFG = load_config()
PSI_WARNING = CFG["monitoring"]["psi_warning"]
PSI_DRIFT = CFG["monitoring"]["psi_drift"]
EPS = 1e-4   # avoids dividing by zero when a group is empty


def psi_from_fractions(expected: np.ndarray, actual: np.ndarray) -> float:
    """expected = share of orders per group in training, actual = share in new data."""
    expected = np.clip(expected, EPS, None)
    actual = np.clip(actual, EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_numeric(ref: pd.Series, new: pd.Series, bins: int = 10) -> float:
    ref, new = ref.dropna(), new.dropna()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))  # bins with equal share in training
    edges[0], edges[-1] = -np.inf, np.inf                              # catch values beyond the training range
    expected = np.histogram(ref, bins=edges)[0] / len(ref)
    actual = np.histogram(new, bins=edges)[0] / len(new)
    return psi_from_fractions(expected, actual)


def psi_categorical(ref: pd.Series, new: pd.Series) -> float:
    ref = ref.fillna("MISSING").astype(str)
    new = new.fillna("MISSING").astype(str)
    cats = sorted(set(ref) | set(new))
    expected = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    actual = new.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return psi_from_fractions(expected, actual)


def status(psi: float) -> str:
    if psi >= PSI_DRIFT:
        return "DRIFT"
    if psi >= PSI_WARNING:
        return "WARNING"
    return "STABLE"


def main(new_path: str):
    # Reference = the exact data the model learned from
    train_df, _ = time_split(pd.read_csv(CFG["paths"]["processed_data"]))
    ref_raw = train_df.drop(columns=[TARGET])
    new_raw = pd.read_csv(new_path).drop(columns=[TARGET], errors="ignore")
    logger.info("Comparing %d new orders (%s) against %d training orders", len(new_raw), new_path, len(ref_raw))

    fe = FeatureEngineer()
    ref, new = fe.transform(ref_raw), fe.transform(new_raw)   # adds distance_km, order_hour, ...

    rows = []
    for col in NUMERIC_FEATURES:
        if ref[col].nunique() <= 10:                          # 0/1 flags etc. behave like categories
            psi = psi_categorical(ref[col], new[col])
        else:
            psi = psi_numeric(ref[col], new[col])
        rows.append({"feature": col, "psi": psi, "train_avg": ref[col].mean(), "new_avg": new[col].mean()})
    for col in CATEGORICAL_FEATURES:
        rows.append({"feature": col, "psi": psi_categorical(ref[col], new[col]),
                     "train_avg": np.nan, "new_avg": np.nan})

    # Also watch what the model itself predicts
    model = joblib.load(CFG["paths"]["model"])
    ref_pred = pd.Series(model.predict(ref_raw))
    new_pred = pd.Series(model.predict(new_raw))
    rows.append({"feature": "PREDICTED_MINUTES", "psi": psi_numeric(ref_pred, new_pred),
                 "train_avg": ref_pred.mean(), "new_avg": new_pred.mean()})

    report = pd.DataFrame(rows)
    report["status"] = report["psi"].apply(status)
    report = report.sort_values("psi", ascending=False).round(3)

    print("\n=== DRIFT REPORT (worst first) ===")
    print(report.to_string(index=False))

    drifted = report.loc[report["status"] == "DRIFT", "feature"].tolist()
    warned = report.loc[report["status"] == "WARNING", "feature"].tolist()
    if drifted:
        verdict = "DRIFT DETECTED - investigate and consider retraining"
        logger.error("%s | drifted features: %s", verdict, ", ".join(drifted))
    elif warned:
        verdict = "WARNING - some features are shifting, keep watching"
        logger.warning("%s | %s", verdict, ", ".join(warned))
    else:
        verdict = "ALL STABLE - model inputs look like training data"
        logger.info(verdict)

    out_path = Path(CFG["monitoring"]["report_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"new_data": new_path, "verdict": verdict,
                                    "features": report.to_dict(orient="records")}, indent=2, default=float))
    print(f"\nVERDICT: {verdict}\nSaved: {out_path}")
    if drifted:
        sys.exit(1)   # non-zero exit = a scheduler can raise an alert


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/new/orders_normal.csv")