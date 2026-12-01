"""
Evaluation report: How good is the model? Where does it fail? What does it rely on?
Run: python -m delivery_time.evaluate
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw charts straight into image files (no pop-up windows)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from delivery_time.features import TARGET
from delivery_time.train import DATA_PATH, MODEL_PATH, evaluate, time_split

REPORT_DIR = Path("reports")
SEGMENT_COLUMNS = ["city", "traffic", "weather", "vehicle_type", "festival"]


def error_by_segment(test_df: pd.DataFrame, abs_err: np.ndarray, column: str) -> pd.DataFrame:
    """Average error (MAE) for each group in a column, worst group first."""
    return (
        test_df.assign(abs_error=abs_err)
        .groupby(column, dropna=False)["abs_error"]       # dropna=False -> also show the 'missing' group
        .agg(orders="count", mae="mean")
        .round(2)
        .sort_values("mae", ascending=False)
    )


def save_plots(y_test, y_pred, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: each dot is one order. Perfect predictions would sit on the red line.
    axes[0].scatter(y_test, y_pred, s=5, alpha=0.3)
    lims = [y_test.min(), y_test.max()]
    axes[0].plot(lims, lims, "r--", label="perfect prediction")
    axes[0].set(xlabel="Actual minutes", ylabel="Predicted minutes", title="Predicted vs actual")
    axes[0].legend()

    # Right: how big the errors are. A tall narrow bump around 0 = good model.
    axes[1].hist(y_pred - y_test, bins=50)
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set(xlabel="Error = predicted - actual (minutes)", ylabel="Number of orders",
                title="Distribution of errors")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    REPORT_DIR.mkdir(exist_ok=True)

    # Load the saved best model and rebuild the exact same test set as training used
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)
    _, test_df = time_split(df)
    X_test, y_test = test_df.drop(columns=[TARGET]), test_df[TARGET]

    y_pred = model.predict(X_test)
    abs_err = np.abs(y_test.to_numpy() - y_pred)

    # ---- 1. Overall scores ----
    overall = evaluate(y_test, y_pred)
    print("\n=== 1. OVERALL (test set:", len(test_df), "newest orders) ===")
    for k, v in overall.items():
        print(f"  {k:<18} {v:.2f}")

    # ---- 2. Error analysis by segment ----
    print("\n=== 2. ERROR BY SEGMENT (worst group first) ===")
    segments = {}
    for col in SEGMENT_COLUMNS:
        table = error_by_segment(test_df, abs_err, col)
        print(f"\n-- {col} --")
        print(table.to_string())
        segments[col] = table.reset_index().astype({col: str}).to_dict(orient="records")

    # ---- 3. Biggest individual mistakes ----
    print("\n=== 3. TOP 10 WORST PREDICTIONS ===")
    worst = test_df.assign(predicted=y_pred.round(1), abs_error=abs_err.round(1)).nlargest(10, "abs_error")
    print(worst[["order_id", "city", "traffic", "weather", "vehicle_type",
                 TARGET, "predicted", "abs_error"]].to_string(index=False))

    # ---- 4. Feature importance (shuffle each column, see how much worse MAE gets) ----
    print("\n=== 4. FEATURE IMPORTANCE (how many minutes MAE gets worse when column is shuffled) ===")
    result = permutation_importance(
        model, X_test, y_test, n_repeats=5, random_state=42, scoring="neg_mean_absolute_error"
    )
    importance = (
        pd.DataFrame({"raw_column": X_test.columns, "mae_increase_min": result.importances_mean})
        .sort_values("mae_increase_min", ascending=False)
        .round(3)
    )
    print(importance.to_string(index=False))

    # ---- 5. Save everything ----
    save_plots(y_test, y_pred, REPORT_DIR / "evaluation_plots.png")
    (REPORT_DIR / "evaluation_report.json").write_text(json.dumps({
        "overall": overall,
        "error_by_segment": segments,
        "feature_importance": importance.to_dict(orient="records"),
    }, indent=2))
    print(f"\nSaved: {REPORT_DIR / 'evaluation_report.json'} and {REPORT_DIR / 'evaluation_plots.png'}")


if __name__ == "__main__":
    main()