"""
Quality gate: check data against rules before it is used.
Run: python -m delivery_time.validate                     (checks raw data)
     python -m delivery_time.validate <path-to-csv>       (checks any file)
"""
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

RAW_PATH = Path("data/raw/orders.csv")
TARGET = "delivery_minutes"
MAX_MISSING_PCT = 5.0

REQUIRED_COLUMNS = [
    "order_id", "order_time", "city",
    "restaurant_lat", "restaurant_lon", "customer_lat", "customer_lon",
    "rider_age", "rider_rating", "weather", "traffic", "vehicle_type",
    "items_count", "festival", TARGET,
]

NUMERIC_RANGES = {
    "rider_age": (18, 65),
    "rider_rating": (1.0, 5.0),
    "items_count": (1, 50),
    "restaurant_lat": (6, 37), "restaurant_lon": (68, 98),
    "customer_lat": (6, 37), "customer_lon": (68, 98),
    TARGET: (5, 180),
}

ALLOWED_VALUES = {
    "city": {"Bengaluru", "Mumbai", "Delhi", "Hyderabad"},
    "weather": {"Sunny", "Cloudy", "Rainy", "Stormy", "Foggy"},
    "traffic": {"Low", "Medium", "High", "Jam"},
    "vehicle_type": {"motorcycle", "scooter", "bicycle"},
    "festival": {"Yes", "No"},
}


def validate(df: pd.DataFrame) -> list[dict]:
    issues = []

    def add(severity, check, column, detail):
        issues.append({"severity": severity, "check": check, "column": column, "detail": detail})

    # 1. Schema: all expected columns present
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    for c in missing_cols:
        add("CRITICAL", "missing_column", c, "column not found")
    if missing_cols:
        return issues

    # 2. Duplicate orders
    dup = int(df["order_id"].duplicated().sum())
    if dup:
        add("WARNING", "duplicates", "order_id", f"{dup} duplicate orders")

    # 3. Missing values
    for col in REQUIRED_COLUMNS:
        n = int(df[col].isna().sum())
        if n:
            pct = n / len(df) * 100
            severity = "CRITICAL" if col == TARGET or pct > MAX_MISSING_PCT else "WARNING"
            add(severity, "missing_values", col, f"{n} rows ({pct:.1f}%)")

    # 4. Impossible numeric values
    for col, (lo, hi) in NUMERIC_RANGES.items():
        bad = int((df[col].notna() & ~df[col].between(lo, hi)).sum())
        if bad:
            add("WARNING", "out_of_range", col, f"{bad} rows outside [{lo}, {hi}]")

    # 5. Unknown categories
    for col, allowed in ALLOWED_VALUES.items():
        unknown = set(df[col].dropna().unique()) - allowed
        if unknown:
            add("WARNING", "unknown_category", col, f"unexpected values: {sorted(unknown)}")

    return issues


def report(issues: list[dict]) -> bool:
    """Log every issue. Returns True if the data is usable (no CRITICAL issues)."""
    for i in issues:
        log = logger.error if i["severity"] == "CRITICAL" else logger.warning
        log("[%s] %s | %s | %s", i["severity"], i["check"], i["column"], i["detail"])

    critical = [i for i in issues if i["severity"] == "CRITICAL"]
    if critical:
        logger.error("VALIDATION FAILED: %d critical issue(s)", len(critical))
        return False
    logger.info("VALIDATION PASSED with %d warning(s)", len(issues))
    return True


def main(path: Path = RAW_PATH):
    df = pd.read_csv(path)
    logger.info("Validating %s (%d rows)", path, len(df))
    if not report(validate(df)):
        sys.exit(1)  # non-zero exit = stop the pipeline


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RAW_PATH)