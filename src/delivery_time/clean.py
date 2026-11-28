"""
Fix clearly-wrong data and save a clean copy for training.
Run: python -m delivery_time.clean
"""
import logging
from pathlib import Path

import pandas as pd

from delivery_time.validate import ALLOWED_VALUES, NUMERIC_RANGES, RAW_PATH, TARGET, report, validate

logger = logging.getLogger(__name__)

PROCESSED_PATH = Path("data/processed/orders_clean.csv")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Remove duplicate orders
    before = len(df)
    df = df.drop_duplicates(subset="order_id", keep="first")
    logger.info("Removed %d duplicate orders", before - len(df))

    # 2. Impossible feature values -> missing (the model pipeline fills these later)
    for col, (lo, hi) in NUMERIC_RANGES.items():
        if col == TARGET:
            continue
        bad = df[col].notna() & ~df[col].between(lo, hi)
        if bad.any():
            df.loc[bad, col] = float("nan")
            logger.info("Set %d impossible values in '%s' to missing", bad.sum(), col)

    # 3. Unknown categories -> missing
    for col, allowed in ALLOWED_VALUES.items():
        bad = df[col].notna() & ~df[col].isin(allowed)
        if bad.any():
            df.loc[bad, col] = None
            logger.info("Set %d unknown values in '%s' to missing", bad.sum(), col)

    # 4. Rows without a valid target are useless for training
    lo, hi = NUMERIC_RANGES[TARGET]
    keep = df[TARGET].between(lo, hi)
    logger.info("Dropped %d rows with missing/invalid target", int((~keep).sum()))
    return df[keep].reset_index(drop=True)


def main():
    df = pd.read_csv(RAW_PATH)
    logger.info("Loaded %d raw rows", len(df))
    df = clean(df)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    logger.info("Saved %d clean rows to %s", len(df), PROCESSED_PATH)

    logger.info("Re-validating cleaned data...")
    report(validate(df))


if __name__ == "__main__":
    main()