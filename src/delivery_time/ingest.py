"""
Step 1 of the ML pipeline: pull raw orders from the company database.
Run: python src/delivery_time/ingest.py
"""
import logging
import sqlite3
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DB_PATH = Path("data/company_db/orders.db")
RAW_PATH = Path("data/raw/orders.csv")

QUERY = """
SELECT *
FROM orders
WHERE order_time >= :start_date
"""


def ingest(start_date: str = "2026-01-01") -> pd.DataFrame:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found at {DB_PATH}. Run scripts/simulate_orders_db.py first.")

    logger.info("Connecting to database %s", DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query(QUERY, conn, params={"start_date": start_date})
    finally:
        conn.close()

    logger.info("Pulled %d rows and %d columns", df.shape[0], df.shape[1])

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH, index=False)
    logger.info("Saved raw data to %s", RAW_PATH)
    return df


if __name__ == "__main__":
    ingest()