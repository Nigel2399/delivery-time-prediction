"""
Creates two batches of 'new production orders' (without delivery_minutes) to test monitoring:
  data/new/orders_normal.csv   -> same kind of world as training
  data/new/orders_drifted.csv  -> monsoon + bigger delivery area + lower rider ratings
Run: python scripts/simulate_new_orders.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import simulate_orders_db as sim  # reuse the generator from Step 2

OUT_DIR = Path("data/new")
N_ORDERS = 5000


def make_orders(seed: int):
    sim.RNG = np.random.default_rng(seed)             # fresh random numbers = different orders
    df = sim.build_orders(N_ORDERS)
    df = df.drop_duplicates("order_id").drop(columns=["delivery_minutes"])  # real new orders have no answer yet
    df.loc[df["rider_age"] > 65, "rider_age"] = np.nan  # the API would reject these bad ages
    return df.reset_index(drop=True)


def add_drift(df, seed: int):
    rng = np.random.default_rng(seed)
    n = len(df)

    m = rng.random(n) < 0.45                            # 1. monsoon: 45% of orders in rain or storm
    df.loc[m, "weather"] = rng.choice(["Rainy", "Stormy"], m.sum(), p=[0.7, 0.3])

    m = rng.random(n) < 0.35                            # 2. worse traffic everywhere
    df.loc[m, "traffic"] = rng.choice(["High", "Jam"], m.sum())

    for axis in ("lat", "lon"):                          # 3. delivery area expanded: customers 2.5x farther
        r, c = df[f"restaurant_{axis}"], df[f"customer_{axis}"]
        df[f"customer_{axis}"] = r + (c - r) * 2.5

    df["rider_rating"] = (df["rider_rating"] - 0.6).clip(lower=1.0)   # 4. lower-rated riders joined
    return df


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    normal = make_orders(seed=101)
    drifted = add_drift(make_orders(seed=202), seed=303)
    normal.to_csv(OUT_DIR / "orders_normal.csv", index=False)
    drifted.to_csv(OUT_DIR / "orders_drifted.csv", index=False)
    print(f"Saved {len(normal)} normal and {len(drifted)} drifted orders to {OUT_DIR}/")


if __name__ == "__main__":
    main()