"""
Plays the role of the company's production orders database.
In a real job this already exists - you only get read access to it.
Run once: python scripts/simulate_orders_db.py
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_ORDERS = 20_000
DB_PATH = Path("data/company_db/orders.db")

CITIES = {
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def build_orders(n: int) -> pd.DataFrame:
    city = RNG.choice(list(CITIES), size=n, p=[0.35, 0.30, 0.20, 0.15])
    base = np.array([CITIES[c] for c in city])
    rest_lat = base[:, 0] + RNG.normal(0, 0.05, n)
    rest_lon = base[:, 1] + RNG.normal(0, 0.05, n)
    cust_lat = rest_lat + RNG.normal(0, 0.03, n)
    cust_lon = rest_lon + RNG.normal(0, 0.03, n)
    distance = haversine_km(rest_lat, rest_lon, cust_lat, cust_lon)

    order_time = pd.Timestamp("2026-01-01") + pd.to_timedelta(RNG.integers(0, 300 * 24 * 60, n), unit="m")
    hour = order_time.hour.to_numpy()

    weather = RNG.choice(["Sunny", "Cloudy", "Rainy", "Stormy", "Foggy"], n, p=[0.40, 0.25, 0.20, 0.05, 0.10])
    traffic = RNG.choice(["Low", "Medium", "High", "Jam"], n, p=[0.30, 0.35, 0.25, 0.10])
    vehicle = RNG.choice(["motorcycle", "scooter", "bicycle"], n, p=[0.55, 0.35, 0.10])
    rider_age = RNG.integers(18, 50, n).astype(float)
    rider_rating = np.clip(RNG.normal(4.5, 0.3, n), 1, 5).round(1)
    items = RNG.integers(1, 8, n)
    festival = RNG.choice(["No", "Yes"], n, p=[0.95, 0.05])

    # Hidden "true" rules of the world - the model has to discover these
    traffic_min = pd.Series(traffic).map({"Low": 0, "Medium": 4, "High": 9, "Jam": 16}).to_numpy()
    weather_min = pd.Series(weather).map({"Sunny": 0, "Cloudy": 1, "Rainy": 5, "Stormy": 10, "Foggy": 4}).to_numpy()
    speed_kmh = pd.Series(vehicle).map({"motorcycle": 25, "scooter": 22, "bicycle": 12}).to_numpy()
    peak_min = np.isin(hour, [12, 13, 19, 20, 21]) * 5

    minutes = (
        8 + items * 1.2 + distance / speed_kmh * 60 + traffic_min + weather_min + peak_min
        + (festival == "Yes") * 8 - (rider_rating - 4.5) * 4 + RNG.normal(0, 3, n)
    )
    minutes = np.clip(minutes, 10, None).round().astype(int)

    df = pd.DataFrame({
        "order_id": [f"ORD{i:06d}" for i in range(n)],
        "order_time": order_time.strftime("%Y-%m-%d %H:%M:%S"),
        "city": city,
        "restaurant_lat": rest_lat.round(6),
        "restaurant_lon": rest_lon.round(6),
        "customer_lat": cust_lat.round(6),
        "customer_lon": cust_lon.round(6),
        "rider_age": rider_age,
        "rider_rating": rider_rating,
        "weather": weather,
        "traffic": traffic,
        "vehicle_type": vehicle,
        "items_count": items,
        "festival": festival,
        "delivery_minutes": minutes,
    })

    # Real production data is messy - add the usual problems
    df.loc[RNG.choice(n, 300, replace=False), "rider_rating"] = np.nan   # missing values
    df.loc[RNG.choice(n, 200, replace=False), "weather"] = None          # missing values
    df.loc[RNG.choice(n, 20, replace=False), "rider_age"] = 99           # bad entries
    df = pd.concat([df, df.sample(50, random_state=1)])                  # duplicate rows
    return df


def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = build_orders(N_ORDERS)
    conn = sqlite3.connect(DB_PATH)
    try:
        df.to_sql("orders", conn, if_exists="replace", index=False)
    finally:
        conn.close()
    print(f"Company database ready: {len(df)} orders -> {DB_PATH}")


if __name__ == "__main__":
    main()