"""
Shared test fixtures. pytest loads this file automatically.
Any test can use `sample_orders` just by adding it as a parameter.
"""
import pandas as pd
import pytest


@pytest.fixture
def sample_orders() -> pd.DataFrame:
    """4 hand-made, perfectly valid orders where we KNOW the correct answers.
    2026-03-02 = Monday, 03-03 = Tuesday, 03-07 = Saturday, 03-08 = Sunday.
    """
    return pd.DataFrame({
        "order_id": ["ORD1", "ORD2", "ORD3", "ORD4"],
        "order_time": ["2026-03-02 12:30:00", "2026-03-07 20:15:00",
                       "2026-03-03 09:00:00", "2026-03-08 19:45:00"],
        "city": ["Bengaluru", "Mumbai", "Delhi", "Hyderabad"],
        "restaurant_lat": [12.97, 19.07, 28.61, 17.38],
        "restaurant_lon": [77.59, 72.87, 77.20, 78.48],
        "customer_lat": [12.99, 19.10, 28.63, 17.40],
        "customer_lon": [77.61, 72.90, 77.22, 78.50],
        "rider_age": [25.0, 32.0, 41.0, 29.0],
        "rider_rating": [4.6, 4.2, 4.9, 4.4],
        "weather": ["Sunny", "Rainy", "Cloudy", "Stormy"],
        "traffic": ["Low", "High", "Medium", "Jam"],
        "vehicle_type": ["motorcycle", "scooter", "bicycle", "motorcycle"],
        "items_count": [2, 4, 1, 6],
        "festival": ["No", "No", "Yes", "No"],
        "delivery_minutes": [22, 38, 30, 45],
    })