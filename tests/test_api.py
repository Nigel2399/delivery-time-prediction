"""Integration + behavioural tests for the prediction API."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from delivery_time.api import app

# These tests need a trained model. If there isn't one, skip instead of failing.
pytestmark = pytest.mark.skipif(
    not Path("models/model.joblib").exists(), reason="No trained model - run training first"
)

VALID_ORDER = {
    "city": "Bengaluru",
    "restaurant_lat": 12.9716, "restaurant_lon": 77.5946,
    "customer_lat": 12.9900, "customer_lon": 77.6100,
    "rider_age": 28, "rider_rating": 4.6,
    "weather": "Cloudy", "traffic": "Medium", "vehicle_type": "scooter",
    "items_count": 3, "festival": "No",
    "order_time": "2026-12-01T15:00:00",
}


@pytest.fixture(scope="module")
def client():
    # 'with' runs the API's startup (loads the model) and shutdown
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_valid_order(client):
    r = client.post("/predict", json=VALID_ORDER)
    assert r.status_code == 200
    body = r.json()
    assert 5 <= body["predicted_minutes"] <= 180
    assert body["eta_range"].endswith("min")


def test_rejects_zero_items(client):
    r = client.post("/predict", json={**VALID_ORDER, "items_count": 0})
    assert r.status_code == 422


def test_rejects_unknown_city(client):
    r = client.post("/predict", json={**VALID_ORDER, "city": "Paris"})
    assert r.status_code == 422


def test_optional_fields_can_be_missing(client):
    order = {k: v for k, v in VALID_ORDER.items() if k not in ("rider_rating", "weather")}
    r = client.post("/predict", json=order)
    assert r.status_code == 200


def test_bad_conditions_take_longer(client):
    good = {**VALID_ORDER, "weather": "Sunny", "traffic": "Low"}
    bad = {**VALID_ORDER, "weather": "Stormy", "traffic": "Jam"}
    good_min = client.post("/predict", json=good).json()["predicted_minutes"]
    bad_min = client.post("/predict", json=bad).json()["predicted_minutes"]
    assert bad_min > good_min